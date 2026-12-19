"""Module B — Collection, preparation and data quality.

Owner: Blue Team (MOHAMMED AYYADI). Raw lab logs are produced by the Red Team
(datagen.py), which plays the role of "logs provided by the Red pair" (B1).

Covers:
  B1 use a cybersecurity dataset (here: the team-built lab flows)
  B2 feature dictionary, classes, data sources
  B3 missing values, duplicates, categoricals, normalization, class imbalance
  B4 train/validation/test split; fit transforms ONLY on train
  B5 leakage control: drop identifiers, no label-derived features, clean splits
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import datagen as dg
from .common import DATA_PROCESSED, DATA_RAW, REPORTS_DIR, ensure_dirs, get_logger

log = get_logger("module_b")

# Human-readable feature dictionary (B2).
FEATURE_DICTIONARY = {
    "proto": "Transport protocol (tcp/udp/icmp) — categorical.",
    "service": "Application service inferred for the flow (http/ssh/dns/ftp/-).",
    "duration": "Flow duration in seconds.",
    "src_bytes": "Bytes sent by the source host.",
    "dst_bytes": "Bytes sent by the destination host.",
    "src_pkts": "Packets sent by the source host.",
    "dst_pkts": "Packets sent by the destination host.",
    "dst_port": "Destination TCP/UDP port.",
    "conn_count": "Connections to the same destination host in the time window.",
    "srv_count": "Connections to the same service in the time window.",
    "failed_logins": "Failed authentication attempts observed in the flow.",
    "syn_ratio": "Fraction of SYN packets in the flow (0..1).",
}


@dataclass
class Dataset:
    """A fully prepared, split and transformed dataset ready for Module C/E."""
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    cat_train: np.ndarray            # attack_cat for test-set per-category metrics
    cat_test: np.ndarray
    feature_names: list[str]
    preprocessor: ColumnTransformer
    class_weight: dict = field(default_factory=dict)
    feature_ranges: np.ndarray = None  # (2, n_features) min/max on train (Module E)
    raw_test: "pd.DataFrame" = None    # untransformed test rows (for SOAR routing, D)


def quality_report(df: pd.DataFrame) -> dict:
    """Compute the data-quality summary used to justify the cleaning steps (B3)."""
    feat = dg.NUMERIC_FEATURES + dg.CATEGORICAL_FEATURES
    dup_mask = df.duplicated(subset=feat, keep="first")
    counts = df[dg.LABEL_COLUMN].value_counts()
    n_attack = int(counts.get(1, 0))
    n_benign = int(counts.get(0, 0))
    return {
        "n_rows": len(df),
        "n_duplicates_on_features": int(dup_mask.sum()),
        "missing_per_column": df[feat].isna().sum().to_dict(),
        "class_counts": {"benign": n_benign, "attack": n_attack},
        "imbalance_ratio": round(n_benign / max(n_attack, 1), 2),
        "attack_cat_counts": df[dg.CATEGORY_COLUMN].value_counts().to_dict(),
    }


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact feature-duplicates before any split (B3/B5).

    Missing values are deliberately NOT filled here: imputation is a learned
    statistic, so it lives in the preprocessor and is fit on the training split
    only (B4, audit #11). Identifiers (flow_id, ts) are never used as features;
    attack_cat is kept for reporting only.
    """
    feat = dg.NUMERIC_FEATURES + dg.CATEGORICAL_FEATURES
    before = len(df)
    df = df.drop_duplicates(subset=feat, keep="first").reset_index(drop=True)
    log.info("Removed %d exact feature-duplicate rows", before - len(df))
    return df


def build_preprocessor() -> ColumnTransformer:
    """The single feature transform shared by Modules A, B (and so C, D, E).

    Numeric: median imputation then standardisation; categorical: one-hot.
    Always fit it on a training split only (B4): the imputation medians and the
    scaling statistics are then learned from training data alone.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("num", numeric, dg.NUMERIC_FEATURES),
        ("cat", OneHotEncoder(handle_unknown="ignore"), dg.CATEGORICAL_FEATURES),
    ])


def _assert_no_leakage(df_train, df_test):
    """B5: identifiers dropped, and no feature is derived from the label."""
    assert "flow_id" not in df_train.columns, "flow_id must be dropped before modelling"
    assert dg.CATEGORY_COLUMN not in (dg.NUMERIC_FEATURES + dg.CATEGORICAL_FEATURES), \
        "attack_cat (label-derived) must never be a feature"
    # Train/test must not share identical feature rows (would inflate scores).
    # Hard failure, not just a log line (audit #11).
    feat = dg.NUMERIC_FEATURES + dg.CATEGORICAL_FEATURES
    merged = df_train[feat].merge(df_test[feat], how="inner")
    log.info("Train/test shared identical feature rows: %d", len(merged))
    assert len(merged) == 0, f"B5 leakage: train and test share {len(merged)} identical rows"


def prepare(config: dict, df: pd.DataFrame | None = None, save: bool = True) -> Dataset:
    """Full Module B pipeline -> a ready-to-model Dataset."""
    ensure_dirs()
    if df is None:
        raw = DATA_RAW / "lab_flows.csv"
        if not raw.exists():
            df = dg.generate_dataset(config)
            df.to_csv(raw, index=False)
        else:
            df = pd.read_csv(raw)

    rep = quality_report(df)
    log.info("Quality: %d rows | %d dup | imbalance benign:attack = %.1f:1",
             rep["n_rows"], rep["n_duplicates_on_features"], rep["imbalance_ratio"])

    df = clean(df)

    y = df[dg.LABEL_COLUMN].to_numpy()
    cat = df[dg.CATEGORY_COLUMN].to_numpy()
    X = df[dg.NUMERIC_FEATURES + dg.CATEGORICAL_FEATURES]
    # Identifiers travel WITH the split (never as features) so every alert can be
    # traced back to its original flow (demo step 2 / D5, audit #13). A public
    # dataset without them gets positional ids and no timestamp.
    ids = pd.DataFrame({
        "flow_id": df["flow_id"] if "flow_id" in df else df.index.astype(str),
        "ts": df["ts"] if "ts" in df else pd.Series([None] * len(df), index=df.index),
    })

    # B4: stratified split, test held out first, then validation from the rest.
    seed = config["seed"]
    Xtr, Xte, ytr, yte, ctr, cte, idtr, idte = train_test_split(
        X, y, cat, ids, test_size=config["data"]["test_size"], stratify=y, random_state=seed)
    val_frac = config["data"]["val_size"] / (1 - config["data"]["test_size"])
    Xtr, Xva, ytr, yva, ctr, _, idtr, _ = train_test_split(
        Xtr, ytr, ctr, idtr, test_size=val_frac, stratify=ytr, random_state=seed)

    _assert_no_leakage(Xtr, Xte)

    # Fit transforms on TRAIN ONLY (B4).
    pre = build_preprocessor()
    Xtr_t = pre.fit_transform(Xtr)
    Xva_t = pre.transform(Xva)
    Xte_t = pre.transform(Xte)
    if hasattr(Xtr_t, "toarray"):
        Xtr_t, Xva_t, Xte_t = Xtr_t.toarray(), Xva_t.toarray(), Xte_t.toarray()
    Xtr_t, Xva_t, Xte_t = map(lambda a: a.astype(np.float32), (Xtr_t, Xva_t, Xte_t))

    feat_names = list(pre.get_feature_names_out())

    # B3: class imbalance -> balanced class weights (used by LogReg/RF/MLP).
    n = len(ytr)
    cw = {c: n / (2 * np.sum(ytr == c)) for c in (0, 1)}

    ranges = np.vstack([Xtr_t.min(axis=0), Xtr_t.max(axis=0)])  # for Module E bounds

    raw_test = Xte.copy()
    raw_test[dg.CATEGORY_COLUMN] = cte
    raw_test[dg.LABEL_COLUMN] = yte
    raw_test["flow_id"] = idte["flow_id"].to_numpy()     # traceability only (D5)
    raw_test["ts"] = idte["ts"].to_numpy()

    ds = Dataset(
        X_train=Xtr_t, X_val=Xva_t, X_test=Xte_t,
        y_train=ytr, y_val=yva, y_test=yte,
        cat_train=ctr, cat_test=cte,
        feature_names=feat_names, preprocessor=pre,
        class_weight=cw, feature_ranges=ranges, raw_test=raw_test,
    )

    if save:
        import joblib
        np.savez_compressed(
            DATA_PROCESSED / "splits.npz",
            X_train=Xtr_t, X_val=Xva_t, X_test=Xte_t,
            y_train=ytr, y_val=yva, y_test=yte, cat_test=cte,
            feature_names=np.array(feat_names),
        )
        joblib.dump(pre, DATA_PROCESSED / "preprocessor.joblib")
        _write_feature_dictionary(rep)
        log.info("Saved processed splits + preprocessor to %s", DATA_PROCESSED)
    return ds


def _write_feature_dictionary(rep: dict):
    """Persist the B2 feature dictionary + quality summary as markdown."""
    lines = ["# Module B — Feature dictionary & data quality\n",
             "## Data source\n",
             "Team-built synthetic lab flows generated by the Red-Team scenario "
             "simulators (`datagen.py`). Public alternatives (UNSW-NB15, CIC-IDS2017) "
             "are drop-in: replace `data/raw/lab_flows.csv` with the same schema.\n",
             "## Classes\n",
             f"- benign: {rep['class_counts']['benign']}  |  attack: {rep['class_counts']['attack']}",
             f"- imbalance ratio (benign:attack) = {rep['imbalance_ratio']} : 1",
             f"- per-category: {rep['attack_cat_counts']}\n",
             "## Features\n",
             "| feature | description |", "|---|---|"]
    for k, v in FEATURE_DICTIONARY.items():
        lines.append(f"| `{k}` | {v} |")
    lines += ["\n## Quality issues handled (B3/B5)\n",
              f"- exact feature-duplicate rows removed: {rep['n_duplicates_on_features']}",
              f"- missing values: {rep['missing_per_column']} — median `SimpleImputer` "
              "inside the preprocessor, fit on the training split only (B4)",
              "- train/test identical-row check is a hard assert (B5)",
              "- identifiers `flow_id`, `ts` dropped before modelling (B5)",
              "- `attack_cat` kept for reporting only — never used as a feature (B5)",
              "- transforms fit on the training split only (B4)"]
    (REPORTS_DIR / "module_b_feature_dictionary.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    from .common import load_config, set_seed
    cfg = load_config()
    set_seed(cfg["seed"])
    ds = prepare(cfg)
    log.info("Shapes: train=%s val=%s test=%s | features=%d",
             ds.X_train.shape, ds.X_val.shape, ds.X_test.shape, len(ds.feature_names))
    log.info("Class weights: %s", {k: round(v, 3) for k, v in ds.class_weight.items()})


if __name__ == "__main__":
    main()
