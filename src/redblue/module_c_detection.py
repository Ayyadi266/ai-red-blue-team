"""Module C — Blue Team intelligent detection.

Owner: Blue Team (Haytam Lzaar).

  Supervised   : Logistic Regression (baseline) + Random Forest   (C)
  Unsupervised : K-Means + Isolation Forest, with anomaly analysis (C)
  Neural net   : a simple MLP in PyTorch (main framework)          (C)

C1 we discuss FN vs FP cost (see metrics.py / report).
C2 accuracy is never used alone — recall/F1/confusion matrix reported.
C3 an anomaly score / cluster is never presented as proof of attack on its own:
   the unsupervised part is evaluated and labelled as a *signal*, not a verdict.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from . import datagen as dg
from .common import (DATA_RAW, FIGURES_DIR, MODELS_DIR, REPORTS_DIR, ensure_dirs,
                     get_logger)
from .metrics import classification_metrics, plot_confusion

log = get_logger("module_c")


# --------------------------------------------------------------------------- #
# PyTorch MLP (main neural network)                                            #
# --------------------------------------------------------------------------- #
def _build_mlp(in_dim, hidden):
    import torch.nn as nn

    layers, prev = [], in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(0.2)]
        prev = h
    layers += [nn.Linear(prev, 2)]
    return nn.Sequential(*layers)


def train_mlp(ds, config):
    """Train the PyTorch MLP with class-weighted loss; return (model, metrics)."""
    import torch
    import torch.nn as nn

    torch.manual_seed(config["seed"])
    mcfg = config["detection"]["mlp"]
    model = _build_mlp(ds.X_train.shape[1], mcfg["hidden"])

    Xtr = torch.tensor(ds.X_train)
    ytr = torch.tensor(ds.y_train, dtype=torch.long)
    Xva = torch.tensor(ds.X_val)
    yva = torch.tensor(ds.y_val, dtype=torch.long)

    w = torch.tensor([ds.class_weight[0], ds.class_weight[1]], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=mcfg["lr"])

    n, bs = len(Xtr), mcfg["batch_size"]
    best_f1, best_state = -1.0, None
    for epoch in range(mcfg["epochs"]):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()
        # validation F1 for early-model-selection
        model.eval()
        with torch.no_grad():
            vpred = model(Xva).argmax(1).numpy()
        f1 = classification_metrics(yva.numpy(), vpred)["f1"]
        if f1 > best_f1:
            best_f1, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        proba = torch.softmax(model(torch.tensor(ds.X_test)), 1)[:, 1].numpy()
    pred = (proba >= 0.5).astype(int)
    met = classification_metrics(ds.y_test, pred)
    met["model"] = "MLP (PyTorch)"
    torch.save(model.state_dict(), MODELS_DIR / "mlp.pt")
    plot_confusion(ds.y_test, pred, "MLP (PyTorch)", FIGURES_DIR / "cm_mlp.png")
    return model, met, proba


# --------------------------------------------------------------------------- #
# Supervised classical models                                                  #
# --------------------------------------------------------------------------- #
def train_supervised(ds, config):
    results = {}
    cw = ds.class_weight

    logreg = LogisticRegression(max_iter=1000, class_weight=cw)
    logreg.fit(ds.X_train, ds.y_train)
    pred = logreg.predict(ds.X_test)
    results["logreg"] = classification_metrics(ds.y_test, pred) | {"model": "LogisticRegression (baseline)"}
    joblib.dump(logreg, MODELS_DIR / "logreg.joblib")
    plot_confusion(ds.y_test, pred, "Logistic Regression", FIGURES_DIR / "cm_logreg.png")

    rf = RandomForestClassifier(
        n_estimators=config["detection"]["rf_estimators"],
        class_weight="balanced_subsample", random_state=config["seed"], n_jobs=-1)
    rf.fit(ds.X_train, ds.y_train)
    pred = rf.predict(ds.X_test)
    proba = rf.predict_proba(ds.X_test)[:, 1]
    results["random_forest"] = classification_metrics(ds.y_test, pred) | {"model": "RandomForest"}
    joblib.dump(rf, MODELS_DIR / "random_forest.joblib")
    plot_confusion(ds.y_test, pred, "Random Forest", FIGURES_DIR / "cm_rf.png")
    return results, rf, proba


# --------------------------------------------------------------------------- #
# Unsupervised models (signals, not verdicts — C3)                             #
# --------------------------------------------------------------------------- #
def train_unsupervised(ds, config):
    """Fit Isolation Forest + K-Means on benign-ish train data; evaluate as signals."""
    iso = IsolationForest(
        contamination=config["detection"]["isoforest_contamination"],
        random_state=config["seed"], n_jobs=-1)
    iso.fit(ds.X_train)
    # IsolationForest: -1 == anomaly -> map to attack=1
    iso_pred = (iso.predict(ds.X_test) == -1).astype(int)
    iso_met = classification_metrics(ds.y_test, iso_pred) | {"model": "IsolationForest (signal)"}
    joblib.dump(iso, MODELS_DIR / "isoforest.joblib")

    km = KMeans(n_clusters=config["detection"]["kmeans_clusters"],
                random_state=config["seed"], n_init=10)
    train_clusters = km.fit_predict(ds.X_train)
    # Label each cluster by its TRAIN attack rate, then apply to test (C3: a cluster
    # is only a heuristic signal; we state this explicitly and still measure it).
    attack_rate = {c: ds.y_train[train_clusters == c].mean() for c in range(km.n_clusters)}
    anomalous = {c for c, r in attack_rate.items() if r >= 0.5}
    km_pred = np.array([1 if c in anomalous else 0 for c in km.predict(ds.X_test)])
    km_met = classification_metrics(ds.y_test, km_pred) | {"model": "K-Means (signal)"}
    joblib.dump(km, MODELS_DIR / "kmeans.joblib")

    return {"isolation_forest": iso_met, "kmeans": km_met,
            "kmeans_cluster_attack_rate": {int(k): round(float(v), 3) for k, v in attack_rate.items()}}


# --------------------------------------------------------------------------- #
# R2 / B5 — leave-one-scenario-out: detect a Red scenario never seen in training #
# --------------------------------------------------------------------------- #
def leave_one_scenario_out(config, df: pd.DataFrame | None = None) -> dict:
    """For each Red scenario, train WITHOUT any of its flows, test on all of them.

    The random split used elsewhere lets every scenario appear in both train and
    test, so it only measures recognition of *known* attacks. Requirement R2 asks
    for evaluation on Red scenarios not used for training: this is that test.
    Benign traffic is split once (75/25) so the benign false-positive rate is
    measured on unseen benign flows too.
    """
    from .module_b_data import build_preprocessor, clean

    if df is None:
        df = pd.read_csv(DATA_RAW / "lab_flows.csv")
    df = clean(df)
    feat = dg.NUMERIC_FEATURES + dg.CATEGORICAL_FEATURES
    lab, cat, seed = dg.LABEL_COLUMN, dg.CATEGORY_COLUMN, config["seed"]

    ben_tr, ben_te = train_test_split(df[df[lab] == 0], test_size=0.25, random_state=seed)
    out = {}
    for sc in sorted(df.loc[df[lab] == 1, cat].unique()):
        train = pd.concat([ben_tr, df[(df[lab] == 1) & (df[cat] != sc)]])
        test = pd.concat([ben_te, df[df[cat] == sc]])
        assert sc not in set(train[cat]), f"R2 violated: {sc} leaked into training"

        pre = build_preprocessor()
        Xtr, Xte = pre.fit_transform(train[feat]), pre.transform(test[feat])
        if hasattr(Xtr, "toarray"):
            Xtr, Xte = Xtr.toarray(), Xte.toarray()
        held = (test[cat] == sc).to_numpy()

        models = {
            "random_forest": RandomForestClassifier(
                n_estimators=config["detection"]["rf_estimators"],
                class_weight="balanced_subsample", random_state=seed, n_jobs=-1),
            "logreg": LogisticRegression(max_iter=1000, class_weight="balanced"),
        }
        res = {"n_unseen_attacks": int(held.sum())}
        for name, model in models.items():
            pred = model.fit(Xtr, train[lab]).predict(Xte)
            res[name] = {"recall_unseen": round(float(pred[held].mean()), 4),
                         "fpr_benign": round(float(pred[~held].mean()), 4)}
        out[sc] = res
    return out


def _recall_by_category(y_pred, categories) -> dict:
    """Per-scenario recall on the ordinary random split (scenario seen in training)."""
    return {sc: round(float((y_pred[categories == sc] == 1).mean()), 4)
            for sc in sorted(set(categories)) if sc != "benign"}


def run(ds, config, raw_df: pd.DataFrame | None = None) -> dict:
    """Train every Module C model and persist a comparison table."""
    ensure_dirs()
    sup, rf, rf_proba = train_supervised(ds, config)
    unsup = train_unsupervised(ds, config)
    _, mlp_met, mlp_proba = train_mlp(ds, config)

    loso = leave_one_scenario_out(config, raw_df)
    seen = _recall_by_category((rf_proba >= 0.5).astype(int), ds.cat_test)
    for sc, recall in seen.items():
        loso[sc]["random_forest"]["recall_seen_random_split"] = recall

    comparison = {
        "supervised": sup,
        "unsupervised": {k: v for k, v in unsup.items() if k != "kmeans_cluster_attack_rate"},
        "neural_network": {"mlp": mlp_met},
        "kmeans_cluster_attack_rate": unsup["kmeans_cluster_attack_rate"],
        "leave_one_scenario_out": loso,
    }
    (REPORTS_DIR / "module_c_results.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8")
    _log_table(comparison)
    # Return probabilities RF/MLP for downstream SOAR (D) and adversarial (E).
    return {"comparison": comparison, "rf": rf, "rf_proba": rf_proba, "mlp_proba": mlp_proba}


def _log_table(cmp):
    rows = [cmp["supervised"]["logreg"], cmp["supervised"]["random_forest"],
            cmp["unsupervised"]["isolation_forest"], cmp["unsupervised"]["kmeans"],
            cmp["neural_network"]["mlp"]]
    log.info("%-32s %7s %7s %7s %7s", "model", "prec", "recall", "f1", "FNR")
    for r in rows:
        log.info("%-32s %7.3f %7.3f %7.3f %7.3f",
                 r["model"], r["precision"], r["recall"], r["f1"], r["false_negative_rate"])
    log.info("R2 leave-one-scenario-out (recall on a scenario never seen in training):")
    log.info("  %-11s %10s %10s %10s %8s", "scenario", "RF seen", "RF unseen", "LR unseen", "RF FPR")
    for sc, r in cmp["leave_one_scenario_out"].items():
        log.info("  %-11s %10.3f %10.3f %10.3f %8.3f", sc,
                 r["random_forest"].get("recall_seen_random_split", float("nan")),
                 r["random_forest"]["recall_unseen"], r["logreg"]["recall_unseen"],
                 r["random_forest"]["fpr_benign"])


def main():
    from .common import load_config, set_seed
    from .module_b_data import prepare
    cfg = load_config()
    set_seed(cfg["seed"])
    ds = prepare(cfg)
    run(ds, cfg)


if __name__ == "__main__":
    main()
