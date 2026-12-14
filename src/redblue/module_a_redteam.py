"""Module A — AI-assisted Red Team.

Owner: Red Team (Mohammed Ayyadi, Soufian Lahfia).

Objective: show a real AI contribution to preparing/analysing authorized tests.
  A1 two authorized scenarios (here four are simulated; see scenarios/*.md)
  A2 an AI assistant that *classifies observations* and *prioritizes* which
     pre-approved scenario to investigate next
  A3 per-scenario record kept in scenarios/ (hypothesis, context, evidence, limits)
  A4 compare the AI recommendation to a simple hand-written rule / manual selection

SAFETY: the assistant only classifies and ranks already-collected lab observations
and selects among pre-approved scenarios. It never autonomously exploits anything.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from . import datagen as dg
from . import module_b_data
from .common import DATA_RAW, REPORTS_DIR, ensure_dirs, get_logger

log = get_logger("module_a")

# Severity weights used to turn a class prediction into a scenario priority.
SEVERITY = {"benign": 0.0, "recon": 0.4, "web_attack": 0.7, "bruteforce": 0.8, "dos": 1.0}


def rule_based_classifier(row) -> str:
    """A4 baseline — a transparent hand-written rule over raw features."""
    if row["failed_logins"] >= 2 and (row["service"] == "ssh" or row["dst_port"] == 22):
        return "bruteforce"
    if row["syn_ratio"] >= 0.8 and row["src_pkts"] >= 100:
        return "dos"
    if row["syn_ratio"] >= 0.8 and row["conn_count"] >= 20:
        return "recon"
    if row["service"] == "http" and row["src_bytes"] >= 4000:
        return "web_attack"
    return "benign"


def _ai_pipeline(seed, n_estimators=300):
    pre = module_b_data.build_preprocessor()     # same transform as Module B
    clf = RandomForestClassifier(n_estimators=n_estimators, random_state=seed,
                                 class_weight="balanced_subsample", n_jobs=-1)
    return Pipeline([("pre", pre), ("clf", clf)])


def run(config, df: pd.DataFrame | None = None) -> dict:
    """Train the AI assistant, compare it to the rule, and prioritize scenarios."""
    ensure_dirs()
    seed = config["seed"]
    if df is None:
        df = pd.read_csv(DATA_RAW / "lab_flows.csv")

    # Reuse Module B's cleaning (feature dedup) BEFORE the split, so no identical
    # flow can sit in both train and test (B5 / audit #10). Imputation is done by
    # Module B's preprocessor inside the pipeline, fit on train only (audit #11).
    n_raw = len(df)
    df = module_b_data.clean(df)

    feat = dg.NUMERIC_FEATURES + dg.CATEGORICAL_FEATURES
    X = df[feat]
    y = df[dg.CATEGORY_COLUMN]                 # multiclass: benign + 4 scenarios
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    n_shared = len(Xte.merge(Xtr.drop_duplicates(), how="inner", on=feat))
    assert n_shared == 0, f"Module A train/test share {n_shared} identical rows"

    # ---- AI assistant (multiclass classification of observations) ----------
    ai = _ai_pipeline(seed, config["detection"]["rf_estimators"])
    ai.fit(Xtr, ytr)
    ai_pred = ai.predict(Xte)
    ai_proba = ai.predict_proba(Xte)
    classes = list(ai.named_steps["clf"].classes_)

    # ---- Rule baseline -----------------------------------------------------
    # The rule reads raw values, so give it the same missing-value treatment as
    # the AI pipeline: medians learned from the TRAINING split only.
    Xte_rule = Xte.fillna(Xtr[dg.NUMERIC_FEATURES].median())
    rule_pred = Xte_rule.apply(rule_based_classifier, axis=1).to_numpy()

    comparison = {
        "ai_assistant": {
            "accuracy": round(accuracy_score(yte, ai_pred), 4),
            "macro_f1": round(f1_score(yte, ai_pred, average="macro"), 4),
        },
        "rule_baseline": {
            "accuracy": round(accuracy_score(yte, rule_pred), 4),
            "macro_f1": round(f1_score(yte, rule_pred, average="macro"), 4),
        },
    }
    log.info("A4 comparison  AI: acc=%.3f f1=%.3f | rule: acc=%.3f f1=%.3f",
             comparison["ai_assistant"]["accuracy"], comparison["ai_assistant"]["macro_f1"],
             comparison["rule_baseline"]["accuracy"], comparison["rule_baseline"]["macro_f1"])

    # ---- A2 scenario prioritization ---------------------------------------
    # For each attack scenario, how confidently does the assistant recognise it,
    # weighted by severity -> a ranked "what to investigate next" list.
    prio = []
    for sc in [c for c in classes if c != "benign"]:
        col = classes.index(sc)
        mask = (yte.to_numpy() == sc)
        mean_conf = float(ai_proba[mask, col].mean()) if mask.any() else 0.0
        prio.append({
            "scenario": sc,
            "severity": SEVERITY[sc],
            "mean_confidence": round(mean_conf, 4),
            "priority_score": round(SEVERITY[sc] * mean_conf, 4),
        })
    prio.sort(key=lambda d: d["priority_score"], reverse=True)
    for rank, p in enumerate(prio, 1):
        p["rank"] = rank
        log.info("  #%d %-12s severity=%.1f conf=%.2f -> score=%.3f",
                 rank, p["scenario"], p["severity"], p["mean_confidence"], p["priority_score"])

    result = {"comparison": comparison, "scenario_priority": prio,
              "data": {"raw_rows": n_raw, "rows_after_dedup": len(df),
                       "train_test_shared_rows": n_shared},
              "note": "AI assistant only classifies/ranks collected observations and "
                      "selects among pre-approved scenarios; it never auto-exploits."}
    (REPORTS_DIR / "module_a_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    return result


def main():
    from .common import load_config, set_seed
    cfg = load_config()
    set_seed(cfg["seed"])
    run(cfg)


if __name__ == "__main__":
    main()
