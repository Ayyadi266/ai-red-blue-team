"""End-to-end orchestration — the section 9 demonstration pipeline.

Runs the full chain and writes a consolidated summary + an evidence matrix:

  1. a controlled event is produced in the lab (or a trace is replayed)  -> datagen
  2. the collector records events with timestamps and usable features    -> Module B
  3. the AI detector classifies / flags observations                     -> Module C
  4. a SOAR playbook is selected and a response is SIMULATED and traced   -> Module D
  5. a valid adversarial variant is measured; a defense is applied        -> Module E

Modules A (Red assistant), the RL experiment and the TF mini-example are included
so one run produces every deliverable's evidence.
"""
from __future__ import annotations

import json

from .common import (REPORTS_DIR, DATA_RAW, ensure_dirs, get_logger, load_config,
                     set_seed)

from .module_c_detection import TOP_N_ANOMALIES as TOP_N  # noqa: E402

log = get_logger("pipeline")


def run_all(config: dict | None = None) -> dict:
    cfg = config or load_config()
    set_seed(cfg["seed"])
    ensure_dirs()

    from . import datagen as dg
    from . import module_a_redteam, module_b_data, module_c_detection
    from . import module_d_soar, module_e_adversarial, rl_experiment
    from . import second_framework_tf

    # Step 1 — lab event generation (Red Team scenarios -> traces).
    raw = DATA_RAW / "lab_flows.csv"
    if not raw.exists():
        df = dg.generate_dataset(cfg)
        df.to_csv(raw, index=False)
    log.info("[1/5] lab traces ready: %s", raw)

    # Module A — AI-assisted Red Team (scenario prioritization vs rule).
    a = module_a_redteam.run(cfg)

    # Step 2 — collection, preparation, quality (Module B).
    ds = module_b_data.prepare(cfg)
    log.info("[2/5] data prepared: train=%s test=%s", ds.X_train.shape, ds.X_test.shape)

    # Step 3 — detection (Module C).
    c = module_c_detection.run(ds, cfg)
    log.info("[3/5] detection trained")

    # Step 4 — SOAR simulated response on the Random-Forest alerts (Module D).
    d = module_d_soar.run(ds.raw_test, c["rf_proba"], cfg)
    log.info("[4/5] SOAR handled %d alerts (simulated)", d["summary"]["total_alerts"])

    # Lighter required pieces.
    rl = rl_experiment.run(cfg)
    tf_mini = second_framework_tf.run(ds, cfg)

    # Step 5 — adversarial robustness + defense (Module E).
    e = module_e_adversarial.run(ds, cfg)
    log.info("[5/5] adversarial before/after measured")

    summary = {
        "module_a_redteam": a["comparison"],
        "module_a_scenario_priority": a["scenario_priority"],
        "module_c_detection": c["comparison"],
        "module_d_soar": d["summary"],
        "module_e_adversarial": {
            "undefended_recall_drop": e["undefended"]["recall_drop"],
            "undefended_attack_recall_under_attack": e["undefended"]["attack_recall_under_attack"],
            "defended_attack_recall_under_attack":
                e["defended_adversarial_training"]["attack_recall_under_attack"],
            "recall_recovered": e["defended_adversarial_training"]["recall_recovered_vs_undefended"],
            # E4: full metrics per condition (clean / under attack, before / after defense)
            "table": _adv_table(e),
            # E5(b): input validation measured on its own (undefended model)
            "input_validation": _validation_table(e["input_validation"]),
            # E3: plausibility of adversarial flows in raw units
            "plausibility": e["plausibility"],
        },
        "rl_experiment": rl["avg_reward"],
        "second_framework_tf": tf_mini["tensorflow_mini_mlp"],
    }
    (REPORTS_DIR / "pipeline_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    _write_evidence_matrix(summary)
    return summary


def _adv_table(e: dict) -> list[dict]:
    """Flatten Module E results into one row per condition (E4)."""
    rows = []
    for model_key, model_name in [("undefended", "undefended"),
                                  ("defended_adversarial_training", "defended (adv. training)")]:
        for cond in ("clean", "under_attack"):
            m = e[model_key].get(cond)
            if m is None:
                continue
            rows.append({"model": model_name, "condition": cond.replace("_", " "),
                         "recall": m["recall"], "fnr": m["false_negative_rate"],
                         "f1": m["f1"], "precision": m["precision"],
                         "fp": m["confusion_matrix"]["fp"], "fn": m["confusion_matrix"]["fn"]})
    return rows


def _validation_table(v: dict) -> list[dict]:
    """Flatten E5(b) input-validation results: one row per attacker x mode."""
    rows = []
    for att, label in (("naive_attacker", "naive (ignores domain)"),
                       ("domain_aware_attacker", "domain-aware (E3)"),
                       ("clean_cost", "no attack (clean)")):
        block = v[att]
        ood = block.get("out_of_domain_rate", block.get("clean_out_of_domain_rate"))
        for mode in ("no_validation", "validation_clip", "validation_reject"):
            m = block.get(mode)
            if m is None:
                continue
            rows.append({"attacker": label, "validation": mode.replace("validation_", ""),
                         "out_of_domain_rate": ood, "recall": m["recall"], "f1": m["f1"],
                         "fp": m["confusion_matrix"]["fp"]})
    return rows


def _plausibility_lines(p: dict) -> list[str]:
    """E3 table: rule pass-rates for adversarial vs clean attack flows, raw units."""
    a, r = p["adversarial"], p["reference_clean_attacks"]
    rules = [("bounds (training range)", "rate_bounds"),
             ("physical (>= 0, ratio in [0,1], port <= 65535)", "rate_physical"),
             ("integral counts and port", "rate_integral"),
             ("consistency (bytes/packet in training range)", "rate_consistency"),
             ("**fully valid as crafted**", "rate_plausible_fully_valid"),
             ("**fully valid after realisation** (round + clip)", "rate_plausible_after_realisation")]
    return [
        "### E3 — plausibility of adversarial flows (raw units, after inverse_transform)\n",
        "| rule | adversarial flows | clean attack flows (reference) |",
        "|---|---|---|",
        *[f"| {label} | {a[k]} | {r[k]} |" for label, k in rules],
        f"\nRecall under attack as crafted **{p['recall_under_attack_as_crafted']}** -> "
        f"after realising the adversarial flows as real flows "
        f"**{p['recall_under_attack_after_realisation']}**.\n",
        "Note: the clean reference is below 1.0 on integrality because ~16% of stealth "
        "attack flows carry a fractional `dst_port` — a data-generator defect found by this "
        "check (`datagen.py` re-casts integer columns after blending but omits `dst_port`).\n",
    ]


def _write_evidence_matrix(s: dict):
    """A compact before/after + per-module evidence table (markdown)."""
    det = s["module_c_detection"]
    adv = s["module_e_adversarial"]
    lines = [
        "# Evidence matrix — end-to-end run\n",
        "## Module C — detection (test set)\n",
        "| model | precision | recall | F1 | FNR |",
        "|---|---|---|---|---|",
    ]
    for r in [det["supervised"]["logreg"], det["supervised"]["random_forest"],
              det["unsupervised"]["isolation_forest"], det["unsupervised"]["kmeans"],
              det["neural_network"]["mlp"]]:
        lines.append(f"| {r['model']} | {r['precision']} | {r['recall']} | "
                     f"{r['f1']} | {r['false_negative_rate']} |")
    insp = det.get("unsupervised_inspection")
    if insp:
        share = insp["isolation_forest_attack_share"]
        lines += [
            "\n## C3 — inspection of unsupervised outputs (signals, not verdicts)\n",
            "K-Means is **semi-supervised**: clusters are named attack/benign from training "
            "labels. Isolation Forest is fully unsupervised.\n",
            f"Share of real attacks among the most anomalous test flows: top {TOP_N} = "
            f"**{share[f'top_{TOP_N}']}**, top 50 = {share['top_50']}, top 100 = "
            f"{share['top_100']} (base rate {share['base_rate']}).\n",
            "| rank | score | true category | service | dst_port | src_pkts | failed_logins | syn_ratio |",
            "|---|---|---|---|---|---|---|---|",
            *[f"| {r['rank']} | {r['anomaly_score']} | {r['true_category']} | {r['service']} | "
              f"{r['dst_port']} | {r['src_pkts']} | {r['failed_logins']} | {r['syn_ratio']} |"
              for r in insp["isolation_forest_top_anomalies"]],
            "\n**K-Means cluster composition (test split, by true category)**\n",
            "| cluster | labelled as | n | composition |",
            "|---|---|---|---|",
            *[f"| {c} | {v['labelled_as']} | {v['n']} | "
              + ", ".join(f"{k} {n}" for k, n in v["by_attack_cat"].items()) + " |"
              for c, v in insp["kmeans_cluster_composition"].items()],
        ]
    lines += [
        "\n## R2 — leave-one-scenario-out (scenario never seen in training)\n",
        "Each Red scenario is removed entirely from training, then the detector is "
        "tested on all of its flows. *Seen* = same scenario under the random split.\n",
        "| held-out scenario | n | RF recall seen | RF recall unseen | LR recall unseen | RF benign FPR |",
        "|---|---|---|---|---|---|",
    ]
    for sc, r in det["leave_one_scenario_out"].items():
        rf = r["random_forest"]
        lines.append(f"| {sc} | {r['n_unseen_attacks']} | {rf.get('recall_seen_random_split', '—')} | "
                     f"**{rf['recall_unseen']}** | {r['logreg']['recall_unseen']} | {rf['fpr_benign']} |")
    lines += [
        "\n## Module A — AI assistant vs rule (macro-F1)\n",
        f"- AI assistant: {s['module_a_redteam']['ai_assistant']['macro_f1']}",
        f"- rule baseline: {s['module_a_redteam']['rule_baseline']['macro_f1']}\n",
        "## Module D — SOAR (simulated)\n",
        f"- alerts handled: {s['module_d_soar']['total_alerts']} "
        f"(priority {s['module_d_soar']['by_priority']})",
        f"- playbooks: {s['module_d_soar']['by_playbook']}\n",
        "## Module E — adversarial robustness (E4: recall, FNR, F1 before/after defense)\n",
        "Under attack = full test set with every attack flow replaced by its "
        "adversarial version (benign flows untouched).\n",
        "| model | condition | recall | FNR | F1 | precision | FP | FN |",
        "|---|---|---|---|---|---|---|---|",
        *[f"| {r['model']} | {r['condition']} | {r['recall']} | {r['fnr']} | {r['f1']} | "
          f"{r['precision']} | {r['fp']} | {r['fn']} |" for r in adv["table"]],
        f"\nUndefended recall drop under attack: **{adv['undefended_recall_drop']}** · "
        f"recovered by adversarial training: **+{adv['recall_recovered']}**\n",
        "### E5(b) — input validation at inference (undefended model, measured separately)\n",
        "Validator learned on the training split: numeric range + one-hot integrity. "
        "`clip` projects the input back into the domain; `reject` flags out-of-domain "
        "input for analyst review (fail-closed).\n",
        "| attacker | validation | out-of-domain rate | recall | F1 | FP |",
        "|---|---|---|---|---|---|",
        *[f"| {r['attacker']} | {r['validation']} | {r['out_of_domain_rate']} | {r['recall']} | "
          f"{r['f1']} | {r['fp']} |" for r in adv["input_validation"]],
        "",
        *_plausibility_lines(adv["plausibility"]),
        "## RL triage (avg reward/alert)\n",
        f"- Q-learning: {s['rl_experiment']['q_learning']} vs "
        f"best baseline {max(v for k,v in s['rl_experiment'].items() if k!='q_learning')}\n",
        "## Second framework (TensorFlow/Keras MLP)\n",
        f"- F1: {s['second_framework_tf']['f1']}",
    ]
    (REPORTS_DIR / "evidence_matrix.md").write_text("\n".join(lines), encoding="utf-8")
    log.info("Wrote evidence matrix -> %s", REPORTS_DIR / "evidence_matrix.md")


def main():
    summary = run_all()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
