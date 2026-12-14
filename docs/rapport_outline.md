# Technical report — outline (15–25 pages, §12)

Target length 15–25 pages excluding annexes. Each section lists the evidence file
to cite. Figures live in `outputs/figures/`, machine-readable results in
`outputs/reports/`.

1. **Problem statement** (1 p) — classic rule/signature limits; why AI helps and
   why AI itself is vulnerable (cahier §1). State the problématique.
2. **Authorized perimeter, rules, safety** (1 p) — §3: isolated lab, synthetic
   data, simulation-by-default, no secrets. Cite `.gitignore`, SOAR `simulate_only`.
3. **Architecture** (2 p) — the two chains (main + robustness) from §6; the
   requirement→code map (README). Include an architecture diagram.
4. **Red-Team scenarios** (2 p) — the four Annexe B sheets; which two are the A1
   focus; the lab trace generator. Cite `scenarios/*.md`.
5. **Module A — AI-assisted Red Team** (2 p) — assistant design, A4 comparison AI
   vs rule, scenario priority. Cite `module_a_results.json`.
6. **Module B — data & quality** (2–3 p) — source, feature dictionary, classes,
   imbalance, cleaning, splits, leakage controls (B1–B5). Cite
   `module_b_feature_dictionary.md`.
7. **Module C — detection** (3 p) — supervised (LogReg baseline + RF), unsupervised
   (K-Means / Isolation Forest), PyTorch MLP; metrics and confusion matrices;
   discuss FN vs FP cost (C1), why not accuracy alone (C2), anomalies as signals
   not proof (C3). Cite `module_c_results.json`, `cm_*.png`.
8. **Module D — SOAR** (2 p) — alert ingestion, prioritization, two playbooks,
   simulated actions, audit log, human-in-the-loop. Cite `soar_audit_log.jsonl`.
9. **Module E — adversarial robustness** (3 p) — threat model, valid constrained
   PGD (ART), before/after recall/FNR/F1 (E4), defense (adversarial training +
   input validation), re-evaluation (E6). Discuss the *honest* partial recovery.
   Cite `module_e_results.json`.
10. **Mini experiments** (1–2 p) — Q-learning triage (7.6) vs baselines; TF/Keras
    second-framework mini-example (7.7). Cite `rl_results.json`,
    `second_framework_tf_results.json`.
11. **End-to-end demonstration** (1 p) — the five §9 steps; `evidence_matrix.md`.
12. **Limits & ethics** (1 p) — synthetic-data limits, no real captures, what is
    out of scope, responsible-use statement.
13. **Conclusion & future work** (0.5 p).

**Annexes** — full scenario sheets, feature dictionary, confusion matrices,
contribution sheet, weekly progress journal.

### Discussion points the jury will expect
- Why synthetic data, and how we avoided making detection trivially easy.
- Why RF/MLP look near-perfect on clean data but the *adversarial* recall is what
  matters for robustness.
- Why the SOAR response is simulated and why that is the correct default.
- Cross-pair understanding (R4): each member can explain the other pair's work.
