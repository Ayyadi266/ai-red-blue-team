# Soutenance — slide outline (10–15 slides, §12)

1. **Title** — AI Red Team & Blue Team · team (Ayyadi, Lahfia — Red; Lzaar — Blue).
2. **Problem & problématique** — rule/signature limits; AI helps but is itself
   attackable (§1).
3. **Safety first** — isolated synthetic lab, simulation-by-default, no secrets (§3).
4. **Architecture** — the two chains (main + robustness); one diagram (§6).
5. **Red Team scenarios** — the four Annexe B sheets; the two A1 focus scenarios.
6. **Module A** — AI assistant vs rule (macro-F1 0.996 vs 0.88); scenario priority.
7. **Module B** — data quality, imbalance, splits, leakage controls (B1–B5).
8. **Module C** — detection comparison table + confusion matrices; FN-vs-FP cost.
9. **Module D** — SOAR: two playbooks, simulated actions, audit log, human gate.
10. **Module E (1/2)** — threat model + constrained PGD; recall drop 0.99 → 0.72.
11. **Module E (2/2)** — defense (adversarial training); honest partial recovery.
12. **Mini experiments** — Q-learning triage beats baselines; TF/Keras mini-example.
13. **Live demo** — the five §9 steps (or the backup video).
14. **Limits & ethics** — synthetic-data limits; responsible use; future work.
15. **Conclusion** — reproducible end-to-end chain with measured evidence.

**Demo fallback (5–8 min video):** `python run_demo.py` then
`streamlit run dashboard/app.py`, walking through the five tabs.
