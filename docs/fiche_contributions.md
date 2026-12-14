# Contribution sheet (§12, R5)

Team of 3. The cahier des charges assumes a 2+2 split; here the Blue Team is solo,
so the Blue workload is concentrated on one member and the Red pair also co-owns
shared integration tasks. This is documented for the individual evaluation (R4/R5).

## By pair and person

| Area / requirement | Mohammed Ayyadi (Red) | Soufian Lahfia (Red) | Haytam Lzaar (Blue) |
|---|---|---|---|
| Architecture & perimeter (shared) | co-lead | co-lead | co-lead |
| Lab trace generator (`datagen.py`) | lead | support | — |
| Scenario sheets (Annexe B, A3) | support | lead | — |
| Module A — assistant + rule (A2/A4) | lead | support | — |
| Module B — data & quality (B1–B5) | — | — | lead |
| Module C — detection (LogReg/RF/KMeans/IsoForest/MLP) | — | — | lead |
| Module D — SOAR playbooks & audit | — | — | lead |
| Module E1–E4 — adversarial attack | lead | co-lead | — |
| Module E5–E6 — defense & re-eval | support | — | lead |
| RL mini-experiment (7.6) | — | — | lead |
| Second framework TF mini (7.7) | lead | support | — |
| Dashboard & integration (shared) | co | co | co |
| Report / slides / demo (shared) | co | co | co |

## Cross-understanding (R4)
Each member must be able to explain the other pair's work at the soutenance:
- Red members: explain Module B leakage controls and the detection metrics choice.
- Blue member: explain the constrained-PGD threat model and the scenario sheets.

## Improvement loop evidence (R3)
One documented Red→Blue→Red loop: Red crafts adversarial attack flows (E1–E4),
Blue measures the recall drop and adds adversarial training (E5), Red re-attacks
the defended model (E6). Recorded in `docs/journal_experiences.md` and
`outputs/reports/module_e_results.json`.
