# Red-Team scenario sheets (Annexe B)

Owner: Red Team — Mohammed Ayyadi, Soufian Lahfia.

Each sheet documents one **authorized** lab scenario before any test is run
(requirement A3 and section 3). Scenarios are *simulated* by `src/redblue/datagen.py`,
which emits network-flow traces inside the isolated lab — no real target, no
network action. The Blue Team consumes the resulting traces (`data/raw/lab_flows.csv`).

| # | scenario | file | maps to generator |
|---|----------|------|-------------------|
| 1 | Authorized reconnaissance | [scenario_recon.md](scenario_recon.md) | `_recon` |
| 2 | Simulated failed SSH logins | [scenario_bruteforce.md](scenario_bruteforce.md) | `_bruteforce` |
| 3 | Anomalous pre-recorded traffic burst | [scenario_dos.md](scenario_dos.md) | `_dos` |
| 4 | HTTP tests on local vulnerable app | [scenario_web_attack.md](scenario_web_attack.md) | `_web_attack` |

A1 requires **two** scenarios; four are provided so the team can pick and still
show breadth. The AI assistant (Module A) ranks them by priority.
