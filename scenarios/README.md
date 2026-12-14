# Red-Team scenario sheets (Annexe B)

Owner: Red Team — Mohammed Ayyadi, Soufian Lahfia.

Each sheet documents one **authorized** lab scenario before any test is run
(requirement A3 and section 3). Scenarios are *simulated* by `src/redblue/datagen.py`,
which emits network-flow traces inside the isolated lab — no real target, no
network action. The Blue Team consumes the resulting traces (`data/raw/lab_flows.csv`).

| # | scenario | file | generator / label | cahier des charges A1 list |
|---|----------|------|-------------------|----------------------------|
| 1 | Authorized reconnaissance | [scenario_recon.md](scenario_recon.md) | `_recon` / `recon` | « reconnaissance autorisée » |
| 2 | Simulated failed SSH logins | [scenario_bruteforce.md](scenario_bruteforce.md) | `_bruteforce` / `bruteforce` | « connexions échouées simulées » |
| 3 | Anomalous pre-recorded traffic burst | [scenario_dos.md](scenario_dos.md) | `_dos` / `dos` | « trafic anormal préenregistré » |
| 4 | HTTP tests on local vulnerable app | [scenario_web_attack.md](scenario_web_attack.md) | `_web_attack` / `web_attack` | « tests HTTP sur application locale volontairement vulnérable » |

All four scenarios are taken **from the authorized A1 list**, so none of them
needs the half-page "own idea" sheet of section 5. In particular, the short label
`dos` is only an internal name for the list's **« trafic anormal préenregistré »**:
it is a *simulated, pre-recorded* traffic burst, not a live denial-of-service test
(see [scenario_dos.md](scenario_dos.md)).

A1 requires **two** scenarios; four are provided so the team can pick and still
show breadth. The AI assistant (Module A) ranks them by priority.
