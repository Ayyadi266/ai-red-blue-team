# AI Red Team & Blue Team — isolated-lab security ML platform

A complete **test → detect → respond → resist** chain for the EMSI 5th-year
"AI for cybersecurity" project, built entirely inside an **isolated synthetic lab**.
The Red Team simulates authorized scenarios that produce network-flow traces; the
Blue Team prepares the data, detects threats with ML, orchestrates a **simulated**
SOAR response, and both teams measure and defend against adversarial attacks.

> **Safety (cahier des charges §3).** Everything runs on team-built synthetic data
> inside this repo. No real target, no network action, no secrets, no personal data.
> All SOAR responses are **simulated by default** and gated behind human validation.

## Team

| Member | Pair | Main modules |
|---|---|---|
| Mohammed Ayyadi | Red Team | A, E1–E4, lab trace generator, second framework (TF) |
| Soufian Lahfia | Red Team | A, E1–E4, scenario sheets, adversarial attack |
| Haytam Lzaar | Blue Team (solo) | B, C, D, E5–E6, RL experiment |

> The brief assumes a 2+2 split; this team has **3 members**, so the Blue Team is
> held by one person (modules B, C, D, E5–E6 and RL) while the Red pair takes on
> more of the shared integration work to balance the load; the contribution sheet
> (`docs/fiche_contributions.md`) records the actual division.

## Quick start

```bash
# 1. Create a virtual environment (Python 3.13)
python -m venv .venv
# Windows:  .venv\Scripts\activate   |   Linux/macOS:  source .venv/bin/activate

# 2. Install dependencies (PyTorch CPU wheel comes from the PyTorch index)
pip install -r requirements.txt
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

# 3. Generate the lab data and run the full end-to-end demo (section 9)
python run_demo.py

# 4. (optional) open the dashboard
streamlit run dashboard/app.py

# 5. run the tests
pytest -q
```

`run_demo.py` runs the whole chain in ~1–2 min on CPU and writes every artifact to
`outputs/` (see below).

## Repository layout

```
ai-redblue/
├── config.yaml              # single source of truth for every run
├── run_demo.py              # section 9 end-to-end demonstration
├── requirements.txt
├── scenarios/               # Red-Team scenario sheets (Annexe B, A3)
├── src/redblue/
│   ├── common.py            # paths, config, seeding, logging
│   ├── datagen.py           # Red scenario simulators -> lab flow traces (A/B1)
│   ├── module_a_redteam.py  # AI assistant vs rule, scenario priority (A)
│   ├── module_b_data.py     # prep, quality, splits, leakage control (B)
│   ├── module_c_detection.py# LogReg+RF, KMeans/IsoForest, PyTorch MLP (C)
│   ├── module_d_soar.py      # priority, playbooks, simulated actions, audit (D)
│   ├── module_e_adversarial.py # ART PGD attack + defense, before/after (E)
│   ├── rl_experiment.py     # tabular Q-learning triage agent (7.6)
│   ├── second_framework_tf.py  # TensorFlow/Keras mini-example (7.7)
│   ├── metrics.py           # shared recall/F1/confusion helpers
│   └── pipeline.py          # orchestration + evidence matrix
├── dashboard/app.py         # Streamlit single-pane dashboard
├── tests/                   # pytest suite (incl. safety invariants)
├── docs/                    # report outline, contribution sheet, journal, slides
└── outputs/                 # generated: models, figures, logs, reports (gitignored)
```

## Requirement → code map

| Req | Where | Evidence file |
|---|---|---|
| A1/A3 scenarios | `scenarios/*.md` | the sheets themselves |
| A2/A4 AI assistant vs rule | `module_a_redteam.py` | `outputs/reports/module_a_results.json` |
| B1–B5 data quality | `module_b_data.py` | `outputs/reports/module_b_feature_dictionary.md` |
| C supervised/unsupervised/MLP | `module_c_detection.py` | `outputs/reports/module_c_results.json`, `outputs/figures/cm_*.png` |
| D SOAR | `module_d_soar.py` | `outputs/logs/soar_audit_log.jsonl`, `module_d_soar_summary.json` |
| E1–E6 adversarial + defense | `module_e_adversarial.py` | `outputs/reports/module_e_results.json` |
| 7.6 RL | `rl_experiment.py` | `outputs/reports/rl_results.json` |
| 7.7 second framework | `second_framework_tf.py` | `outputs/reports/second_framework_tf_results.json` |
| §9 demo | `run_demo.py` / `pipeline.py` | `outputs/reports/evidence_matrix.md` |

## The dataset

The default dataset is **team-built** (option in B1): `datagen.py` samples network
flows from per-scenario statistical profiles (UNSW-NB15-style schema), injects
realistic quality issues (duplicates, missing values) for Module B to clean, and
blends a fraction of attacks toward benign so the classes genuinely overlap
(otherwise detection is trivially perfect and unrealistic).

To use a **public dataset instead** (UNSW-NB15, CIC-IDS2017), replace
`data/raw/lab_flows.csv` with the same columns (`datagen.FEATURE_COLUMNS` + `label`
+ `attack_cat`) and rerun from Module B. Check each dataset's licence first.

## Sources: what was reused, adapted, or written by the team (L3)

No third-party code was copied into this repository: all project code is original
and uses the libraries below through their public APIs.

| Source | How it is used | Reused / adapted / own |
|---|---|---|
| scikit-learn (Pedregosa et al., JMLR 2011) | LogisticRegression, RandomForest, IsolationForest, KMeans, ColumnTransformer, SimpleImputer, StandardScaler, OneHotEncoder | **Reused** as-is |
| PyTorch (Paszke et al., NeurIPS 2019) | main MLP, written by the team on the standard `nn` API | **Reused** library, **own** model |
| TensorFlow / Keras (Abadi et al., OSDI 2016) | second-framework mini MLP | **Reused** library, **own** model |
| Adversarial Robustness Toolbox (Nicolae et al., 2018) | `ProjectedGradientDescent`, `PyTorchClassifier` | **Reused** as-is |
| PGD (Madry et al., ICLR 2018); FGSM (Goodfellow et al., ICLR 2015) | attack method run through ART | **Reused** method |
| UNSW-NB15 (Moustafa & Slay, MilCIS 2015) | flow feature schema (simplified names) | **Adapted**; no data reused |
| CIC-IDS2017 (Sharafaldin et al., ICISSP 2018) | documented as a drop-in alternative dataset | Cited only |
| Apruzzese et al. (DTRAP 2022); Pierazzi et al. (IEEE S&P 2020) | idea of realistic, problem-space constraints for attacks on NIDS | **Adapted**: the mask, domain projection, `InputValidator` and `PlausibilityChecker` are **own** code |
| Arp et al., "Dos and Don'ts of ML in Security" (USENIX Security 2022) | leakage pitfalls that motivated dedup-before-split and leave-one-scenario-out | **Adapted** as methodology |
| Breiman (2001); Liu, Ting & Zhou (ICDM 2008) | Random Forest; Isolation Forest | Cited (algorithms used via scikit-learn) |
| Watkins & Dayan (1992) | tabular Q-learning update | **Reused** method, **own** environment and rewards |
| Sommer & Paxson (IEEE S&P 2010) | limits of anomaly detection in networks | Cited in the discussion |

Own work (no external source): the lab trace generator and its four scenario
profiles, the stealth-blending mechanism, the AI-vs-rule assistant, both SOAR
playbooks and the audit log, the triage RL environment, the evaluation pipeline,
the dashboard and the tests.

## Results (default config, seed 42)

See `outputs/reports/evidence_matrix.md` after a run. Typical figures:

- Detection: Random Forest F1 ≈ 0.998, PyTorch MLP F1 ≈ 0.995, Logistic Regression
  baseline F1 ≈ 0.98; unsupervised signals clearly weaker (Isolation Forest, K-Means).
- AI assistant macro-F1 ≈ 0.996 vs rule baseline ≈ 0.88.
- Adversarial (PGD, ε = 0.10 of feature range): attack-class recall drops from
  ≈ 0.99 to ≈ 0.72 undefended; adversarial training recovers part of it while
  keeping clean recall ≈ 0.99.
- RL triage beats every fixed/rule baseline on average reward.

Numbers are reproducible from `config.yaml` (fixed seed).
