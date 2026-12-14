# Audit de conformité — AI-Powered Red Team & Blue Team

- **Référentiel :** `Projet-AI.docx` (cahier des charges, lu intégralement ; l'annexe B est citée mais absente du document).
- **Périmètre :** dépôt `ai-redblue/` — code, docs, sorties générées.
- **Mode :** lecture seule. Seul ce fichier a été créé. `pytest` et `run_demo.py` ont été exécutés pour obtenir des preuves réelles.
- **Date :** 14/12/2026.

Légende : ✅ conforme · ⚠️ partiel · ❌ absent · ❓ non vérifiable dans le dépôt.

---

## 1. Tableau de conformité

### Module A — Red Team assistée par IA

| Exigence | Statut | Preuve (fichier:ligne) | Ce qui manque |
|---|---|---|---|
| A1 deux scénarios de la liste | ✅ | `datagen.py:80` `_recon`, `:99` `_bruteforce`, `:118` `_dos`, `:137` `_web_attack` | Les 4 sont dans la liste autorisée : reconnaissance, connexions échouées, **trafic anormal préenregistré** (`_dos`, docstring `:119` « pre-recorded »), tests HTTP. Le libellé `dos` peut laisser croire à un scénario hors liste : expliciter la correspondance. Aucune fiche « demi-page » n'est requise (rien hors liste). Aucune trace de **validation préalable** par l'enseignant (❓). |
| A2 assistant IA (classe / priorise / sélectionne) | ✅ | `module_a_redteam.py:76` (prédiction RF multiclasse), priorisation `:94-111` | — |
| A3 fiche par scénario (hypothèse, contexte, événements attendus, preuves, limites) | ✅ | `scenarios/scenario_*.md` : 5 rubriques sur 5 dans chacune des 4 fiches | Fiches rédigées en anglais. |
| A4 IA comparée à une règle | ✅ | règle `module_a_redteam.py:37`, comparaison `:83` ; F1 macro 0,996 contre 0,883 | **Fuite** : le module A lit le CSV brut sans dédoublonner (`:65`, split `:71`) ; **2,26 %** des lignes de test (63/2 792) sont identiques à des lignes d'entraînement. |
| Interdit : agent autonome / charges destructrices | ✅ | aucun import réseau ou exec dans `src/` (grep vide) | — |

### Module B — Données

| Exigence | Statut | Preuve (fichier:ligne) | Ce qui manque |
|---|---|---|---|
| B1 jeu de données | ✅ | jeu construit par l'équipe, `datagen.py:168` `generate_dataset` | — |
| B2 dictionnaire, classes, sources | ✅ | `module_b_data.py` `FEATURE_DICTIONARY`, `_write_feature_dictionary` → `outputs/reports/module_b_feature_dictionary.md` | — |
| B3 manquants, doublons, catégories, normalisation, déséquilibre | ⚠️ | dédoublonnage + imputation `module_b_data.py:96`, one-hot + scaler `:142-146`, poids de classe `:156` | L'imputation médiane est calculée **sur tout le jeu avant le split** (`:96`) : fuite légère. |
| B4 train / val / test, transformations ajustées sur le train seul | ✅ | split `:134`, validation `:136-138`, `fit_transform` sur le train seul `:147`, `transform` sur val/test `:148-149` | Sauf l'imputation (voir B3). |
| B5 éviter les fuites | ⚠️ | identifiants retirés, `attack_cat` exclu (asserts `:102-103`) | Le contrôle train/test n'est qu'un **log**, pas un assert (`:107-108`). Le module A n'est pas dédoublonné (voir A4). **Pas d'évaluation sur scénario jamais vu** (voir R2). |

### Module C — Détection

| Exigence | Statut | Preuve (fichier:ligne) | Ce qui manque |
|---|---|---|---|
| Socle : LR + RF, K-Means ou IF, MLP | ✅ | `module_c_detection.py` `train_supervised`, `train_unsupervised`, `train_mlp` (PyTorch) | — |
| C1 coût FN / FP expliqué | ✅ | `metrics.py:3`, rapport ch. « Détection » | — |
| C2 pas l'accuracy seule | ✅ | `metrics.py:14-26` : précision, rappel, F1, FNR, FPR, matrice de confusion | — |
| C3 « inspection d'exemples » ; cluster ou score jamais présenté comme preuve | ⚠️ | étiquettes « (signal) » `:131`, `:142` ; docstring `:11` | **Aucune inspection d'exemples** (grep vide) : pas de tableau des anomalies les plus fortes avec leur catégorie réelle. Le K-Means est étiqueté avec les labels d'entraînement (`:137`), donc il est semi-supervisé : à dire dans le rapport. |
| C4 aller au-delà du minimum | ✅ | K-Means **et** IF, MLP Keras en plus | — |

### Module D — SOAR

| Exigence | Statut | Preuve (fichier:ligne) | Ce qui manque |
|---|---|---|---|
| D1 recevoir les alertes du détecteur | ✅ | `module_d_soar.py` `run(raw_test, proba)`, branché dans `pipeline.py` | — |
| D2 priorité documentée | ✅ | `prioritize` `:41`, seuils `config.yaml:35` | — |
| D3 au moins 2 playbooks | ✅ | `_playbook_suspicious_login` `:50`, `_playbook_network_anomaly` `:66`, routage `:82` | — |
| D4 actions simulées | ✅ | préfixe `SIMULATED:` ; test `test_module_d_soar_is_simulated` | — |
| D5 journal : horodatage, événement, prédiction, justification, décision humaine, résultat simulé | ⚠️ | les 6 champs sont présents `:124-131` | `ts` = heure de traitement, et l'événement est l'**index** de ligne (`:125`) : le `flow_id` et le `ts` d'origine du flux ne sont pas repris, donc la traçabilité vers l'événement source est perdue. |
| Simulation par défaut | ✅ | `config.yaml:36` ; refus si faux `module_d_soar.py:96` ; test `test_module_d_refuses_non_simulated` | — |

### Module E — Robustesse adversariale

| Exigence | Statut | Preuve (fichier:ligne) | Ce qui manque |
|---|---|---|---|
| E1 modèle + menace | ✅ | docstring `module_e_adversarial.py`, `threat_model` dans le JSON | — |
| E2 perturbations sur jeu local | ✅ | `_attack` (PGD), uniquement sur `X_test` | — |
| E3 contraintes métier (domaines, cohérence, plausibilité) | ⚠️ | masque catégoriel `:74`, clip aux bornes du train `:81-89` | Les bornes sont respectées dans l'espace **standardisé**, mais pas l'intégralité, la non-négativité après inversion, ni la cohérence entre variables (ex. octets ≥ paquets). Le taux d'exemples réellement valides n'est pas mesuré. |
| E4 avant/après : rappel, FNR, F1 | ⚠️ | rappel sous attaque `:131`, `:149` | **FNR et F1 sous attaque non calculés** : seul le rappel est mesuré sur les flux attaqués. F1 et FNR n'existent qu'en conditions propres. |
| E5 défense + effet mesuré | ⚠️ | entraînement adversarial (`extra_X`), rappel 0,7232 → **0,7531** (+0,0299) | La « validation des entrées » revendiquée (`:147`, rapport) **n'est pas une défense** : `_project_valid` est appliqué côté attaquant et rien n'est validé à l'inférence. Effet de bord non rapporté : précision propre **0,9975 → 0,9754**, FP **1 → 10**, F1 propre 0,9963 → 0,9827. |
| E6 ART | ✅ | `ProjectedGradientDescent` + `PyTorchClassifier` | — |

### Mini-expériences et règles de coopération

| Exigence | Statut | Preuve (fichier:ligne) | Ce qui manque |
|---|---|---|---|
| 7.6 ignorer / analyser / escalader ; états gravité / confiance / coût ; politique de référence | ✅ | `rl_experiment.py:23`, `_sample_state` `:27`, baselines `:86` ; Q-learning 1,711 contre 1,140 | Épisodes à une étape (γ sans effet) : à dire. |
| 7.7 MLP principal + mini-exemple dans l'autre framework | ✅ | PyTorch (`module_c_detection.py`), Keras (`second_framework_tf.py:32`) | — |
| R1 scénarios et traces remis au Blue en fin de semaine 2 | ❓ | fiches + générateur présents | Aucune trace datée de la remise. |
| R2 évaluation sur scénarios Red **non utilisés à l'entraînement** | ❌ | split aléatoire stratifié (`module_b_data.py:134`) ; aucun split par groupe (grep vide) | Le split aléatoire masque le vrai problème. Mesure hors dépôt en *leave-one-scenario-out* (RF), rappel sur le scénario jamais vu : recon **0,999**, bruteforce **0,995**, dos **0,895**, **web_attack 0,671**. |
| R3 boucle Red → Blue → Red | ✅ | `module_e_adversarial.py` (attaque, défense, réattaque du modèle défendu) ; `docs/journal_experiences.md` | Boucle exécutée en un seul script : pas d'itération datée. |
| R4 compréhension croisée | ❓ | déclarée dans `docs/fiche_contributions.md` | Évaluée à l'oral. |
| R5 travail tracé par personne | ⚠️ | `docs/fiche_contributions.md` | Fiche **rédigée par défaut** : l'équipe doit valider la répartition réelle. |
| L1 aller au-delà du minimum | ✅ | 4 scénarios, 2 non supervisés, Keras, dashboard | — |
| L2 journal d'expériences avec pistes abandonnées | ✅ | `docs/journal_experiences.md` D1–D5 | — |
| L3 sources citées + ce qui a été réutilisé ou adapté | ⚠️ | bibliographie de 15 références dans `docs/rapport/rapport.tex` | Aucune section « réutilisé / adapté » ; aucune source dans le README. |

### Socle obligatoire (section 8)

| Élément | Statut |
|---|---|
| 2 scénarios offensifs documentés | ✅ (4) |
| Pipeline de préparation reproductible | ✅ (graine, `config.yaml`) |
| LR + RF | ✅ |
| K-Means ou IF | ✅ (les deux) |
| MLP TF ou PyTorch | ✅ |
| 2 playbooks simulés | ✅ |
| 1 expérience adversariale + 1 défense | ✅ (défense à requalifier, voir E5) |
| Dashboard, logs, démo de bout en bout | ✅ (`dashboard/app.py`, `run_demo.py`) |

### Démonstration (section 9)

| Étape | Statut | Commentaire |
|---|---|---|
| 1 événement produit ou trace rejouée | ✅ | `datagen.py` |
| 2 collecteur avec horodatage | ⚠️ | `ts` généré (`datagen.py:200`) puis supprimé (`ID_COLUMNS`, `:48`) ; il n'est pas propagé jusqu'aux alertes ni au journal. |
| 3 détection + affichage dashboard | ✅ | |
| 4 playbook sélectionné, réponse simulée et tracée | ✅ | |
| 5 variante adversariale, mesure, défense, comparaison | ✅ | Comparaison incomplète (E4). |

### Livrables (section 12) et sécurité (section 3)

| Élément | Statut | Commentaire |
|---|---|---|
| README, requirements, instructions de lancement | ✅ | |
| Configuration sans secret | ✅ | grep secrets / PII propre (2 faux positifs : macro `\detokenize`) |
| Aucune action réseau réelle | ✅ | aucun `socket`, `requests`, `subprocess`, `os.system` dans `src/`, `dashboard/`, `run_demo.py` |
| Rapport 15–25 pages | ⚠️ | `rapport.tex` + zip Overleaf présents, **PDF non compilé**. Contient 2 affirmations inexactes (voir E5). |
| Slides 10–15 | ❌ | seulement un plan (`docs/soutenance_slides_outline.md`) ; aucun `.pptx`. |
| Vidéo de secours 5–8 min | ❌ | mentionnée dans `DEMO.md`, aucun fichier. |
| Fiche de contributions par personne | ⚠️ | à valider par l'équipe (R5). |
| Journal de progression **hebdomadaire** | ❌ | absent (le journal d'expériences ne le remplace pas). |
| Tableaux comparatifs (modèles, avant/après) | ✅ | `evidence_matrix.md`, `module_c_results.json`, `module_e_results.json` |
| Équipe de 3 au lieu de 4 justifiée | ⚠️ | **constatée** (README:21, fiche:3, rapport l.683) mais **non justifiée** (pourquoi 3 ? accord de l'encadrant ?). |

---

## 2. Résultats réels obtenus

### `pytest -q`

12 passés en 31,8 s :

- `test_schema_and_labels`
- `test_reproducible`
- `test_quality_issues_injected`
- `test_module_b_no_leakage_and_shapes`
- `test_transforms_fit_on_train_only`
- `test_metrics_basic`
- `test_module_a_ai_beats_or_matches_rule`
- `test_module_c_supervised_reasonable`
- `test_module_d_soar_is_simulated`
- `test_module_d_refuses_non_simulated`
- `test_rl_learns_better_than_ignoring`
- `test_module_e_attack_degrades_recall`

**Effet de bord constaté :** les tests **écrasent 5 artefacts de production**, avec des valeurs en configuration réduite :

- `module_a_results.json`
- `module_d_soar_summary.json`
- `soar_audit_log.jsonl`
- `module_e_results.json`
- `rl_results.json`

Le dashboard lit `soar_audit_log.jsonl`. Si `pytest` est lancé après la démo, le dashboard affiche donc des données de test.

### `python run_demo.py`

Code de sortie 0, 47 s, 18 artefacts produits.

**Détection (test, 2 202 flux) :**

| Modèle | Précision | Rappel | F1 | FNR |
|---|---|---|---|---|
| Régression logistique | 0,9849 | 0,9776 | 0,9812 | 0,0224 |
| Random Forest | 1,0000 | 0,9950 | 0,9975 | 0,0050 |
| Isolation Forest (signal) | 0,7877 | 0,5736 | 0,6638 | 0,4264 |
| K-Means (signal) | 1,0000 | 0,6958 | 0,8206 | 0,3042 |
| MLP PyTorch | 0,9975 | 0,9925 | 0,9950 | 0,0075 |
| MLP Keras | 0,995 | 0,985 | 0,990 | — |

**Module A :** F1 macro IA 0,9958 contre 0,8833 pour la règle. Valeur gonflée par 2,26 % de doublons train/test.

**SOAR :**

- 399 alertes : 388 haute priorité, 11 moyenne.
- Playbooks : 268 tri réseau, 131 enquête connexions.
- 0 action appliquée.

**Module E (MLP propre à E, ε = 0,10) :**

| Condition | Rappel propre | Rappel sous attaque | Précision propre | FP propres | F1 propre |
|---|---|---|---|---|---|
| Non défendu | 0,995 | 0,7232 | 0,9975 | 1 | 0,9963 |
| Défendu | 0,990 | 0,7531 | 0,9754 | 10 | 0,9827 |

Rappel récupéré sous attaque : **+0,0299**.

**RL :**

| Politique | Récompense moyenne |
|---|---|
| Q-learning | 1,711 |
| Règle à seuils | 1,140 |
| Toujours analyser | 0,903 |
| Toujours escalader | 0,865 |
| Toujours ignorer | −6,026 |

**Mesures complémentaires (sonde hors dépôt, lecture seule) :**

- *Leave-one-scenario-out*, rappel sur le scénario jamais vu : recon 0,999 · bruteforce 0,995 · dos 0,895 · **web_attack 0,671**.
- FPR bénin : 0,000.

---

## 3. Corrections proposées, par priorité

### Bloquant (exigence explicite non tenue ou livrable manquant)

| # | Correction | Effort | Fichiers |
|---|---|---|---|
| 1 | **R2/B5** : ajouter une évaluation *leave-one-scenario-out* (rappel par scénario jamais vu) au module C, à la matrice de preuves et au rapport. | 2–3 h | `module_b_data.py` (split par groupe), `module_c_detection.py`, `pipeline.py`, `dashboard/app.py`, `tests/test_modules.py`, `rapport.tex` |
| 2 | **Corriger 2 affirmations inexactes du rapport et du README** : (a) la défense dégrade la précision propre (FP 1 → 10) ; (b) la « validation des entrées » n'est pas implémentée comme défense. | 30 min | `rapport.tex` (+ copie Overleaf), `README.md`, `docs/journal_experiences.md` |
| 3 | **Compiler le PDF du rapport.** | 15–30 min | `docs/rapport/` |
| 4 | **Produire les slides (10–15)** à partir du plan et du script. | 3–4 h | nouveau `docs/soutenance.pptx` |
| 5 | **Journal de progression hebdomadaire** (8 semaines). | 1 h (avec l'équipe) | nouveau `docs/journal_hebdomadaire.md` |
| 6 | **Vidéo de secours de 5–8 min** (enregistrement de `DEMO.md`). | 1 h (l'équipe) | hors code |

### Important (conformité partielle ou fiabilité des preuves)

| # | Correction | Effort | Fichiers |
|---|---|---|---|
| 7 | **E4** : calculer FNR et F1 **sous attaque** (jeu de test complet, flux d'attaque remplacés par leurs versions adversariales). | 1 h | `module_e_adversarial.py`, `pipeline.py`, `dashboard/app.py`, `rapport.tex` |
| 8 | **E5** : implémenter une vraie validation à l'inférence (rejet ou clip des entrées hors domaine) et la mesurer, ou retirer la revendication. | 1–2 h | `module_e_adversarial.py` |
| 9 | **Isoler les tests des sorties** : rediriger `REPORTS_DIR` et `LOGS_DIR` vers `tmp_path` (monkeypatch). | 1 h | `tests/conftest.py` |
| 10 | **Module A** : dédoublonner avant le split et réutiliser l'imputation du module B. | 30 min | `module_a_redteam.py` |
| 11 | **B3/B5** : mettre l'imputeur (`SimpleImputer`) dans le `ColumnTransformer` ; transformer le contrôle des lignes communes en `assert`. | 30 min | `module_b_data.py` |
| 12 | **C3** : ajouter l'inspection d'exemples (top-N anomalies IF et composition des clusters par `attack_cat`) ; préciser que le K-Means est semi-supervisé. | 1 h | `module_c_detection.py`, `rapport.tex` |
| 13 | **Démo étape 2 / D5** : propager `flow_id` et `ts` d'origine jusqu'aux alertes et au journal d'audit. | 30 min | `module_b_data.py`, `module_d_soar.py` |
| 14 | **E3** : mesurer et faire respecter la plausibilité après `inverse_transform` (entiers ≥ 0, ratio dans [0;1], cohérence octets/paquets) ; rapporter le taux d'exemples valides. | 2 h | `module_e_adversarial.py` |
| 15 | **R5** : faire valider la fiche de contributions par les 3 membres. | 30 min (équipe) | `docs/fiche_contributions.md` |

### Bonus (amélioration de la note)

| # | Correction | Effort | Fichiers |
|---|---|---|---|
| 16 | **L3** : section « sources réutilisées / adaptées » (ART, scikit-learn, schéma UNSW-NB15…). | 20 min | `README.md`, `rapport.tex` |
| 17 | **A1** : expliciter que `dos` = « trafic anormal préenregistré » de la liste ; joindre une trace de validation par l'enseignant (R1, date de remise). | 20 min | `scenarios/README.md`, `scenarios/scenario_dos.md` |
| 18 | **Équipe de 3** : une phrase de justification (contexte, accord de l'encadrant). | 10 min | `README.md`, `rapport.tex` |
| 19 | Pistes bonus du cahier : SHAP, collecte quasi temps réel, agent RL intégré au SOAR. | 3 h + | nouveaux modules |

**Effort total estimé :**

- Bloquants : environ 8–10 h, dont environ 3 h côté équipe (vidéo, journal).
- Importants : environ 8–9 h.
