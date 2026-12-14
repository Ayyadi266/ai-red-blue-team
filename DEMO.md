====================================================================
  DEMO RUNBOOK — PRESENTATION DAY
  Projet : AI-Powered Red Team & Blue Team (EMSI, 5e annee CIR)
  Equipe : Mohammed Ayyadi + Soufian Lahfia (Red) · Haytam Lzaar (Blue)
====================================================================

Everything below runs on the ISOLATED SYNTHETIC LAB. No real target, no
network action, no secrets. SOAR responses are SIMULATED by default.

Shell used below: Windows PowerShell, from the project folder.
Each command is preceded by a one-line "SAY:" = what to explain out loud.


--------------------------------------------------------------------
[0] BEFORE THE PRESENTATION (do this once, not recorded / not on stage)
--------------------------------------------------------------------
# 0.1 Open PowerShell in the project folder
cd C:\Users\maoha\Downloads\AI\ai-redblue

# 0.2 Activate the virtual environment (prompt should then show "(.venv)")
..\.venv\Scripts\Activate.ps1
#   If activation is blocked by execution policy, run ONCE in this window:
#   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass

# 0.3 Quieten TensorFlow's noisy startup logs (cosmetic only)
$env:TF_CPP_MIN_LOG_LEVEL = "3"
$env:PYTHONIOENCODING = "utf-8"

# 0.4 Sanity check: dependencies import and the test suite is green
python -c "import torch, tensorflow, art, sklearn; print('stack OK')"
pytest -q
#   Expected: "12 passed". If red, STOP and fix before going on stage.

# 0.5 Do ONE full dry-run so everything is warm and artifacts exist
python run_demo.py
#   Expected: steps [1/5]..[5/5] then a JSON summary. ~1-2 min on CPU.

# 0.6 (optional) pre-open the dashboard in a browser tab, then leave it
#     You will refresh it live in step [5]. Launch in a SECOND window:
#     streamlit run dashboard\app.py
#   Leave it running; closing the terminal stops it.


====================================================================
  START SCREEN RECORDING NOW (Win + Alt + R) — or go live on stage
====================================================================


--------------------------------------------------------------------
[1] CONTEXT & SAFETY  (~0:00 -> 0:20)
--------------------------------------------------------------------
# SAY: "Goal: a full chain test -> detect -> respond -> resist, built
#       entirely in an isolated synthetic lab. Nothing touches a real system."
# Show the safety guarantees in code (SOAR is simulate-only, secrets gitignored):
Get-Content config.yaml | Select-String "simulate_only"
Get-Content .gitignore  | Select-String "secret","\.env","credentials"


--------------------------------------------------------------------
[2] RED TEAM: SCENARIOS + AI ASSISTANT  (0:20 -> 0:50)
--------------------------------------------------------------------
# SAY: "The Red team simulates four authorized scenarios and documents each
#       one (Annexe B). An AI assistant classifies observations and ranks which
#       scenario to investigate first, and we compare it to a simple rule."
# Show one scenario sheet:
Get-Content scenarios\scenario_bruteforce.md

# Run Module A (AI assistant vs rule + scenario priority):
python -m src.redblue.module_a_redteam
# SAY: point at "AI f1=0.996 vs rule f1=0.883" and the ranked scenarios (DoS #1).


--------------------------------------------------------------------
[3] BLUE TEAM: DATA QUALITY + DETECTION  (0:50 -> 1:25)
--------------------------------------------------------------------
# SAY: "The Blue team cleans the data, controls data leakage, handles the class
#       imbalance, then trains supervised, unsupervised and a neural network."
# Data preparation (quality + leakage checks print to screen):
python -m src.redblue.module_b_data
# SAY: "Zero shared rows train/test = no leakage; class weights handle imbalance."

# Detection models + comparison table:
python -m src.redblue.module_c_detection
# SAY: "Random Forest and the PyTorch MLP are best; we report recall and F1, not
#       accuracy alone, because a missed attack (false negative) is the costly error."
# (Confusion matrices are saved in outputs\figures\cm_*.png — show if you like:)
ii outputs\figures\cm_rf.png


--------------------------------------------------------------------
[4] SOAR: SIMULATED RESPONSE  (1:25 -> 1:45)
--------------------------------------------------------------------
# SAY: "Alerts feed a SOAR layer: each gets a priority, a playbook, and SIMULATED
#       actions. Any real containment stays a proposal, gated by a human."
python -m src.redblue.module_d_soar
# Show two audit records (note human_decision = pending, actions = SIMULATED):
Get-Content outputs\logs\soar_audit_log.jsonl | Select-Object -First 2


--------------------------------------------------------------------
[5] RESIST: ADVERSARIAL ATTACK + DEFENSE  (1:45 -> 2:20)
--------------------------------------------------------------------
# SAY: "Now robustness. The Red team crafts valid, bounded adversarial flows that
#       make attacks look benign. We measure the recall drop, add a defense, and
#       re-attack the defended model."
python -m src.redblue.module_e_adversarial
# SAY: "Recall falls ~0.99 -> ~0.72 under attack; adversarial training recovers
#       part of it while keeping clean recall ~0.99. We report this honestly."


--------------------------------------------------------------------
[6] ONE-SHOT END-TO-END + DASHBOARD  (2:20 -> 2:50)
--------------------------------------------------------------------
# SAY: "All of that in a single command — the five demo steps of the brief."
python run_demo.py

# Show the evidence matrix (the summary table of the whole run):
Get-Content outputs\reports\evidence_matrix.md

# Switch to the dashboard tab and refresh it (if launched in step 0.6),
# or launch it now in a second PowerShell window:
#   streamlit run dashboard\app.py
# SAY: walk the 5 tabs — Detection, SOAR, Adversarial, RL, Red Team.


--------------------------------------------------------------------
[7] (BONUS if asked) MINI RL + SECOND FRAMEWORK
--------------------------------------------------------------------
# SAY: "A small Q-learning agent learns a triage policy that beats every baseline."
python -m src.redblue.rl_experiment
# SAY: "And a TensorFlow/Keras mini-model, to cover the second framework."
python -m src.redblue.second_framework_tf


====================================================================
  STOP SCREEN RECORDING NOW
====================================================================


--------------------------------------------------------------------
[8] IF SOMETHING GOES WRONG ON STAGE (quick recovery)
--------------------------------------------------------------------
# - "(.venv)" not in the prompt    -> re-run:  ..\.venv\Scripts\Activate.ps1
# - a module command errors         -> fall back to:  python run_demo.py
#                                       (it reruns the whole chain from scratch)
# - run_demo itself errors          -> show the pre-generated proof files instead:
Get-Content outputs\reports\evidence_matrix.md
Get-Content outputs\reports\pipeline_summary.json
# - dashboard won't start           -> everything is also in outputs\reports\*.json
# - total failure                   -> play the 5-8 min backup screen recording.


--------------------------------------------------------------------
[9] AFTER THE PRESENTATION (optional cleanup)
--------------------------------------------------------------------
# Regenerated artifacts live under outputs\ and data\ (both gitignored).
# To reset to a clean state:
Remove-Item -Recurse -Force outputs, data\processed, data\raw -ErrorAction SilentlyContinue
# Stop the dashboard by closing its PowerShell window (Ctrl + C).
