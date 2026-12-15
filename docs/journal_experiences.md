# Experiment journal (L2)

Kept deliberately honest: it records the paths we abandoned, the failures, and what
each taught us — not just the final numbers.

## Decision log

### D1 — Dataset: public vs team-built
- **Options:** download UNSW-NB15 / CIC-IDS2017, or build our own synthetic flows.
- **Chosen:** team-built synthetic flows (`datagen.py`).
- **Why:** keeps everything inside the isolated lab with zero network dependency,
  fully reproducible from a seed, and creates a real narrative link (Red scenarios →
  traces → Blue detection). Public sets remain a documented drop-in (same schema).
- **Trade-off:** synthetic data is simpler than real captures; we state this as a
  limit and mitigate it (see D2).

### D2 — Detection looked "too perfect"
- **Observation:** first version gave every supervised model F1 ≈ 1.000. Unrealistic,
  and it left Module E (adversarial) nothing to exploit — no margin to erode.
- **Fix:** added `stealth_fraction` — blend a fraction of attack flows toward the
  benign centroid so the classes genuinely overlap.
- **Result:** Logistic Regression baseline dropped to F1 ≈ 0.98, unsupervised
  signals clearly weaker, and the adversarial attack now has room to work.
- **Lesson:** a benchmark you cannot fail is not a benchmark.

### D3 — Pandas 3 dtype error in the blend step
- **Failure:** assigning blended float values into int columns raised
  `ValueError ... for dtype 'int64'`.
- **Fix:** cast numeric columns to float before blending; integer columns are
  re-cast afterwards. Lesson: in pandas 3, in-place float→int assignment is strict.

### D4 — ART PGD rejected a zero step size
- **Failure:** we zeroed `eps` on categorical one-hot columns to freeze them, which
  made `eps_step` contain zeros; ART raises "eps_step has to be positive".
- **Fix:** keep `eps` positive on all columns and freeze categoricals with the
  attack **mask** instead. The mask zeroes the gradient on those dims, so they never
  move regardless of the step size.
- **Lesson:** enforce constraints with the mask / projection, not by crippling eps.

### D5 — Adversarial defense recovery is modest, and we kept it honest
- **Observation:** adversarial training recovers attack-class recall under attack
  from 0.723 to 0.751 (+0.027) and keeps clean recall at 0.990 — **but it is not
  free**: clean precision drops from 0.998 to 0.973 and false positives rise from
  1 to 11 (clean F1 0.996 → 0.982). An earlier version of this entry said the
  defense did not degrade clean detection; that was true of recall only, and was
  corrected after the audit (D10).
- **Temptation:** over-tune (bigger ε gap, more epochs, cherry-pick a seed) to show
  a dramatic recovery.
- **Decision:** we did **not** inflate it. A constrained PGD attack against a small
  MLP is strong, and a partial recovery with no clean-accuracy collapse is the
  realistic, defensible result. The cahier values measured, reproducible evidence
  over leaderboard numbers.
- **Future work:** feature-squeezing, detector ensembles, or certified defenses.

## Audit corrections (December 2026)

A requirement-by-requirement audit (`docs/audit_conformite.md`) found gaps; each was
fixed in its own commit and re-measured. Figures below are from the reference run.

### D6 — The tests were overwriting the real results
- **Failure:** `pytest` wrote reduced-config reports, models, figures and the SOAR
  audit log straight into `outputs/`, so the dashboard could show test data.
- **Fix:** every module's output path is redirected to a temp dir during tests;
  `outputs/` is byte-identical before and after `pytest`.

### D7 — Two small leaks, both closed
- **Module A** split the raw data without removing duplicates: 63 of 2,792 test rows
  (2.26 %) also sat in training. Now dedup happens first (0 shared rows). The rule
  baseline moved 0.883 → 0.868; the AI assistant stayed at 0.996.
- **Module B** computed the median imputation on the full dataset before splitting.
  The imputer now lives in the preprocessor and is fit on the training split only;
  identical train/test rows now raise an error instead of being logged.

### D8 — The random split was hiding the real weakness (R2)
- **Observation:** with a random split every scenario is in both train and test, so
  we only measured recognition of *known* attacks.
- **Fix:** leave-one-scenario-out — remove one Red scenario from training entirely.
- **Result:** Random Forest recall on a never-seen scenario: bruteforce 0.995,
  recon 0.999, dos 0.902, **web_attack 0.674** (0.967 when seen). Logistic
  Regression collapses to 0.179 on unseen web attacks but generalises better on
  unseen dos (1.000 vs 0.902).
- **Lesson:** a near-perfect score on a random split says little about a *new*
  attack — the honest headline is 0.674, not 0.998.

### D9 — Looking at examples, not just scores (C3)
- Isolation Forest's 100 most anomalous test flows are 99–100 % real attacks, but
  all loud DoS flows; the quiet attacks never look anomalous, hence its 43 % miss rate.
- K-Means' "benign" cluster (1,827 flows) hides 107 attacks (46 web, 25 recon, 23
  bruteforce, 13 dos), which explains its 0.696 recall. K-Means is now labelled
  semi-supervised, since its clusters are named from training labels.

### D10 — "Input validation" was claimed but not implemented
- **Failure:** the defense listed input validation, but the only clipping ran on the
  attacker's side; nothing was validated before the model predicted.
- **Fix:** `InputValidator` (training range + one-hot integrity; *clip* or fail-closed
  *reject*), measured on its own, separately from adversarial training.
- **Result:** against a naive attacker (97 % out of domain) recall goes 0.372 →
  0.723 (clip) → 1.000 (reject); against the domain-aware attacker it adds nothing
  (0.723). Clean cost: 0.18 % of flows out of domain, +1 false positive with reject.
- **Lesson:** validation shrinks what an attacker can do, but does not replace
  robustness inside the valid domain.

### D11 — Are the adversarial flows real flows? (E3, E4)
- E4 now reports FNR and F1 under attack: undefended F1 0.996 → 0.838
  (FNR 0.5 % → 27.7 %); defended F1 0.844 under attack (FNR 24.9 %).
- Only 2.2 % of adversarial flows are fully valid as crafted (fractional counts);
  realised as real flows (rounded, clipped), 49.9 % are valid and evasion is unchanged
  (recall 0.723). The attack survives being made real.
- **Defect found, not yet fixed:** the same check showed ~16 % of *clean* attack
  flows have a fractional `dst_port`. `datagen.py` re-casts integer columns after
  stealth blending but omits `dst_port`. Fixing it changes every figure, so it is
  left for a separate change.

### D12 — Every alert now traces back to its flow
- Alerts and audit records carry the original `flow_id` and its observation time
  (`flow_ts`), separate from the SOAR handling time (`ts`).

## Red→Blue→Red improvement loop (R3)
1. Red crafts bounded valid adversarial attack flows (E1–E4).
2. Blue measures the recall drop and adds adversarial training (E5).
3. Red re-attacks the **defended** model (E6) — the attack adapts, so the measured
   gain is honest rather than an artefact of attacking a stale model.
