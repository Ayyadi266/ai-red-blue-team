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
  from ≈ 0.72 to ≈ 0.75 (+0.03) while keeping clean recall ≈ 0.99.
- **Temptation:** over-tune (bigger ε gap, more epochs, cherry-pick a seed) to show
  a dramatic recovery.
- **Decision:** we did **not** inflate it. A constrained PGD attack against a small
  MLP is strong, and a partial recovery with no clean-accuracy collapse is the
  realistic, defensible result. The cahier values measured, reproducible evidence
  over leaderboard numbers.
- **Future work:** feature-squeezing, detector ensembles, or certified defenses.

## Red→Blue→Red improvement loop (R3)
1. Red crafts bounded valid adversarial attack flows (E1–E4).
2. Blue measures the recall drop and adds adversarial training (E5).
3. Red re-attacks the **defended** model (E6) — the attack adapts, so the measured
   gain is honest rather than an artefact of attacking a stale model.
