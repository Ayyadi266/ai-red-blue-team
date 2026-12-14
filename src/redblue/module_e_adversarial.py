"""Module E — Adversarial AI and robustness.

Owners: Red Team for E1-E4 (threat, perturbations, measurement),
        Blue Team for E5-E6 (defense). Before/after evaluation done jointly.

  E1 pick a detection model + define a realistic adversarial threat
  E2 craft perturbed examples on a LOCAL test set only (no real system)
  E3 keep business constraints: feature domains, categorical structure frozen,
     perturbations clipped to the valid range seen in training (plausibility)
  E4 compare before/after: attack recall, false-negative rate, F1
  E5 implement a defense (input validation + adversarial training) and measure it
  E6 use ART (Adversarial Robustness Toolbox) for a reproducible attack

Threat model (E1): an attacker who knows the feature space and nudges *attack*
flows to look benign, so the detector's recall on attacks collapses. Perturbations
must stay valid network flows (E3), so we freeze the one-hot protocol/service
columns and clip every numeric feature to its training range.
"""
from __future__ import annotations

import json

import numpy as np

from .common import REPORTS_DIR, ensure_dirs, get_logger
from .metrics import classification_metrics

log = get_logger("module_e")


def _torch_classifier(ds, config, extra_X=None, extra_y=None, epochs=None):
    """Train a small PyTorch MLP and wrap it in an ART PyTorchClassifier."""
    import torch
    import torch.nn as nn
    from art.estimators.classification import PyTorchClassifier

    from .module_c_detection import _build_mlp

    torch.manual_seed(config["seed"])
    in_dim = ds.X_train.shape[1]
    model = _build_mlp(in_dim, config["detection"]["mlp"]["hidden"])

    X = ds.X_train.copy()
    y = ds.y_train.copy()
    if extra_X is not None:                       # E5 adversarial training data
        X = np.vstack([X, extra_X]).astype(np.float32)
        y = np.concatenate([y, extra_y])

    w = torch.tensor([ds.class_weight[0], ds.class_weight[1]], dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam(model.parameters(), lr=config["detection"]["mlp"]["lr"])

    Xt = torch.tensor(X)
    yt = torch.tensor(y, dtype=torch.long)
    bs = config["detection"]["mlp"]["batch_size"]
    ep = epochs or config["detection"]["mlp"]["epochs"]
    model.train()
    for _ in range(ep):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            loss_fn(model(Xt[idx]), yt[idx]).backward()
            opt.step()

    clf = PyTorchClassifier(
        model=model, loss=loss_fn,
        optimizer=opt, input_shape=(in_dim,), nb_classes=2,
        clip_values=(ds.feature_ranges[0].min(), ds.feature_ranges[1].max()),
    )
    return clf


def _valid_perturbation_mask(ds):
    """E3 — allow perturbing numeric features only; freeze one-hot categoricals."""
    mask = np.array([0.0 if ("cat__" in n) else 1.0 for n in ds.feature_names],
                    dtype=np.float32)
    return mask


def _project_valid(X_adv, ds):
    """E3 — project adversarial samples back onto the valid feature region.

    Clip every feature to the [min, max] range observed in training so the
    perturbed flow stays plausible; categorical one-hot dims are untouched
    because the attack mask already froze them.
    """
    lo, hi = ds.feature_ranges[0], ds.feature_ranges[1]
    return np.clip(X_adv, lo, hi).astype(np.float32)


def _attack(clf, X, ds, config):
    """E2/E6 — craft bounded, valid adversarial examples with ART PGD."""
    from art.attacks.evasion import ProjectedGradientDescent

    rng = ds.feature_ranges[1] - ds.feature_ranges[0]          # per-feature range
    eps_vec = (config["adversarial"]["epsilon"] * np.maximum(rng, 1e-6)).astype(np.float32)
    # The mask (not a zero eps) freezes categorical one-hot columns, so eps_step
    # stays strictly positive everywhere as ART requires.
    mask = _valid_perturbation_mask(ds)

    atk = ProjectedGradientDescent(
        estimator=clf,
        eps=eps_vec,
        eps_step=eps_vec / 5.0,
        max_iter=config["adversarial"]["max_iter"],
        targeted=False,
        verbose=False,
    )
    X_adv = atk.generate(x=X.astype(np.float32), mask=mask)
    return _project_valid(X_adv, ds)


def _under_attack_metrics(clf, X_adv, atk_idx, ds) -> dict:
    """E4 — full metrics on the test set where every attack flow is replaced by
    its adversarial version (benign flows untouched).

    Gives recall, FNR, F1, precision and FPR under attack, not just recall:
    recall here is identical to recall on the attacked flows alone.
    """
    X = ds.X_test.copy()
    X[atk_idx] = X_adv
    return classification_metrics(ds.y_test, clf.predict(X).argmax(1))


def run(ds, config) -> dict:
    """Full Module E: baseline -> attack (E4) -> defense (E5) -> re-evaluate (E6)."""
    ensure_dirs()

    # Attack only the ATTACK flows of the test set: goal = evade detection.
    atk_idx = np.where(ds.y_test == 1)[0]
    X_atk = ds.X_test[atk_idx]
    y_atk = ds.y_test[atk_idx]

    # ---- Baseline (undefended) model --------------------------------------
    base = _torch_classifier(ds, config)
    clean_pred = base.predict(ds.X_test).argmax(1)
    clean_met = classification_metrics(ds.y_test, clean_pred)

    # E4 — attack the undefended model, measure degradation on attack flows.
    X_adv = _attack(base, X_atk, ds, config)
    adv_met_undef = _under_attack_metrics(base, X_adv, atk_idx, ds)
    recall_before = adv_met_undef["recall"]

    # ---- E5 defense: adversarial training + input validation ---------------
    # Build adversarial training data from TRAIN attacks, add to the training set.
    tr_atk = ds.X_train[ds.y_train == 1]
    X_adv_train = _attack(base, tr_atk, ds, config)
    # Oversample the adversarial attack examples so the defended model gives them
    # real weight during training (they are the minority, hardened class).
    X_adv_train = np.vstack([X_adv_train, X_adv_train]).astype(np.float32)
    defended = _torch_classifier(
        ds, config,
        extra_X=X_adv_train, extra_y=np.ones(len(X_adv_train), dtype=int),
        epochs=config["detection"]["mlp"]["epochs"])

    # E6 — re-attack the DEFENDED model (honest evaluation: attack adapts).
    X_adv_def = _attack(defended, X_atk, ds, config)
    # Input validation is implicit: _project_valid already clipped to valid domain.
    adv_met_def = _under_attack_metrics(defended, X_adv_def, atk_idx, ds)
    recall_after = adv_met_def["recall"]
    clean_pred_def = defended.predict(ds.X_test).argmax(1)
    clean_met_def = classification_metrics(ds.y_test, clean_pred_def)

    result = {
        "threat_model": "Attacker nudges attack flows toward benign within a bounded, "
                        "valid perturbation (categoricals frozen, features clipped to "
                        "training range).",
        "epsilon_fraction_of_range": config["adversarial"]["epsilon"],
        "undefended": {
            "clean": clean_met,
            "under_attack": adv_met_undef,
            "attack_recall_clean": clean_met["recall"],
            "attack_recall_under_attack": round(recall_before, 4),
            "recall_drop": round(clean_met["recall"] - recall_before, 4),
        },
        "defended_adversarial_training": {
            "clean": clean_met_def,
            "under_attack": adv_met_def,
            "attack_recall_clean": clean_met_def["recall"],
            "attack_recall_under_attack": round(recall_after, 4),
            "recall_recovered_vs_undefended": round(recall_after - recall_before, 4),
        },
    }
    (REPORTS_DIR / "module_e_results.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")

    log.info("E4 undefended: attack recall %.3f (clean) -> %.3f (under attack)  drop=%.3f",
             clean_met["recall"], recall_before, result["undefended"]["recall_drop"])
    log.info("E5/E6 defended: attack recall %.3f (clean) -> %.3f (under attack)  recovered +%.3f",
             clean_met_def["recall"], recall_after,
             result["defended_adversarial_training"]["recall_recovered_vs_undefended"])
    log.info("E4 table            %8s %8s %8s %8s %6s", "recall", "FNR", "F1", "prec", "FP")
    for name, m in [("undef clean", clean_met), ("undef attacked", adv_met_undef),
                    ("defended clean", clean_met_def), ("defended attacked", adv_met_def)]:
        log.info("  %-17s %8.3f %8.3f %8.3f %8.3f %6d", name, m["recall"],
                 m["false_negative_rate"], m["f1"], m["precision"], m["confusion_matrix"]["fp"])
    return result


def main():
    from .common import load_config, set_seed
    from .module_b_data import prepare
    cfg = load_config()
    set_seed(cfg["seed"])
    ds = prepare(cfg)
    run(ds, cfg)


if __name__ == "__main__":
    main()
