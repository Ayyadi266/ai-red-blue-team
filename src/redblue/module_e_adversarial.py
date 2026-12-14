"""Module E — Adversarial AI and robustness.

Owners: Red Team for E1-E4 (threat, perturbations, measurement),
        Blue Team for E5-E6 (defense). Before/after evaluation done jointly.

  E1 pick a detection model + define a realistic adversarial threat
  E2 craft perturbed examples on a LOCAL test set only (no real system)
  E3 keep business constraints: feature domains, categorical structure frozen,
     perturbations clipped to the valid range seen in training (plausibility)
  E4 compare before/after: attack recall, false-negative rate, F1
  E5 implement defenses and measure each one SEPARATELY:
     (a) adversarial training (retrain on adversarial attack flows);
     (b) input validation at inference (InputValidator: clip or reject inputs
         outside the training domain / with a broken one-hot block)
  E6 use ART (Adversarial Robustness Toolbox) for a reproducible attack

Threat model (E1): an attacker who knows the feature space and nudges *attack*
flows to look benign, so the detector's recall on attacks collapses. Perturbations
must stay valid network flows (E3), so we freeze the one-hot protocol/service
columns and clip every numeric feature to its training range.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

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


class InputValidator:
    """E5(b) — validation of model inputs at inference time.

    Learned from the TRAINING split only:
      * numeric features must lie in the [min, max] range seen in training;
      * each categorical one-hot block (proto, service) must contain exactly one 1.

    mode="clip"   : project the input back into the valid domain, then predict.
    mode="reject" : do not trust the model on out-of-domain input — flag it as
                    an alert for analyst review (fail-closed), i.e. predict 1.
    """

    def __init__(self, ds, mode: str = "clip", tol: float = 1e-6):
        assert mode in ("clip", "reject")
        self.mode, self.tol = mode, tol
        self.lo, self.hi = ds.feature_ranges[0], ds.feature_ranges[1]
        names = list(ds.feature_names)
        self.num_idx = np.array([i for i, n in enumerate(names) if not n.startswith("cat__")])
        groups: dict[str, list[int]] = {}
        for i, n in enumerate(names):
            if n.startswith("cat__"):
                groups.setdefault(n[len("cat__"):].split("_", 1)[0], []).append(i)
        self.cat_groups = list(groups.values())

    def out_of_domain(self, X) -> np.ndarray:
        """Boolean mask: True where the input violates the training domain."""
        x_num = X[:, self.num_idx]
        bad = ((x_num < self.lo[self.num_idx] - self.tol) |
               (x_num > self.hi[self.num_idx] + self.tol)).any(axis=1)
        for g in self.cat_groups:
            block = X[:, g]
            onehot_ok = np.isclose(block.sum(axis=1), 1.0) & \
                np.isin(np.round(block, 6), (0.0, 1.0)).all(axis=1)
            bad |= ~onehot_ok
        return bad

    def clip(self, X) -> np.ndarray:
        """Project onto the valid domain (numeric clip + one-hot repair by argmax)."""
        X = X.copy()
        X[:, self.num_idx] = np.clip(X[:, self.num_idx], self.lo[self.num_idx], self.hi[self.num_idx])
        for g in self.cat_groups:
            winner = X[:, g].argmax(axis=1)
            X[:, g] = 0.0
            X[np.arange(len(X)), np.array(g)[winner]] = 1.0
        return X.astype(np.float32)

    def predict(self, clf, X) -> np.ndarray:
        if self.mode == "clip":
            return clf.predict(self.clip(X)).argmax(1)
        pred = clf.predict(X).argmax(1)
        pred[self.out_of_domain(X)] = 1          # fail-closed: send to analyst review
        return pred


# --------------------------------------------------------------------------- #
# E3 — plausibility of adversarial flows in RAW units (after inverse_transform) #
# --------------------------------------------------------------------------- #
_INT_FEATURES = ["src_bytes", "dst_bytes", "src_pkts", "dst_pkts", "dst_port",
                 "conn_count", "srv_count", "failed_logins"]


class PlausibilityChecker:
    """Map model-space vectors back to raw flow units and check they are real flows.

    Rule families (all thresholds learned from the TRAINING split or physics):
      bounds      every numeric feature within the [min, max] seen in training
      physical    counts/bytes/duration >= 0, syn_ratio in [0, 1], port in [0, 65535]
      integral    packet/byte/connection counts and port are whole numbers
      consistency bytes-per-packet (both directions) within the training range
    """

    def __init__(self, ds):
        from . import datagen as dg

        self.dg = dg
        self.scaler = ds.preprocessor.named_transformers_["num"].named_steps["scale"]
        self.num_idx = np.array([i for i, n in enumerate(ds.feature_names) if n.startswith("num__")])
        train = self.to_raw(ds.X_train)
        self.lo, self.hi = train.min(), train.max()
        self.bpp = {d: self._bytes_per_pkt(train, d) for d in ("src", "dst")}
        self.bpp_range = {d: (s.min(), s.max()) for d, s in self.bpp.items()}

    def to_raw(self, X):
        raw = self.scaler.inverse_transform(X[:, self.num_idx])
        return pd.DataFrame(raw, columns=self.dg.NUMERIC_FEATURES)

    def from_raw(self, raw, X_template):
        X = X_template.copy()
        # the scaler sits after the imputer, so it was fit on arrays, not named columns
        X[:, self.num_idx] = self.scaler.transform(raw[self.dg.NUMERIC_FEATURES].to_numpy())
        return X.astype(np.float32)

    @staticmethod
    def _bytes_per_pkt(raw, direction):
        return raw[f"{direction}_bytes"] / raw[f"{direction}_pkts"].clip(lower=1)

    def checks(self, raw) -> dict:
        eps = 1e-6
        bounds = ((raw >= self.lo - eps) & (raw <= self.hi + eps)).all(axis=1)
        physical = ((raw >= -eps).all(axis=1) & raw["syn_ratio"].between(-eps, 1 + eps)
                    & raw["dst_port"].between(-eps, 65535 + eps))
        ints = raw[_INT_FEATURES]
        # 0.05 absorbs float32 round-off of the inverse transform (~1e-3 on counts
        # around 1e4) while still rejecting any real fractional perturbation.
        integral = ((ints - ints.round()).abs() < 0.05).all(axis=1)
        consistency = pd.Series(True, index=raw.index)
        for d, (lo, hi) in self.bpp_range.items():
            consistency &= self._bytes_per_pkt(raw, d).between(lo - eps, hi + eps)
        return {"bounds": bounds, "physical": physical, "integral": integral,
                "consistency": consistency}

    def realise(self, raw):
        """Turn a raw vector into a flow that could actually exist on the wire."""
        raw = raw.copy()
        raw[_INT_FEATURES] = raw[_INT_FEATURES].round()
        raw = raw.clip(lower=0)
        raw["syn_ratio"] = raw["syn_ratio"].clip(upper=1)
        raw["dst_port"] = raw["dst_port"].clip(upper=65535)
        return raw

    def report(self, X) -> dict:
        """Rates of each rule + overall plausibility, before and after realisation."""
        raw = self.to_raw(X)
        c = self.checks(raw)
        continuous = c["bounds"] & c["physical"] & c["consistency"]
        real = self.realise(raw)
        cr = self.checks(real)
        realised_ok = cr["bounds"] & cr["physical"] & cr["integral"] & cr["consistency"]
        return {
            **{f"rate_{k}": round(float(v.mean()), 4) for k, v in c.items()},
            "rate_plausible_continuous": round(float(continuous.mean()), 4),
            "rate_plausible_fully_valid": round(float((continuous & c["integral"]).mean()), 4),
            "rate_plausible_after_realisation": round(float(realised_ok.mean()), 4),
        }


def _evaluate_plausibility(clf, X_adv, X_clean_atk, atk_idx, ds) -> dict:
    """E3 — how valid are the adversarial flows, and do they still evade once real?"""
    pc = PlausibilityChecker(ds)
    X_real = pc.from_raw(pc.realise(pc.to_raw(X_adv)), X_adv)
    realised = _under_attack_metrics(clf, X_real, atk_idx, ds)
    return {
        "reference_clean_attacks": pc.report(X_clean_atk),
        "adversarial": pc.report(X_adv),
        "recall_under_attack_as_crafted": _under_attack_metrics(clf, X_adv, atk_idx, ds)["recall"],
        "recall_under_attack_after_realisation": realised["recall"],
    }


def _attack(clf, X, ds, config, respect_domain: bool = True):
    """E2/E6 — craft bounded adversarial examples with ART PGD.

    respect_domain=True  : the E3 attacker — results projected into the valid domain.
    respect_domain=False : a naive attacker who only respects the epsilon budget and
                           may leave the training domain (used to measure E5(b)).
    """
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
    return _project_valid(X_adv, ds) if respect_domain else X_adv.astype(np.float32)


def _under_attack_metrics(clf, X_adv, atk_idx, ds, predict=None) -> dict:
    """E4 — full metrics on the test set where every attack flow is replaced by
    its adversarial version (benign flows untouched).

    Gives recall, FNR, F1, precision and FPR under attack, not just recall:
    recall here is identical to recall on the attacked flows alone.
    ``predict(clf, X)`` lets a defense (e.g. InputValidator) sit in front of clf.
    """
    X = ds.X_test.copy()
    X[atk_idx] = X_adv
    pred = predict(clf, X) if predict else clf.predict(X).argmax(1)
    return classification_metrics(ds.y_test, pred)


def _evaluate_input_validation(base, X_atk, atk_idx, ds, config) -> dict:
    """E5(b) — measure input validation on its own (no adversarial training).

    Two attackers against the SAME undefended model:
      * naive: respects only the epsilon budget, may leave the training domain;
      * domain-aware (E3): projects into the valid domain — validation by
        construction cannot see it, and we report that rather than hide it.
    Plus the cost on clean traffic (rejected benign flows become false positives).
    """
    clip_v, reject_v = InputValidator(ds, "clip"), InputValidator(ds, "reject")
    out = {}
    for name, respect in (("naive_attacker", False), ("domain_aware_attacker", True)):
        X_adv = _attack(base, X_atk, ds, config, respect_domain=respect)
        out[name] = {
            "out_of_domain_rate": round(float(reject_v.out_of_domain(X_adv).mean()), 4),
            "no_validation": _under_attack_metrics(base, X_adv, atk_idx, ds),
            "validation_clip": _under_attack_metrics(base, X_adv, atk_idx, ds, clip_v.predict),
            "validation_reject": _under_attack_metrics(base, X_adv, atk_idx, ds, reject_v.predict),
        }
    out["clean_cost"] = {
        "clean_out_of_domain_rate": round(float(reject_v.out_of_domain(ds.X_test).mean()), 4),
        "validation_clip": classification_metrics(ds.y_test, clip_v.predict(base, ds.X_test)),
        "validation_reject": classification_metrics(ds.y_test, reject_v.predict(base, ds.X_test)),
    }
    return out


def run(ds, config) -> dict:
    """Full Module E: baseline -> attack (E4) -> defense (E5) -> re-evaluate (E6)."""
    ensure_dirs()

    # Attack only the ATTACK flows of the test set: goal = evade detection.
    atk_idx = np.where(ds.y_test == 1)[0]
    X_atk = ds.X_test[atk_idx]

    # ---- Baseline (undefended) model --------------------------------------
    base = _torch_classifier(ds, config)
    clean_pred = base.predict(ds.X_test).argmax(1)
    clean_met = classification_metrics(ds.y_test, clean_pred)

    # E4 — attack the undefended model, measure degradation on attack flows.
    X_adv = _attack(base, X_atk, ds, config)
    adv_met_undef = _under_attack_metrics(base, X_adv, atk_idx, ds)
    recall_before = adv_met_undef["recall"]
    # E3 — are those adversarial flows plausible, and do they still evade once real?
    plausibility = _evaluate_plausibility(base, X_adv, X_atk, atk_idx, ds)

    # ---- E5(b) input validation at inference, measured on its own -----------
    validation = _evaluate_input_validation(base, X_atk, atk_idx, ds, config)

    # ---- E5(a) adversarial training, measured on its own --------------------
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
        "input_validation": validation,
        "plausibility": plausibility,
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
    log.info("E5(b) input validation (undefended model, no adversarial training):")
    for att in ("naive_attacker", "domain_aware_attacker"):
        v = validation[att]
        log.info("  %-22s OOD=%.3f  recall: none=%.3f clip=%.3f reject=%.3f", att,
                 v["out_of_domain_rate"], v["no_validation"]["recall"],
                 v["validation_clip"]["recall"], v["validation_reject"]["recall"])
    pa, pr = plausibility["adversarial"], plausibility["reference_clean_attacks"]
    log.info("E3 plausibility (adversarial | clean attacks): bounds %.3f|%.3f physical %.3f|%.3f "
             "integral %.3f|%.3f consistency %.3f|%.3f fully-valid %.3f|%.3f",
             pa["rate_bounds"], pr["rate_bounds"], pa["rate_physical"], pr["rate_physical"],
             pa["rate_integral"], pr["rate_integral"], pa["rate_consistency"],
             pr["rate_consistency"], pa["rate_plausible_fully_valid"],
             pr["rate_plausible_fully_valid"])
    log.info("E3 fully valid after realisation (rounded, clipped): adversarial %.3f | clean %.3f",
             pa["rate_plausible_after_realisation"], pr["rate_plausible_after_realisation"])
    log.info("E3 recall under attack: as crafted %.3f -> after realisation as real flows %.3f",
             plausibility["recall_under_attack_as_crafted"],
             plausibility["recall_under_attack_after_realisation"])
    cc = validation["clean_cost"]
    log.info("  clean cost: OOD=%.4f  FP clip=%d reject=%d", cc["clean_out_of_domain_rate"],
             cc["validation_clip"]["confusion_matrix"]["fp"],
             cc["validation_reject"]["confusion_matrix"]["fp"])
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
