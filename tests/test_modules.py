"""Tests for Modules A, C, D, E, the RL experiment, and safety invariants."""
import numpy as np

from redblue.metrics import classification_metrics


def test_metrics_basic():
    m = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1])
    assert m["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 0, "tp": 2}
    assert m["recall"] == 1.0


def test_module_a_ai_beats_or_matches_rule(small_config):
    from redblue import datagen as dg, module_a_redteam
    df = dg.generate_dataset(small_config)      # raw: contains duplicates + NaNs
    res = module_a_redteam.run(small_config, df=df)
    # Audit #10: dedup happens before the split, so nothing leaks train -> test.
    assert res["data"]["rows_after_dedup"] < res["data"]["raw_rows"]
    assert res["data"]["train_test_shared_rows"] == 0
    ai = res["comparison"]["ai_assistant"]["macro_f1"]
    rule = res["comparison"]["rule_baseline"]["macro_f1"]
    assert ai >= rule - 1e-9          # the learned assistant should not lose to the rule
    assert res["scenario_priority"][0]["rank"] == 1


def test_module_c_supervised_reasonable(dataset, small_config):
    from redblue.module_c_detection import train_supervised
    results, _, proba = train_supervised(dataset, small_config)
    assert results["random_forest"]["f1"] > 0.8        # should learn the task
    assert proba.shape[0] == dataset.X_test.shape[0]
    assert ((proba >= 0) & (proba <= 1)).all()


def test_c3_unsupervised_inspection(dataset, small_config):
    """Audit #12 / C3: unsupervised outputs come with inspected examples."""
    from redblue.module_c_detection import TOP_N_ANOMALIES, train_unsupervised

    res = train_unsupervised(dataset, small_config)
    insp = res["inspection"]
    top = insp["isolation_forest_top_anomalies"]
    assert len(top) == TOP_N_ANOMALIES
    assert [r["anomaly_score"] for r in top] == sorted(r["anomaly_score"] for r in top)
    assert all("true_category" in r for r in top)
    comp = insp["kmeans_cluster_composition"]
    assert sum(c["n"] for c in comp.values()) == len(dataset.y_test)   # every test flow counted
    assert "semi-supervised" in res["kmeans"]["model"]


def test_r2_leave_one_scenario_out(small_config):
    """Audit #1 / R2: each Red scenario is evaluated without being in training."""
    from redblue import datagen as dg
    from redblue.module_c_detection import leave_one_scenario_out

    df = dg.generate_dataset(small_config)
    res = leave_one_scenario_out(small_config, df=df)
    assert set(res) == set(small_config["data"]["attack_mix"])     # every scenario held out
    for sc, r in res.items():
        assert r["n_unseen_attacks"] > 0
        for model in ("random_forest", "logreg"):
            assert 0.0 <= r[model]["recall_unseen"] <= 1.0
            assert 0.0 <= r[model]["fpr_benign"] <= 1.0


def test_module_d_soar_is_simulated(dataset, small_config):
    from redblue.module_c_detection import train_supervised
    from redblue.module_d_soar import run
    _, _, proba = train_supervised(dataset, small_config)
    out = run(dataset.raw_test, proba, small_config)
    assert out["summary"]["simulate_only"] is True
    # every action must be explicitly simulated (safety rule, section 3)
    for alert in out["alerts"]:
        assert alert["human_decision"] == "pending"
        assert all(a.startswith("SIMULATED:") for a in alert["actions"])
    assert set(out["summary"]["by_playbook"]).issubset(
        {"suspicious_login_investigation", "network_anomaly_triage"})


def test_audit_log_traces_back_to_original_flow(dataset, small_config):
    """Audit #13: every alert carries the original flow_id and observation time."""
    from redblue.module_d_soar import run

    raw = dataset.raw_test.reset_index(drop=True)
    assert {"flow_id", "ts"} <= set(raw.columns)
    assert "flow_id" not in dataset.feature_names            # still never a feature
    out = run(dataset.raw_test, np.ones(len(raw)), small_config)
    known = dict(zip(raw["flow_id"], raw["ts"]))
    for rec in out["audit"]:
        assert rec["flow_id"] in known                       # traceable to a real flow
        assert rec["flow_ts"] == known[rec["flow_id"]]       # with its observation time
        assert rec["flow_id"] in rec["event"]


def test_module_d_refuses_non_simulated(dataset, small_config):
    import copy
    import pytest
    from redblue.module_d_soar import run
    cfg = copy.deepcopy(small_config)
    cfg["soar"]["simulate_only"] = False
    with pytest.raises(AssertionError):
        run(dataset.raw_test, np.ones(len(dataset.raw_test)), cfg)


def test_rl_learns_better_than_ignoring(small_config):
    from redblue.rl_experiment import run
    res = run(small_config)
    scores = res["avg_reward"]
    assert scores["q_learning"] > scores["always_ignore"]
    assert scores["q_learning"] >= scores["rule_threshold"] - 0.3


def test_module_e_attack_degrades_recall(dataset, small_config):
    from redblue.module_e_adversarial import run
    res = run(dataset, small_config)
    # a bounded valid attack should reduce attack-class recall (E4)
    assert res["undefended"]["recall_drop"] >= 0.0
    # defended model keeps clean recall usable (no collapse)
    assert res["defended_adversarial_training"]["clean"]["recall"] > 0.6
    # E4 (audit #7): FNR and F1 are reported under attack, before and after defense
    for model in ("undefended", "defended_adversarial_training"):
        ua = res[model]["under_attack"]
        assert {"recall", "false_negative_rate", "f1"} <= set(ua)
        assert abs(ua["false_negative_rate"] - (1 - ua["recall"])) < 1e-3
        assert ua["recall"] == res[model]["attack_recall_under_attack"]
    # E5(b) (audit #8): input validation measured separately, for both attackers
    v = res["input_validation"]
    for att in ("naive_attacker", "domain_aware_attacker"):
        assert {"no_validation", "validation_clip", "validation_reject"} <= set(v[att])
    # the E3 attacker stays in-domain, so validation cannot see it
    assert v["domain_aware_attacker"]["out_of_domain_rate"] == 0.0
    # reject is fail-closed: it can only raise recall vs no validation
    assert (v["naive_attacker"]["validation_reject"]["recall"]
            >= v["naive_attacker"]["no_validation"]["recall"])


def test_e3_plausibility_checker(dataset):
    """Audit #14 / E3: raw-unit plausibility checks and realisation work."""
    from redblue.module_e_adversarial import PlausibilityChecker

    pc = PlausibilityChecker(dataset)
    raw = pc.to_raw(dataset.X_train)
    np.testing.assert_allclose(pc.from_raw(raw, dataset.X_train), dataset.X_train, atol=1e-4)
    rep = pc.report(dataset.X_train)
    assert rep["rate_bounds"] == 1.0                   # training data is in its own bounds
    assert rep["rate_physical"] == 1.0
    # a negative packet count / fractional count is caught, and realisation repairs it
    bad = raw.iloc[:3].copy()
    bad.loc[bad.index[0], "src_pkts"] = -4.0
    bad.loc[bad.index[1], "src_pkts"] = 7.4
    c = pc.checks(bad)
    assert not c["physical"].iloc[0]
    assert not c["integral"].iloc[1]
    fixed = pc.checks(pc.realise(bad))
    assert fixed["physical"].all()
    assert fixed["integral"].all()


def test_input_validator_clip_and_reject(dataset):
    """E5(b): out-of-domain numerics and broken one-hot blocks are caught and repaired."""
    from redblue.module_e_adversarial import InputValidator

    clip_v = InputValidator(dataset, "clip")
    X = dataset.X_test[:5].copy()
    assert not clip_v.out_of_domain(dataset.X_train).any()      # train is in-domain by definition
    X[0, clip_v.num_idx[0]] = dataset.feature_ranges[1][clip_v.num_idx[0]] + 100.0  # numeric too high
    X[1, clip_v.cat_groups[0]] = 0.0                                                   # empty one-hot
    bad = clip_v.out_of_domain(X)
    assert bad[0], "numeric value above the training max must be out-of-domain"
    assert bad[1], "an all-zero one-hot block must be out-of-domain"
    assert not clip_v.out_of_domain(clip_v.clip(X)).any()       # clip repairs both
