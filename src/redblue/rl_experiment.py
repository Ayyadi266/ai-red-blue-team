"""Mini reinforcement-learning experiment (section 7.6).

Owner: Blue Team (MOHAMMED AYYADI).

A small, fully simulated triage environment: for each incoming alert the agent
chooses among {ignore, analyze, escalate}. States are discrete (severity,
confidence, cost); rewards encode the real trade-off — missing a true incident is
very costly, needless escalation wastes analyst time. A tabular Q-learning agent
learns a policy, which we compare against fixed baseline policies.

SAFETY: no real infrastructure is touched; this is a decision simulator only.
"""
from __future__ import annotations

import json

import numpy as np

from .common import REPORTS_DIR, ensure_dirs, get_logger

log = get_logger("rl")

ACTIONS = ["ignore", "analyze", "escalate"]
LEVELS = 3   # severity, confidence, cost each in {0,1,2}


def _sample_state(rng):
    sev = rng.integers(0, LEVELS)
    conf = rng.integers(0, LEVELS)
    cost = rng.integers(0, LEVELS)
    # Probability the alert is truly malicious rises with severity and confidence.
    p_mal = np.clip(0.1 + 0.25 * sev + 0.2 * conf, 0, 0.95)
    malicious = rng.random() < p_mal
    return (sev, conf, cost), malicious


def _reward(action, state, malicious):
    sev, conf, cost = state
    if action == "ignore":
        return -8.0 - 3.0 * sev if malicious else +1.0          # missing is very bad
    if action == "analyze":
        base = -1.0 - 0.5 * cost                                # analyst time cost
        return base + (4.0 if malicious else +0.5)
    # escalate
    base = -2.0 - 1.0 * cost                                    # expensive
    if malicious:
        return base + 6.0 + 2.0 * sev
    return base - 2.0                                           # over-escalation


def _state_index(s):
    sev, conf, cost = s
    return sev * LEVELS * LEVELS + conf * LEVELS + cost


def train_q_learning(config):
    cfg = config["rl"]
    rng = np.random.default_rng(config["seed"])
    n_states = LEVELS ** 3
    Q = np.zeros((n_states, len(ACTIONS)))

    for _ in range(cfg["episodes"]):
        s, mal = _sample_state(rng)
        si = _state_index(s)
        a = (rng.integers(0, len(ACTIONS)) if rng.random() < cfg["epsilon"]
             else int(Q[si].argmax()))
        r = _reward(ACTIONS[a], s, mal)
        # Single-step (bandit-style) episodes: next state is terminal.
        Q[si, a] += cfg["alpha"] * (r + cfg["gamma"] * 0.0 - Q[si, a])
    return Q, rng


def _evaluate(policy_fn, rng, n=20000):
    total = 0.0
    for _ in range(n):
        s, mal = _sample_state(rng)
        total += _reward(policy_fn(s), s, mal)
    return total / n


def run(config) -> dict:
    ensure_dirs()
    Q, rng = train_q_learning(config)

    learned = lambda s: ACTIONS[int(Q[_state_index(s)].argmax())]
    baselines = {
        "always_ignore": lambda s: "ignore",
        "always_analyze": lambda s: "analyze",
        "always_escalate": lambda s: "escalate",
        "rule_threshold": lambda s: "escalate" if s[0] >= 2 and s[1] >= 1
                          else ("analyze" if s[0] + s[1] >= 2 else "ignore"),
    }

    scores = {"q_learning": round(_evaluate(learned, rng), 3)}
    for name, fn in baselines.items():
        scores[name] = round(_evaluate(fn, rng), 3)

    # Dump the learned policy table for the report.
    policy = {}
    for sev in range(LEVELS):
        for conf in range(LEVELS):
            for cost in range(LEVELS):
                policy[f"sev{sev}_conf{conf}_cost{cost}"] = learned((sev, conf, cost))

    result = {"avg_reward": scores, "learned_policy": policy,
              "actions": ACTIONS,
              "note": "Simulated triage only; no real action taken."}
    (REPORTS_DIR / "rl_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    best_base = max((v for k, v in scores.items() if k != "q_learning"))
    log.info("Avg reward/alert -> Q-learning=%.3f | best baseline=%.3f", scores["q_learning"], best_base)
    for k, v in scores.items():
        log.info("   %-16s %.3f", k, v)
    return result


def main():
    from .common import load_config, set_seed
    cfg = load_config()
    set_seed(cfg["seed"])
    run(cfg)


if __name__ == "__main__":
    main()
