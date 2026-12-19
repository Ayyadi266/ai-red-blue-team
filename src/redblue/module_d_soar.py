"""Module D — SOAR: orchestration and response (simulated).

Owner: Blue Team (MOHAMMED AYYADI).

  D1 ingest alerts produced by the detection module (Module C probabilities)
  D2 attach a documented priority to each alert (score-based)
  D3 at least two playbooks (suspicious-login investigation; network-anomaly triage)
  D4 simulated actions: open a ticket, request analysis, propose a fake block, escalate
  D5 timestamped audit log: event, prediction, justification, human decision, result

SAFETY (section 3): every action is SIMULATED. No real block, no real system is
touched. Any "real" action is gated behind an explicit human-validation field that
defaults to pending; simulate_only in config must be true.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import asdict, dataclass, field

import pandas as pd

from .common import LOGS_DIR, REPORTS_DIR, ensure_dirs, get_logger

log = get_logger("module_d")


@dataclass
class Alert:
    alert_id: int
    attack_proba: float
    priority: str
    service: str
    dst_port: int
    failed_logins: int
    playbook: str
    flow_id: str = ""                                # original flow (traceability, D5)
    flow_ts: str | None = None                       # when the flow was observed
    actions: list = field(default_factory=list)      # simulated actions
    justification: str = ""
    human_decision: str = "pending"                  # human-in-the-loop gate (D5)
    simulated_result: str = ""


def prioritize(proba: float, thresholds: dict) -> str:
    """D2 — map detector probability to a documented priority level."""
    if proba >= thresholds["high"]:
        return "high"
    if proba >= thresholds["medium"]:
        return "medium"
    return "low"


def _playbook_suspicious_login(alert: Alert) -> Alert:
    """D3 playbook #1 — investigate suspicious authentication activity."""
    alert.playbook = "suspicious_login_investigation"
    alert.justification = (f"SSH/auth service with {alert.failed_logins} failed logins "
                           f"and attack probability {alert.attack_proba:.2f}.")
    alert.actions = [
        "SIMULATED: open incident ticket (severity=%s)" % alert.priority,
        "SIMULATED: enrich source IP against local reputation list",
        "SIMULATED: request analyst review of auth logs",
    ]
    if alert.priority == "high":
        alert.actions.append("SIMULATED: propose temporary block of source IP (NOT applied)")
        alert.actions.append("SIMULATED: escalate to tier-2 analyst")
    return alert


def _playbook_network_anomaly(alert: Alert) -> Alert:
    """D3 playbook #2 — triage anomalous network traffic (recon/DoS/web)."""
    alert.playbook = "network_anomaly_triage"
    alert.justification = (f"Anomalous flow on port {alert.dst_port} "
                           f"with attack probability {alert.attack_proba:.2f}.")
    alert.actions = [
        "SIMULATED: open triage ticket (severity=%s)" % alert.priority,
        "SIMULATED: capture related flows for 5 min window",
        "SIMULATED: request analyst confirmation before any containment",
    ]
    if alert.priority == "high":
        alert.actions.append("SIMULATED: propose rate-limit / fake block of offending host (NOT applied)")
        alert.actions.append("SIMULATED: escalate to tier-2 analyst")
    return alert


def route(alert: Alert) -> Alert:
    """Select a playbook from alert metadata (login-related vs network anomaly)."""
    if alert.service == "ssh" or alert.failed_logins >= 2 or alert.dst_port == 22:
        return _playbook_suspicious_login(alert)
    return _playbook_network_anomaly(alert)


def run(raw_test, proba, config, top_k: int | None = None) -> dict:
    """Turn detector outputs into prioritized, playbook-driven simulated responses.

    raw_test : DataFrame of untransformed test rows (service, dst_port, failed_logins)
    proba    : attack probability per row, aligned with raw_test
    """
    ensure_dirs()
    assert config["soar"]["simulate_only"], "SAFETY: SOAR must run in simulate_only mode"
    thr = config["soar"]["priority_thresholds"]

    rows = raw_test.reset_index(drop=True)
    order = proba.argsort()[::-1]            # highest-probability alerts first
    if top_k:
        order = order[:top_k]

    alerts, audit = [], []
    for aid, i in enumerate(order):
        p = float(proba[i])
        if p < thr["medium"]:
            continue                         # below alerting threshold -> no ticket
        alert = Alert(
            alert_id=aid,
            attack_proba=round(p, 4),
            priority=prioritize(p, thr),
            service=str(rows.loc[i, "service"]),
            dst_port=int(rows.loc[i, "dst_port"]),
            failed_logins=int(rows.loc[i, "failed_logins"]),
            playbook="",
            flow_id=str(rows.loc[i, "flow_id"]) if "flow_id" in rows else f"row-{int(i)}",
            flow_ts=(str(rows.loc[i, "ts"]) if "ts" in rows and pd.notna(rows.loc[i, "ts"])
                     else None),
        )
        alert = route(alert)
        alert.simulated_result = "ticket created; containment proposed but NOT applied (simulation)"
        alerts.append(alert)

        # D5 — one timestamped audit record per handled alert. Two clocks:
        # "ts" = when SOAR handled it; "flow_ts" = when the flow itself was observed.
        audit.append({
            "ts": dt.datetime.now().isoformat(timespec="seconds"),
            "flow_id": alert.flow_id,
            "flow_ts": alert.flow_ts,
            "event": (f"flow {alert.flow_id} observed {alert.flow_ts or 'n/a'} "
                      f"on port {alert.dst_port}/{alert.service}"),
            "prediction": {"attack_proba": alert.attack_proba, "priority": alert.priority},
            "justification": alert.justification,
            "playbook": alert.playbook,
            "actions": alert.actions,
            "human_decision": alert.human_decision,     # pending until an analyst acts
            "simulated_result": alert.simulated_result,
        })

    # Persist audit log (JSON Lines) + a summary.
    audit_path = LOGS_DIR / "soar_audit_log.jsonl"
    with open(audit_path, "w", encoding="utf-8") as fh:
        for rec in audit:
            fh.write(json.dumps(rec) + "\n")

    by_priority = {lv: sum(a.priority == lv for a in alerts) for lv in ("high", "medium", "low")}
    by_playbook = {}
    for a in alerts:
        by_playbook[a.playbook] = by_playbook.get(a.playbook, 0) + 1
    summary = {"total_alerts": len(alerts), "by_priority": by_priority,
               "by_playbook": by_playbook, "audit_log": str(audit_path),
               "simulate_only": True}
    (REPORTS_DIR / "module_d_soar_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")

    log.info("SOAR handled %d alerts | by priority: %s | playbooks: %s",
             summary["total_alerts"], by_priority, by_playbook)
    return {"alerts": [asdict(a) for a in alerts], "summary": summary, "audit": audit}


def main():
    from .common import load_config, set_seed
    from .module_b_data import prepare
    from .module_c_detection import train_supervised
    cfg = load_config()
    set_seed(cfg["seed"])
    ds = prepare(cfg)
    _, _, rf_proba = train_supervised(ds, cfg)
    run(ds.raw_test, rf_proba, cfg)


if __name__ == "__main__":
    main()
