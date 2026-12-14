# Scenario 2 — Simulated failed SSH logins (Annexe B)

- **ID:** A1-bruteforce
- **Owner:** Red Team (Mohammed Ayyadi, Soufian Lahfia)
- **Status:** authorized — isolated lab only

## Hypothesis
A dictionary-style login attempt against SSH produces repeated short auth flows on
port 22 with a high count of failed logins, separable from legitimate SSH use.

## Context (authorized perimeter)
- Simulated by `datagen._bruteforce`; no real credential testing is performed.
- Equivalent real activity would target a lab VM's SSH only, with throwaway
  accounts and bounded attempt counts (section 3 — no real accounts).

## Expected events
- `service = ssh`, `dst_port = 22`, `proto = tcp`.
- `failed_logins` elevated (typically >= 2, often ~10).
- Moderate `conn_count` to the same host; short `duration`.

## Observed evidence
- Flows labelled `attack_cat = bruteforce`.
- Routed by the SOAR module (Module D) to the **suspicious_login_investigation**
  playbook (`outputs/logs/soar_audit_log.jsonl`).
- Module A ranks brute force #2 by priority (severity 0.8).

## Limits
- Does not model a successful login or lateral movement (out of scope, section 3).
- Distributed / low-and-slow brute force is not represented.
