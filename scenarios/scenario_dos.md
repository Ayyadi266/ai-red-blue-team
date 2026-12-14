# Scenario 3 — Anomalous pre-recorded traffic burst (Annexe B)

- **ID:** A1-dos
- **Owner:** Red Team (Mohammed Ayyadi, Soufian Lahfia)
- **Status:** authorized — isolated lab, pre-recorded trace only
- **A1 list item:** « trafic anormal préenregistré ». The label `dos` is an internal
  short name for this item only: no live denial-of-service is run, no load is
  generated, and the scenario is not outside the authorized list.

## Hypothesis
A volumetric burst toward a web port produces flows with very high packet/byte
volume and SYN ratio, clearly anomalous versus baseline web traffic.

## Context (authorized perimeter)
- Simulated by `datagen._dos`. Per section 3, load tests are kept short and a
  **pre-recorded trace** is preferred over generating real load. No real flood is
  produced; no availability of any real service is affected.

## Expected events
- Very high `src_pkts` and `src_bytes`; `syn_ratio` ~0.95.
- `dst_port` 80/443; elevated `conn_count` / `srv_count`.

## Observed evidence
- Flows labelled `attack_cat = dos`.
- Highest Module A priority (#1, severity 1.0).
- Routed by SOAR to **network_anomaly_triage**; containment only proposed, never
  applied (simulation).

## Limits
- Single-source burst only; amplification/reflection not modelled.
- Volumes are illustrative, not calibrated to a specific attack tool.
