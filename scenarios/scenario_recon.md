# Scenario 1 — Authorized reconnaissance (Annexe B)

- **ID:** A1-recon
- **Owner:** Red Team (Mohammed Ayyadi, Soufian Lahfia)
- **Status:** authorized — isolated lab only

## Hypothesis
A host performing port/host discovery produces many short, SYN-heavy flows spread
across a wide destination-port range, distinguishable from normal traffic.

## Context (authorized perimeter)
- Simulated inside the lab by `datagen._recon`; no real scan is executed.
- Equivalent real activity would be `nmap` against a lab VM only (section 10).
- No third-party network, no EMSI infrastructure, no real host (section 3).

## Expected events
- High `conn_count` / `srv_count` (many contacts per window).
- `syn_ratio` near 0.85; very short `duration`; small byte/packet counts.
- `dst_port` spread across a large range (1–10000).

## Observed evidence
- Flows labelled `attack_cat = recon` in `data/raw/lab_flows.csv`.
- Detected by Module C (see `outputs/reports/module_c_results.json`).
- Module A assistant recognises the class with high confidence (recon ranked by
  severity 0.4 -> lower priority than DoS/brute force).

## Limits
- Synthetic profile, not a capture of a real scanner; timing/jitter simplified.
- A stealthy slow-scan spread over hours is not modelled here.
