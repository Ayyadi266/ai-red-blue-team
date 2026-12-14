# Scenario 4 — HTTP tests on local vulnerable app (Annexe B)

- **ID:** A1-web_attack
- **Owner:** Red Team (Mohammed Ayyadi, Soufian Lahfia)
- **Status:** authorized — isolated lab only

## Hypothesis
Injection-style HTTP requests against a deliberately vulnerable local app produce
flows with larger-than-normal request payloads on HTTP ports.

## Context (authorized perimeter)
- Simulated by `datagen._web_attack`. A real equivalent would target only a local,
  deliberately vulnerable app (e.g. a lab container), never a real site (section 3).

## Expected events
- `service = http`, `dst_port` 80/8080/443, `proto = tcp`.
- Elevated `src_bytes` (long payloads); occasional `failed_logins`.

## Observed evidence
- Flows labelled `attack_cat = web_attack`.
- Module A ranks it #3 (severity 0.7).
- These are the hardest to catch after the "stealth" blending, which is reflected
  in the before/after adversarial results (Module E).

## Limits
- Payload content is not modelled (flow-level features only); a real WAF/L7 view
  would add request bodies, which are out of scope here.
