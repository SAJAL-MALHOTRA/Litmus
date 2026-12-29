# Reproducible Release-Decision Demonstration

Generated deterministically via `python examples/demo_release_decision.py --out examples/DEMO_REPORT.md`.

**Scenario:** A team evaluates downgrading a customer-support agent from `prod-frontier` (420 ms, 980 tok/case) to `candidate-cheap` (165 ms, 410 tok/case — **2.5× faster, 58% fewer tokens**) across 12 policy domains (clusters) and 2 metrics (`policy-compliance` and `tool-selection`).

---

## Part A: Small 15-Case Pilot (3 Clusters) — Why Statistical Uncertainty Prevents Premature Decisions

On only 15 cases (3 clusters), `policy-compliance` drops `-13.3%` (`93.3% -> 80.0%`). A naive point-threshold rule immediately blocks or misinterprets the delta, whereas Touchstone's **clustered Student-$t$ CI**, **Holm-Bonferroni adjusted p-value**, and **3-way sequential gate (`UNCERTAIN`, exit `3`)** show the pilot is underpowered to separate signal from cluster variance:

# Touchstone paired comparison

- Baseline target: `prod-frontier`
- Candidate target: `candidate-cheap`
- Multiple-comparison correction: Holm-Bonferroni across 2 shared (component, scorer) metric(s)

## Paired metric deltas

| Component | Scorer | Cases | Clusters | Baseline | Candidate | Delta | 95% CI | p-value | Holm p-adj | MDE@80% | pass^k |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| agent | policy-compliance | 15 | 3 | 93.3% | 80.0% | -13.3% | [-42.0%, +15.4%] | 0.1835 | 0.3670 | 34.3% | - |
| agent | tool-selection | 15 | 3 | 93.3% | 93.3% | +0.0% | [-100.0%, +100.0%] | 1.0000 | 1.0000 | 100.0% | - |

## Paired case flips

| Component | Scorer | Both pass | Pass -> Fail | Fail -> Pass | Both fail | Regressed cases | Improved cases |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| agent | policy-compliance | 12 | 2 | 0 | 1 | case-003, case-011 | - |
| agent | tool-selection | 14 | 0 | 0 | 1 | - | - |

## Operational deltas (latency and tokens)

| Component | Scorer | Baseline latency (ms) | Candidate latency (ms) | Baseline tokens | Candidate tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| agent | policy-compliance | 420.0 | 165.0 | 980.0 | 410.0 |
| agent | tool-selection | 420.0 | 165.0 | 980.0 | 410.0 |

# Touchstone sequential release gate: UNCERTAIN

- Baseline: `prod-frontier`
- Candidate: `candidate-cheap`
- Overall verdict: **UNCERTAIN**
- Case sampling: `stratified_shuffled` (seed: `0`)

## Anytime-valid metric gates

| Component | Scorer | Verdict | Cases | Saved | Mean delta | Tolerance | Anytime CS | e_pass | e_fail | Threshold |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| agent | policy-compliance | **UNCERTAIN** | 15/15 | 0.0% | -13.3% | -2.0% | [-58.0%, +29.0%] | 1.00 | 1.37 | 80.0 |
| agent | tool-selection | **UNCERTAIN** | 15/15 | 0.0% | +0.0% | -2.0% | [-34.0%, +34.0%] | 1.05 | 1.00 | 80.0 |

## Sample-size planning estimates (UNCERTAIN metrics)

> **Note:** Heuristic planning estimates (combining the zero-noise sequential stopping floor with a variance-adjusted approximation), not a formal power certificate.

- `agent/policy-compliance`: budget exhausted at 15 cases (anytime CS `[-58.0%, +29.0%]`); plan for at least ~308 paired cases (planning estimate).
- `agent/tool-selection`: budget exhausted at 15 cases (anytime CS `[-34.0%, +34.0%]`); plan for at least ~3701 paired cases (planning estimate).

## Observed case regressions

- `agent/policy-compliance`: case-003, case-011

---

## Part B: Full 60-Case Clustered Suite (12 Clusters) — Confirmed Regression, Early Stop, Deployment Blocked

Expanding to 60 paired cases across 12 clusters resolves the uncertainty cleanly:
- `policy-compliance` drops **`95.0% -> 73.3%` (`-21.7%`)** with Holm-adjusted `p < 0.01` and a clustered 95% CI strictly below zero.
- `tool-selection` (`96.7% -> 95.0%`, `-1.7%`) is **not** a statistically significant regression (Holm `p = 0.34`, 95% CI crosses zero), avoiding false root-cause chasing.
- Touchstone's stratified sequential gate certifies **`FAIL` (`exit 1`)** early on `policy-compliance`, blocking deployment while saving evaluation calls.

# Touchstone paired comparison

- Baseline target: `prod-frontier`
- Candidate target: `candidate-cheap`
- Multiple-comparison correction: Holm-Bonferroni across 2 shared (component, scorer) metric(s)

## Paired metric deltas

| Component | Scorer | Cases | Clusters | Baseline | Candidate | Delta | 95% CI | p-value | Holm p-adj | MDE@80% | pass^k |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |
| agent | policy-compliance | 60 | 12 | 95.0% | 73.3% | -21.7% | [-30.2%, -13.2%] | 0.0002 | 0.0003 | 11.7% | - |
| agent | tool-selection | 60 | 12 | 96.7% | 95.0% | -1.7% | [-5.3%, +2.0%] | 0.3388 | 0.3388 | 5.1% | - |

## Paired case flips

| Component | Scorer | Both pass | Pass -> Fail | Fail -> Pass | Both fail | Regressed cases | Improved cases |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| agent | policy-compliance | 44 | 13 | 0 | 3 | case-003, case-011, case-016, case-017, case-021, case-022, case-026, case-031, case-036, case-037 (+3 more) | - |
| agent | tool-selection | 57 | 1 | 0 | 2 | case-033 | - |

## Operational deltas (latency and tokens)

| Component | Scorer | Baseline latency (ms) | Candidate latency (ms) | Baseline tokens | Candidate tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| agent | policy-compliance | 420.0 | 165.0 | 980.0 | 410.0 |
| agent | tool-selection | 420.0 | 165.0 | 980.0 | 410.0 |

# Touchstone sequential release gate: FAIL

- Baseline: `prod-frontier`
- Candidate: `candidate-cheap`
- Overall verdict: **FAIL**
- Case sampling: `stratified_shuffled` (seed: `0`)

## Anytime-valid metric gates

| Component | Scorer | Verdict | Cases | Saved | Mean delta | Tolerance | Anytime CS | e_pass | e_fail | Threshold |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| agent | policy-compliance | **FAIL** | 50/60 | 16.7% | -22.0% | -2.0% | [-44.0%, -3.0%] | 1.00 | 114.69 | 80.0 |
| agent | tool-selection | **UNCERTAIN** | 60/60 | 0.0% | -1.7% | -2.0% | [-13.0%, +9.0%] | 1.13 | 1.00 | 80.0 |

## Sample-size planning estimates (UNCERTAIN metrics)

> **Note:** Heuristic planning estimates (combining the zero-noise sequential stopping floor with a variance-adjusted approximation), not a formal power certificate.

- `agent/tool-selection`: budget exhausted at 60 cases (anytime CS `[-13.0%, +9.0%]`); plan for at least ~596 paired cases (planning estimate).

## Observed case regressions

- `agent/policy-compliance`: case-056, case-021, case-036, case-026, case-016, case-011, case-046, case-003, case-041, case-031, case-017
- `agent/tool-selection`: case-033
