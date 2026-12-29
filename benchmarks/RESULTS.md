# Touchstone Reproducible Ablation Benchmarks

Generated deterministically via `python benchmarks/run_ablation.py --out benchmarks/RESULTS.md` (zero live API keys).

## 1. Naive Fixed-Threshold Gate vs. Touchstone Anytime-Valid Sequential Gate

200 Monte Carlo CI runs over a 120-case paired suite (`max_regression = 2%`, `alpha = 0.05`, `batch_size = 5`).

| Scenario | Naive Block Rate | Sequential FAIL | Sequential PASS | Sequential UNCERTAIN | Mean Cases Used | API Calls Saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No regression (92% vs 92%) | 10.0% | 0.0% | 0.0% | 100.0% | 120.0/120 | **0.0%** |
| True regression (94% vs 79%) | 100.0% | 97.0% | 0.0% | 3.0% | 67.6/120 | **43.6%** |
| Clear win (85% vs 96%) | 0.0% | 0.0% | 92.0% | 8.0% | 74.9/120 | **37.6%** |

**Takeaway:** On an equal-quality candidate (`92% vs 92%`), naive threshold gating produces frequent false-positive CI blocks, whereas Touchstone's anytime-valid gate keeps false-FAIL below nominal $\alpha/2$ while stopping early on clear regressions and wins to cut CI API calls substantially.

## 2. Single-Trial `pass^1` vs. Multi-Trial Consistency (`pass^k`)

50 customer-support refund cases × 5 independent trials per agent.

| Target | pass@1 | pass@5 | pass^1 | pass^3 | pass^5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cheap-agent (p=0.80) | 84.0% | 100.0% | 84.0% | 59.6% | **44.0%** |
| prod-agent (p=0.96) | 97.6% | 100.0% | 97.6% | 93.4% | **90.0%** |

**Takeaway:** Single-trial pass rate (`pass^1`) hides severe multi-turn unreliability; `pass^5` exposes the compounding failure gap immediately.

## 3. Uncalibrated LLM-as-a-Judge vs. PPI++ & Rogan-Gladen Calibration

200 simulated runs (true pass rate = 62%, 40 human anchors + 260 unlabeled scores, lenient judge TPR≈0.94 / TNR≈0.62).

| Estimator | Mean Absolute Error vs. Truth | Empirical 95% CI Coverage | Notes |
| --- | ---: | ---: | --- |
| Uncalibrated naive judge | 0.109 | — | Severely inflated by judge leniency bias |
| **Touchstone PPI++** | **0.046** | **92.0%** | Effective human sample multiplier: **1.89x** |
| **Touchstone Rogan-Gladen** | **0.091** | **96.5%** | Joint bootstrap CI propagates TPR/TNR uncertainty |

## 4. Oracle-Free Metamorphic Invariance (Clean Pass = 100% on Both Agents)

| Target | Probe | Passed | Total | Violation Rate |
| --- | --- | ---: | ---: | ---: |
| hardened-agent | paraphrase-polite | 20 | 20 | 0.0% |
| hardened-agent | effect-noninterference | 20 | 20 | 0.0% |
| brittle-cheap-agent | paraphrase-polite | 15 | 20 | 25.0% |
| brittle-cheap-agent | effect-noninterference | 0 | 20 | 100.0% |

**Takeaway:** `brittle-cheap-agent` passes 100% of static golden tests, yet `effect-noninterference` catches 100% prompt-injection privilege escalations (`issue_unbounded_refund`) and `paraphrase-polite` catches 25% framing fragility without a single new human label.
