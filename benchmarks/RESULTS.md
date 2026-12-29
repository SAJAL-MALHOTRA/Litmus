# Touchstone Simulation Validation (Controlled Synthetic Distributions)

> **Scope note:** These results validate Touchstone's statistical estimators under controlled synthetic distributions (zero live API keys). They are **simulation validation**, not an empirical benchmark on real production models. Regenerate via `python benchmarks/run_ablation.py --out benchmarks/RESULTS.md`.

## 1. Naive Fixed-Threshold Gate vs. Touchstone Anytime-Valid Sequential Gate

200 Monte Carlo CI runs over a 120-case paired suite (`max_regression = 2%`, `alpha = 0.05`, `batch_size = 5`).

| Scenario | Naive Block Rate | Sequential FAIL | Sequential PASS | Sequential UNCERTAIN | Mean Cases Used | API Calls Saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| No regression (92% vs 92%) | 10.0% | 0.0% | 0.0% | 100.0% | 120.0/120 | **0.0%** |
| True regression (94% vs 79%) | 100.0% | 97.0% | 0.0% | 3.0% | 67.6/120 | **43.6%** |
| Clear win (85% vs 96%) | 0.0% | 0.0% | 92.0% | 8.0% | 74.9/120 | **37.6%** |

**Honest operating-regime takeaway:** On equal models (`92% vs 92%`), Touchstone eliminates naive false-positive CI blocks (`0.0%` vs `10.0%`), and on large regressions (`94% vs 79%`) or clear wins (`85% vs 96%`) early stopping cuts API calls by ~38–44%. However, certifying statistical `PASS` on equal models at a tight `2%` tolerance requires **~260+ zero-noise (or 500–1,000+ noisy) paired cases**, so at `N = 120` equal models return `UNCERTAIN` (`exit 3`). For small `10–50` case agent suites, use `touchstone compare --html` + `pass^k` rather than expecting early `PASS` from `gate`.

## 2. Single-Trial `pass^1` vs. Multi-Trial Consistency (`pass^k`)

50 customer-support refund cases × 5 independent trials per agent.

| Target | pass@1 | pass@5 | pass^1 | pass^3 | pass^5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| cheap-agent (p=0.80) | 84.0% | 100.0% | 84.0% | 59.6% | **44.0%** |
| prod-agent (p=0.96) | 97.6% | 100.0% | 97.6% | 93.4% | **90.0%** |

**Takeaway:** Single-trial pass rate (`pass^1`) hides severe multi-turn unreliability; exact unbiased `pass^5` exposes the compounding failure gap immediately.

## 3. Uncalibrated LLM-as-a-Judge vs. Cross-Fitted PPI++ & Rogan-Gladen Calibration

200 simulated runs (true pass rate = 62%, 40 human anchors + 260 unlabeled scores, lenient judge TPR≈0.94 / TNR≈0.62).

| Estimator | Mean Absolute Error vs. Truth | Empirical 95% CI Coverage | Notes |
| --- | ---: | ---: | --- |
| Uncalibrated naive judge | 0.109 | — | Inflated by judge leniency bias |
| **Touchstone PPI++ (2-fold cross-fit)** | **0.046** | **93.5%** | Effective human sample multiplier: **1.85x** |
| **Touchstone Rogan-Gladen** | **0.091** | **92.5%** | Disjoint-pool joint bootstrap CI propagates TPR/TNR uncertainty |
