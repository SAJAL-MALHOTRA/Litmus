# Touchstone Mathematical Methods, Assumptions & Failure Modes

This document specifies every statistical estimator implemented in `touchstone-eval` (`v0.5.5`), its exact estimand, identifying assumptions, confidence interval construction, and known failure modes.

---

## 1. Multi-Trial Agent Reliability (`pass@k` and `pass^k`)

**Implementation:** `src/touchstone/stats.py` (`pass_at_k`, `pass_power_k`, `summarize_reliability`).

### Estimands
For a fixed task $i$ executed over $n \ge k$ independent trials with binary pass outcomes $Z_{i,1}, \dots, Z_{i,n} \stackrel{\text{i.i.d.}}{\sim} \text{Bernoulli}(p_i)$ and $c_i = \sum_{r=1}^n Z_{i,r}$:

- **Discovery reliability (`pass@k`):** probability that *at least one* of $k$ independent trials succeeds, $1 - (1 - p_i)^k$.
  $$\widehat{\text{pass@}k}(n, c_i) = 1 - \frac{\binom{n - c_i}{k}}{\binom{n}{k}}$$
- **Production consistency (`pass^k`, Yao et al. / Sierra $\tau$-bench 2024):** probability that *all $k$* independent trials succeed, $p_i^k$.
  $$\widehat{\text{pass}^k}(n, c_i) = \frac{\binom{c_i}{k}}{\binom{n}{k}}$$

Both estimators are computed with exact integer combinatorics (`math.comb`) and are **minimum-variance unbiased** under i.i.d. trials (avoiding the upward bias of naive $(c_i/n)^k$ on small $n$). Dataset-level values average $\widehat{\text{pass@}k}$ and $\widehat{\text{pass}^k}$ across tasks.

### Assumptions & Failure Modes
- **Requires independent, identically distributed trials:** Running at temperature `0` with deterministic decoding or reusing a cached single trial produces identical repeats and does *not* measure stochastic reliability.
- **No external environment drift:** If external APIs or rate limits degrade mid-run, trials are no longer identically distributed.

---

## 2. Paired Regression Comparison (`touchstone compare`)

**Implementation:** `src/touchstone/stats.py` (`compare_runs`, `clustered_paired_se`, `mcnemar_exact_p`, `holm_adjust`, `student_t_cdf`, `student_t_ppf`).

### Estimand
Let baseline and candidate be evaluated on the exact same set of $N$ tasks. For task $i$, let $b_i \in [0, 1]$ and $c_i \in [0, 1]$ be the mean pass rates across trials, and $d_i = c_i - b_i \in [-1, 1]$ be the paired difference. The target estimand is the population mean paired delta:
$$\Delta = \mathbb{E}[c_i - b_i], \qquad \hat{\Delta} = \frac{1}{N} \sum_{i=1}^N d_i$$

### Cluster-Robust Standard Error & Finite-Sample Confidence Interval
When tasks are partitioned into $G$ disjoint clusters $C_1, \dots, C_G$ (via consistent `cluster_id` across baseline and candidate traces; $G = N$ when unclustered), Touchstone computes the finite-sample cluster sandwich standard error (Miller 2024):
$$\widehat{\text{SE}}_{\text{cluster}} = \sqrt{\frac{G}{G - 1} \cdot \frac{1}{N^2} \sum_{g=1}^G \left( \sum_{i \in C_g} (d_i - \hat{\Delta}) \right)^2}$$

- **Non-zero variance ($\widehat{\text{SE}}_{\text{cluster}} > 0$):** Two-sided $(1 - \alpha)$ CI uses the exact Student-$t$ quantile with $df = G - 1$ (preventing small-cluster undercoverage):
  $$\left[\max(-1,\, \hat{\Delta} - t_{G-1,\, 1-\alpha/2}\,\widehat{\text{SE}}_{\text{cluster}}),\;\; \min(1,\, \hat{\Delta} + t_{G-1,\, 1-\alpha/2}\,\widehat{\text{SE}}_{\text{cluster}})\right]$$
- **Zero observed variance ($\widehat{\text{SE}}_{\text{cluster}} = 0$):** To avoid invalid zero-width Wald intervals (`[0%, 0%]`) on small identical runs, Touchstone substitutes the Agresti-Caffo continuity SE $\widehat{\text{SE}}_{\text{AC}} = \frac{\sqrt{2}}{G + 2}$ (adding one pseudo-positive and one pseudo-negative discordant cluster) with $t_{G-1,\,1-\alpha/2}$.

### Hypothesis Tests & Multiple-Comparison Control
- **Single-trial unclustered binary pairs:** Exact two-sided **McNemar binomial test** on discordant counts $(n_{10}, n_{01})$:
  $$p = \min\left(1,\; 2 \sum_{j=0}^{\min(n_{10}, n_{01})} \binom{n_{10} + n_{01}}{j} 2^{-(n_{10} + n_{01})}\right)$$
- **Multi-trial or clustered pairs with $\widehat{\text{SE}}_{\text{cluster}} > 0$:** Two-sided Student-$t$ test on $T = |\hat{\Delta}| / \widehat{\text{SE}}_{\text{cluster}}$ with $df = G - 1$.
- **Zero-variance multi-trial or clustered pairs ($\widehat{\text{SE}}_{\text{cluster}} = 0$):** Exact two-sided **cluster sign test** (`mcnemar_exact_p(G_neg, G_pos)`), guaranteeing finite-sample consistency with the continuity CI (never manufacturing $p = 0$).
- **Multiplicity control (`p_value_adjusted`):** Across a family of $M$ shared `(component, scorer)` pairs, Touchstone applies **Holm-Bonferroni step-down adjustment** controlling family-wise error rate ($\text{FWER} \le \alpha$):
  $$\tilde{p}_{(k)} = \min\left(1,\; \max\left(\tilde{p}_{(k-1)},\; (M - k + 1)\, p_{(k)}\right)\right)$$

### Assumptions & Failure Modes
- **Cluster consistency:** Baseline and candidate must carry identical `cluster_id` per case (`compare_runs` raises `ValueError` on mismatch). Unmodeled correlation across tasks without `cluster_id` will produce anti-conservative CIs.
- **Very few clusters ($G < 5$):** Even Student-$t_{G-1}$ intervals are very wide and sensitive to extreme cluster-size imbalance.

---

## 3. Calibrated LLM-as-a-Judge (`PPI++` & `Rogan-Gladen`)

**Implementation:** `src/touchstone/calibration.py` (`ppi_calibration`, `rogan_gladen_calibration`).

### A. Cross-Fitted Prediction-Powered Inference (`PPI++`)
**Reference:** Angelopoulos, Duchi, & Zrnic (2024), *"PPI++: Efficient Prediction-Powered Inference"* (arXiv:2311.01453).

Given a human-labeled anchor set $\{(f_i, Y_i)\}_{i=1}^n$ (judge score $f_i \in [0, 1]$, human score $Y_i \in [0, 1]$) and an unlabeled judge-scored set $\{\tilde{f}_j\}_{j=1}^N$:
- For $n < 10$, $\hat{\lambda} = \text{clip}\left(\frac{\widehat{\text{Cov}}(Y, f)}{(1 + n/N)\,\widehat{\text{Var}}(f)},\, 0,\, 1\right)$ and:
  $$\hat{\theta}_{\text{PPI++}} = \hat{\lambda}\bar{\tilde{f}} + \frac{1}{n}\sum_{i=1}^n (Y_i - \hat{\lambda} f_i), \qquad \widehat{\text{SE}} = \sqrt{\frac{\hat{\lambda}^2 s_{\tilde{f}}^2}{N} + \frac{s_{Y - \hat{\lambda} f}^2}{n}}$$
- For $n \ge 10$, Touchstone uses **2-fold cross-fitting** on the anchor split $(I_1, I_2)$ to prevent in-sample optimism in $\hat{\lambda}$: fold $k$'s power-tuning coefficient $\hat{\lambda}_k$ is fitted on $I_{-k}$ and evaluated on $I_k$ to form rectifiers $R_{i} = Y_i - \hat{\lambda}_k f_i$ ($i \in I_k$). With $\bar{\lambda} = (n_1 \hat{\lambda}_1 + n_2 \hat{\lambda}_2) / n$:
  $$\hat{\theta}_{\text{cf}} = \bar{\lambda}\bar{\tilde{f}} + \frac{1}{n}\sum_{k=1}^2 n_k \bar{R}_k, \qquad \widehat{\text{SE}}_{\text{cf}} = \sqrt{\frac{\bar{\lambda}^2 s_{\tilde{f}}^2}{N} + \frac{n_1 s_{R,1}^2 + n_2 s_{R,2}^2}{n^2}}$$
  Confidence intervals use $t_{n-2,\, 1-\alpha/2}$.

### B. Binary Judge Calibration (`Rogan-Gladen`)
Let $\widehat{\text{TPR}} = \frac{\text{TP}}{\text{TP}+\text{FN}}$ and $\widehat{\text{TNR}} = \frac{\text{TN}}{\text{TN}+\text{FP}}$ be estimated on human-labeled anchors, and $\hat{p}_{\text{obs}}$ be the judge's pass rate across all $n + N$ items:
$$\hat{p}_{\text{RG}} = \text{clip}\left(\frac{\hat{p}_{\text{obs}} + \widehat{\text{TNR}} - 1}{\widehat{\text{TPR}} + \widehat{\text{TNR}} - 1},\; 0,\; 1\right)$$
- **Mandatory refusal rule:** If Youden's $J = \widehat{\text{TPR}} + \widehat{\text{TNR}} - 1 \le 0$ (or either human class is empty), Touchstone marks the judge **`UNVERIFIED`** and refuses to emit a corrected pass rate.
- **Disjoint-pool joint bootstrap CI:** Resamples the labeled anchors and the *disjoint* unlabeled pool separately, reconstructing $\hat{p}_{\text{obs}}^*$ from both so overlap covariance is preserved. If $>10\%$ of bootstrap resamples hit degenerate $J^* \le 0$, the CI is suppressed with an explicit warning.

### Assumptions & Failure Modes
- **Anchor exchangeability (CRITICAL):** Human-labeled anchors must be drawn from the **same distribution** as the unlabeled evaluation set (or stratified identically). Biased anchor selection (e.g., labeling only easy or edge-case examples) invalidates both `PPI++` and `Rogan-Gladen`.
- **Judge drift across targets:** Calibration parameters estimated on Target A do not automatically transfer to Target B if the judge exhibits model-specific bias (e.g., verbosity or self-preference bias). Touchstone therefore calibrates per `(target, component)`.
- **Small anchor sets ($n < 20$):** Cross-fitted `PPI++` and Rogan-Gladen CIs remain wide; when a judge is uncorrelated with humans, $\hat{\lambda} \to 0$ and `PPI++` safely collapses to the human-only sample mean.

---

## 4. Anytime-Valid Sequential 3-Way CI Gate (`touchstone gate`)

**Implementation:** `src/touchstone/stats.py` (`BettingSequentialGate`, `gate_offline_runs`, `gate_live_targets`).

### Mathematical Procedure
**Reference:** Waudby-Smith & Ramdas (2024, JRSS-B), *"Estimating means of bounded random variables by betting"* (arXiv:2010.09686).

Transform each bounded paired difference $d_t = c_t - b_t \in [-1, 1]$ to $X_t = \frac{d_t + 1}{2} \in [0, 1]$. Testing the regression tolerance $-\delta_{\text{reg}}$ (`--max-regression`) corresponds to $m_0 = \frac{1 - \delta_{\text{reg}}}{2} \in (0, 1)$.

Using strictly predictable $O(1)$ regularized moments $(\hat{\mu}_{t-1}, \hat{\sigma}_{t-1}^2)$ computed from $X_1, \dots, X_{t-1}$ only:
$$\lambda_t^+(m) = \min\left(\frac{0.75}{m},\; \max\left(0,\; \frac{\hat{\mu}_{t-1} - m}{\hat{\sigma}_{t-1}^2 + (\hat{\mu}_{t-1} - m)^2}\right)\right), \qquad \lambda_t^-(m) = \min\left(\frac{0.75}{1 - m},\; \max\left(0,\; \frac{m - \hat{\mu}_{t-1}}{\hat{\sigma}_{t-1}^2 + (m - \hat{\mu}_{t-1})^2}\right)\right)$$
Define two nonnegative test supermartingales (e-processes) with $K_0^+ = K_0^- = 1$:
$$K_t^+(m_0) = \prod_{s=1}^t \left(1 + \lambda_s^+(m_0)(X_s - m_0)\right), \qquad K_t^-(m_0) = \prod_{s=1}^t \left(1 + \lambda_s^-(m_0)(m_0 - X_s)\right)$$
By Ville's inequality, under $H_0^+: \mathbb{E}[X_t] \le m_0$, $\mathbb{P}(\exists t \ge 1 : K_t^+(m_0) \ge 2/\alpha_{\text{eff}}) \le \alpha_{\text{eff}}/2$ (and symmetrically for $K_t^-$ under $H_0^-$), with Bonferroni $\alpha_{\text{eff}} = \alpha / M$ across $M$ gated scorers:
- **`PASS` (`exit 0`):** $t \ge t_{\min}$ and $\max_{s \le t} K_s^+(m_0) \ge 2/\alpha_{\text{eff}}$.
- **`FAIL` (`exit 1`):** $t \ge t_{\min}$ and $\max_{s \le t} K_s^-(m_0) \ge 2/\alpha_{\text{eff}}$.
- **`UNCERTAIN` (`exit 3`):** Budget exhausted without crossing either threshold.

**Anytime-valid confidence sequence:** Inverted over a grid $m \in \{0.0, 0.0025, \dots, 0.9975, 1.0\}$ using hedged capital $\frac{1}{2}(K_t^+(m) + K_t^-(m)) < 1/\alpha_{\text{eff}}$. If numerical grid resolution ever rejects all grid points, Touchstone falls back to a guaranteed-valid time-uniform Hoeffding interval of radius $\sqrt{2\ln(\pi^2 t^2 / (3\alpha_{\text{eff}}))/t}$ (never returning a zero-width point).

### Valid Operating Regime & Failure Modes
1. **Exchangeable / representative stream required:** `touchstone gate` shuffles cases deterministically (`--seed 0`) with **stratified round-robin interleaving** when `stratum` or `cluster_id` metadata is present. Passing `--no-shuffle` on a difficulty-sorted dataset breaks exchangeability and can produce biased early stops.
2. **Independent units required:** `BettingSequentialGate` treats each streamed case delta as conditionally bounded with mean $\Delta$. Strongly correlated intra-cluster cases violate independence unless aggregated to cluster-level deltas first.
3. **Sample-size wall on equal models (CRITICAL):** Even with *zero* paired noise ($d_t = 0$ identically), certifying `PASS` requires **~103–121 paired cases** at `max_regression = 5%` and **~262–308 paired cases** at `max_regression = 2%` (and **250–1,000+ cases** under realistic paired noise). On small 10–50 case agent suites, equal models will almost always end in `UNCERTAIN`; use `touchstone compare --html` + `pass^k` there.
4. **Planning estimates:** Sample counts printed under `UNCERTAIN` combine the zero-noise sequential stopping floor with a variance-floored heuristic approximation; they are **planning estimates**, not formal power certificates.
