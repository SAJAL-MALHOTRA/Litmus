from __future__ import annotations

import math
import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import NormalDist

from touchstone.models import Score
from touchstone.stats import student_t_ppf

_STD_NORMAL = NormalDist(0.0, 1.0)


@dataclass(frozen=True)
class CalibrationMetrics:
    target: str
    samples: int
    mean_absolute_error: float
    mean_bias: float
    brier_score: float


@dataclass(frozen=True)
class PPICalibration:
    """Prediction-Powered Inference (PPI++) calibrated estimate for an LLM judge.

    Combines a small human-labeled anchor set {(f_i, Y_i)} with a larger set of
    unlabeled judge scores {f_tilde_j} to produce an unbiased, bias-corrected
    mean score and valid confidence interval even when the judge is biased.
    """

    target: str
    component: str
    n_labeled: int
    n_unlabeled: int
    naive_judge_mean: float
    human_anchor_mean: float
    lambda_hat: float
    ppi_estimate: float
    se: float
    ci_low: float
    ci_high: float
    effective_sample_multiplier: float | None


@dataclass(frozen=True)
class RoganGladenCalibration:
    """Rogan-Gladen bias-corrected pass rate for a binary LLM judge.

    Validates the judge against human labels via TPR (sensitivity) and TNR
    (specificity), refuses to certify judges with Youden's J = TPR + TNR - 1 <= 0,
    and propagates both anchor calibration uncertainty and eval sampling variance
    into a joint bootstrap confidence interval.
    """

    target: str
    component: str
    n_labeled: int
    n_total: int
    tp: int
    fp: int
    tn: int
    fn: int
    tpr: float | None
    tnr: float | None
    youden_j: float | None
    is_valid: bool
    observed_pass_rate: float
    corrected_pass_rate: float | None
    ci_low: float | None
    ci_high: float | None
    warning: str | None


def judge_calibration(scores: list[Score]) -> list[CalibrationMetrics]:
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for score in scores:
        if (
            score.scorer == "llm-judge"
            and score.value is not None
            and score.human_label is not None
        ):
            grouped[score.target].append((score.value, score.human_label))

    summaries: list[CalibrationMetrics] = []
    for target, pairs in sorted(grouped.items()):
        differences = [predicted - human for predicted, human in pairs]
        summaries.append(CalibrationMetrics(
            target=target,
            samples=len(pairs),
            mean_absolute_error=sum(abs(diff) for diff in differences) / len(pairs),
            mean_bias=sum(differences) / len(pairs),
            brier_score=sum(diff * diff for diff in differences) / len(pairs),
        ))
    return summaries


def _sample_var(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return sum((x - mean) ** 2 for x in values) / (n - 1)


def _sample_cov(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (n - 1)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def ppi_calibration(
    scores: list[Score],
    *,
    scorer: str = "llm-judge",
    alpha: float = 0.05,
) -> list[PPICalibration]:
    """Compute PPI++ bias-corrected judge estimates and confidence intervals."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    labeled: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    unlabeled: dict[tuple[str, str], list[float]] = defaultdict(list)

    for score in scores:
        if score.scorer != scorer or score.value is None:
            continue
        key = (score.target, score.component)
        if score.human_label is not None:
            labeled[key].append((float(score.value), float(score.human_label)))
        else:
            unlabeled[key].append(float(score.value))

    z = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    results: list[PPICalibration] = []

    for key in sorted(labeled):
        target, component = key
        pairs = labeled[key]
        u_vals = unlabeled.get(key, [])
        n = len(pairs)
        m = len(u_vals)
        f_lab = [p[0] for p in pairs]
        y_lab = [p[1] for p in pairs]
        all_f = f_lab + u_vals
        naive_mean = sum(all_f) / len(all_f)
        human_mean = sum(y_lab) / n

        if m == 0 or n < 2:
            # No unlabeled pool or too few anchors for power-tuning: exact human-only estimate.
            var_y = _sample_var(y_lab)
            se = math.sqrt(var_y / n) if n >= 2 else 0.0
            results.append(PPICalibration(
                target=target,
                component=component,
                n_labeled=n,
                n_unlabeled=m,
                naive_judge_mean=naive_mean,
                human_anchor_mean=human_mean,
                lambda_hat=0.0,
                ppi_estimate=_clip01(human_mean),
                se=se,
                ci_low=_clip01(human_mean - z * se),
                ci_high=_clip01(human_mean + z * se),
                effective_sample_multiplier=1.0 if n >= 2 else None,
            ))
            continue

        var_f_unlab = _sample_var(u_vals) if m >= 2 else _sample_var(f_lab)
        mean_unlab = sum(u_vals) / m

        # 2-fold cross-fitting for lambda_hat when n >= 10 prevents in-sample
        # optimism; exact within-fold rectifier variance + Student-t quantile
        # preserve nominal 95% CI coverage on small anchor sets.
        if n >= 10:
            mid = n // 2
            folds = [(pairs[:mid], pairs[mid:]), (pairs[mid:], pairs[:mid])]
            fold_lams: list[float] = []
            fold_sizes: list[int] = []
            fold_rect_means: list[float] = []
            fold_rect_vars: list[float] = []
            for eval_fold, fit_fold in folds:
                ff = [p[0] for p in fit_fold]
                fy = [p[1] for p in fit_fold]
                vf = _sample_var(ff)
                denom = (1.0 + n / m) * vf
                lam_k = _clip01(_sample_cov(fy, ff) / denom) if denom > 1e-12 else 0.0
                r_k = [y_val - lam_k * f_val for f_val, y_val in eval_fold]
                fold_lams.append(lam_k)
                fold_sizes.append(len(eval_fold))
                fold_rect_means.append(sum(r_k) / len(r_k))
                fold_rect_vars.append(_sample_var(r_k))
            lam = sum(nk * lk for nk, lk in zip(fold_sizes, fold_lams)) / n
            theta_raw = lam * mean_unlab + sum(
                nk * rm for nk, rm in zip(fold_sizes, fold_rect_means)
            ) / n
            # Exact cross-fitted variance: (lam^2 * Var(f_unlab))/m + sum(n_k * Var(R_k))/n^2
            var_rect_term = sum(
                nk * rv for nk, rv in zip(fold_sizes, fold_rect_vars)
            ) / (n * n)
            se = math.sqrt((lam * lam * var_f_unlab) / m + var_rect_term)
            crit = student_t_ppf(1.0 - alpha / 2.0, max(2, n - 2))
        else:
            var_f_lab = _sample_var(f_lab)
            cov_yf = _sample_cov(y_lab, f_lab)
            denom = (1.0 + n / m) * var_f_lab
            lam = _clip01(cov_yf / denom) if denom > 1e-12 else 0.0
            rectifiers = [y - lam * f for f, y in pairs]
            theta_raw = lam * mean_unlab + sum(rectifiers) / n
            var_rect = _sample_var(rectifiers)
            se = math.sqrt((lam * lam * var_f_unlab) / m + var_rect / n)
            crit = z

        var_y = _sample_var(y_lab)
        if se > 1e-12 and var_y > 1e-12:
            eff_mult: float | None = (var_y / n) / (se * se)
        else:
            eff_mult = None

        results.append(PPICalibration(
            target=target,
            component=component,
            n_labeled=n,
            n_unlabeled=m,
            naive_judge_mean=naive_mean,
            human_anchor_mean=human_mean,
            lambda_hat=lam,
            ppi_estimate=_clip01(theta_raw),
            se=se,
            ci_low=_clip01(theta_raw - crit * se),
            ci_high=_clip01(theta_raw + crit * se),
            effective_sample_multiplier=eff_mult,
        ))

    return results


def _rogan_gladen_point(
    p_obs: float, tp: int, fp: int, tn: int, fn: int
) -> tuple[float | None, float | None, float | None, float | None]:
    pos = tp + fn
    neg = tn + fp
    if pos == 0 or neg == 0:
        return None, None, None, None
    tpr = tp / pos
    tnr = tn / neg
    j = tpr + tnr - 1.0
    if j <= 0.0:
        return tpr, tnr, j, None
    corrected = _clip01((p_obs + tnr - 1.0) / j)
    return tpr, tnr, j, corrected


def rogan_gladen_calibration(
    scores: list[Score],
    *,
    scorer: str = "llm-judge",
    alpha: float = 0.05,
    bootstrap_samples: int = 1000,
    seed: int = 0,
) -> list[RoganGladenCalibration]:
    """Compute Rogan-Gladen bias-corrected binary pass rates with joint bootstrap CIs."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    labeled: dict[tuple[str, str], list[tuple[bool, bool]]] = defaultdict(list)
    unlabeled_passed: dict[tuple[str, str], list[bool]] = defaultdict(list)

    for score in scores:
        if score.scorer != scorer:
            continue
        key = (score.target, score.component)
        if score.human_label is not None:
            threshold = score.threshold if score.threshold is not None else 0.5
            human_pass = score.human_label >= threshold
            labeled[key].append((bool(score.passed), human_pass))
        else:
            unlabeled_passed[key].append(bool(score.passed))

    rng = random.Random(seed)
    results: list[RoganGladenCalibration] = []

    for key in sorted(labeled):
        target, component = key
        pairs = labeled[key]
        u_obs = unlabeled_passed.get(key, [])
        n_labeled = len(pairs)
        n_unlabeled = len(u_obs)
        n_total = n_labeled + n_unlabeled
        p_obs = (sum(jp for jp, _ in pairs) + sum(u_obs)) / n_total if n_total else 0.0

        tp = sum(1 for j_pass, h_pass in pairs if j_pass and h_pass)
        fp = sum(1 for j_pass, h_pass in pairs if j_pass and not h_pass)
        tn = sum(1 for j_pass, h_pass in pairs if not j_pass and not h_pass)
        fn = sum(1 for j_pass, h_pass in pairs if not j_pass and h_pass)

        tpr, tnr, youden_j, corrected = _rogan_gladen_point(p_obs, tp, fp, tn, fn)

        warning: str | None = None
        if tp + fn == 0 or tn + fp == 0:
            warning = (
                "human anchor set lacks both positive and negative examples; "
                "cannot estimate TPR and TNR"
            )
            is_valid = False
        elif youden_j is not None and youden_j <= 0.0:
            warning = (
                f"judge fails calibration (TPR + TNR = {youden_j + 1.0:.3f} <= 1.0); "
                "refusing to certify bias-corrected pass rate"
            )
            is_valid = False
        else:
            is_valid = True

        ci_low: float | None = None
        ci_high: float | None = None
        if is_valid and bootstrap_samples > 0 and n_labeled >= 2 and n_total >= 1:
            boot_estimates: list[float] = []
            for _ in range(bootstrap_samples):
                # Resample disjoint labeled and unlabeled pools jointly so
                # overlap covariance in p_obs is preserved accurately.
                b_pairs = [pairs[rng.randrange(n_labeled)] for _ in range(n_labeled)]
                b_u_obs = (
                    [u_obs[rng.randrange(n_unlabeled)] for _ in range(n_unlabeled)]
                    if n_unlabeled
                    else []
                )
                b_p_obs = (sum(jp for jp, _ in b_pairs) + sum(b_u_obs)) / n_total
                b_tp = sum(1 for jp, hp in b_pairs if jp and hp)
                b_fp = sum(1 for jp, hp in b_pairs if jp and not hp)
                b_tn = sum(1 for jp, hp in b_pairs if not jp and not hp)
                b_fn = sum(1 for jp, hp in b_pairs if not jp and hp)
                _, _, _, b_corr = _rogan_gladen_point(
                    b_p_obs, b_tp, b_fp, b_tn, b_fn
                )
                if b_corr is not None:
                    boot_estimates.append(b_corr)
            # Only report bootstrap CI if >= 90% of resamples stayed calibrated;
            # otherwise the anchor set is too small/noisy to bound the ratio.
            if len(boot_estimates) >= int(0.9 * bootstrap_samples):
                boot_estimates.sort()
                lo_idx = max(0, int(math.floor((alpha / 2.0) * len(boot_estimates))))
                hi_idx = min(
                    len(boot_estimates) - 1,
                    int(math.ceil((1.0 - alpha / 2.0) * len(boot_estimates))) - 1,
                )
                ci_low = boot_estimates[lo_idx]
                ci_high = boot_estimates[hi_idx]
            else:
                warning = (
                    "bootstrap judge calibration unstable (too many degenerate resamples); "
                    "add more human anchors"
                )

        results.append(RoganGladenCalibration(
            target=target,
            component=component,
            n_labeled=n_labeled,
            n_total=n_total,
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
            tpr=tpr,
            tnr=tnr,
            youden_j=youden_j,
            is_valid=is_valid,
            observed_pass_rate=p_obs,
            corrected_pass_rate=corrected,
            ci_low=ci_low,
            ci_high=ci_high,
            warning=warning,
        ))

    return results
