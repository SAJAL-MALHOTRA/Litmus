from __future__ import annotations

import dataclasses
import math
import random
from collections import defaultdict
from dataclasses import dataclass
from statistics import NormalDist
from typing import Literal, Sequence

from touchstone.models import Case, Score, Trace
from touchstone.runner import _ordered_scorers, _run_one
from touchstone.scorers import Scorer
from touchstone.targets import Target

_STD_NORMAL = NormalDist(0.0, 1.0)

GateVerdict = Literal["PASS", "FAIL", "UNCERTAIN"]


# ---------------------------------------------------------------------------
# 1. Exact Unbiased Agent Reliability Estimators: pass@k and pass^k
# ---------------------------------------------------------------------------


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k: P(at least 1 of k trials passes).

    Uses exact integer combinatorics: 1 - C(n - c, k) / C(n, k).
    """
    if n < 1 or k < 1 or k > n or c < 0 or c > n:
        raise ValueError(f"invalid pass@k arguments: n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def pass_power_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass^k (Sierra tau-bench): P(all k trials pass).

    Uses exact integer combinatorics: C(c, k) / C(n, k), avoiding the upward
    bias of naive (c / n) ** k on small trial counts.
    """
    if n < 1 or k < 1 or k > n or c < 0 or c > n:
        raise ValueError(f"invalid pass^k arguments: n={n}, c={c}, k={k}")
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)


@dataclass(frozen=True)
class ReliabilitySummary:
    target: str
    component: str
    scorer: str
    cases: int
    min_trials: int
    max_trials: int
    pass_at_k: dict[int, float]
    pass_power_k: dict[int, float]


def summarize_reliability(
    scores: Sequence[Score],
    ks: Sequence[int] | None = None,
) -> list[ReliabilitySummary]:
    """Summarize multi-trial pass@k and pass^k per (target, component, scorer)."""
    grouped: dict[tuple[str, str, str], dict[str, list[bool]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for score in scores:
        grouped[(score.target, score.component, score.scorer)][score.case_id].append(
            bool(score.passed)
        )

    summaries: list[ReliabilitySummary] = []
    for (target, component, scorer), by_case in sorted(grouped.items()):
        trial_counts = [len(results) for results in by_case.values()]
        min_n = min(trial_counts)
        max_n = max(trial_counts)
        if max_n < 2:
            continue
        chosen_ks = (
            [k for k in sorted(set(ks)) if 1 <= k <= min_n]
            if ks is not None
            else sorted({1, min_n, *(k for k in (2, 3, 5, 8) if k <= min_n)})
        )
        at_k: dict[int, float] = {}
        pow_k: dict[int, float] = {}
        for k in chosen_ks:
            at_k[k] = sum(
                pass_at_k(len(res), sum(res), k) for res in by_case.values()
            ) / len(by_case)
            pow_k[k] = sum(
                pass_power_k(len(res), sum(res), k) for res in by_case.values()
            ) / len(by_case)
        summaries.append(ReliabilitySummary(
            target=target,
            component=component,
            scorer=scorer,
            cases=len(by_case),
            min_trials=min_n,
            max_trials=max_n,
            pass_at_k=at_k,
            pass_power_k=pow_k,
        ))
    return summaries


# ---------------------------------------------------------------------------
# 2. Paired Regression Comparison (Clustered SEs, Exact McNemar, Power / MDE)
# ---------------------------------------------------------------------------


def mcnemar_exact_p(baseline_only: int, candidate_only: int) -> float:
    """Exact two-sided McNemar p-value from discordant paired counts."""
    n = baseline_only + candidate_only
    if n == 0:
        return 1.0
    k = min(baseline_only, candidate_only)
    if n <= 1000:
        tail = sum(math.comb(n, i) for i in range(k + 1)) * math.ldexp(1.0, -n)
    else:
        # Log-space binomial sum for very large discordant counts.
        log2_half = -n * math.log(2.0)
        log_terms = [
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log2_half
            for i in range(k + 1)
        ]
        max_lt = max(log_terms)
        tail = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
    return min(1.0, 2.0 * tail)


def clustered_paired_se(
    case_deltas: dict[str, float],
    cluster_map: dict[str, str] | None = None,
) -> tuple[float, float, int]:
    """Compute paired mean delta and cluster-robust standard error (Miller 2024).

    When cluster_map is None or every case is its own cluster, this reduces
    identically to the classical paired standard error s_d / sqrt(N).
    Returns (mean_delta, se, n_clusters).
    """
    n = len(case_deltas)
    if n == 0:
        raise ValueError("case_deltas must be non-empty")
    mean_d = sum(case_deltas.values()) / n
    clusters: dict[str, list[float]] = defaultdict(list)
    for case_id, delta in case_deltas.items():
        cid = cluster_map.get(case_id, case_id) if cluster_map else case_id
        clusters[cid].append(delta)
    g = len(clusters)
    if g < 2:
        return mean_d, 0.0, g
    ss = sum(
        (sum(d - mean_d for d in members)) ** 2
        for members in clusters.values()
    )
    variance = (g / (g - 1)) * ss / (n * n)
    return mean_d, math.sqrt(max(0.0, variance)), g


def required_sample_size(
    paired_sd: float,
    effect_size: float,
    *,
    alpha: float = 0.05,
    power: float = 0.80,
) -> int | None:
    """Minimum paired cases needed for two-sided alpha and target power."""
    margin = abs(effect_size)
    if margin <= 1e-12 or paired_sd <= 1e-12:
        return None
    z_alpha = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    z_beta = _STD_NORMAL.inv_cdf(power)
    return max(2, int(math.ceil(((z_alpha + z_beta) * paired_sd / margin) ** 2)))


def _student_t_pdf(x: float, df: int) -> float:
    log_c = (
        math.lgamma((df + 1) / 2.0)
        - math.lgamma(df / 2.0)
        - 0.5 * math.log(df * math.pi)
    )
    return math.exp(log_c - ((df + 1) / 2.0) * math.log1p((x * x) / df))


def student_t_cdf(x: float, df: int) -> float:
    """Exact Student-t CDF in pure stdlib Python (composite Simpson integration)."""
    if df < 1:
        raise ValueError("df must be at least 1")
    if df >= 500:
        return _STD_NORMAL.cdf(x)
    if x == 0.0:
        return 0.5
    if x < 0.0:
        return 1.0 - student_t_cdf(-x, df)
    if df == 1:
        return 0.5 + math.atan(x) / math.pi
    if df == 2:
        return 0.5 + x / (2.0 * math.sqrt(2.0 + x * x))
    # Transform integral on [0, x] with 200-panel Simpson rule (exact to <1e-9).
    n_panels = 200
    h = x / n_panels
    total = _student_t_pdf(0.0, df) + _student_t_pdf(x, df)
    for i in range(1, n_panels):
        weight = 4.0 if i % 2 == 1 else 2.0
        total += weight * _student_t_pdf(i * h, df)
    return min(1.0, 0.5 + total * h / 3.0)


def student_t_ppf(p: float, df: int) -> float:
    """Exact Student-t inverse CDF via bisection on student_t_cdf."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    if df >= 500:
        return _STD_NORMAL.inv_cdf(p)
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -student_t_ppf(1.0 - p, df)
    lo = 0.0
    hi = max(2.0, _STD_NORMAL.inv_cdf(p) * 2.0)
    while student_t_cdf(hi, df) < p:
        hi *= 2.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _zero_variance_se(n_clusters: int) -> float:
    """Agresti-Caffo continuity-corrected SE when all observed paired deltas are identical.

    Prevents invalid 0-width Wald CIs ([+0.0%, +0.0%]) and 0% MDE on small
    unfluctuating samples by adding one pseudo-positive and one pseudo-negative
    discordant cluster (SE = sqrt(2) / (G + 2)).
    """
    return math.sqrt(2.0) / (max(1, n_clusters) + 2.0)


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values controlling FWER across a family."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda pair: pair[1])
    adjusted = [1.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        scaled = min(1.0, (m - rank) * p_val)
        running_max = max(running_max, scaled)
        adjusted[orig_idx] = running_max
    return adjusted


@dataclass(frozen=True)
class PairedComparison:
    baseline_target: str
    candidate_target: str
    component: str
    scorer: str
    n_cases: int
    n_clusters: int
    baseline_trials: int
    candidate_trials: int
    baseline_rate: float
    candidate_rate: float
    delta: float
    se_paired: float
    ci_low: float
    ci_high: float
    p_value: float
    mde_80: float
    both_pass: int
    baseline_only_pass: int
    candidate_only_pass: int
    both_fail: int
    regressed_cases: tuple[str, ...]
    improved_cases: tuple[str, ...]
    p_value_adjusted: float = 1.0
    comparison_family_size: int = 1
    baseline_pass_power_k: float | None = None
    candidate_pass_power_k: float | None = None
    reliability_k: int | None = None
    baseline_mean_ms: float | None = None
    candidate_mean_ms: float | None = None
    baseline_mean_tokens: float | None = None
    candidate_mean_tokens: float | None = None


def _select_target(scores: Sequence[Score], requested: str | None, label: str) -> str:
    available = sorted({s.target for s in scores})
    if not available:
        raise ValueError(f"{label} contains no scores")
    if requested is not None:
        if requested not in available:
            raise ValueError(
                f"{label} target {requested!r} not found; available: {', '.join(available)}"
            )
        return requested
    if len(available) != 1:
        raise ValueError(
            f"{label} contains multiple targets ({', '.join(available)}); "
            f"specify --{label}-target"
        )
    return available[0]


def _extract_trace_stats(
    traces: Sequence[Trace], target: str, case_ids: set[str]
) -> tuple[float | None, float | None, dict[str, str]]:
    durations: list[float] = []
    tokens: list[int] = []
    clusters: dict[str, str] = {}
    for trace in traces:
        if trace.target != target or trace.case_id not in case_ids:
            continue
        durations.append(trace.duration_ms)
        if trace.total_tokens is not None:
            tokens.append(trace.total_tokens)
        if trace.cluster_id:
            clusters[trace.case_id] = trace.cluster_id
    mean_ms = sum(durations) / len(durations) if durations else None
    mean_tok = sum(tokens) / len(tokens) if tokens else None
    return mean_ms, mean_tok, clusters


def compare_runs(
    baseline_traces: Sequence[Trace],
    baseline_scores: Sequence[Score],
    candidate_traces: Sequence[Trace],
    candidate_scores: Sequence[Score],
    *,
    baseline_target: str | None = None,
    candidate_target: str | None = None,
    alpha: float = 0.05,
    cluster_map: dict[str, str] | None = None,
) -> list[PairedComparison]:
    """Compare baseline and candidate runs on identical paired cases."""
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")

    base_t = _select_target(baseline_scores, baseline_target, "baseline")
    cand_t = _select_target(candidate_scores, candidate_target, "candidate")

    base_grouped: dict[tuple[str, str], dict[str, list[Score]]] = defaultdict(
        lambda: defaultdict(list)
    )
    cand_grouped: dict[tuple[str, str], dict[str, list[Score]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for s in baseline_scores:
        if s.target == base_t:
            base_grouped[(s.component, s.scorer)][s.case_id].append(s)
    for s in candidate_scores:
        if s.target == cand_t:
            cand_grouped[(s.component, s.scorer)][s.case_id].append(s)

    shared_metrics = sorted(set(base_grouped) & set(cand_grouped))
    if not shared_metrics:
        raise ValueError(
            f"no shared (component, scorer) pairs between {base_t!r} and {cand_t!r}"
        )

    z_crit = _STD_NORMAL.inv_cdf(1.0 - alpha / 2.0)
    z_power = _STD_NORMAL.inv_cdf(0.80)
    comparisons: list[PairedComparison] = []

    for component, scorer in shared_metrics:
        b_cases = base_grouped[(component, scorer)]
        c_cases = cand_grouped[(component, scorer)]
        shared_ids = sorted(set(b_cases) & set(c_cases))
        if not shared_ids:
            continue

        base_ms, base_tok, base_clusters = _extract_trace_stats(
            baseline_traces, base_t, set(shared_ids)
        )
        cand_ms, cand_tok, cand_clusters = _extract_trace_stats(
            candidate_traces, cand_t, set(shared_ids)
        )
        if cluster_map is not None:
            effective_clusters = dict(cluster_map)
        else:
            if base_clusters or cand_clusters:
                for cid in shared_ids:
                    b_cl = base_clusters.get(cid)
                    c_cl = cand_clusters.get(cid)
                    if b_cl != c_cl:
                        raise ValueError(
                            f"inconsistent cluster_id for case {cid!r}: "
                            f"baseline={b_cl!r}, candidate={c_cl!r}"
                        )
            effective_clusters = dict(base_clusters)

        case_deltas: dict[str, float] = {}
        b_rates: list[float] = []
        c_rates: list[float] = []
        both_pass = 0
        base_only = 0
        cand_only = 0
        both_fail = 0
        regressed: list[str] = []
        improved: list[str] = []

        min_b_trials = min(len(b_cases[cid]) for cid in shared_ids)
        min_c_trials = min(len(c_cases[cid]) for cid in shared_ids)

        for cid in shared_ids:
            b_pass_list = [bool(s.passed) for s in b_cases[cid]]
            c_pass_list = [bool(s.passed) for s in c_cases[cid]]
            br = sum(b_pass_list) / len(b_pass_list)
            cr = sum(c_pass_list) / len(c_pass_list)
            b_rates.append(br)
            c_rates.append(cr)
            case_deltas[cid] = cr - br

            b_ok = br >= 0.5
            c_ok = cr >= 0.5
            if b_ok and c_ok:
                both_pass += 1
            elif b_ok and not c_ok:
                base_only += 1
                regressed.append(cid)
            elif not b_ok and c_ok:
                cand_only += 1
                improved.append(cid)
            else:
                both_fail += 1
            # For multi-trial partial regressions where both >= 0.5 or both < 0.5:
            if (b_ok == c_ok) and cr < br - 1e-9:
                regressed.append(cid)
            elif (b_ok == c_ok) and cr > br + 1e-9:
                improved.append(cid)

        delta, se, n_clusters = clustered_paired_se(
            case_deltas, effective_clusters or None
        )
        # Finite-sample Student-t critical value (df = G - 1) prevents small-cluster
        # undercoverage compared to asymptotic normal z_crit.
        df = max(1, n_clusters - 1)
        t_crit = student_t_ppf(1.0 - alpha / 2.0, df)
        # Avoid zero-width Wald intervals ([+0.0%, +0.0%]) when all observed
        # paired deltas are identical; fall back to Agresti-Caffo continuity SE.
        effective_se = se if se > 1e-12 else _zero_variance_se(n_clusters)
        ci_low = max(-1.0, delta - t_crit * effective_se)
        ci_high = min(1.0, delta + t_crit * effective_se)
        mde_80 = min(1.0, (t_crit + z_power) * effective_se)

        is_single_trial_unclustered = (
            min_b_trials == 1
            and min_c_trials == 1
            and n_clusters == len(shared_ids)
        )
        if is_single_trial_unclustered:
            p_value = mcnemar_exact_p(base_only, cand_only)
        elif se > 1e-12:
            p_value = 2.0 * (1.0 - student_t_cdf(abs(delta) / se, df))
        else:
            # Zero observed paired variance on multi-trial or clustered runs:
            # use exact two-sided cluster sign test rather than manufacturing p=0.
            cluster_buckets: dict[str, list[float]] = defaultdict(list)
            for cid, d_val in case_deltas.items():
                cl_key = effective_clusters.get(cid, cid) if effective_clusters else cid
                cluster_buckets[cl_key].append(d_val)
            neg_clusters = sum(
                1 for vals in cluster_buckets.values()
                if (sum(vals) / len(vals)) < -1e-12
            )
            pos_clusters = sum(
                1 for vals in cluster_buckets.values()
                if (sum(vals) / len(vals)) > 1e-12
            )
            p_value = mcnemar_exact_p(neg_clusters, pos_clusters)

        rel_k: int | None = None
        b_pk: float | None = None
        c_pk: float | None = None
        common_k = min(min_b_trials, min_c_trials)
        if common_k >= 2:
            rel_k = common_k
            b_pk = sum(
                pass_power_k(len(b_cases[cid]), sum(s.passed for s in b_cases[cid]), common_k)
                for cid in shared_ids
            ) / len(shared_ids)
            c_pk = sum(
                pass_power_k(len(c_cases[cid]), sum(s.passed for s in c_cases[cid]), common_k)
                for cid in shared_ids
            ) / len(shared_ids)

        comparisons.append(PairedComparison(
            baseline_target=base_t,
            candidate_target=cand_t,
            component=component,
            scorer=scorer,
            n_cases=len(shared_ids),
            n_clusters=n_clusters,
            baseline_trials=min_b_trials,
            candidate_trials=min_c_trials,
            baseline_rate=sum(b_rates) / len(b_rates),
            candidate_rate=sum(c_rates) / len(c_rates),
            delta=delta,
            se_paired=se,
            ci_low=ci_low,
            ci_high=ci_high,
            p_value=p_value,
            mde_80=mde_80,
            both_pass=both_pass,
            baseline_only_pass=base_only,
            candidate_only_pass=cand_only,
            both_fail=both_fail,
            regressed_cases=tuple(regressed),
            improved_cases=tuple(improved),
            baseline_pass_power_k=b_pk,
            candidate_pass_power_k=c_pk,
            reliability_k=rel_k,
            baseline_mean_ms=base_ms,
            candidate_mean_ms=cand_ms,
            baseline_mean_tokens=base_tok,
            candidate_mean_tokens=cand_tok,
        ))

    adjusted = holm_adjust([c.p_value for c in comparisons])
    family_size = len(comparisons)
    return [
        dataclasses.replace(
            comp,
            p_value_adjusted=p_adj,
            comparison_family_size=family_size,
        )
        for comp, p_adj in zip(comparisons, adjusted)
    ]


# ---------------------------------------------------------------------------
# 3. Anytime-Valid Sequential 3-Way CI Gate (Waudby-Smith & Ramdas 2024)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SequentialGateResult:
    scorer: str
    component: str
    verdict: GateVerdict
    cases_evaluated: int
    total_cases: int
    stopped_early: bool
    calls_saved_pct: float
    mean_delta: float
    max_regression: float
    alpha: float
    cs_low: float
    cs_high: float
    e_value_pass: float
    e_value_fail: float
    e_threshold: float
    recommended_total_cases: int | None
    regressed_cases: tuple[str, ...]
    improved_cases: tuple[str, ...]
    sampling_mode: str = "dataset_order"
    seed: int | None = None


class BettingSequentialGate:
    """Anytime-valid 3-way sequential hypothesis test for bounded paired deltas in [-1, 1].

    Uses predictable plug-in Empirical-Bernstein betting supermartingales
    (Waudby-Smith & Ramdas, JRSS-B 2024) so peeking after every batch never
    inflates Type-I error:
      - PASS:      proves E[cand - base] > -max_regression  (e_pass >= 2/alpha)
      - FAIL:      proves E[cand - base] < -max_regression  (e_fail >= 2/alpha)
      - UNCERTAIN: budget exhausted without statistical separation
    """

    _TRUNC = 0.75
    _GRID_STEPS = 200  # resolution = 0.01 in delta space [-1, 1]

    def __init__(
        self,
        *,
        max_regression: float = 0.02,
        alpha: float = 0.05,
        min_cases: int = 10,
    ):
        if not 0.0 <= max_regression < 0.9:
            raise ValueError("max_regression must be in [0, 0.9)")
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        if min_cases < 1:
            raise ValueError("min_cases must be at least 1")

        self.max_regression = max_regression
        self.alpha = alpha
        self.min_cases = min_cases
        self.e_threshold = 2.0 / alpha
        self._m0 = (1.0 - max_regression) / 2.0

        self.t = 0
        self._sum_x = 0.0
        self._sum_x2 = 0.0
        self.e_pass = 1.0
        self.e_fail = 1.0
        self._max_e_pass = 1.0
        self._max_e_fail = 1.0

        # Grid for anytime-valid confidence sequence inversion in x in [0, 1],
        # including exact boundary endpoints 0.0 and 1.0.
        self._grid_m = (
            [0.0]
            + [(i + 0.5) / self._GRID_STEPS for i in range(self._GRID_STEPS)]
            + [1.0]
        )
        n_grid = len(self._grid_m)
        self._grid_k_plus = [1.0] * n_grid
        self._grid_k_minus = [1.0] * n_grid
        self._grid_rejected = [False] * n_grid

    def _predictable_stats(self) -> tuple[float, float]:
        # Strictly predictable O(1) mean & variance from X_1 .. X_{t-1},
        # regularized with prior (0.5, 0.25).
        mu_hat = (0.5 + self._sum_x) / (self.t + 1)
        if self.t == 0:
            var_hat = 0.25
        else:
            sum_sq_dev = max(
                0.0,
                self._sum_x2 - 2.0 * mu_hat * self._sum_x + self.t * mu_hat * mu_hat,
            )
            var_hat = (0.25 + sum_sq_dev) / (self.t + 1)
        return mu_hat, max(var_hat, 1e-6)

    def _bet_plus(self, m: float, mu_hat: float, var_hat: float) -> float:
        if mu_hat <= m:
            return 0.0
        raw = (mu_hat - m) / (var_hat + (mu_hat - m) ** 2)
        cap = 100.0 if m <= 1e-12 else self._TRUNC / m
        return min(cap, max(0.0, raw))

    def _bet_minus(self, m: float, mu_hat: float, var_hat: float) -> float:
        if mu_hat >= m:
            return 0.0
        raw = (m - mu_hat) / (var_hat + (m - mu_hat) ** 2)
        cap = 100.0 if (1.0 - m) <= 1e-12 else self._TRUNC / (1.0 - m)
        return min(cap, max(0.0, raw))

    def update(self, delta: float) -> GateVerdict:
        """Consume one bounded paired difference delta = cand - base in [-1, 1]."""
        if not -1.0 - 1e-9 <= delta <= 1.0 + 1e-9:
            raise ValueError(f"paired delta must be in [-1, 1], got {delta}")
        x = max(0.0, min(1.0, (delta + 1.0) / 2.0))

        mu_hat, var_hat = self._predictable_stats()

        # Update PASS and FAIL boundary supermartingales at m0 = (1 - max_regression) / 2.
        lam_p = self._bet_plus(self._m0, mu_hat, var_hat)
        lam_m = self._bet_minus(self._m0, mu_hat, var_hat)
        self.e_pass *= 1.0 + lam_p * (x - self._m0)
        self.e_fail *= 1.0 + lam_m * (self._m0 - x)
        self._max_e_pass = max(self._max_e_pass, self.e_pass)
        self._max_e_fail = max(self._max_e_fail, self.e_fail)

        # Update hedged betting confidence sequence across the m-grid.
        cs_threshold = 1.0 / self.alpha
        for idx, m in enumerate(self._grid_m):
            if self._grid_rejected[idx]:
                continue
            lp = self._bet_plus(m, mu_hat, var_hat)
            lm = self._bet_minus(m, mu_hat, var_hat)
            self._grid_k_plus[idx] *= 1.0 + lp * (x - m)
            self._grid_k_minus[idx] *= 1.0 + lm * (m - x)
            if 0.5 * (self._grid_k_plus[idx] + self._grid_k_minus[idx]) >= cs_threshold:
                self._grid_rejected[idx] = True

        self.t += 1
        self._sum_x += x
        self._sum_x2 += x * x
        return self.verdict()

    @property
    def mean_delta(self) -> float:
        if self.t == 0:
            return 0.0
        return 2.0 * (self._sum_x / self.t) - 1.0

    def confidence_sequence(self) -> tuple[float, float]:
        """Return current anytime-valid (1 - alpha) confidence sequence [L_t, U_t] for delta.

        If numerical grid resolution ever rejects every grid point, falls back to
        a provably valid time-uniform Hoeffding interval rather than returning a
        degenerate zero-width point estimate.
        """
        if self.t == 0:
            return -1.0, 1.0
        surviving = [
            m for m, rejected in zip(self._grid_m, self._grid_rejected) if not rejected
        ]
        if not surviving:
            md = self.mean_delta
            # Time-uniform Hoeffding fallback for bounded [-1, 1] (union bound sum 6/(pi^2 t^2) = 1)
            radius = math.sqrt(
                2.0 * math.log((math.pi * math.pi * self.t * self.t) / (3.0 * self.alpha))
                / self.t
            )
            return max(-1.0, md - radius), min(1.0, md + radius)
        half_step = 0.5 / self._GRID_STEPS
        low_x = 0.0 if min(surviving) == 0.0 else max(0.0, min(surviving) - half_step)
        high_x = 1.0 if max(surviving) == 1.0 else min(1.0, max(surviving) + half_step)
        return 2.0 * low_x - 1.0, 2.0 * high_x - 1.0

    def verdict(self) -> GateVerdict:
        if self.t < self.min_cases:
            return "UNCERTAIN"
        if self._max_e_fail >= self.e_threshold:
            return "FAIL"
        if self._max_e_pass >= self.e_threshold:
            return "PASS"
        return "UNCERTAIN"

    def _zero_noise_sequential_min(self) -> int:
        """Exact minimum paired cases needed by this betting gate under delta=0."""
        if self.max_regression <= 1e-9:
            return max(self.min_cases, self.t + 1)
        m0 = self._m0
        x = 0.5  # delta = 0.0
        e_val = 1.0
        sum_x = 0.0
        sum_x2 = 0.0
        for step in range(1, 5001):
            mu_hat = (0.5 + sum_x) / step
            if step == 1:
                var_hat = 0.25
            else:
                ss = max(0.0, sum_x2 - 2.0 * mu_hat * sum_x + (step - 1) * mu_hat * mu_hat)
                var_hat = max((0.25 + ss) / step, 1e-6)
            lam = self._bet_plus(m0, mu_hat, var_hat)
            e_val *= 1.0 + lam * (x - m0)
            sum_x += x
            sum_x2 += x * x
            if step >= self.min_cases and e_val >= self.e_threshold:
                return step
        return 5000

    def recommended_cases(self) -> int | None:
        """Conservative lower-bound paired case count to resolve UNCERTAIN.

        Combines the exact zero-noise stopping floor of the betting supermartingale
        with a variance-adjusted power estimate (never returning < current cases
        or 1 on zero-variance runs).
        """
        if self.t < 2:
            return None
        seq_floor = self._zero_noise_sequential_min()
        mean_x = self._sum_x / self.t
        var_x = max(
            0.0,
            (self._sum_x2 - self.t * mean_x * mean_x) / (self.t - 1),
        )
        # Delta = 2*X - 1 -> sd(delta) = 2 * sd(X); apply Agresti-Caffo floor when sd=0.
        sd_delta = 2.0 * math.sqrt(var_x)
        if sd_delta <= 1e-12:
            sd_delta = math.sqrt(2.0 * self.t) / (self.t + 2.0)
        mean_delta = 2.0 * mean_x - 1.0
        gap = max(abs(mean_delta - (-self.max_regression)), self.max_regression, 0.02)
        fixed_n = required_sample_size(sd_delta, gap, alpha=self.alpha, power=0.80) or 0
        # Sequential anytime-valid boundaries require ~1.5x fixed-horizon N under noise.
        seq_est = int(math.ceil(1.5 * fixed_n))
        return max(self.t + 1, seq_floor, seq_est)


def _order_indices(
    n: int,
    *,
    shuffle: bool,
    seed: int,
    strata: Sequence[str | None] | None = None,
) -> tuple[list[int], str]:
    """Return reproducible evaluation order, preserving strata balance when present."""
    if not shuffle or n <= 1:
        return list(range(n)), "dataset_order"
    rng = random.Random(seed)
    if strata is not None and any(s is not None for s in strata):
        buckets: dict[str, list[int]] = defaultdict(list)
        for idx, s in enumerate(strata):
            buckets[s if s is not None else "__unstratified__"].append(idx)
        keys = sorted(buckets)
        rng.shuffle(keys)
        for k in keys:
            rng.shuffle(buckets[k])
        ordered: list[int] = []
        max_len = max(len(buckets[k]) for k in keys)
        for pos in range(max_len):
            for k in keys:
                if pos < len(buckets[k]):
                    ordered.append(buckets[k][pos])
        return ordered, "stratified_shuffled"
    indices = list(range(n))
    rng.shuffle(indices)
    return indices, "shuffled"


def evaluate_sequential_gate_deltas(
    case_ids: Sequence[str],
    deltas: Sequence[float],
    *,
    scorer: str,
    component: str = "generation",
    max_regression: float = 0.02,
    alpha: float = 0.05,
    min_cases: int = 10,
    batch_size: int = 1,
    sampling_mode: str = "dataset_order",
    seed: int | None = None,
) -> SequentialGateResult:
    """Run the anytime-valid 3-way sequential gate over a stream of paired deltas."""
    if len(case_ids) != len(deltas):
        raise ValueError("case_ids and deltas must have equal length")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    total = len(deltas)
    gate = BettingSequentialGate(
        max_regression=max_regression,
        alpha=alpha,
        min_cases=min(min_cases, total) if total else 1,
    )
    regressed: list[str] = []
    improved: list[str] = []
    verdict: GateVerdict = "UNCERTAIN"

    for start in range(0, total, batch_size):
        end = min(total, start + batch_size)
        for cid, delta in zip(case_ids[start:end], deltas[start:end]):
            if delta < -1e-9:
                regressed.append(cid)
            elif delta > 1e-9:
                improved.append(cid)
            verdict = gate.update(delta)
        if verdict != "UNCERTAIN":
            break

    cs_low, cs_high = gate.confidence_sequence()
    stopped_early = gate.t < total and verdict != "UNCERTAIN"
    saved_pct = ((total - gate.t) / total * 100.0) if total else 0.0
    return SequentialGateResult(
        scorer=scorer,
        component=component,
        verdict=verdict,
        cases_evaluated=gate.t,
        total_cases=total,
        stopped_early=stopped_early,
        calls_saved_pct=saved_pct,
        mean_delta=gate.mean_delta,
        max_regression=max_regression,
        alpha=alpha,
        cs_low=cs_low,
        cs_high=cs_high,
        e_value_pass=gate._max_e_pass,
        e_value_fail=gate._max_e_fail,
        e_threshold=gate.e_threshold,
        recommended_total_cases=gate.recommended_cases() if verdict == "UNCERTAIN" else None,
        regressed_cases=tuple(regressed),
        improved_cases=tuple(improved),
        sampling_mode=sampling_mode,
        seed=seed,
    )


def gate_offline_runs(
    baseline_scores: Sequence[Score],
    candidate_scores: Sequence[Score],
    *,
    baseline_target: str | None = None,
    candidate_target: str | None = None,
    max_regression: float = 0.02,
    alpha: float = 0.05,
    min_cases: int = 10,
    batch_size: int = 1,
    shuffle: bool = True,
    seed: int = 0,
    strata_map: dict[str, str] | None = None,
) -> tuple[GateVerdict, list[SequentialGateResult]]:
    """Run anytime-valid sequential 3-way gating on recorded baseline/candidate scores.

    Applies Bonferroni correction across multiple scorers and reproducible seeded
    shuffling (stratified when strata_map is supplied) so early stopping is not
    skewed by dataset ordering.
    """
    base_t = _select_target(baseline_scores, baseline_target, "baseline")
    cand_t = _select_target(candidate_scores, candidate_target, "candidate")

    base_grouped: dict[tuple[str, str], dict[str, list[Score]]] = defaultdict(
        lambda: defaultdict(list)
    )
    cand_grouped: dict[tuple[str, str], dict[str, list[Score]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for s in baseline_scores:
        if s.target == base_t:
            base_grouped[(s.component, s.scorer)][s.case_id].append(s)
    for s in candidate_scores:
        if s.target == cand_t:
            cand_grouped[(s.component, s.scorer)][s.case_id].append(s)

    shared_metrics = sorted(set(base_grouped) & set(cand_grouped))
    if not shared_metrics:
        raise ValueError(
            f"no shared (component, scorer) pairs between {base_t!r} and {cand_t!r}"
        )

    alpha_per_metric = alpha / len(shared_metrics)
    results: list[SequentialGateResult] = []

    for component, scorer in shared_metrics:
        b_cases = base_grouped[(component, scorer)]
        c_cases = cand_grouped[(component, scorer)]
        shared_ids = sorted(set(b_cases) & set(c_cases))
        strata = (
            [strata_map.get(cid) for cid in shared_ids]
            if strata_map
            else None
        )
        order, sampling_mode = _order_indices(
            len(shared_ids), shuffle=shuffle, seed=seed, strata=strata
        )
        ordered_ids = [shared_ids[i] for i in order]
        deltas = [
            (sum(s.passed for s in c_cases[cid]) / len(c_cases[cid]))
            - (sum(s.passed for s in b_cases[cid]) / len(b_cases[cid]))
            for cid in ordered_ids
        ]
        results.append(evaluate_sequential_gate_deltas(
            ordered_ids,
            deltas,
            scorer=scorer,
            component=component,
            max_regression=max_regression,
            alpha=alpha_per_metric,
            min_cases=min_cases,
            batch_size=batch_size,
            sampling_mode=sampling_mode,
            seed=seed if shuffle else None,
        ))

    overall: GateVerdict
    if any(r.verdict == "FAIL" for r in results):
        overall = "FAIL"
    elif all(r.verdict == "PASS" for r in results):
        overall = "PASS"
    else:
        overall = "UNCERTAIN"
    return overall, results


def gate_live_targets(
    cases: Sequence[Case],
    baseline: Target,
    candidate: Target,
    scorers: Sequence[Scorer],
    *,
    max_regression: float = 0.02,
    alpha: float = 0.05,
    min_cases: int = 10,
    batch_size: int = 5,
    trials: int = 1,
    shuffle: bool = True,
    seed: int = 0,
) -> tuple[GateVerdict, list[SequentialGateResult], list[Trace], list[Score]]:
    """Stream paired cases against baseline and candidate targets, stopping early on PASS/FAIL.

    Shuffles case order reproducibly (stratified by metadata.stratum or
    metadata.cluster_id when present) so early batches remain representative.
    """
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not cases:
        raise ValueError("dataset must contain at least one case")

    strata = [
        (
            str(c.metadata["stratum"])
            if c.metadata.get("stratum") is not None
            else (str(c.metadata["cluster_id"]) if c.metadata.get("cluster_id") is not None else None)
        )
        for c in cases
    ]
    order, sampling_mode = _order_indices(
        len(cases), shuffle=shuffle, seed=seed, strata=strata
    )
    ordered_cases = [cases[i] for i in order]

    ordered = _ordered_scorers(list(scorers))
    total = len(ordered_cases)
    eff_min = min(min_cases, total)

    # Pre-register every selected (component, scorer) upfront so mixed-component
    # datasets never drop late-appearing scorers and Bonferroni alpha is exact.
    all_metric_keys = sorted({(s.component, s.name) for s in ordered})
    alpha_per_metric = alpha / len(all_metric_keys)
    gates: dict[tuple[str, str], BettingSequentialGate] = {
        key: BettingSequentialGate(
            max_regression=max_regression,
            alpha=alpha_per_metric,
            min_cases=eff_min,
        )
        for key in all_metric_keys
    }
    observed_keys: set[tuple[str, str]] = set()
    regressed_by_metric: dict[tuple[str, str], list[str]] = defaultdict(list)
    improved_by_metric: dict[tuple[str, str], list[str]] = defaultdict(list)
    all_traces: list[Trace] = []
    all_scores: list[Score] = []

    for start in range(0, total, batch_size):
        batch = ordered_cases[start : min(total, start + batch_size)]
        for case in batch:
            base_case_scores: dict[tuple[str, str], list[bool]] = defaultdict(list)
            cand_case_scores: dict[tuple[str, str], list[bool]] = defaultdict(list)
            for trial_index in range(trials):
                b_trace, b_scores = _run_one(baseline, case, ordered, trial_index)
                c_trace, c_scores = _run_one(candidate, case, ordered, trial_index)
                all_traces.extend([b_trace, c_trace])
                all_scores.extend(b_scores)
                all_scores.extend(c_scores)
                for s in b_scores:
                    base_case_scores[(s.component, s.scorer)].append(bool(s.passed))
                for s in c_scores:
                    cand_case_scores[(s.component, s.scorer)].append(bool(s.passed))

            shared_keys = sorted(set(base_case_scores) & set(cand_case_scores))
            for key in shared_keys:
                observed_keys.add(key)
                br = sum(base_case_scores[key]) / len(base_case_scores[key])
                cr = sum(cand_case_scores[key]) / len(cand_case_scores[key])
                delta = cr - br
                if delta < -1e-9:
                    regressed_by_metric[key].append(case.id)
                elif delta > 1e-9:
                    improved_by_metric[key].append(case.id)
                gates[key].update(delta)

        if observed_keys:
            active_verdicts = [gates[k].verdict() for k in observed_keys]
            if any(v == "FAIL" for v in active_verdicts):
                break
            if len(observed_keys) == len(all_metric_keys) and all(
                v == "PASS" for v in active_verdicts
            ):
                break

    if not observed_keys:
        raise ValueError("no selected scorer matched both baseline and candidate targets")

    results: list[SequentialGateResult] = []
    for key in sorted(observed_keys):
        component, scorer = key
        gate = gates[key]
        verdict = gate.verdict()
        cs_low, cs_high = gate.confidence_sequence()
        stopped_early = gate.t < total and verdict != "UNCERTAIN"
        saved_pct = ((total - gate.t) / total * 100.0) if total else 0.0
        results.append(SequentialGateResult(
            scorer=scorer,
            component=component,
            verdict=verdict,
            cases_evaluated=gate.t,
            total_cases=total,
            stopped_early=stopped_early,
            calls_saved_pct=saved_pct,
            mean_delta=gate.mean_delta,
            max_regression=max_regression,
            alpha=gate.alpha,
            cs_low=cs_low,
            cs_high=cs_high,
            e_value_pass=gate._max_e_pass,
            e_value_fail=gate._max_e_fail,
            e_threshold=gate.e_threshold,
            recommended_total_cases=gate.recommended_cases() if verdict == "UNCERTAIN" else None,
            regressed_cases=tuple(regressed_by_metric[(component, scorer)]),
            improved_cases=tuple(improved_by_metric[(component, scorer)]),
            sampling_mode=sampling_mode,
            seed=seed if shuffle else None,
        ))

    overall: GateVerdict
    if any(r.verdict == "FAIL" for r in results):
        overall = "FAIL"
    elif all(r.verdict == "PASS" for r in results):
        overall = "PASS"
    else:
        overall = "UNCERTAIN"
    return overall, results, all_traces, all_scores
