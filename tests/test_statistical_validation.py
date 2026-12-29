"""Independent simulation-based statistical validation tests for Touchstone v0.5.5.

Verifies:
  1. Exact Student-t quantiles against tabulated analytical values.
  2. Empirical 95% CI coverage on strongly correlated clustered data (G=12 clusters),
     contrasting naive unclustered CIs (severe undercoverage) vs. Touchstone's
     cluster-robust Student-t_{G-1} CIs.
  3. Anytime-valid sequential CS simultaneous coverage & Type-I error across
     multiple bounded delta distributions under continuous batch peeking.
  4. Cross-fitted PPI++ 95% CI coverage across multiple anchor sizes and both
     lenient and strict judge bias regimes.
"""

from __future__ import annotations

import math
import random

from touchstone.calibration import ppi_calibration
from touchstone.models import Score, Trace
from touchstone.stats import (
    BettingSequentialGate,
    compare_runs,
    student_t_cdf,
    student_t_ppf,
)


def test_student_t_quantiles_match_analytical_reference():
    # Exact two-sided 95% critical values t_{df, 0.975}
    expected = {
        1: 12.706205,
        2: 4.302653,
        5: 2.570582,
        10: 2.228139,
        30: 2.042272,
    }
    for df, ref in expected.items():
        got = student_t_ppf(0.975, df)
        assert abs(got - ref) < 1e-4, f"df={df}: got {got}, expected {ref}"
        assert abs(student_t_cdf(ref, df) - 0.975) < 1e-4


def test_clustered_student_t_ci_achieves_nominal_coverage_under_high_icc():
    rng = random.Random(2026)
    n_sims = 300
    n_clusters = 12
    items_per_cluster = 8
    true_delta = -0.10

    naive_covered = 0
    clustered_covered = 0

    for sim in range(n_sims):
        b_traces: list[Trace] = []
        c_traces: list[Trace] = []
        b_scores: list[Score] = []
        c_scores: list[Score] = []

        for g in range(n_clusters):
            # Strong shared cluster-level random effect (high ICC)
            cluster_shift = rng.choice([-0.40, 0.40])
            p_base = 0.55
            p_cand = min(0.98, max(0.02, p_base + true_delta + cluster_shift))
            for j in range(items_per_cluster):
                cid = f"g{g}-i{j}"
                cl_id = f"cluster-{g}"
                # Paired shared difficulty inside cluster
                u = rng.random()
                b_ok = u < p_base
                c_ok = u < p_cand
                bt = Trace(case_id=cid, target="base", prompt="p", duration_ms=1.0, cluster_id=cl_id)
                ct = Trace(case_id=cid, target="cand", prompt="p", duration_ms=1.0, cluster_id=cl_id)
                b_traces.append(bt)
                c_traces.append(ct)
                b_scores.append(Score(
                    trace_id=bt.id, case_id=cid, target="base", scorer="exact",
                    passed=b_ok, expected="1", actual=str(int(b_ok)), details="ok",
                ))
                c_scores.append(Score(
                    trace_id=ct.id, case_id=cid, target="cand", scorer="exact",
                    passed=c_ok, expected="1", actual=str(int(c_ok)), details="ok",
                ))

        # Touchstone cluster-robust Student-t_{G-1} CI
        cl_comp = compare_runs(b_traces, b_scores, c_traces, c_scores)[0]
        if cl_comp.ci_low <= true_delta <= cl_comp.ci_high:
            clustered_covered += 1

        # Naive unclustered CI (ignoring cluster_id)
        naive_map = {t.case_id: t.case_id for t in b_traces}
        naive_comp = compare_runs(
            b_traces, b_scores, c_traces, c_scores, cluster_map=naive_map
        )[0]
        if naive_comp.ci_low <= true_delta <= naive_comp.ci_high:
            naive_covered += 1

    # Naive unclustered CI severely undercovers under cluster correlation;
    # Touchstone's clustered Student-t_{G-1} CI achieves nominal ~95% coverage.
    assert naive_covered / n_sims < 0.80
    assert clustered_covered / n_sims >= 0.92


def test_sequential_gate_simultaneous_coverage_across_three_distributions():
    rng = random.Random(9001)
    alpha = 0.05
    n_sims = 150
    horizon = 120

    def draw_bernoulli_pair() -> float:
        # E[d] = -0.05: P(-1)=0.15, P(+1)=0.10, P(0)=0.75
        u = rng.random()
        return -1.0 if u < 0.15 else (1.0 if u < 0.25 else 0.0)

    def draw_multitrial_avg() -> float:
        # 5-trial difference of Bernoulli(0.75) - Bernoulli(0.80), E[d] = -0.05
        b = sum(1 for _ in range(5) if rng.random() < 0.80) / 5.0
        c = sum(1 for _ in range(5) if rng.random() < 0.75) / 5.0
        return c - b

    def draw_skewed_continuous() -> float:
        # Skewed bounded deltas on [-1, 1] with exact E[d] = -0.05:
        # 85% small +0.05, 15% large drop (-0.6166667) -> 0.85*0.05 - 0.15*0.6166667 = -0.05
        return 0.05 if rng.random() < 0.85 else -(0.05 + 0.85 * 0.05) / 0.15

    for name, sampler in (
        ("bernoulli_pair", draw_bernoulli_pair),
        ("multitrial_k5", draw_multitrial_avg),
        ("skewed_continuous", draw_skewed_continuous),
    ):
        missed = 0
        false_decisions = 0
        true_mean = -0.05
        for _ in range(n_sims):
            gate = BettingSequentialGate(max_regression=0.05, alpha=alpha, min_cases=10)
            ever_missed = False
            decided = False
            for step in range(1, horizon + 1):
                v = gate.update(sampler())
                if step % 5 == 0:
                    lo, hi = gate.confidence_sequence()
                    if not (lo - 1e-9 <= true_mean <= hi + 1e-9):
                        ever_missed = True
                    if v != "UNCERTAIN":
                        decided = True
            if ever_missed:
                missed += 1
            if decided:
                false_decisions += 1

        cov = (n_sims - missed) / n_sims
        fwer = false_decisions / n_sims
        assert cov >= 0.92, f"{name}: CS coverage dropped to {cov:.3f}"
        assert fwer <= 0.07, f"{name}: null-boundary Type-I error {fwer:.3f} exceeded bound"


def test_cross_fitted_ppi_coverage_across_anchor_sizes_and_bias_directions():
    rng = random.Random(77)
    true_mean = 0.58
    n_sims = 160

    for n_anchors, bias_mode in ((25, "lenient"), (50, "strict")):
        covered = 0
        for sim in range(n_sims):
            scores: list[Score] = []
            for i in range(250):
                y = 1.0 if rng.random() < true_mean else 0.0
                if bias_mode == "lenient":
                    f = min(1.0, max(0.0, 0.65 * y + 0.30 + rng.gauss(0.0, 0.08)))
                else:
                    # Strict judge: systematically under-scores passing examples
                    f = min(1.0, max(0.0, 0.70 * y + 0.05 + rng.gauss(0.0, 0.08)))
                scores.append(Score(
                    trace_id=f"t-{sim}-{i}",
                    case_id=f"c-{i}",
                    target="cand",
                    scorer="llm-judge",
                    passed=f >= 0.5,
                    expected="ref",
                    actual="ok",
                    details="judged",
                    value=f,
                    threshold=0.5,
                    human_label=y if i < n_anchors else None,
                ))
            res = ppi_calibration(scores, alpha=0.05)[0]
            if res.ci_low <= true_mean <= res.ci_high:
                covered += 1

        cov = covered / n_sims
        assert cov >= 0.92, f"PPI++ ({bias_mode}, n={n_anchors}) coverage={cov:.3f}"
