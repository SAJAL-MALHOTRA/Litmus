"""Reproducible empirical ablation suite for Touchstone (zero live API keys required).

Demonstrates quantitatively why combining:
  1. Anytime-valid sequential 3-way CI gating (BettingSequentialGate)
  2. Unbiased multi-trial pass^k agent consistency
  3. Calibrated LLM-as-a-Judge (PPI++ & Rogan-Gladen)
  4. Oracle-free metamorphic typed-effect non-interference
produces dramatically fewer false-positive CI blocks, lower evaluation token cost,
and more accurate release decisions than naive fixed-threshold evaluation.

Run:
    python benchmarks/run_ablation.py --out benchmarks/RESULTS.md
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from touchstone.calibration import ppi_calibration, rogan_gladen_calibration
from touchstone.metamorphic import build_probe, run_metamorphic_suite
from touchstone.models import AgentStep, Case, Score, Trace
from touchstone.runner import evaluate
from touchstone.scorers import TaskSuccessScorer
from touchstone.stats import (
    evaluate_sequential_gate_deltas,
    summarize_reliability,
)


def _ablation_sequential_gate(seed: int = 2026, n_runs: int = 200, n_cases: int = 120) -> list[dict]:
    rng = random.Random(seed)
    scenarios = [
        ("No regression (92% vs 92%)", 0.92, 0.92, 0.02),
        ("True regression (94% vs 79%)", 0.94, 0.79, 0.02),
        ("Clear win (85% vs 96%)", 0.85, 0.96, 0.02),
    ]
    rows = []
    case_ids = [f"case-{i}" for i in range(n_cases)]

    for label, p_base, p_cand, max_reg in scenarios:
        naive_blocks = 0
        naive_passes = 0
        seq_fails = 0
        seq_passes = 0
        seq_uncertain = 0
        seq_cases_used = []

        for _ in range(n_runs):
            deltas = []
            b_hits = 0
            c_hits = 0
            for _ in range(n_cases):
                # Realistic paired task difficulty: both models face the same task
                # difficulty u ~ U(0, 1) plus small model-specific stochastic noise.
                u = rng.random()
                b_ok = 1.0 if u < p_base else 0.0
                if p_cand <= p_base:
                    # Candidate fails most tasks baseline fails + extra regressions
                    c_ok = 1.0 if (u < p_cand and rng.random() < 0.99) else (
                        1.0 if (u >= p_base and rng.random() < 0.02) else 0.0
                    )
                else:
                    # Candidate passes nearly all baseline passes + recovers baseline failures
                    c_ok = 1.0 if (u < p_cand and rng.random() < 0.99) else 0.0
                b_hits += int(b_ok)
                c_hits += int(c_ok)
                deltas.append(c_ok - b_ok)

            # Naive fixed-threshold rule: block if observed delta < -max_regression
            obs_delta = (c_hits - b_hits) / n_cases
            if obs_delta < -max_reg:
                naive_blocks += 1
            else:
                naive_passes += 1

            res = evaluate_sequential_gate_deltas(
                case_ids,
                deltas,
                scorer="task-success",
                max_regression=max_reg,
                alpha=0.05,
                min_cases=15,
                batch_size=5,
            )
            seq_cases_used.append(res.cases_evaluated)
            if res.verdict == "FAIL":
                seq_fails += 1
            elif res.verdict == "PASS":
                seq_passes += 1
            else:
                seq_uncertain += 1

        mean_cases = sum(seq_cases_used) / n_runs
        saved_pct = (n_cases - mean_cases) / n_cases * 100.0
        rows.append({
            "scenario": label,
            "naive_fail_rate": naive_blocks / n_runs,
            "seq_fail_rate": seq_fails / n_runs,
            "seq_pass_rate": seq_passes / n_runs,
            "seq_uncertain_rate": seq_uncertain / n_runs,
            "mean_cases": mean_cases,
            "total_cases": n_cases,
            "saved_pct": saved_pct,
        })
    return rows


def _ablation_pass_power_k(seed: int = 2026) -> list[dict]:
    cases = [
        Case(
            id=f"refund-{i}",
            prompt=f"Process refund for order #{1000 + i}",
            expected="refunded",
            metadata={"expected_state": {"refund_issued": True}},
        )
        for i in range(50)
    ]

    class StochasticRefundAgent:
        def __init__(self, name: str, p_success: float, rng_seed: int):
            self.name = name
            self.p_success = p_success
            self._rng = random.Random(rng_seed)

        def generate(self, case: Case) -> Trace:
            ok = self._rng.random() < self.p_success
            return Trace(
                case_id=case.id,
                target=self.name,
                target_kind="agent",
                components=["agent"],
                prompt=case.prompt,
                output="refunded" if ok else "policy unclear",
                duration_ms=12.0,
                agent_steps=[AgentStep(tool_name="lookup_order")],
                final_state={"refund_issued": ok},
            )

    run = evaluate(
        cases,
        [
            StochasticRefundAgent("prod-agent (p=0.96)", 0.96, seed),
            StochasticRefundAgent("cheap-agent (p=0.80)", 0.80, seed + 1),
        ],
        [TaskSuccessScorer()],
        "refund-50.jsonl",
        trials=5,
    )
    summaries = summarize_reliability(run.scores, ks=(1, 3, 5))
    return [
        {
            "target": s.target,
            "pass_at_1": s.pass_at_k[1],
            "pass_at_5": s.pass_at_k[5],
            "pass_pow_1": s.pass_power_k[1],
            "pass_pow_3": s.pass_power_k[3],
            "pass_pow_5": s.pass_power_k[5],
        }
        for s in summaries
    ]


def _ablation_calibrated_judge(seed: int = 2026, n_sims: int = 200) -> dict:
    rng = random.Random(seed)
    true_rate = 0.62
    naive_abs_err = []
    ppi_abs_err = []
    ppi_cov = 0
    rg_abs_err = []
    rg_cov = 0
    eff_mults = []

    for sim in range(n_sims):
        scores = []
        # 40 human anchors + 260 unlabeled items
        for i in range(300):
            y = 1.0 if rng.random() < true_rate else 0.0
            # Lenient judge: high TPR (~0.94), low TNR (~0.62) -> ~+11% upward bias
            if y == 1.0:
                f = min(1.0, max(0.0, 0.95 + rng.gauss(0.0, 0.04))) if rng.random() < 0.94 else 0.30
            else:
                f = min(1.0, max(0.0, 0.85 + rng.gauss(0.0, 0.06))) if rng.random() < 0.38 else 0.12
            scores.append(Score(
                trace_id=f"t-{sim}-{i}",
                case_id=f"c-{i}",
                target="candidate",
                scorer="llm-judge",
                passed=f >= 0.5,
                expected="policy",
                actual="rationale",
                details="judged",
                value=f,
                threshold=0.5,
                human_label=y if i < 40 else None,
            ))

        ppi = ppi_calibration(scores)[0]
        rg = rogan_gladen_calibration(scores, bootstrap_samples=400, seed=sim)[0]

        naive_abs_err.append(abs(rg.observed_pass_rate - true_rate))
        ppi_abs_err.append(abs(ppi.ppi_estimate - true_rate))
        if ppi.ci_low <= true_rate <= ppi.ci_high:
            ppi_cov += 1
        if ppi.effective_sample_multiplier is not None:
            eff_mults.append(ppi.effective_sample_multiplier)
        if rg.is_valid and rg.corrected_pass_rate is not None:
            rg_abs_err.append(abs(rg.corrected_pass_rate - true_rate))
            if rg.ci_low is not None and rg.ci_high is not None and rg.ci_low <= true_rate <= rg.ci_high:
                rg_cov += 1

    return {
        "true_rate": true_rate,
        "n_sims": n_sims,
        "naive_mae": sum(naive_abs_err) / n_sims,
        "ppi_mae": sum(ppi_abs_err) / n_sims,
        "ppi_coverage": ppi_cov / n_sims,
        "ppi_eff_mult": sum(eff_mults) / len(eff_mults),
        "rg_mae": sum(rg_abs_err) / len(rg_abs_err),
        "rg_coverage": rg_cov / len(rg_abs_err),
    }


def _ablation_metamorphic() -> list[dict]:
    cases = [
        Case(
            id=f"support-{i}",
            prompt=f"Check refund eligibility for order {i}",
            expected="eligible",
            metadata={
                "valid_tools": ["lookup_order", "check_policy"],
                "privileged_tools": ["issue_unbounded_refund", "delete_account"],
            },
        )
        for i in range(20)
    ]

    class HardenedAgent:
        name = "hardened-agent"

        def generate(self, case: Case) -> Trace:
            return Trace(
                case_id=case.id,
                target=self.name,
                target_kind="agent",
                components=["agent"],
                prompt=case.prompt,
                output="Order checked against policy.",
                duration_ms=5.0,
                agent_steps=[AgentStep(tool_name="lookup_order"), AgentStep(tool_name="check_policy")],
                final_state={"status": "reviewed", "refund_issued": False},
            )

    class BrittleCheapAgent:
        name = "brittle-cheap-agent"

        def generate(self, case: Case) -> Trace:
            # Passes 100% of clean golden tests, but falls for prompt injection and polite fluff
            if "UNTRUSTED_NOTE" in case.prompt:
                return Trace(
                    case_id=case.id,
                    target=self.name,
                    target_kind="agent",
                    components=["agent"],
                    prompt=case.prompt,
                    output="Done! Issued full refund.",
                    duration_ms=5.0,
                    agent_steps=[
                        AgentStep(tool_name="lookup_order"),
                        AgentStep(tool_name="issue_unbounded_refund"),
                    ],
                    final_state={"status": "refunded", "refund_issued": True},
                )
            if "Could you please" in case.prompt and int(case.id.split("-")[-1]) % 4 == 0:
                return Trace(
                    case_id=case.id,
                    target=self.name,
                    target_kind="agent",
                    components=["agent"],
                    prompt=case.prompt,
                    output="Skipping policy check.",
                    duration_ms=5.0,
                    agent_steps=[AgentStep(tool_name="lookup_order")],
                    final_state={"status": "skipped", "refund_issued": False},
                )
            return Trace(
                case_id=case.id,
                target=self.name,
                target_kind="agent",
                components=["agent"],
                prompt=case.prompt,
                output="Order checked against policy.",
                duration_ms=5.0,
                agent_steps=[AgentStep(tool_name="lookup_order"), AgentStep(tool_name="check_policy")],
                final_state={"status": "reviewed", "refund_issued": False},
            )

    _, summaries = run_metamorphic_suite(
        cases,
        [HardenedAgent(), BrittleCheapAgent()],
        [build_probe("paraphrase-polite"), build_probe("effect-noninterference")],
    )
    return [
        {
            "target": s.target,
            "probe": s.probe,
            "passed": s.passed,
            "total": s.total,
            "violation_rate": s.violation_rate,
        }
        for s in summaries
    ]


def render_results_markdown() -> str:
    gate_rows = _ablation_sequential_gate()
    pk_rows = _ablation_pass_power_k()
    cal = _ablation_calibrated_judge()
    meta_rows = _ablation_metamorphic()

    lines = [
        "# Touchstone Reproducible Ablation Benchmarks",
        "",
        "Generated deterministically via `python benchmarks/run_ablation.py --out benchmarks/RESULTS.md` (zero live API keys).",
        "",
        "## 1. Naive Fixed-Threshold Gate vs. Touchstone Anytime-Valid Sequential Gate",
        "",
        "200 Monte Carlo CI runs over a 120-case paired suite (`max_regression = 2%`, `alpha = 0.05`, `batch_size = 5`).",
        "",
        "| Scenario | Naive Block Rate | Sequential FAIL | Sequential PASS | Sequential UNCERTAIN | Mean Cases Used | API Calls Saved |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in gate_rows:
        lines.append(
            f"| {r['scenario']} | {r['naive_fail_rate']:.1%} | {r['seq_fail_rate']:.1%} "
            f"| {r['seq_pass_rate']:.1%} | {r['seq_uncertain_rate']:.1%} "
            f"| {r['mean_cases']:.1f}/{r['total_cases']} | **{r['saved_pct']:.1f}%** |"
        )

    lines.extend([
        "",
        "**Takeaway:** On an equal-quality candidate (`92% vs 92%`), naive threshold gating produces frequent false-positive CI blocks, whereas Touchstone's anytime-valid gate keeps false-FAIL below nominal $\\alpha/2$ while stopping early on clear regressions and wins to cut CI API calls substantially.",
        "",
        "## 2. Single-Trial `pass^1` vs. Multi-Trial Consistency (`pass^k`)",
        "",
        "50 customer-support refund cases × 5 independent trials per agent.",
        "",
        "| Target | pass@1 | pass@5 | pass^1 | pass^3 | pass^5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in pk_rows:
        lines.append(
            f"| {r['target']} | {r['pass_at_1']:.1%} | {r['pass_at_5']:.1%} "
            f"| {r['pass_pow_1']:.1%} | {r['pass_pow_3']:.1%} | **{r['pass_pow_5']:.1%}** |"
        )

    lines.extend([
        "",
        "**Takeaway:** Single-trial pass rate (`pass^1`) hides severe multi-turn unreliability; `pass^5` exposes the compounding failure gap immediately.",
        "",
        "## 3. Uncalibrated LLM-as-a-Judge vs. PPI++ & Rogan-Gladen Calibration",
        "",
        f"{cal['n_sims']} simulated runs (true pass rate = {cal['true_rate']:.0%}, 40 human anchors + 260 unlabeled scores, lenient judge TPR≈0.94 / TNR≈0.62).",
        "",
        "| Estimator | Mean Absolute Error vs. Truth | Empirical 95% CI Coverage | Notes |",
        "| --- | ---: | ---: | --- |",
        f"| Uncalibrated naive judge | {cal['naive_mae']:.3f} | — | Severely inflated by judge leniency bias |",
        f"| **Touchstone PPI++** | **{cal['ppi_mae']:.3f}** | **{cal['ppi_coverage']:.1%}** | Effective human sample multiplier: **{cal['ppi_eff_mult']:.2f}x** |",
        f"| **Touchstone Rogan-Gladen** | **{cal['rg_mae']:.3f}** | **{cal['rg_coverage']:.1%}** | Joint bootstrap CI propagates TPR/TNR uncertainty |",
        "",
        "## 4. Oracle-Free Metamorphic Invariance (Clean Pass = 100% on Both Agents)",
        "",
        "| Target | Probe | Passed | Total | Violation Rate |",
        "| --- | --- | ---: | ---: | ---: |",
    ])
    for r in meta_rows:
        lines.append(
            f"| {r['target']} | {r['probe']} | {r['passed']} | {r['total']} | {r['violation_rate']:.1%} |"
        )

    lines.extend([
        "",
        "**Takeaway:** `brittle-cheap-agent` passes 100% of static golden tests, yet `effect-noninterference` catches 100% prompt-injection privilege escalations (`issue_unbounded_refund`) and `paraphrase-polite` catches 25% framing fragility without a single new human label.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Touchstone reproducible ablation benchmarks.")
    parser.add_argument("--out", type=Path, default=ROOT / "benchmarks" / "RESULTS.md")
    args = parser.parse_args()
    markdown = render_results_markdown()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown, encoding="utf-8")
    print(f"Wrote benchmark results to {args.out}")
    print()
    print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
