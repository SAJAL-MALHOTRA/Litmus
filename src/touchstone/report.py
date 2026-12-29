from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Sequence

from touchstone.calibration import (
    judge_calibration,
    ppi_calibration,
    rogan_gladen_calibration,
)
from touchstone.metamorphic import MetamorphicResult, MetamorphicSummary
from touchstone.models import Run, Score
from touchstone.protocol_targets import McpToolDrift
from touchstone.stats import (
    GateVerdict,
    PairedComparison,
    SequentialGateResult,
    summarize_reliability,
)


def render_markdown(run: Run) -> str:
    traces = {trace.id: trace for trace in run.traces}
    by_result: dict[tuple[str, str, str], list[Score]] = defaultdict(list)
    for score in run.scores:
        by_result[(score.target, score.component, score.scorer)].append(score)

    token_totals = [t.total_tokens for t in run.traces if t.total_tokens is not None]
    lines = [
        "# Touchstone evaluation report",
        "",
        f"- Run: `{run.id}`",
        f"- Dataset: `{run.dataset}`",
        f"- Created: {run.created_at.isoformat()}",
        f"- Cases: {len({trace.case_id for trace in run.traces})}",
        f"- Targets: {', '.join(run.targets)}",
        f"- Cached traces: {sum(trace.cached for trace in run.traces)}",
    ]
    if token_totals:
        lines.append(f"- Total tokens: {sum(token_totals)} (mean {sum(token_totals) / len(token_totals):.1f}/trace)")
    lines.extend([
        "",
        "## Summary",
        "",
        "| Target | Component | Scorer | Passed | Total | Pass rate | Mean value |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for (target, component, scorer), scores in sorted(by_result.items()):
        passed = sum(score.passed for score in scores)
        rate = passed / len(scores) * 100 if scores else 0
        values = [score.value for score in scores if score.value is not None]
        mean_value = f"{sum(values) / len(values):.3f}" if values else "-"
        lines.append(
            f"| {_cell(target)} | {component} | {scorer} | {passed} | {len(scores)} "
            f"| {rate:.1f}% | {mean_value} |"
        )

    reliability = summarize_reliability(run.scores)
    if reliability:
        lines.extend(["", "## Reliability (pass@k and pass^k)", ""])
        lines.extend([
            "| Target | Component | Scorer | Cases | Trials | pass@k | pass^k |",
            "| --- | --- | --- | ---: | ---: | --- | --- |",
        ])
        for rel in reliability:
            at_k_str = ", ".join(f"@{k}={v:.1%}" for k, v in rel.pass_at_k.items())
            pow_k_str = ", ".join(f"^{k}={v:.1%}" for k, v in rel.pass_power_k.items())
            trials_label = (
                str(rel.min_trials)
                if rel.min_trials == rel.max_trials
                else f"{rel.min_trials}-{rel.max_trials}"
            )
            lines.append(
                f"| {_cell(rel.target)} | {rel.component} | {rel.scorer} | {rel.cases} "
                f"| {trials_label} | {at_k_str} | {pow_k_str} |"
            )

    lines.extend(["", "## Case results", ""])
    lines.extend([
        "| Target | Component | Case | Scorer | Result | Value | Latency (ms) | Details |",
        "| --- | --- | --- | --- | --- | ---: | ---: | --- |",
    ])
    for score in run.scores:
        trace = traces[score.trace_id]
        details = _cell(score.details)
        value = f"{score.value:.3f}" if score.value is not None else "-"
        lines.append(
            f"| {_cell(score.target)} | {score.component} | {_cell(score.case_id)} "
            f"| {score.scorer} | {'PASS' if score.passed else 'FAIL'} | {value} "
            f"| {trace.duration_ms:.1f} | {details} |"
        )

    lines.extend(["", "## Trace artifacts", ""])
    lines.extend([
        "| Target | Case | Kind | Retrieved document IDs | Agent tool calls | Final state |",
        "| --- | --- | --- | --- | --- | --- |",
    ])
    for trace in run.traces:
        documents = ", ".join(document.id for document in trace.retrieved_documents) or "-"
        tools = ", ".join(
            f"{step.tool_name} ({step.status})" for step in trace.agent_steps
        ) or "-"
        state = json.dumps(trace.final_state, sort_keys=True) if trace.final_state else "-"
        lines.append(
            f"| {_cell(trace.target)} | {_cell(trace.case_id)} | {trace.target_kind} "
            f"| {_cell(documents)} | {_cell(tools)} | {_cell(state)} |"
        )
    calibration = judge_calibration(run.scores)
    if calibration:
        lines.extend(["", "## Judge calibration", ""])
        lines.extend([
            "| Target | Human-labeled cases | MAE | Mean bias | Brier score |",
            "| --- | ---: | ---: | ---: | ---: |",
        ])
        for metrics in calibration:
            lines.append(
                f"| {_cell(metrics.target)} | {metrics.samples} "
                f"| {metrics.mean_absolute_error:.3f} | {metrics.mean_bias:.3f} "
                f"| {metrics.brier_score:.3f} |"
            )

    ppi_rows = ppi_calibration(run.scores)
    rg_rows = rogan_gladen_calibration(run.scores)
    if ppi_rows:
        lines.extend(["", "## Calibrated judge estimates (PPI++)", ""])
        lines.extend([
            "| Target | Component | Labeled | Unlabeled | Naive judge | PPI++ estimate | 95% CI | Lambda | Eff. sample mult |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |",
        ])
        for row in ppi_rows:
            mult = (
                f"{row.effective_sample_multiplier:.2f}x"
                if row.effective_sample_multiplier is not None
                else "-"
            )
            lines.append(
                f"| {_cell(row.target)} | {row.component} | {row.n_labeled} | {row.n_unlabeled} "
                f"| {row.naive_judge_mean:.3f} | {row.ppi_estimate:.3f} "
                f"| [{row.ci_low:.3f}, {row.ci_high:.3f}] | {row.lambda_hat:.3f} | {mult} |"
            )
    if rg_rows:
        lines.extend(["", "## Binary judge calibration (Rogan-Gladen)", ""])
        lines.extend([
            "| Target | Component | Labeled | TPR | TNR | Youden J | Observed pass | Corrected pass | 95% CI | Status |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
        ])
        for row in rg_rows:
            tpr = f"{row.tpr:.3f}" if row.tpr is not None else "-"
            tnr = f"{row.tnr:.3f}" if row.tnr is not None else "-"
            yj = f"{row.youden_j:.3f}" if row.youden_j is not None else "-"
            corr = (
                f"{row.corrected_pass_rate:.1%}"
                if row.corrected_pass_rate is not None
                else "-"
            )
            ci = (
                f"[{row.ci_low:.1%}, {row.ci_high:.1%}]"
                if row.ci_low is not None and row.ci_high is not None
                else "-"
            )
            status = "CERTIFIED" if row.is_valid else f"UNVERIFIED ({row.warning})"
            lines.append(
                f"| {_cell(row.target)} | {row.component} | {row.n_labeled} | {tpr} | {tnr} "
                f"| {yj} | {row.observed_pass_rate:.1%} | {corr} | {ci} | {_cell(status)} |"
            )

    lines.append("")
    return "\n".join(lines)


def render_comparison_markdown(comparisons: Sequence[PairedComparison]) -> str:
    if not comparisons:
        return "# Touchstone paired comparison\n\nNo shared metrics found.\n"

    first = comparisons[0]
    lines = [
        "# Touchstone paired comparison",
        "",
        f"- Baseline target: `{first.baseline_target}`",
        f"- Candidate target: `{first.candidate_target}`",
        f"- Multiple-comparison correction: Holm-Bonferroni across {first.comparison_family_size} shared (component, scorer) metric(s)",
        "",
        "## Paired metric deltas",
        "",
        "| Component | Scorer | Cases | Clusters | Baseline | Candidate | Delta | 95% CI | p-value | Holm p-adj | MDE@80% | pass^k |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- |",
    ]
    for c in comparisons:
        pk_str = (
            f"{c.baseline_pass_power_k:.1%} -> {c.candidate_pass_power_k:.1%} (k={c.reliability_k})"
            if c.baseline_pass_power_k is not None and c.candidate_pass_power_k is not None
            else "-"
        )
        lines.append(
            f"| {c.component} | {c.scorer} | {c.n_cases} | {c.n_clusters} "
            f"| {c.baseline_rate:.1%} | {c.candidate_rate:.1%} | {c.delta:+.1%} "
            f"| [{c.ci_low:+.1%}, {c.ci_high:+.1%}] | {c.p_value:.4f} | {c.p_value_adjusted:.4f} "
            f"| {c.mde_80:.1%} | {pk_str} |"
        )

    lines.extend(["", "## Paired case flips", ""])
    lines.extend([
        "| Component | Scorer | Both pass | Pass -> Fail | Fail -> Pass | Both fail | Regressed cases | Improved cases |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ])
    for c in comparisons:
        reg = ", ".join(c.regressed_cases[:10]) or "-"
        if len(c.regressed_cases) > 10:
            reg += f" (+{len(c.regressed_cases) - 10} more)"
        imp = ", ".join(c.improved_cases[:10]) or "-"
        if len(c.improved_cases) > 10:
            imp += f" (+{len(c.improved_cases) - 10} more)"
        lines.append(
            f"| {c.component} | {c.scorer} | {c.both_pass} | {c.baseline_only_pass} "
            f"| {c.candidate_only_pass} | {c.both_fail} | {_cell(reg)} | {_cell(imp)} |"
        )

    if any(c.baseline_mean_ms is not None or c.baseline_mean_tokens is not None for c in comparisons):
        lines.extend(["", "## Operational deltas (latency and tokens)", ""])
        lines.extend([
            "| Component | Scorer | Baseline latency (ms) | Candidate latency (ms) | Baseline tokens | Candidate tokens |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ])
        for c in comparisons:
            b_ms = f"{c.baseline_mean_ms:.1f}" if c.baseline_mean_ms is not None else "-"
            c_ms = f"{c.candidate_mean_ms:.1f}" if c.candidate_mean_ms is not None else "-"
            b_tok = f"{c.baseline_mean_tokens:.1f}" if c.baseline_mean_tokens is not None else "-"
            c_tok = f"{c.candidate_mean_tokens:.1f}" if c.candidate_mean_tokens is not None else "-"
            lines.append(
                f"| {c.component} | {c.scorer} | {b_ms} | {c_ms} | {b_tok} | {c_tok} |"
            )

    lines.append("")
    return "\n".join(lines)


def render_gate_markdown(
    overall: GateVerdict,
    results: Sequence[SequentialGateResult],
    *,
    baseline_label: str,
    candidate_label: str,
) -> str:
    sampling_mode = results[0].sampling_mode if results else "dataset_order"
    seed_label = str(results[0].seed) if (results and results[0].seed is not None) else "none"
    lines = [
        f"# Touchstone sequential release gate: {overall}",
        "",
        f"- Baseline: `{baseline_label}`",
        f"- Candidate: `{candidate_label}`",
        f"- Overall verdict: **{overall}**",
        f"- Case sampling: `{sampling_mode}` (seed: `{seed_label}`)",
        "",
        "## Anytime-valid metric gates",
        "",
        "| Component | Scorer | Verdict | Cases | Saved | Mean delta | Tolerance | Anytime CS | e_pass | e_fail | Threshold |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |",
    ]
    for r in results:
        lines.append(
            f"| {r.component} | {r.scorer} | **{r.verdict}** | {r.cases_evaluated}/{r.total_cases} "
            f"| {r.calls_saved_pct:.1f}% | {r.mean_delta:+.1%} | -{r.max_regression:.1%} "
            f"| [{r.cs_low:+.1%}, {r.cs_high:+.1%}] | {r.e_value_pass:.2f} | {r.e_value_fail:.2f} "
            f"| {r.e_threshold:.1f} |"
        )

    uncertain = [r for r in results if r.verdict == "UNCERTAIN"]
    if uncertain:
        lines.extend([
            "",
            "## Sample-size planning estimates (UNCERTAIN metrics)",
            "",
            "> **Note:** Heuristic planning estimates (combining the zero-noise sequential stopping floor with a variance-adjusted approximation), not a formal power certificate.",
            "",
        ])
        for r in uncertain:
            rec = (
                f"~{r.recommended_total_cases} paired cases (planning estimate)"
                if r.recommended_total_cases is not None
                else "more paired cases"
            )
            lines.append(
                f"- `{r.component}/{r.scorer}`: budget exhausted at {r.cases_evaluated} cases "
                f"(anytime CS `[{r.cs_low:+.1%}, {r.cs_high:+.1%}]`); plan for at least {rec}."
            )

    regressed_any = [r for r in results if r.regressed_cases]
    if regressed_any:
        lines.extend(["", "## Observed case regressions", ""])
        for r in regressed_any:
            sample = ", ".join(r.regressed_cases[:15])
            extra = (
                f" (+{len(r.regressed_cases) - 15} more)"
                if len(r.regressed_cases) > 15
                else ""
            )
            lines.append(f"- `{r.component}/{r.scorer}`: {sample}{extra}")

    lines.append("")
    return "\n".join(lines)


def render_metamorphic_markdown(
    summaries: Sequence[MetamorphicSummary],
    results: Sequence[MetamorphicResult],
) -> str:
    lines = [
        "# Touchstone metamorphic invariance report",
        "",
        "## Probe summary",
        "",
        "| Target | Probe | Passed | Total | Violation rate | Violated cases |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for s in summaries:
        violated = ", ".join(s.violated_cases[:10]) or "-"
        if len(s.violated_cases) > 10:
            violated += f" (+{len(s.violated_cases) - 10} more)"
        lines.append(
            f"| {_cell(s.target)} | {s.probe} | {s.passed} | {s.total} "
            f"| {s.violation_rate:.1%} | {_cell(violated)} |"
        )

    failures = [r for r in results if not r.invariant_held]
    if failures:
        lines.extend(["", "## Invariance violations", ""])
        lines.extend([
            "| Target | Probe | Case | Details |",
            "| --- | --- | --- | --- |",
        ])
        for r in failures:
            lines.append(
                f"| {_cell(r.target)} | {r.probe} | {_cell(r.case_id)} | {_cell(r.details)} |"
            )

    lines.append("")
    return "\n".join(lines)


def render_mcp_drift_markdown(
    baseline_label: str,
    candidate_label: str,
    drifts: Sequence[McpToolDrift],
) -> str:
    lines = [
        "# Touchstone MCP tools/list contract drift report",
        "",
        f"- Baseline snapshot: `{baseline_label}`",
        f"- Candidate snapshot: `{candidate_label}`",
        f"- Drifts detected: {len(drifts)}",
        "",
    ]
    if not drifts:
        lines.append("No schema or description drift detected across MCP `tools/list`.")
        lines.append("")
        return "\n".join(lines)

    lines.extend([
        "| Tool | Change type | Severity | Details |",
        "| --- | --- | --- | --- |",
    ])
    for d in drifts:
        lines.append(
            f"| {_cell(d.tool_name)} | {d.change_type} | **{d.severity}** | {_cell(d.details)} |"
        )
    lines.append("")
    return "\n".join(lines)


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def write_report(run: Run, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(run), encoding="utf-8")


def write_text_report(content: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
