import json
from collections import defaultdict
from pathlib import Path

from touchstone.calibration import judge_calibration
from touchstone.models import Run, Score


def render_markdown(run: Run) -> str:
    traces = {trace.id: trace for trace in run.traces}
    by_result: dict[tuple[str, str, str], list[Score]] = defaultdict(list)
    for score in run.scores:
        by_result[(score.target, score.component, score.scorer)].append(score)

    lines = [
        "# Touchstone evaluation report",
        "",
        f"- Run: `{run.id}`",
        f"- Dataset: `{run.dataset}`",
        f"- Created: {run.created_at.isoformat()}",
        f"- Cases: {len({trace.case_id for trace in run.traces})}",
        f"- Targets: {', '.join(run.targets)}",
        f"- Cached traces: {sum(trace.cached for trace in run.traces)}",
        "",
        "## Summary",
        "",
        "| Target | Component | Scorer | Passed | Total | Pass rate | Mean value |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for (target, component, scorer), scores in sorted(by_result.items()):
        passed = sum(score.passed for score in scores)
        rate = passed / len(scores) * 100 if scores else 0
        values = [score.value for score in scores if score.value is not None]
        mean_value = f"{sum(values) / len(values):.3f}" if values else "-"
        lines.append(
            f"| {_cell(target)} | {component} | {scorer} | {passed} | {len(scores)} "
            f"| {rate:.1f}% | {mean_value} |"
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
    lines.append("")
    return "\n".join(lines)


def _cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ")


def write_report(run: Run, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(run), encoding="utf-8")
