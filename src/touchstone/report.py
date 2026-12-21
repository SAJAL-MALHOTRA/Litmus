from collections import defaultdict
from pathlib import Path

from touchstone.models import Run, Score


def render_markdown(run: Run) -> str:
    traces = {trace.id: trace for trace in run.traces}
    by_result: dict[tuple[str, str], list[Score]] = defaultdict(list)
    for score in run.scores:
        by_result[(score.target, score.scorer)].append(score)

    lines = [
        "# Touchstone evaluation report",
        "",
        f"- Run: `{run.id}`",
        f"- Dataset: `{run.dataset}`",
        f"- Created: {run.created_at.isoformat()}",
        f"- Cases: {len({trace.case_id for trace in run.traces})}",
        f"- Targets: {', '.join(run.targets)}",
        "",
        "## Summary",
        "",
        "| Target | Scorer | Passed | Total | Pass rate |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for (target, scorer), scores in sorted(by_result.items()):
        passed = sum(score.passed for score in scores)
        rate = passed / len(scores) * 100 if scores else 0
        lines.append(f"| {target} | {scorer} | {passed} | {len(scores)} | {rate:.1f}% |")

    lines.extend(["", "## Case results", ""])
    lines.extend([
        "| Target | Case | Scorer | Result | Latency (ms) | Details |",
        "| --- | --- | --- | --- | ---: | --- |",
    ])
    for score in run.scores:
        trace = traces[score.trace_id]
        details = score.details.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {score.target} | {score.case_id} | {score.scorer} "
            f"| {'PASS' if score.passed else 'FAIL'} | {trace.duration_ms:.1f} | {details} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_report(run: Run, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(run), encoding="utf-8")
