from __future__ import annotations

import argparse
import dataclasses
import json
import sqlite3
import sys
from pathlib import Path

from pydantic import ValidationError

from touchstone.cache import CachedTarget, SQLiteTraceCache
from touchstone.component_targets import build_target
from touchstone.dataset import load_dataset
from touchstone.html_report import render_trajectory_diff_html, write_html_report
from touchstone.judges import JudgeConfig, LlmJudgeScorer
from touchstone.metamorphic import BUILTIN_PROBES, build_probe, run_metamorphic_suite
from touchstone.models import Run
from touchstone.protocol_targets import diff_mcp_snapshots, snapshot_mcp_tools
from touchstone.report import (
    render_comparison_markdown,
    render_gate_markdown,
    render_mcp_drift_markdown,
    render_metamorphic_markdown,
    write_report,
    write_text_report,
)
from touchstone.runner import (
    evaluate,
    load_run_records,
    load_traces,
    replay,
    write_jsonl,
    write_sqlite,
)
from touchstone.scorers import build_scorer
from touchstone.stats import compare_runs, gate_live_targets, gate_offline_runs


_SCORER_HELP = (
    "comma-separated scorer names: exact,contains,regex,recall@k,precision@k,"
    "mrr,task-success,tool-validity,step-efficiency,loop-detection,llm-judge, "
    "or an installed touchstone.scorers entry point"
)
_PROBE_HELP = f"comma-separated metamorphic probes: {', '.join(sorted(BUILTIN_PROBES))}"


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="touchstone")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="evaluate a JSONL dataset")
    run_parser.add_argument("--dataset", required=True, type=Path)
    run_parser.add_argument(
        "--target", required=True, action="append", type=Path,
        help="target JSON config; repeat to evaluate multiple targets",
    )
    run_parser.add_argument("--scorers", required=True, help=_SCORER_HELP)
    run_parser.add_argument(
        "--judge-config", type=Path,
        help="JSON config for the OpenAI-compatible LLM judge endpoint",
    )
    run_parser.add_argument(
        "--cache", type=Path,
        help="optional SQLite cache for successful target traces",
    )
    run_parser.add_argument(
        "--trials", type=int, default=1,
        help="independent trials per case per target for pass@k and pass^k (default: 1)",
    )
    run_parser.add_argument(
        "--concurrency", type=int, default=1,
        help="worker threads for parallel target execution (default: 1)",
    )
    run_parser.add_argument("--out", required=True, type=Path, help="Markdown report path")

    replay_parser = subparsers.add_parser(
        "replay", help="rescore recorded traces without calling targets"
    )
    replay_parser.add_argument("--dataset", required=True, type=Path)
    replay_parser.add_argument(
        "--traces", required=True, type=Path,
        help="JSONL results file produced by touchstone run",
    )
    replay_parser.add_argument("--scorers", required=True, help=_SCORER_HELP)
    replay_parser.add_argument("--out", required=True, type=Path, help="Markdown report path")

    compare_parser = subparsers.add_parser(
        "compare", help="paired statistical comparison of baseline vs candidate JSONL runs"
    )
    compare_parser.add_argument("--baseline", required=True, type=Path)
    compare_parser.add_argument("--candidate", required=True, type=Path)
    compare_parser.add_argument("--baseline-target", default=None)
    compare_parser.add_argument("--candidate-target", default=None)
    compare_parser.add_argument("--alpha", type=float, default=0.05)
    compare_parser.add_argument("--out", required=True, type=Path, help="Markdown report path")
    compare_parser.add_argument(
        "--html", type=Path, default=None,
        help="optional single-file static HTML trajectory diff & failure-tagging report path",
    )

    gate_parser = subparsers.add_parser(
        "gate",
        help="anytime-valid 3-way sequential CI release gate (exit 0=PASS, 1=FAIL, 3=UNCERTAIN)",
    )
    gate_parser.add_argument("--dataset", type=Path, help="dataset JSONL (live mode)")
    gate_parser.add_argument("--baseline", type=Path, help="baseline target JSON (live mode)")
    gate_parser.add_argument("--candidate", type=Path, help="candidate target JSON (live mode)")
    gate_parser.add_argument("--scorers", help=_SCORER_HELP)
    gate_parser.add_argument("--judge-config", type=Path)
    gate_parser.add_argument("--cache", type=Path)
    gate_parser.add_argument("--trials", type=int, default=1)
    gate_parser.add_argument(
        "--baseline-traces", type=Path,
        help="recorded baseline results JSONL (offline mode)",
    )
    gate_parser.add_argument(
        "--candidate-traces", type=Path,
        help="recorded candidate results JSONL (offline mode)",
    )
    gate_parser.add_argument("--baseline-target", default=None)
    gate_parser.add_argument("--candidate-target", default=None)
    gate_parser.add_argument(
        "--max-regression", type=float, default=0.02,
        help="maximum tolerable pass-rate drop before FAIL (default: 0.02)",
    )
    gate_parser.add_argument("--alpha", type=float, default=0.05)
    gate_parser.add_argument("--min-cases", type=int, default=10)
    gate_parser.add_argument("--batch-size", type=int, default=None)
    gate_parser.add_argument(
        "--seed", type=int, default=0,
        help="deterministic RNG seed for representative case shuffling (default: 0)",
    )
    gate_parser.add_argument(
        "--no-shuffle", action="store_true",
        help="evaluate cases in raw dataset/ID order instead of seeded shuffling",
    )
    gate_parser.add_argument("--out", required=True, type=Path, help="Markdown report path")
    gate_parser.add_argument(
        "--html", type=Path, default=None,
        help="optional single-file static HTML trajectory diff & failure-tagging report path",
    )

    meta_parser = subparsers.add_parser(
        "metamorphic",
        help="oracle-free metamorphic invariance testing (paraphrase, RAG distractor, effect non-interference)",
    )
    meta_parser.add_argument("--dataset", required=True, type=Path)
    meta_parser.add_argument("--target", required=True, action="append", type=Path)
    meta_parser.add_argument("--probes", required=True, help=_PROBE_HELP)
    meta_parser.add_argument(
        "--max-violation-rate", type=float, default=0.0,
        help="exit 1 if any probe violation rate exceeds this threshold (default: 0.0)",
    )
    meta_parser.add_argument("--out", required=True, type=Path, help="Markdown report path")

    mcp_snap_parser = subparsers.add_parser(
        "mcp-snapshot",
        help="capture canonical SHA-256 hashes of MCP tools/list schemas and descriptions",
    )
    mcp_snap_parser.add_argument("--endpoint", required=True)
    mcp_snap_parser.add_argument("--api-key-env", default=None)
    mcp_snap_parser.add_argument("--timeout-seconds", type=float, default=60.0)
    mcp_snap_parser.add_argument("--out", required=True, type=Path, help="Snapshot JSON path")

    mcp_diff_parser = subparsers.add_parser(
        "mcp-diff",
        help="diff two MCP tools/list snapshots for breaking schema or silent description drift",
    )
    mcp_diff_parser.add_argument("--baseline", required=True, type=Path)
    mcp_diff_parser.add_argument("--candidate", required=True, type=Path)
    mcp_diff_parser.add_argument(
        "--fail-on-description-drift", action="store_true",
        help="also exit 1 on silent tool description edits (default fails only on breaking schema/removals)",
    )
    mcp_diff_parser.add_argument("--out", required=True, type=Path, help="Markdown report path")
    return parser


def _csv_names(value: str, label: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    if not names:
        raise ValueError(f"provide at least one {label}")
    return list(dict.fromkeys(names))


def _load_target_config(path: Path):
    config_data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(config_data, dict):
        raise ValueError(f"{path}: target config must be a JSON object")
    return build_target(config_data)


def _build_scorers(scorer_names: list[str], judge_config_path: Path | None):
    uses_judge = "llm-judge" in scorer_names
    if uses_judge and not judge_config_path:
        raise ValueError("--judge-config is required when using llm-judge")
    if judge_config_path and not uses_judge:
        raise ValueError("--judge-config requires llm-judge in --scorers")
    judge_config = (
        JudgeConfig.model_validate_json(
            judge_config_path.read_text(encoding="utf-8")
        )
        if judge_config_path
        else None
    )
    return [
        LlmJudgeScorer(judge_config) if name == "llm-judge"
        else build_scorer(name)
        for name in scorer_names
    ]


def _write_outputs(run: Run, report_path: Path) -> None:
    write_report(run, report_path)
    write_jsonl(run, report_path.with_suffix(".jsonl"))
    write_sqlite(run, report_path.with_suffix(".sqlite3"))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "run":
            cases = load_dataset(args.dataset)
            target_configs = [_load_target_config(path) for path in args.target]
            names = [target.name for target in target_configs]
            if len(set(names)) != len(names):
                raise ValueError("target names must be unique")
            scorers = _build_scorers(_csv_names(args.scorers, "scorer"), args.judge_config)
            targets = target_configs
            if args.cache:
                cache = SQLiteTraceCache(args.cache)
                targets = [CachedTarget(target, cache) for target in target_configs]
            run = evaluate(
                cases,
                targets,
                scorers,
                str(args.dataset),
                trials=args.trials,
                concurrency=args.concurrency,
            )
            _write_outputs(run, args.out)
            print(f"Report: {args.out}")
            print(f"Traces and scores: {args.out.with_suffix('.jsonl')}")
            print(f"SQLite results: {args.out.with_suffix('.sqlite3')}")
            if any(trace.error for trace in run.traces):
                return 1
            if not run.scores:
                print(
                    "touchstone: no selected scorer matches any target component",
                    file=sys.stderr,
                )
                return 2
            return 1 if any(not score.passed for score in run.scores) else 0

        if args.command == "replay":
            cases = load_dataset(args.dataset)
            scorer_names = _csv_names(args.scorers, "scorer")
            if "llm-judge" in scorer_names:
                raise ValueError(
                    "llm-judge cannot be used with replay because it calls a remote judge"
                )
            scorers = [build_scorer(name) for name in scorer_names]
            run = replay(
                cases,
                load_traces(args.traces),
                scorers,
                str(args.dataset),
            )
            _write_outputs(run, args.out)
            print(f"Report: {args.out}")
            print(f"Traces and scores: {args.out.with_suffix('.jsonl')}")
            print(f"SQLite results: {args.out.with_suffix('.sqlite3')}")
            if any(trace.error for trace in run.traces):
                return 1
            if not run.scores:
                print(
                    "touchstone: no selected scorer matches any target component",
                    file=sys.stderr,
                )
                return 2
            return 1 if any(not score.passed for score in run.scores) else 0

        if args.command == "compare":
            base_traces, base_scores = load_run_records(args.baseline)
            cand_traces, cand_scores = load_run_records(args.candidate)
            comparisons = compare_runs(
                base_traces,
                base_scores,
                cand_traces,
                cand_scores,
                baseline_target=args.baseline_target,
                candidate_target=args.candidate_target,
                alpha=args.alpha,
            )
            md = render_comparison_markdown(comparisons)
            write_text_report(md, args.out)
            args.out.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "comparisons": [dataclasses.asdict(c) for c in comparisons],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"Comparison report: {args.out}")
            print(f"Comparison JSON: {args.out.with_suffix('.json')}")
            if args.html and comparisons:
                html_doc = render_trajectory_diff_html(
                    title="Touchstone Trajectory Diff & Failure Tagger",
                    baseline_label=comparisons[0].baseline_target,
                    candidate_label=comparisons[0].candidate_target,
                    baseline_traces=base_traces,
                    baseline_scores=base_scores,
                    candidate_traces=cand_traces,
                    candidate_scores=cand_scores,
                    comparisons=comparisons,
                )
                write_html_report(html_doc, args.html)
                print(f"Interactive HTML diff: {args.html}")
            return 0

        if args.command == "gate":
            offline_mode = bool(args.baseline_traces or args.candidate_traces)
            live_mode = bool(args.dataset or args.baseline or args.candidate)
            if offline_mode and live_mode:
                raise ValueError(
                    "choose either offline mode (--baseline-traces/--candidate-traces) "
                    "or live mode (--dataset/--baseline/--candidate/--scorers), not both"
                )
            if not offline_mode and not live_mode:
                raise ValueError(
                    "provide either --baseline-traces/--candidate-traces or "
                    "--dataset/--baseline/--candidate/--scorers"
                )

            if offline_mode:
                if not args.baseline_traces or not args.candidate_traces:
                    raise ValueError(
                        "offline gate requires both --baseline-traces and --candidate-traces"
                    )
                base_traces, base_scores = load_run_records(args.baseline_traces)
                cand_traces, cand_scores = load_run_records(args.candidate_traces)
                strata_map = {
                    t.case_id: t.cluster_id
                    for t in base_traces
                    if t.cluster_id is not None
                } or None
                overall, results = gate_offline_runs(
                    base_scores,
                    cand_scores,
                    baseline_target=args.baseline_target,
                    candidate_target=args.candidate_target,
                    max_regression=args.max_regression,
                    alpha=args.alpha,
                    min_cases=args.min_cases,
                    batch_size=args.batch_size or 1,
                    shuffle=not args.no_shuffle,
                    seed=args.seed,
                    strata_map=strata_map,
                )
                base_label = args.baseline_target or sorted({s.target for s in base_scores})[0]
                cand_label = args.candidate_target or sorted({s.target for s in cand_scores})[0]
            else:
                if not (args.dataset and args.baseline and args.candidate and args.scorers):
                    raise ValueError(
                        "live gate requires --dataset, --baseline, --candidate, and --scorers"
                    )
                cases = load_dataset(args.dataset)
                base_target = _load_target_config(args.baseline)
                cand_target = _load_target_config(args.candidate)
                if base_target.name == cand_target.name:
                    raise ValueError("baseline and candidate target names must differ")
                scorers = _build_scorers(_csv_names(args.scorers, "scorer"), args.judge_config)
                if args.cache:
                    cache = SQLiteTraceCache(args.cache)
                    base_target = CachedTarget(base_target, cache)
                    cand_target = CachedTarget(cand_target, cache)
                overall, results, traces, scores = gate_live_targets(
                    cases,
                    base_target,
                    cand_target,
                    scorers,
                    max_regression=args.max_regression,
                    alpha=args.alpha,
                    min_cases=args.min_cases,
                    batch_size=args.batch_size or 5,
                    trials=args.trials,
                    shuffle=not args.no_shuffle,
                    seed=args.seed,
                )
                gate_run = Run(
                    dataset=str(args.dataset),
                    targets=[base_target.name, cand_target.name],
                    traces=traces,
                    scores=scores,
                )
                write_jsonl(gate_run, args.out.with_suffix(".jsonl"))
                base_label = base_target.name
                cand_label = cand_target.name
                base_traces = [t for t in traces if t.target == base_label]
                cand_traces = [t for t in traces if t.target == cand_label]
                base_scores = [s for s in scores if s.target == base_label]
                cand_scores = [s for s in scores if s.target == cand_label]

            md = render_gate_markdown(
                overall,
                results,
                baseline_label=base_label,
                candidate_label=cand_label,
            )
            write_text_report(md, args.out)
            args.out.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "verdict": overall,
                        "results": [dataclasses.asdict(r) for r in results],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"Gate verdict: {overall}")
            print(f"Gate report: {args.out}")
            print(f"Gate JSON: {args.out.with_suffix('.json')}")
            if args.html:
                html_doc = render_trajectory_diff_html(
                    title=f"Touchstone Release Gate: {overall}",
                    baseline_label=base_label,
                    candidate_label=cand_label,
                    baseline_traces=base_traces,
                    baseline_scores=base_scores,
                    candidate_traces=cand_traces,
                    candidate_scores=cand_scores,
                    gate_verdict=overall,
                    gate_results=results,
                )
                write_html_report(html_doc, args.html)
                print(f"Interactive HTML diff: {args.html}")
            if overall == "PASS":
                return 0
            if overall == "FAIL":
                return 1
            return 3

        if args.command == "metamorphic":
            cases = load_dataset(args.dataset)
            targets = [_load_target_config(path) for path in args.target]
            probes = [build_probe(name) for name in _csv_names(args.probes, "probe")]
            results, summaries = run_metamorphic_suite(cases, targets, probes)
            md = render_metamorphic_markdown(summaries, results)
            write_text_report(md, args.out)
            args.out.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "summaries": [dataclasses.asdict(s) for s in summaries],
                        "results": [dataclasses.asdict(r) for r in results],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"Metamorphic report: {args.out}")
            return (
                1
                if any(s.violation_rate > args.max_violation_rate for s in summaries)
                else 0
            )

        if args.command == "mcp-snapshot":
            snapshot = snapshot_mcp_tools(
                args.endpoint,
                api_key_env=args.api_key_env,
                timeout_seconds=args.timeout_seconds,
            )
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
            print(f"MCP snapshot ({snapshot['tool_count']} tools): {args.out}")
            return 0

        if args.command == "mcp-diff":
            baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
            candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
            drifts = diff_mcp_snapshots(baseline, candidate)
            md = render_mcp_drift_markdown(
                str(args.baseline), str(args.candidate), drifts
            )
            write_text_report(md, args.out)
            args.out.with_suffix(".json").write_text(
                json.dumps(
                    {
                        "schema_version": "1.0",
                        "drifts": [dataclasses.asdict(d) for d in drifts],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"MCP drift report ({len(drifts)} drift(s)): {args.out}")
            has_breaking = any(d.severity == "breaking" for d in drifts)
            has_desc = any(d.severity == "behavioral_risk" for d in drifts)
            if has_breaking or (args.fail_on_description_drift and has_desc):
                return 1
            return 0

    except (OSError, ValueError, json.JSONDecodeError, ValidationError, sqlite3.Error) as exc:
        print(f"touchstone: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
