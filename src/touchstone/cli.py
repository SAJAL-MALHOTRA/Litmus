from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from pydantic import ValidationError

from touchstone.cache import CachedTarget, SQLiteTraceCache
from touchstone.component_targets import build_target
from touchstone.dataset import load_dataset
from touchstone.judges import JudgeConfig, LlmJudgeScorer
from touchstone.report import write_report
from touchstone.runner import evaluate, load_traces, replay, write_jsonl, write_sqlite
from touchstone.scorers import build_scorer


_SCORER_HELP = (
    "comma-separated scorer names: exact,contains,regex,recall@k,precision@k,"
    "mrr,task-success,tool-validity,step-efficiency,loop-detection,llm-judge, "
    "or an installed touchstone.scorers entry point"
)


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
    return parser


def _scorer_names(value: str) -> list[str]:
    names = [name.strip() for name in value.split(",") if name.strip()]
    if not names:
        raise ValueError("provide at least one scorer")
    return list(dict.fromkeys(names))


def _write_outputs(run, report_path: Path) -> None:
    write_report(run, report_path)
    write_jsonl(run, report_path.with_suffix(".jsonl"))
    write_sqlite(run, report_path.with_suffix(".sqlite3"))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cases = load_dataset(args.dataset)
        if args.command == "run":
            target_configs = []
            for path in args.target:
                config_data = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(config_data, dict):
                    raise ValueError(f"{path}: target config must be a JSON object")
                target_configs.append(build_target(config_data))
            names = [target.name for target in target_configs]
            if len(set(names)) != len(names):
                raise ValueError("target names must be unique")
            scorer_names = _scorer_names(args.scorers)
            uses_judge = "llm-judge" in scorer_names
            if uses_judge and not args.judge_config:
                raise ValueError("--judge-config is required when using llm-judge")
            if args.judge_config and not uses_judge:
                raise ValueError("--judge-config requires llm-judge in --scorers")
            judge_config = (
                JudgeConfig.model_validate_json(
                    args.judge_config.read_text(encoding="utf-8")
                )
                if args.judge_config
                else None
            )
            scorers = [
                LlmJudgeScorer(judge_config) if name == "llm-judge"
                else build_scorer(name)
                for name in scorer_names
            ]
            targets = target_configs
            if args.cache:
                cache = SQLiteTraceCache(args.cache)
                targets = [CachedTarget(target, cache) for target in target_configs]
            run = evaluate(cases, targets, scorers, str(args.dataset))
        else:
            scorer_names = _scorer_names(args.scorers)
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

        report_path = args.out
        _write_outputs(run, report_path)
    except (OSError, ValueError, json.JSONDecodeError, ValidationError, sqlite3.Error) as exc:
        print(f"touchstone: {exc}", file=sys.stderr)
        return 2

    print(f"Report: {report_path}")
    print(f"Traces and scores: {report_path.with_suffix('.jsonl')}")
    print(f"SQLite results: {report_path.with_suffix('.sqlite3')}")
    if any(trace.error for trace in run.traces):
        return 1
    if not run.scores:
        print(
            "touchstone: no selected scorer matches any target component",
            file=sys.stderr,
        )
        return 2
    return 1 if any(not score.passed for score in run.scores) else 0


if __name__ == "__main__":
    raise SystemExit(main())
