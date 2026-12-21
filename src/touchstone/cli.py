from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from touchstone.component_targets import build_target
from touchstone.dataset import load_dataset
from touchstone.report import write_report
from touchstone.runner import evaluate, write_jsonl, write_sqlite
from touchstone.scorers import build_scorer


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="touchstone")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="evaluate a JSONL dataset")
    run_parser.add_argument("--dataset", required=True, type=Path)
    run_parser.add_argument(
        "--target", required=True, action="append", type=Path,
        help="target JSON config; repeat to evaluate multiple models",
    )
    run_parser.add_argument(
        "--scorers", required=True,
        help=(
            "comma-separated scorer names: exact,contains,regex,recall@k,precision@k,"
            "mrr,task-success,tool-validity,step-efficiency,loop-detection"
        ),
    )
    run_parser.add_argument("--out", required=True, type=Path, help="Markdown report path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cases = load_dataset(args.dataset)
        target_configs = []
        for path in args.target:
            config_data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(config_data, dict):
                raise ValueError(f"{path}: target config must be a JSON object")
            target_configs.append(build_target(config_data))
        names = [target.name for target in target_configs]
        if len(set(names)) != len(names):
            raise ValueError("target names must be unique")
        scorer_names = [name.strip() for name in args.scorers.split(",") if name.strip()]
        if not scorer_names:
            raise ValueError("provide at least one scorer")
        scorers = [build_scorer(name) for name in dict.fromkeys(scorer_names)]
        run = evaluate(cases, target_configs, scorers, str(args.dataset))

        report_path = args.out
        write_report(run, report_path)
        write_jsonl(run, report_path.with_suffix(".jsonl"))
        write_sqlite(run, report_path.with_suffix(".sqlite3"))
    except (OSError, ValueError, json.JSONDecodeError, ValidationError) as exc:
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
