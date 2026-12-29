"""Thin CI containment adapter for staged Touchstone adoption.

Implements the containment architecture in docs/ADOPTION.md:
  1. Enforces a phase-specific allowlist of target kinds and scorers.
  2. Validates the JSON sidecar's `schema_version` so 0.x schema drift fails loudly.
  3. Translates Touchstone exit codes (0=PASS, 1=FAIL, 3=UNCERTAIN) according to
     phase authority:
       - pilot / shadow / advisory: never blocks CI (returns 0 on PASS/FAIL/UNCERTAIN).
       - blocking: blocks ONLY on confirmed FAIL (exit 1); treats UNCERTAIN (exit 3)
         as escalate/warn (exit 0) unless --fail-on-uncertain is explicitly set.

Usage:
    python examples/ci_adapter.py --phase shadow \
      --dataset examples/cases.jsonl \
      --baseline examples/echo-baseline.json \
      --candidate examples/echo-candidate.json \
      --scorers exact --out results/shadow-gate.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Literal

from touchstone.cli import main as touchstone_main

Phase = Literal["pilot", "shadow", "advisory", "blocking"]

STABLE_TARGET_KINDS = frozenset({"echo", "raw", "retrieval", "rag", "agent"})
ADVISORY_TARGET_KINDS = STABLE_TARGET_KINDS | frozenset({"command", "mcp", "a2a"})

DETERMINISTIC_SCORERS = frozenset({
    "exact",
    "contains",
    "regex",
    "mrr",
    "task-success",
    "tool-validity",
    "step-efficiency",
    "loop-detection",
})
ADVISORY_SCORERS = DETERMINISTIC_SCORERS | frozenset({"llm-judge"})

EXPECTED_SCHEMA_VERSION = "1.0"


def _is_retrieval_k_scorer(name: str) -> bool:
    return re.fullmatch(r"(recall|precision)@[1-9]\d*", name) is not None


def _allowed_target_kinds(phase: Phase) -> frozenset[str]:
    if phase in ("pilot", "blocking"):
        return STABLE_TARGET_KINDS
    return ADVISORY_TARGET_KINDS


def _is_scorer_allowed(name: str, phase: Phase) -> bool:
    if _is_retrieval_k_scorer(name):
        return True
    if phase in ("pilot", "blocking"):
        return name in DETERMINISTIC_SCORERS
    return name in ADVISORY_SCORERS


def _validate_target_file(path: Path, phase: Phase) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    kind = data.get("kind", "raw")
    allowed = _allowed_target_kinds(phase)
    if kind not in allowed:
        raise ValueError(
            f"target {path} uses kind={kind!r}, which is not allowlisted for phase={phase!r} "
            f"(allowed: {', '.join(sorted(allowed))})"
        )


def run_adapter(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Staged Touchstone CI adapter")
    parser.add_argument(
        "--phase",
        required=True,
        choices=("pilot", "shadow", "advisory", "blocking"),
    )
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--scorers", required=True)
    parser.add_argument("--max-regression", type=float, default=0.02)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--min-cases", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--html", type=Path, default=None)
    parser.add_argument("--fail-on-uncertain", action="store_true")
    args = parser.parse_args(argv)

    phase: Phase = args.phase
    try:
        _validate_target_file(args.baseline, phase)
        _validate_target_file(args.candidate, phase)
        scorer_names = [s.strip() for s in args.scorers.split(",") if s.strip()]
        if not scorer_names:
            raise ValueError("at least one scorer is required")
        disallowed = [s for s in scorer_names if not _is_scorer_allowed(s, phase)]
        if disallowed:
            raise ValueError(
                f"scorer(s) {', '.join(disallowed)} are not allowlisted for phase={phase!r}"
            )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ci_adapter policy error: {exc}", file=sys.stderr)
        return 2

    cli_args = [
        "gate",
        "--dataset", str(args.dataset),
        "--baseline", str(args.baseline),
        "--candidate", str(args.candidate),
        "--scorers", ",".join(scorer_names),
        "--max-regression", str(args.max_regression),
        "--alpha", str(args.alpha),
        "--min-cases", str(args.min_cases),
        "--batch-size", str(args.batch_size),
        "--out", str(args.out),
    ]
    if args.html:
        cli_args.extend(["--html", str(args.html)])

    rc = touchstone_main(cli_args)
    if rc == 2:
        return 2

    json_path = args.out.with_suffix(".json")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != EXPECTED_SCHEMA_VERSION:
        print(
            f"ci_adapter schema error: expected schema_version={EXPECTED_SCHEMA_VERSION!r}, "
            f"got {payload.get('schema_version')!r}",
            file=sys.stderr,
        )
        return 2

    verdict = payload.get("verdict")
    print(f"ci_adapter [{phase}]: Touchstone verdict={verdict} (raw exit={rc})")

    if phase in ("pilot", "shadow", "advisory"):
        # Non-blocking phases surface diagnostics without ever failing CI builds.
        return 0
    if rc == 1:
        return 1
    if rc == 3:
        return 1 if args.fail_on_uncertain else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(run_adapter())
