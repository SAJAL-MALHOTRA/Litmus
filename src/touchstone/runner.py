from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from touchstone.models import Case, Run, Score, Trace
from touchstone.scorers import Scorer
from touchstone.targets import Target


def _ordered_scorers(scorers: list[Scorer]) -> list[Scorer]:
    return sorted(scorers, key=lambda scorer: bool(getattr(scorer, "is_judge", False)))


def evaluate(
    cases: list[Case],
    targets: list[Target],
    scorers: list[Scorer],
    dataset: str,
) -> Run:
    traces: list[Trace] = []
    scores: list[Score] = []
    ordered_scorers = _ordered_scorers(scorers)
    for target in targets:
        for case in cases:
            trace = target.generate(case)
            traces.append(trace)
            scores.extend(
                scorer.score(case, trace)
                for scorer in ordered_scorers
                if scorer.component in trace.components
            )
    return Run(
        dataset=dataset,
        targets=[target.name for target in targets],
        traces=traces,
        scores=scores,
    )


def load_traces(path: Path) -> list[Trace]:
    traces: list[Trace] = []
    seen: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError("record must be a JSON object")
                record_type = record.pop("type", None)
                if record_type == "score":
                    continue
                if record_type != "trace":
                    raise ValueError("record type must be 'trace' or 'score'")
                trace = Trace.model_validate(record)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid result record: {exc}") from exc
            key = (trace.target, trace.case_id)
            if key in seen:
                raise ValueError(
                    f"{path}:{line_number}: duplicate trace for target "
                    f"{trace.target!r} and case {trace.case_id!r}"
                )
            seen.add(key)
            traces.append(trace)
    if not traces:
        raise ValueError(f"{path}: results contain no traces")
    return traces


def replay(
    cases: list[Case],
    traces: list[Trace],
    scorers: list[Scorer],
    dataset: str,
) -> Run:
    case_ids = [case.id for case in cases]
    target_names = list(dict.fromkeys(trace.target for trace in traces))
    by_key = {(trace.target, trace.case_id): trace for trace in traces}
    expected_keys = {
        (target, case_id) for target in target_names for case_id in case_ids
    }
    unexpected = set(by_key) - expected_keys
    missing = expected_keys - set(by_key)
    if unexpected:
        target, case_id = sorted(unexpected)[0]
        raise ValueError(
            f"trace for target {target!r} references case {case_id!r} "
            "which is not in the dataset"
        )
    if missing:
        target, case_id = sorted(missing)[0]
        raise ValueError(
            f"missing trace for target {target!r} and dataset case {case_id!r}"
        )

    ordered_scorers = _ordered_scorers(scorers)
    replayed_traces: list[Trace] = []
    scores: list[Score] = []
    for target in target_names:
        for case in cases:
            trace = by_key[(target, case.id)].model_copy(update={"id": str(uuid4())})
            replayed_traces.append(trace)
            scores.extend(
                scorer.score(case, trace)
                for scorer in ordered_scorers
                if scorer.component in trace.components
            )
    return Run(
        dataset=dataset,
        targets=target_names,
        traces=replayed_traces,
        scores=scores,
    )


def write_jsonl(run: Run, path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output_file:
        for trace in run.traces:
            output_file.write(json.dumps({"type": "trace", **trace.model_dump(mode="json")}) + "\n")
        for score in run.scores:
            output_file.write(json.dumps({"type": "score", **score.model_dump(mode="json")}) + "\n")


def write_sqlite(run: Run, path: Path) -> None:
    with sqlite3.connect(path) as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                dataset TEXT NOT NULL,
                targets_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS traces (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES runs(id),
                case_id TEXT NOT NULL,
                target TEXT NOT NULL,
                started_at TEXT NOT NULL,
                duration_ms REAL NOT NULL,
                output TEXT,
                error TEXT,
                trace_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS scores (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES runs(id),
                trace_id TEXT NOT NULL REFERENCES traces(id),
                case_id TEXT NOT NULL,
                target TEXT NOT NULL,
                scorer TEXT NOT NULL,
                passed INTEGER NOT NULL,
                component TEXT NOT NULL DEFAULT 'generation',
                value REAL,
                threshold REAL,
                human_label REAL,
                score_json TEXT NOT NULL
            );
        """)
        score_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(scores)")
        }
        for column, definition in (
            ("component", "TEXT NOT NULL DEFAULT 'generation'"),
            ("value", "REAL"),
            ("threshold", "REAL"),
            ("human_label", "REAL"),
        ):
            if column not in score_columns:
                connection.execute(f"ALTER TABLE scores ADD COLUMN {column} {definition}")
        connection.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?)",
            (run.id, run.created_at.isoformat(), run.dataset, json.dumps(run.targets)),
        )
        connection.executemany(
            """INSERT INTO traces
               (id, run_id, case_id, target, started_at, duration_ms, output, error, trace_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    trace.id, run.id, trace.case_id, trace.target,
                    trace.started_at.isoformat(), trace.duration_ms, trace.output,
                    trace.error, trace.model_dump_json(),
                )
                for trace in run.traces
            ],
        )
        connection.executemany(
            """INSERT INTO scores
               (id, run_id, trace_id, case_id, target, scorer, passed,
                component, value, threshold, human_label, score_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    score.id, run.id, score.trace_id, score.case_id,
                    score.target, score.scorer, int(score.passed), score.component,
                    score.value, score.threshold, score.human_label, score.model_dump_json(),
                )
                for score in run.scores
            ],
        )
