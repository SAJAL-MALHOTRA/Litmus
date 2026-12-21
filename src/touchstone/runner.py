from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from touchstone.models import Case, Run, Score, Trace
from touchstone.scorers import Scorer
from touchstone.targets import Target


def evaluate(
    cases: list[Case],
    targets: list[Target],
    scorers: list[Scorer],
    dataset: str,
) -> Run:
    traces: list[Trace] = []
    scores: list[Score] = []
    ordered_scorers = sorted(
        scorers, key=lambda scorer: bool(getattr(scorer, "is_judge", False))
    )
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
