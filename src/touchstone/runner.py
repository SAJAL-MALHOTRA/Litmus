from __future__ import annotations

import inspect
import json
import sqlite3
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from touchstone.models import Case, Run, Score, Trace
from touchstone.scorers import Scorer
from touchstone.targets import Target


def _ordered_scorers(scorers: list[Scorer]) -> list[Scorer]:
    return sorted(scorers, key=lambda scorer: bool(getattr(scorer, "is_judge", False)))


def _accepts_trial_index(target: Target) -> bool:
    try:
        sig = inspect.signature(target.generate)
    except (TypeError, ValueError):
        return False
    return "trial_index" in sig.parameters


def _run_one(
    target: Target,
    case: Case,
    ordered_scorers: list[Scorer],
    trial_index: int,
) -> tuple[Trace, list[Score]]:
    if _accepts_trial_index(target):
        trace = target.generate(case, trial_index=trial_index)  # type: ignore[call-arg]
    else:
        trace = target.generate(case)
    updates: dict[str, object] = {}
    if trace.trial_index != trial_index:
        updates["trial_index"] = trial_index
    raw_cluster = case.metadata.get("cluster_id")
    if trace.cluster_id is None and isinstance(raw_cluster, str) and raw_cluster.strip():
        updates["cluster_id"] = raw_cluster.strip()
    if updates:
        trace = trace.model_copy(update=updates)

    case_scores: list[Score] = []
    for scorer in ordered_scorers:
        if scorer.component not in trace.components:
            continue
        score = scorer.score(case, trace)
        if score.trial_index != trace.trial_index:
            score = score.model_copy(update={"trial_index": trace.trial_index})
        case_scores.append(score)
    return trace, case_scores


def evaluate(
    cases: list[Case],
    targets: list[Target],
    scorers: list[Scorer],
    dataset: str,
    *,
    trials: int = 1,
    concurrency: int = 1,
) -> Run:
    if trials < 1:
        raise ValueError("trials must be at least 1")
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")

    ordered_scorers = _ordered_scorers(scorers)
    jobs = [
        (target, case, trial_index)
        for target in targets
        for case in cases
        for trial_index in range(trials)
    ]

    if concurrency == 1 or len(jobs) <= 1:
        results = [
            _run_one(target, case, ordered_scorers, trial_index)
            for target, case, trial_index in jobs
        ]
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [
                executor.submit(_run_one, target, case, ordered_scorers, trial_index)
                for target, case, trial_index in jobs
            ]
            results = [future.result() for future in futures]

    traces: list[Trace] = []
    scores: list[Score] = []
    for trace, case_scores in results:
        traces.append(trace)
        scores.extend(case_scores)

    return Run(
        dataset=dataset,
        targets=[target.name for target in targets],
        traces=traces,
        scores=scores,
    )


def load_run_records(path: Path) -> tuple[list[Trace], list[Score]]:
    traces: list[Trace] = []
    scores: list[Score] = []
    seen_traces: set[tuple[str, str, int]] = set()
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
                    scores.append(Score.model_validate(record))
                    continue
                if record_type != "trace":
                    raise ValueError("record type must be 'trace' or 'score'")
                trace = Trace.model_validate(record)
            except (json.JSONDecodeError, ValidationError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: invalid result record: {exc}") from exc
            key = (trace.target, trace.case_id, trace.trial_index)
            if key in seen_traces:
                raise ValueError(
                    f"{path}:{line_number}: duplicate trace for target "
                    f"{trace.target!r}, case {trace.case_id!r}, trial {trace.trial_index}"
                )
            seen_traces.add(key)
            traces.append(trace)
    if not traces:
        raise ValueError(f"{path}: results contain no traces")
    return traces, scores


def load_traces(path: Path) -> list[Trace]:
    traces, _ = load_run_records(path)
    return traces


def replay(
    cases: list[Case],
    traces: list[Trace],
    scorers: list[Scorer],
    dataset: str,
) -> Run:
    case_ids = [case.id for case in cases]
    target_names = list(dict.fromkeys(trace.target for trace in traces))
    grouped: dict[tuple[str, str], list[Trace]] = defaultdict(list)
    for trace in traces:
        grouped[(trace.target, trace.case_id)].append(trace)

    expected_keys = {
        (target, case_id) for target in target_names for case_id in case_ids
    }
    unexpected = set(grouped) - expected_keys
    missing = expected_keys - set(grouped)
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
            for original in sorted(grouped[(target, case.id)], key=lambda item: item.trial_index):
                trace = original.model_copy(update={"id": str(uuid4())})
                replayed_traces.append(trace)
                for scorer in ordered_scorers:
                    if scorer.component not in trace.components:
                        continue
                    score = scorer.score(case, trace)
                    if score.trial_index != trace.trial_index:
                        score = score.model_copy(update={"trial_index": trace.trial_index})
                    scores.append(score)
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
                trial_index INTEGER NOT NULL DEFAULT 0,
                started_at TEXT NOT NULL,
                duration_ms REAL NOT NULL,
                output TEXT,
                error TEXT,
                prompt_tokens INTEGER,
                completion_tokens INTEGER,
                total_tokens INTEGER,
                trace_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS scores (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL REFERENCES runs(id),
                trace_id TEXT NOT NULL REFERENCES traces(id),
                case_id TEXT NOT NULL,
                target TEXT NOT NULL,
                trial_index INTEGER NOT NULL DEFAULT 0,
                scorer TEXT NOT NULL,
                passed INTEGER NOT NULL,
                component TEXT NOT NULL DEFAULT 'generation',
                value REAL,
                threshold REAL,
                human_label REAL,
                duration_ms REAL,
                score_json TEXT NOT NULL
            );
        """)
        trace_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(traces)")
        }
        for column, definition in (
            ("trial_index", "INTEGER NOT NULL DEFAULT 0"),
            ("prompt_tokens", "INTEGER"),
            ("completion_tokens", "INTEGER"),
            ("total_tokens", "INTEGER"),
        ):
            if column not in trace_columns:
                connection.execute(f"ALTER TABLE traces ADD COLUMN {column} {definition}")

        score_columns = {
            row[1] for row in connection.execute("PRAGMA table_info(scores)")
        }
        for column, definition in (
            ("trial_index", "INTEGER NOT NULL DEFAULT 0"),
            ("component", "TEXT NOT NULL DEFAULT 'generation'"),
            ("value", "REAL"),
            ("threshold", "REAL"),
            ("human_label", "REAL"),
            ("duration_ms", "REAL"),
        ):
            if column not in score_columns:
                connection.execute(f"ALTER TABLE scores ADD COLUMN {column} {definition}")
        connection.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?)",
            (run.id, run.created_at.isoformat(), run.dataset, json.dumps(run.targets)),
        )
        connection.executemany(
            """INSERT INTO traces
               (id, run_id, case_id, target, trial_index, started_at, duration_ms,
                output, error, prompt_tokens, completion_tokens, total_tokens, trace_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    trace.id, run.id, trace.case_id, trace.target, trace.trial_index,
                    trace.started_at.isoformat(), trace.duration_ms, trace.output,
                    trace.error, trace.prompt_tokens, trace.completion_tokens,
                    trace.total_tokens, trace.model_dump_json(),
                )
                for trace in run.traces
            ],
        )
        connection.executemany(
            """INSERT INTO scores
               (id, run_id, trace_id, case_id, target, trial_index, scorer, passed,
                component, value, threshold, human_label, duration_ms, score_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    score.id, run.id, score.trace_id, score.case_id,
                    score.target, score.trial_index, score.scorer, int(score.passed),
                    score.component, score.value, score.threshold, score.human_label,
                    score.duration_ms, score.model_dump_json(),
                )
                for score in run.scores
            ],
        )
