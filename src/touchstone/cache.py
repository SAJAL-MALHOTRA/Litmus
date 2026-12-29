from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

from touchstone.models import Case, Trace, utc_now
from touchstone.targets import Target


class SQLiteTraceCache:
    """Thread-safe persistent cache for successful target traces."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, sqlite3.connect(path, timeout=30.0) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS trace_cache (
                    cache_key TEXT PRIMARY KEY,
                    trace_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

    def get(self, cache_key: str) -> Trace | None:
        with self._lock, sqlite3.connect(self.path, timeout=30.0) as connection:
            row = connection.execute(
                "SELECT trace_json FROM trace_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        return Trace.model_validate_json(row[0]) if row else None

    def put(self, cache_key: str, trace: Trace) -> None:
        with self._lock, sqlite3.connect(self.path, timeout=30.0) as connection:
            connection.execute(
                """INSERT OR REPLACE INTO trace_cache
                   (cache_key, trace_json, created_at) VALUES (?, ?, ?)""",
                (cache_key, trace.model_dump_json(), utc_now().isoformat()),
            )


class CachedTarget:
    """Target decorator that caches successful traces by config, case, and trial."""

    def __init__(self, target: Target, cache: SQLiteTraceCache):
        self.target = target
        self.cache = cache
        self.name = target.name

    def generate(self, case: Case, *, trial_index: int = 0) -> Trace:
        cache_key = self._cache_key(case, trial_index)
        cached_trace = self.cache.get(cache_key)
        if cached_trace is not None:
            return cached_trace.model_copy(update={
                "id": str(uuid4()),
                "trial_index": trial_index,
                "started_at": utc_now(),
                "duration_ms": 0,
                "component_durations_ms": {
                    component: 0 for component in cached_trace.components
                },
                "cached": True,
            })

        trace = self.target.generate(case)
        if trace.trial_index != trial_index:
            trace = trace.model_copy(update={"trial_index": trial_index})
        if not trace.error:
            self.cache.put(cache_key, trace)
        return trace

    def _cache_key(self, case: Case, trial_index: int = 0) -> str:
        config: Any = getattr(self.target, "config", {})
        if hasattr(config, "model_dump"):
            config = config.model_dump(mode="json")
        payload = {
            "target_type": (
                f"{type(self.target).__module__}.{type(self.target).__qualname__}"
            ),
            "target_name": self.name,
            "target_config": config,
            "case": case.model_dump(mode="json"),
            "trial_index": trial_index,
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
