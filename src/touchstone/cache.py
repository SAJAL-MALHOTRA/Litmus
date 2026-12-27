from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any
from uuid import uuid4

from touchstone.models import Case, Trace, utc_now
from touchstone.targets import Target


class SQLiteTraceCache:
    """Persistent cache for successful target traces."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as connection:
            connection.execute("""
                CREATE TABLE IF NOT EXISTS trace_cache (
                    cache_key TEXT PRIMARY KEY,
                    trace_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
            """)

    def get(self, cache_key: str) -> Trace | None:
        with sqlite3.connect(self.path) as connection:
            row = connection.execute(
                "SELECT trace_json FROM trace_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
        return Trace.model_validate_json(row[0]) if row else None

    def put(self, cache_key: str, trace: Trace) -> None:
        with sqlite3.connect(self.path) as connection:
            connection.execute(
                """INSERT OR REPLACE INTO trace_cache
                   (cache_key, trace_json, created_at) VALUES (?, ?, ?)""",
                (cache_key, trace.model_dump_json(), utc_now().isoformat()),
            )


class CachedTarget:
    """Target decorator that caches successful traces by config and full case."""

    def __init__(self, target: Target, cache: SQLiteTraceCache):
        self.target = target
        self.cache = cache
        self.name = target.name

    def generate(self, case: Case) -> Trace:
        cached_trace = self.cache.get(self._cache_key(case))
        if cached_trace is not None:
            return cached_trace.model_copy(update={
                "id": str(uuid4()),
                "started_at": utc_now(),
                "duration_ms": 0,
                "component_durations_ms": {
                    component: 0 for component in cached_trace.components
                },
                "cached": True,
            })

        trace = self.target.generate(case)
        if not trace.error:
            self.cache.put(self._cache_key(case), trace)
        return trace

    def _cache_key(self, case: Case) -> str:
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
        }
        encoded = json.dumps(
            payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
