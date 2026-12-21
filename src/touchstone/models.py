from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, HttpUrl


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Case(Contract):
    id: str = Field(min_length=1)
    prompt: str
    expected: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class TargetConfig(Contract):
    name: str = Field(min_length=1)
    base_url: HttpUrl
    model: str = Field(min_length=1)
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=60, gt=0)
    headers: dict[str, str] = Field(default_factory=dict)


class Trace(Contract):
    id: str = Field(default_factory=lambda: str(uuid4()))
    case_id: str
    target: str
    prompt: str
    output: str | None = None
    started_at: datetime = Field(default_factory=utc_now)
    duration_ms: float = Field(ge=0)
    error: str | None = None


class Score(Contract):
    id: str = Field(default_factory=lambda: str(uuid4()))
    trace_id: str
    case_id: str
    target: str
    scorer: str
    passed: bool
    expected: str
    actual: str
    details: str


class Run(Contract):
    id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: datetime = Field(default_factory=utc_now)
    dataset: str
    targets: list[str]
    traces: list[Trace]
    scores: list[Score]
