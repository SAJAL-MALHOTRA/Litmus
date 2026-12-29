from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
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
    kind: Literal["raw"] = "raw"
    name: str = Field(min_length=1)
    base_url: HttpUrl
    model: str = Field(min_length=1)
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=60, gt=0)
    headers: dict[str, str] = Field(default_factory=dict)


class RetrievedDocument(Contract):
    id: str = Field(min_length=1)
    content: str
    score: float | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentStep(Contract):
    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    status: str = "success"
    duration_ms: float = Field(default=0, ge=0)


class Trace(Contract):
    id: str = Field(default_factory=lambda: str(uuid4()))
    case_id: str
    target: str
    trial_index: int = Field(default=0, ge=0)
    prompt: str
    output: str | None = None
    started_at: datetime = Field(default_factory=utc_now)
    duration_ms: float = Field(ge=0)
    error: str | None = None
    target_kind: str = "generation"
    components: list[str] = Field(default_factory=lambda: ["generation"])
    request_prompt: str | None = None
    retrieved_documents: list[RetrievedDocument] = Field(default_factory=list)
    agent_steps: list[AgentStep] = Field(default_factory=list)
    final_state: dict[str, Any] = Field(default_factory=dict)
    component_durations_ms: dict[str, float] = Field(default_factory=dict)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    cluster_id: str | None = None
    cached: bool = False


class Score(Contract):
    id: str = Field(default_factory=lambda: str(uuid4()))
    trace_id: str
    case_id: str
    target: str
    trial_index: int = Field(default=0, ge=0)
    scorer: str
    passed: bool
    expected: str
    actual: str
    details: str
    component: str = "generation"
    value: float | None = None
    threshold: float | None = None
    human_label: float | None = Field(default=None, ge=0, le=1)
    duration_ms: float | None = Field(default=None, ge=0)


class Run(Contract):
    id: str = Field(default_factory=lambda: str(uuid4()))
    created_at: datetime = Field(default_factory=utc_now)
    dataset: str
    targets: list[str]
    traces: list[Trace]
    scores: list[Score]
