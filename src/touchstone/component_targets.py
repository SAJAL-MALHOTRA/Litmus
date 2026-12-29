from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from http.client import HTTPException
from typing import Any, Literal
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from pydantic import Field, HttpUrl, ValidationError

from touchstone.command_target import CommandTarget, CommandTargetConfig
from touchstone.models import AgentStep, Case, Contract, RetrievedDocument, TargetConfig, Trace
from touchstone.protocol_targets import (
    A2ATarget,
    A2ATargetConfig,
    McpTargetConfig,
    McpToolTarget,
)
from touchstone.targets import EchoTarget, EchoTargetConfig, RawModelTarget, Target


class HttpRetrievalConfig(Contract):
    kind: Literal["retrieval"] = "retrieval"
    name: str = "retrieval"
    endpoint: HttpUrl
    top_k: int = Field(default=5, ge=1)
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=60, gt=0)
    headers: dict[str, str] = Field(default_factory=dict)


class HttpAgentConfig(Contract):
    kind: Literal["agent"] = "agent"
    name: str = Field(min_length=1)
    endpoint: HttpUrl
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=60, gt=0)
    headers: dict[str, str] = Field(default_factory=dict)


class RagTargetConfig(Contract):
    kind: Literal["rag"] = "rag"
    name: str = Field(min_length=1)
    retrieval: HttpRetrievalConfig
    generation: TargetConfig
    context_instruction: str = "Answer the query using the retrieved documents."


def _headers(api_key_env: str | None, configured: dict[str, str]) -> dict[str, str]:
    headers = {"Content-Type": "application/json", **configured}
    if api_key_env:
        api_key = os.environ.get(api_key_env)
        if not api_key:
            raise ValueError(f"environment variable {api_key_env!r} is not set")
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _post_json(
    endpoint: str,
    body: dict[str, Any],
    headers: dict[str, str],
    timeout_seconds: float,
) -> tuple[dict[str, Any] | None, str | None, float]:
    started = time.perf_counter()
    try:
        request = Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen(request, timeout=timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("endpoint response must be a JSON object")
        return payload, None, (time.perf_counter() - started) * 1000
    except HTTPError as exc:
        error = f"HTTP {exc.code}: {exc.reason}"
    except (
        HTTPException, OSError, TimeoutError, ValueError, TypeError, json.JSONDecodeError
    ) as exc:
        error = f"{type(exc).__name__}: {exc}"
    return None, error, (time.perf_counter() - started) * 1000


class HttpRetrievalTarget:
    """Calls a JSON retrieval endpoint and captures its ranked document results."""

    def __init__(self, config: HttpRetrievalConfig, name: str = "retrieval"):
        self.config = config
        self.name = name

    def retrieve(
        self, case: Case
    ) -> tuple[list[RetrievedDocument], datetime, float, str | None]:
        started_at = datetime.now(timezone.utc)
        try:
            headers = _headers(self.config.api_key_env, self.config.headers)
        except ValueError as exc:
            return [], started_at, 0, str(exc)
        payload, error, duration_ms = _post_json(
            str(self.config.endpoint),
            {"query": case.prompt, "top_k": self.config.top_k},
            headers,
            self.config.timeout_seconds,
        )
        if error:
            return [], started_at, duration_ms, error
        try:
            raw_documents = payload.get("documents")
            if not isinstance(raw_documents, list):
                raise ValueError("retrieval response must contain a documents array")
            documents = [
                RetrievedDocument.model_validate(document)
                for document in raw_documents[:self.config.top_k]
            ]
        except (ValidationError, ValueError, TypeError) as exc:
            return [], started_at, duration_ms, f"{type(exc).__name__}: {exc}"
        return documents, started_at, duration_ms, None

    def generate(self, case: Case) -> Trace:
        documents, started_at, duration_ms, error = self.retrieve(case)
        return Trace(
            case_id=case.id,
            target=self.name,
            target_kind="retrieval",
            components=["retrieval"],
            prompt=case.prompt,
            started_at=started_at,
            duration_ms=duration_ms,
            retrieved_documents=documents,
            component_durations_ms={"retrieval": duration_ms},
            error=error,
        )


class RagTarget:
    """Runs HTTP retrieval followed by the v0.1 raw model target."""

    def __init__(self, config: RagTargetConfig):
        self.config = config
        self.name = config.name
        self.retriever = HttpRetrievalTarget(config.retrieval, name=f"{config.name}:retrieval")
        self.generator = RawModelTarget(config.generation)

    def generate(self, case: Case) -> Trace:
        documents, started_at, retrieval_ms, error = self.retriever.retrieve(case)
        if error:
            return Trace(
                case_id=case.id,
                target=self.name,
                target_kind="rag",
                components=["retrieval"],
                prompt=case.prompt,
                started_at=started_at,
                duration_ms=retrieval_ms,
                retrieved_documents=documents,
                component_durations_ms={"retrieval": retrieval_ms, "generation": 0},
                error=error,
            )

        context = "\n\n".join(
            f"[{document.id}] {document.content}" for document in documents
        )
        request_prompt = (
            f"{self.config.context_instruction}\n\n"
            f"Retrieved documents:\n{context}\n\n"
            f"Query:\n{case.prompt}"
        )
        generation_trace = self.generator.generate(
            case.model_copy(update={"prompt": request_prompt})
        )
        return Trace(
            case_id=case.id,
            target=self.name,
            target_kind="rag",
            components=["retrieval", "generation"],
            prompt=case.prompt,
            request_prompt=request_prompt,
            output=generation_trace.output,
            started_at=started_at,
            duration_ms=retrieval_ms + generation_trace.duration_ms,
            error=generation_trace.error,
            retrieved_documents=documents,
            component_durations_ms={
                "retrieval": retrieval_ms,
                "generation": generation_trace.duration_ms,
            },
        )


class HttpAgentTarget:
    """Calls an agent JSON endpoint and captures tool calls plus final state."""

    def __init__(self, config: HttpAgentConfig):
        self.config = config
        self.name = config.name

    def generate(self, case: Case) -> Trace:
        started_at = datetime.now(timezone.utc)
        try:
            headers = _headers(self.config.api_key_env, self.config.headers)
        except ValueError as exc:
            return Trace(
                case_id=case.id,
                target=self.name,
                target_kind="agent",
                components=["agent"],
                prompt=case.prompt,
                started_at=started_at,
                duration_ms=0,
                component_durations_ms={"agent": 0},
                error=str(exc),
            )

        payload, error, duration_ms = _post_json(
            str(self.config.endpoint),
            {
                "case_id": case.id,
                "prompt": case.prompt,
                "initial_state": case.metadata.get("initial_state", {}),
            },
            headers,
            self.config.timeout_seconds,
        )
        if error:
            return Trace(
                case_id=case.id,
                target=self.name,
                target_kind="agent",
                components=["agent"],
                prompt=case.prompt,
                started_at=started_at,
                duration_ms=duration_ms,
                component_durations_ms={"agent": duration_ms},
                error=error,
            )
        try:
            output = payload.get("output")
            if not isinstance(output, str):
                raise ValueError("agent response output must be a string")
            raw_steps = payload.get("steps", [])
            if not isinstance(raw_steps, list):
                raise ValueError("agent response steps must be an array")
            steps = [AgentStep.model_validate(step) for step in raw_steps]
            final_state = payload.get("final_state", {})
            if not isinstance(final_state, dict):
                raise ValueError("agent response final_state must be an object")
        except (ValidationError, ValueError, TypeError) as exc:
            return Trace(
                case_id=case.id,
                target=self.name,
                target_kind="agent",
                components=["agent"],
                prompt=case.prompt,
                started_at=started_at,
                duration_ms=duration_ms,
                component_durations_ms={"agent": duration_ms},
                error=f"{type(exc).__name__}: {exc}",
            )
        return Trace(
            case_id=case.id,
            target=self.name,
            target_kind="agent",
            components=["agent"],
            prompt=case.prompt,
            output=output,
            started_at=started_at,
            duration_ms=duration_ms,
            agent_steps=steps,
            final_state=final_state,
            component_durations_ms={"agent": duration_ms},
        )


def build_target(config_data: dict[str, Any]) -> Target:
    kind = config_data.get("kind", "raw")
    if kind == "raw":
        return RawModelTarget(TargetConfig.model_validate(config_data))
    if kind == "echo":
        return EchoTarget(EchoTargetConfig.model_validate(config_data))
    if kind == "command":
        return CommandTarget(CommandTargetConfig.model_validate(config_data))
    if kind == "retrieval":
        config = HttpRetrievalConfig.model_validate(config_data)
        return HttpRetrievalTarget(config, name=config.name)
    if kind == "rag":
        return RagTarget(RagTargetConfig.model_validate(config_data))
    if kind == "agent":
        return HttpAgentTarget(HttpAgentConfig.model_validate(config_data))
    if kind == "mcp":
        return McpToolTarget(McpTargetConfig.model_validate(config_data))
    if kind == "a2a":
        return A2ATarget(A2ATargetConfig.model_validate(config_data))
    raise ValueError(f"unknown target kind {kind!r}")
