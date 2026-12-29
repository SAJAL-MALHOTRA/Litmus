from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from http.client import HTTPException
from typing import Any, Literal
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from pydantic import Field, HttpUrl

from touchstone import __version__
from touchstone.models import AgentStep, Case, Contract, Trace

_MCP_PROTOCOL_VERSION = "2025-11-25"


class McpTargetConfig(Contract):
    kind: Literal["mcp"] = "mcp"
    name: str = Field(min_length=1)
    endpoint: HttpUrl
    tool_name: str = Field(min_length=1)
    prompt_argument: str = Field(default="prompt", min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=60, gt=0)
    headers: dict[str, str] = Field(default_factory=dict)


class A2ATargetConfig(Contract):
    kind: Literal["a2a"] = "a2a"
    name: str = Field(min_length=1)
    endpoint: HttpUrl
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=60, gt=0)
    headers: dict[str, str] = Field(default_factory=dict)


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
    *,
    accept: str = "application/json",
) -> tuple[dict[str, Any] | None, str | None]:
    request_headers = {**headers, "Accept": accept}
    request = Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers=request_headers,
        method="POST",
    )
    with urlopen(request, timeout=timeout_seconds) as response:
        content_type = response.headers.get("Content-Type", "")
        raw = response.read().decode("utf-8")
    if not raw.strip():
        return None, None
    if "text/event-stream" in content_type.lower():
        raw = _sse_json_response(raw)
    payload = json.loads(raw)
    if not isinstance(payload, dict):
        raise ValueError("JSON-RPC response must be an object")
    return payload, content_type


def _sse_json_response(stream: str) -> str:
    data: list[str] = []
    events: list[str] = []
    for line in stream.splitlines() + [""]:
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line and data:
            events.append("\n".join(data))
            data = []
    for event in events:
        try:
            payload = json.loads(event)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and ("result" in payload or "error" in payload):
            return event
    raise ValueError("SSE response did not contain a JSON-RPC result")


def _rpc_result(response: dict[str, Any] | None, request_id: int | str) -> dict[str, Any]:
    if not isinstance(response, dict):
        raise ValueError("server returned an empty JSON-RPC response")
    if response.get("jsonrpc") != "2.0" or response.get("id") != request_id:
        raise ValueError("server returned an invalid JSON-RPC response")
    error = response.get("error")
    if error is not None:
        message = error.get("message", "unknown JSON-RPC error") if isinstance(error, dict) else str(error)
        raise ValueError(f"JSON-RPC error: {message}")
    result = response.get("result")
    if not isinstance(result, dict):
        raise ValueError("JSON-RPC result must be an object")
    return result


def _error_trace(
    case: Case,
    target: str,
    target_kind: str,
    started_at: datetime,
    clock_start: float,
    error: str,
) -> Trace:
    elapsed_ms = (time.perf_counter() - clock_start) * 1000
    return Trace(
        case_id=case.id,
        target=target,
        target_kind=target_kind,
        components=["agent"],
        prompt=case.prompt,
        started_at=started_at,
        duration_ms=elapsed_ms,
        component_durations_ms={"agent": elapsed_ms},
        error=error,
    )


class McpToolTarget:
    """Calls one configured MCP tool using Streamable HTTP JSON-RPC."""

    def __init__(self, config: McpTargetConfig):
        self.config = config
        self.name = config.name
        self._session_id: str | None = None
        self._protocol_version = _MCP_PROTOCOL_VERSION
        self._next_id = 1
        self._initialized = False

    def generate(self, case: Case) -> Trace:
        started_at = datetime.now(timezone.utc)
        clock_start = time.perf_counter()
        try:
            headers = _headers(self.config.api_key_env, self.config.headers)
            if not self._initialized:
                self._initialize(headers)
            arguments = dict(self.config.arguments)
            arguments[self.config.prompt_argument] = case.prompt
            call_start = time.perf_counter()
            result = self._request(
                "tools/call",
                {"name": self.config.tool_name, "arguments": arguments},
                headers,
            )
            content = result.get("content", [])
            if not isinstance(content, list):
                raise ValueError("MCP tool result content must be an array")
            output = "\n".join(
                block["text"]
                for block in content
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
            )
            structured = result.get("structuredContent")
            if not output and structured is not None:
                output = json.dumps(structured, sort_keys=True, ensure_ascii=False)
            is_error = result.get("isError", False)
            if not isinstance(is_error, bool):
                raise ValueError("MCP tool result isError must be a boolean")
            call_ms = (time.perf_counter() - call_start) * 1000
            error = (output or "MCP tool reported an error") if is_error else None
            step = AgentStep(
                tool_name=self.config.tool_name,
                arguments=arguments,
                result=result,
                status="error" if is_error else "success",
                duration_ms=call_ms,
            )
            elapsed_ms = (time.perf_counter() - clock_start) * 1000
            return Trace(
                case_id=case.id,
                target=self.name,
                target_kind="mcp",
                components=["agent"],
                prompt=case.prompt,
                output=output,
                started_at=started_at,
                duration_ms=elapsed_ms,
                error=error,
                agent_steps=[step],
                component_durations_ms={"agent": elapsed_ms},
            )
        except HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.reason}"
        except (
            HTTPException, OSError, TimeoutError, ValueError, TypeError, KeyError,
            json.JSONDecodeError,
        ) as exc:
            error = f"{type(exc).__name__}: {exc}"
        return _error_trace(case, self.name, "mcp", started_at, clock_start, error)

    def _initialize(self, headers: dict[str, str]) -> None:
        request_id = self._request_id()
        response = self._post(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": _MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "touchstone", "version": __version__},
                },
            },
            headers,
        )
        result = _rpc_result(response, request_id)
        version = result.get("protocolVersion")
        if not isinstance(version, str) or not version:
            raise ValueError("MCP initialize result must include protocolVersion")
        self._protocol_version = version
        self._post(
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            headers,
        )
        self._initialized = True

    def _request(
        self, method: str, params: dict[str, Any], headers: dict[str, str]
    ) -> dict[str, Any]:
        request_id = self._request_id()
        response = self._post(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "method": method,
                "params": params,
            },
            headers,
        )
        return _rpc_result(response, request_id)

    def _request_id(self) -> int:
        request_id = self._next_id
        self._next_id += 1
        return request_id

    def _post(
        self, body: dict[str, Any], headers: dict[str, str]
    ) -> dict[str, Any] | None:
        request_headers = {
            **headers,
            "Accept": "application/json, text/event-stream",
        }
        if body.get("method") != "initialize":
            request_headers["MCP-Protocol-Version"] = self._protocol_version
        if self._session_id:
            request_headers["MCP-Session-Id"] = self._session_id
        request = Request(
            str(self.config.endpoint),
            data=json.dumps(body).encode("utf-8"),
            headers=request_headers,
            method="POST",
        )
        with urlopen(request, timeout=self.config.timeout_seconds) as response:
            self._session_id = (
                response.headers.get("MCP-Session-Id") or self._session_id
            )
            content_type = response.headers.get("Content-Type", "")
            raw = response.read().decode("utf-8")
        if not raw.strip():
            return None
        if "text/event-stream" in content_type.lower():
            raw = _sse_json_response(raw)
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("MCP response must be a JSON object")
        return payload


def _a2a_text(parts: Any) -> list[str]:
    if not isinstance(parts, list):
        return []
    return [
        part["text"]
        for part in parts
        if isinstance(part, dict)
        and part.get("kind") == "text"
        and isinstance(part.get("text"), str)
    ]


def _a2a_output(result: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    state: dict[str, Any] = {}
    for source, target in (("id", "task_id"), ("contextId", "context_id")):
        if isinstance(result.get(source), str):
            state[target] = result[source]
    status = result.get("status")
    if isinstance(status, dict):
        task_state = status.get("state")
        if isinstance(task_state, str):
            state["state"] = task_state
            if task_state != "completed":
                raise ValueError(f"A2A task ended in state {task_state!r}")

    texts: list[str] = []
    artifacts = result.get("artifacts", [])
    if artifacts is not None:
        if not isinstance(artifacts, list):
            raise ValueError("A2A task artifacts must be an array")
        for artifact in artifacts:
            if isinstance(artifact, dict):
                texts.extend(_a2a_text(artifact.get("parts")))
    if not texts:
        texts.extend(_a2a_text(result.get("parts")))
    if not texts and isinstance(status, dict):
        status_message = status.get("message")
        if isinstance(status_message, dict):
            texts.extend(_a2a_text(status_message.get("parts")))
    if not texts:
        history = result.get("history", [])
        if isinstance(history, list):
            for message in reversed(history):
                if isinstance(message, dict) and message.get("role") == "agent":
                    texts.extend(_a2a_text(message.get("parts")))
                    if texts:
                        break
    if not texts:
        raise ValueError("A2A response contained no text output")
    return "\n".join(texts), state


class A2ATarget:
    """Sends one blocking text message using the A2A JSON-RPC transport."""

    def __init__(self, config: A2ATargetConfig):
        self.config = config
        self.name = config.name

    def generate(self, case: Case) -> Trace:
        started_at = datetime.now(timezone.utc)
        clock_start = time.perf_counter()
        try:
            headers = _headers(self.config.api_key_env, self.config.headers)
            request_id = str(uuid4())
            payload, _ = _post_json(
                str(self.config.endpoint),
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "method": "message/send",
                    "params": {
                        "message": {
                            "messageId": str(uuid4()),
                            "role": "user",
                            "parts": [{"kind": "text", "text": case.prompt}],
                        },
                    },
                },
                headers,
                self.config.timeout_seconds,
            )
            result = _rpc_result(payload, request_id)
            output, final_state = _a2a_output(result)
            elapsed_ms = (time.perf_counter() - clock_start) * 1000
            return Trace(
                case_id=case.id,
                target=self.name,
                target_kind="a2a",
                components=["agent"],
                prompt=case.prompt,
                output=output,
                started_at=started_at,
                duration_ms=elapsed_ms,
                final_state=final_state,
                component_durations_ms={"agent": elapsed_ms},
            )
        except HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.reason}"
        except (
            HTTPException, OSError, TimeoutError, ValueError, TypeError, KeyError,
            json.JSONDecodeError,
        ) as exc:
            error = f"{type(exc).__name__}: {exc}"
        return _error_trace(case, self.name, "a2a", started_at, clock_start, error)


# ---------------------------------------------------------------------------
# MCP tools/list Contract & Description Drift Detection
# ---------------------------------------------------------------------------


def _canonical_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass(frozen=True)
class McpToolDrift:
    tool_name: str
    change_type: Literal["added", "removed", "schema_changed", "description_changed"]
    severity: Literal["breaking", "behavioral_risk", "info"]
    details: str


def snapshot_mcp_tools(
    endpoint: str,
    *,
    api_key_env: str | None = None,
    headers: dict[str, str] | None = None,
    timeout_seconds: float = 60.0,
) -> dict[str, Any]:
    """Query an MCP Streamable HTTP server via initialize + tools/list and hash contracts."""
    cfg = McpTargetConfig(
        name="mcp-snapshot",
        endpoint=endpoint,  # type: ignore[arg-type]
        tool_name="_snapshot_",
        api_key_env=api_key_env,
        timeout_seconds=timeout_seconds,
        headers=headers or {},
    )
    client = McpToolTarget(cfg)
    req_headers = _headers(api_key_env, headers or {})
    client._initialize(req_headers)
    result = client._request("tools/list", {}, req_headers)
    raw_tools = result.get("tools", [])
    if not isinstance(raw_tools, list):
        raise ValueError("MCP tools/list result must contain a tools array")

    tools_map: dict[str, dict[str, Any]] = {}
    for tool in raw_tools:
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            continue
        name = tool["name"]
        description = str(tool.get("description") or "")
        input_schema = tool.get("inputSchema") or {}
        tools_map[name] = {
            "name": name,
            "description": description,
            "description_hash": _canonical_hash(description),
            "input_schema": input_schema,
            "schema_hash": _canonical_hash(input_schema),
        }

    return {
        "schema_version": "1.0",
        "endpoint": endpoint,
        "protocol_version": client._protocol_version,
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "tool_count": len(tools_map),
        "tools": dict(sorted(tools_map.items())),
    }


def diff_mcp_snapshots(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> list[McpToolDrift]:
    """Detect removed tools, JSON-schema drift, and silent description drift."""
    b_tools = baseline.get("tools", {})
    c_tools = candidate.get("tools", {})
    if not isinstance(b_tools, dict) or not isinstance(c_tools, dict):
        raise ValueError("MCP snapshots must contain a 'tools' object")

    drifts: list[McpToolDrift] = []
    all_names = sorted(set(b_tools) | set(c_tools))
    for name in all_names:
        if name not in c_tools:
            drifts.append(McpToolDrift(
                tool_name=name,
                change_type="removed",
                severity="breaking",
                details=f"tool {name!r} was removed from tools/list",
            ))
            continue
        if name not in b_tools:
            drifts.append(McpToolDrift(
                tool_name=name,
                change_type="added",
                severity="info",
                details=f"new tool {name!r} added (verify routing collisions with existing tools)",
            ))
            continue

        b_entry = b_tools[name]
        c_entry = c_tools[name]
        if b_entry.get("schema_hash") != c_entry.get("schema_hash"):
            drifts.append(McpToolDrift(
                tool_name=name,
                change_type="schema_changed",
                severity="breaking",
                details=(
                    f"inputSchema hash changed "
                    f"{b_entry.get('schema_hash')} -> {c_entry.get('schema_hash')}"
                ),
            ))
        if b_entry.get("description_hash") != c_entry.get("description_hash"):
            drifts.append(McpToolDrift(
                tool_name=name,
                change_type="description_changed",
                severity="behavioral_risk",
                details=(
                    f"tool description changed silently "
                    f"({b_entry.get('description_hash')} -> {c_entry.get('description_hash')}): "
                    f"{b_entry.get('description', '')!r} -> {c_entry.get('description', '')!r}"
                ),
            ))

    return drifts
