from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from http.client import HTTPException
from typing import Protocol
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from touchstone.models import Case, TargetConfig, Trace


class Target(Protocol):
    name: str

    def generate(self, case: Case) -> Trace: ...


def _nonneg_int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _extract_usage(usage: object) -> tuple[int | None, int | None, int | None]:
    if not isinstance(usage, dict):
        return None, None, None
    prompt = _nonneg_int(usage.get("prompt_tokens"))
    completion = _nonneg_int(usage.get("completion_tokens"))
    total = _nonneg_int(usage.get("total_tokens"))
    if total is None and prompt is not None and completion is not None:
        total = prompt + completion
    return prompt, completion, total


class RawModelTarget:
    """Calls an OpenAI-compatible chat-completions endpoint directly."""

    def __init__(self, config: TargetConfig):
        self.config = config
        self.name = config.name

    def generate(self, case: Case) -> Trace:
        started = datetime.now(timezone.utc)
        clock_start = time.perf_counter()
        try:
            headers = {"Content-Type": "application/json", **self.config.headers}
            if self.config.api_key_env:
                api_key = os.environ.get(self.config.api_key_env)
                if not api_key:
                    raise ValueError(
                        f"environment variable {self.config.api_key_env!r} is not set"
                    )
                headers["Authorization"] = f"Bearer {api_key}"

            body = json.dumps({
                "model": self.config.model,
                "messages": [{"role": "user", "content": case.prompt}],
            }).encode("utf-8")
            endpoint = f"{str(self.config.base_url).rstrip('/')}/chat/completions"
            request = Request(endpoint, data=body, headers=headers, method="POST")
            with urlopen(request, timeout=self.config.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
            output = payload["choices"][0]["message"]["content"]
            if not isinstance(output, str):
                raise ValueError("endpoint response content is not a string")
            prompt_tokens, completion_tokens, total_tokens = _extract_usage(
                payload.get("usage")
            )
            return Trace(
                case_id=case.id,
                target=self.name,
                prompt=case.prompt,
                output=output,
                started_at=started,
                duration_ms=(time.perf_counter() - clock_start) * 1000,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            )
        except HTTPError as exc:
            error = f"HTTP {exc.code}: {exc.reason}"
        except (
            HTTPException, OSError, TimeoutError, ValueError, KeyError, IndexError, TypeError,
            json.JSONDecodeError,
        ) as exc:
            error = f"{type(exc).__name__}: {exc}"
        return Trace(
            case_id=case.id,
            target=self.name,
            prompt=case.prompt,
            started_at=started,
            duration_ms=(time.perf_counter() - clock_start) * 1000,
            error=error,
        )
