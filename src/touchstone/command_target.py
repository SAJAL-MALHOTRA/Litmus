from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from touchstone.models import AgentStep, Case, Contract, Trace

_IGNORED_DIRS = frozenset({".git", "__pycache__", ".pytest_cache", ".mypy_cache", "node_modules"})


class CommandTargetConfig(Contract):
    """Subprocess CLI agent target (Codex CLI, Claude Code, Gemini CLI, or custom scripts)."""

    kind: Literal["command"] = "command"
    name: str = Field(min_length=1)
    argv: list[str] = Field(min_length=1)
    workdir_template: str | None = None
    verify_cmd: list[str] | None = None
    timeout_seconds: float = Field(default=120, gt=0)
    verify_timeout_seconds: float = Field(default=60, gt=0)
    env: dict[str, str] = Field(default_factory=dict)
    stdin_prompt: bool = False


def _snapshot_tree(root: Path) -> dict[str, str]:
    snapshot: dict[str, str] = {}
    if not root.exists():
        return snapshot
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _IGNORED_DIRS]
        base = Path(dirpath)
        for fname in filenames:
            fpath = base / fname
            rel = fpath.relative_to(root).as_posix()
            try:
                digest = hashlib.sha256(fpath.read_bytes()).hexdigest()
            except OSError:
                continue
            snapshot[rel] = digest
    return snapshot


def _diff_snapshots(before: dict[str, str], after: dict[str, str]) -> list[str]:
    changed = [
        rel
        for rel in sorted(set(before) | set(after))
        if before.get(rel) != after.get(rel)
    ]
    return changed


def _resolve_executable(argv: list[str]) -> list[str]:
    if not argv:
        return argv
    resolved = shutil.which(argv[0])
    if resolved:
        return [resolved, *argv[1:]]
    return argv


def _render_argv(
    template: list[str], *, prompt: str, case_id: str, workdir: Path
) -> list[str]:
    rendered = [
        part.replace("{prompt}", prompt)
        .replace("{case_id}", case_id)
        .replace("{workdir}", str(workdir))
        for part in template
    ]
    return _resolve_executable(rendered)


def _extract_cli_usage(stdout: str) -> tuple[int | None, int | None, int | None]:
    """Best-effort token extraction from Codex/Claude JSON or JSONL CLI output."""
    prompt_tok = 0
    comp_tok = 0
    found = False
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        usage = obj.get("usage")
        if isinstance(usage, dict):
            p = usage.get("input_tokens") or usage.get("prompt_tokens")
            c = usage.get("output_tokens") or usage.get("completion_tokens")
            if isinstance(p, int) and not isinstance(p, bool) and p >= 0:
                prompt_tok += p
                found = True
            if isinstance(c, int) and not isinstance(c, bool) and c >= 0:
                comp_tok += c
                found = True
    if not found:
        return None, None, None
    return prompt_tok, comp_tok, prompt_tok + comp_tok


class CommandTarget:
    """Runs a CLI coding agent inside an isolated temp copy of the case workspace."""

    def __init__(self, config: CommandTargetConfig):
        self.config = config
        self.name = config.name

    def _source_workdir(self, case: Case) -> Path | None:
        meta_dir = case.metadata.get("workdir")
        if isinstance(meta_dir, str) and meta_dir.strip():
            return Path(meta_dir)
        if self.config.workdir_template:
            return Path(
                self.config.workdir_template.replace("{case_id}", case.id)
            )
        return None

    def _verify_cmd(self, case: Case) -> list[str] | None:
        meta_cmd = case.metadata.get("verify_cmd")
        if isinstance(meta_cmd, list) and all(isinstance(x, str) for x in meta_cmd) and meta_cmd:
            return meta_cmd
        return self.config.verify_cmd

    def generate(self, case: Case) -> Trace:
        started_at = datetime.now(timezone.utc)
        clock_start = time.perf_counter()
        steps: list[AgentStep] = []
        final_state: dict[str, Any] = {}
        error: str | None = None
        output = ""
        prompt_tokens: int | None = None
        completion_tokens: int | None = None
        total_tokens: int | None = None

        try:
            with tempfile.TemporaryDirectory(prefix="touchstone-cmd-") as tmp_str:
                workdir = Path(tmp_str) / "workspace"
                src_dir = self._source_workdir(case)
                if src_dir is not None:
                    if not src_dir.is_dir():
                        raise ValueError(f"workspace directory does not exist: {src_dir}")
                    shutil.copytree(src_dir, workdir)
                else:
                    workdir.mkdir(parents=True, exist_ok=True)

                before_snap = _snapshot_tree(workdir)
                env = {**os.environ, **self.config.env}
                cmd = _render_argv(
                    self.config.argv,
                    prompt=case.prompt,
                    case_id=case.id,
                    workdir=workdir,
                )

                agent_start = time.perf_counter()
                proc = subprocess.run(
                    cmd,
                    cwd=workdir,
                    env=env,
                    input=case.prompt if self.config.stdin_prompt else None,
                    capture_output=True,
                    text=True,
                    timeout=self.config.timeout_seconds,
                    check=False,
                )
                agent_ms = (time.perf_counter() - agent_start) * 1000
                after_snap = _snapshot_tree(workdir)
                files_changed = _diff_snapshots(before_snap, after_snap)

                output = proc.stdout.strip()
                prompt_tokens, completion_tokens, total_tokens = _extract_cli_usage(
                    proc.stdout
                )
                steps.append(AgentStep(
                    tool_name=Path(self.config.argv[0]).name,
                    arguments={"argv": self.config.argv, "files_changed": files_changed},
                    result={
                        "exit_code": proc.returncode,
                        "stderr_excerpt": proc.stderr.strip()[:400],
                    },
                    status="success" if proc.returncode == 0 else "error",
                    duration_ms=agent_ms,
                ))
                final_state["exit_code"] = proc.returncode
                final_state["files_changed"] = files_changed
                if proc.stderr.strip():
                    final_state["stderr_excerpt"] = proc.stderr.strip()[:400]

                verify_cmd = self._verify_cmd(case)
                if verify_cmd:
                    v_cmd = _render_argv(
                        verify_cmd,
                        prompt=case.prompt,
                        case_id=case.id,
                        workdir=workdir,
                    )
                    v_start = time.perf_counter()
                    v_proc = subprocess.run(
                        v_cmd,
                        cwd=workdir,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=self.config.verify_timeout_seconds,
                        check=False,
                    )
                    v_ms = (time.perf_counter() - v_start) * 1000
                    v_ok = v_proc.returncode == 0
                    steps.append(AgentStep(
                        tool_name="verify",
                        arguments={"argv": verify_cmd},
                        result={
                            "exit_code": v_proc.returncode,
                            "output_excerpt": (v_proc.stdout + "\n" + v_proc.stderr).strip()[:500],
                        },
                        status="success" if v_ok else "error",
                        duration_ms=v_ms,
                    ))
                    final_state["verify_exit_code"] = v_proc.returncode
                    final_state["verify_passed"] = v_ok

                if proc.returncode != 0 and not verify_cmd:
                    error = f"command exited with status {proc.returncode}: {proc.stderr.strip()[:200]}"
        except subprocess.TimeoutExpired as exc:
            error = f"TimeoutExpired: command timed out after {exc.timeout}s"
        except (OSError, ValueError) as exc:
            error = f"{type(exc).__name__}: {exc}"

        elapsed_ms = (time.perf_counter() - clock_start) * 1000
        return Trace(
            case_id=case.id,
            target=self.name,
            target_kind="command",
            components=["agent", "generation"],
            prompt=case.prompt,
            output=output,
            started_at=started_at,
            duration_ms=elapsed_ms,
            error=error,
            agent_steps=steps,
            final_state=final_state,
            component_durations_ms={"agent": elapsed_ms, "generation": elapsed_ms},
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        )
