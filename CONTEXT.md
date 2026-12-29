# Touchstone Context, Stability Matrix & Known Limits

This document states Touchstone's architectural intent, which paths are stable enough for CI blocking, and which paths are intentionally minimal or experimental.

## What Touchstone Is (and Is Not)

* **Is:** A zero-server, trace-first CLI and Python library for **statistically rigorous behavioral regression testing** of LLMs, RAG pipelines, agents, and MCP servers.
* **Is Not:** A hosted observability SaaS, a tracing collector, a prompt playground, a container/VM sandbox orchestrator, or a provider SDK abstraction layer.

## Stability Matrix (v0.5.x)

Use this matrix when configuring your CI scope allowlist (see [docs/ADOPTION.md](docs/ADOPTION.md)):

| Surface | Status | Recommended CI Authority | Notes |
| --- | --- | --- | --- |
| `echo` target (`kind: "echo"`) | **Stable Core** | Offline smoke / CI self-test | Zero-network deterministic target for pipeline validation. |
| `raw` OpenAI-compatible target (`kind: "raw"`) | **Stable Core** | Blocking-eligible | Sequential or bounded-thread (`--concurrency`), captures `usage` tokens. |
| `retrieval`, `rag`, `agent` HTTP contracts | **Stable Core** | Blocking-eligible | Generic JSON HTTP contracts; no provider SDK lock-in. |
| `command` subprocess target (`kind: "command"`) | **Advisory** | Advisory / Pilot | Isolated temp workspace copy + `verify_cmd` outcome capture for Codex CLI, Claude Code, or local agent scripts. |
| Deterministic scorers (`exact`, `contains`, `regex`, `recall@k`, `precision@k`, `mrr`, `task-success`, `tool-validity`, `step-efficiency`, `loop-detection`) | **Stable Core** | Blocking-eligible | Always executed before LLM judges; zero external API calls. |
| SQLite trace cache (`--cache`) & `touchstone replay` | **Stable Core** | Blocking-eligible | Trial-aware SHA-256 keys; thread-safe SQLite locking. |
| Multi-trial `pass@k` / `pass^k` & `touchstone compare` | **Stable Core** | Advisory / Blocking | Exact combinatorial estimators, clustered paired SEs, exact McNemar's test. |
| `touchstone gate` (deterministic scorers) | **Stable Core** | High-volume CI (`N>=200`) or fast-fail regression checks | Anytime-valid Empirical-Bernstein betting supermartingale (`exit 0/1/3`). On small suites (`N<100`), equal models stay `UNCERTAIN`; use `compare` + `pass^k`. |
| `llm-judge` + `PPI++` & `Rogan-Gladen` calibration | **Advisory** | Advisory / Shadow only | Remote judge dependency; requires human anchor split (`metadata.human_judge_score`). |
| `touchstone metamorphic` probes | **Experimental / Heuristic** | Advisory / Nightly | Simple rule-based text/RAG perturbations (polarity + Jaccard heuristic) and agent typed-effect diffing. |
| `mcp` & `a2a` targets, `mcp-snapshot` / `mcp-diff` | **Partial / Minimal** | Advisory | Focused Streamable HTTP `tools/call` + `tools/list` and blocking text A2A `message/send`. |
| `touchstone.embodied` (FindingDory offline proxies) | **Domain Plugin** | Research only | Offline frame-index matching proxy — **never** equivalent to Habitat simulator HL-SR. |

## Explicit Known Limits

1. **Sequential gate operating regime:** `BettingSequentialGate` guarantees time-uniform Type-I error control ($\le \alpha$) under exchangeable bounded paired differences in $[-1, 1]$. Even with zero noise, certifying `PASS` requires ~103–121 paired cases at `max_regression=5%` and ~262–308 cases at `max_regression=2%` (more under paired noise). Do not expect early `PASS` on 10–50 case suites — use `touchstone compare` + `pass^k` there, and shuffle case order before running `touchstone gate`.
2. **MCP target boundaries:** Implements Streamable HTTP (`2025-11-25`) `initialize`, `tools/list`, and single-tool `tools/call` (JSON or single SSE response). Does **not** implement stream resumption, server-initiated requests, resources, or prompts.
3. **A2A target boundaries:** Implements blocking text `message/send` (`v0.3` JSON-RPC). Does **not** implement agent-card discovery, streaming, async task polling, or non-text parts.
4. **JSON schema versioning:** CLI JSON sidecar outputs (`compare`, `gate`, `metamorphic`, `mcp-snapshot`, `mcp-diff`) carry `"schema_version": "1.0"`. Breaking JSON shape changes will increment the major schema version and be recorded in [CHANGELOG.md](CHANGELOG.md).
5. **Single-maintainer / 0.x maturity:** Pin exact versions (`touchstone-eval==0.5.1`), mirror/fork before granting blocking CI authority, and wrap invocations behind an adapter seam ([examples/ci_adapter.py](examples/ci_adapter.py)).

## Architecture Decision Records

* [ADR-0001: Zero-Server, Single-Dependency Core](docs/adr/0001-zero-server-stdlib-core.md)
* [ADR-0002: Anytime-Valid Sequential 3-Way CI Gating](docs/adr/0002-anytime-valid-sequential-gating.md)
* [ADR-0003: Deterministic Checks First & Calibrated Judges (PPI++ / Rogan-Gladen)](docs/adr/0003-calibrated-judges-over-raw-likert.md)
* [ADR-0004: Minimal Protocol Adapters & Entry-Point Plugin Boundaries](docs/adr/0004-minimal-protocol-and-plugin-boundaries.md)
