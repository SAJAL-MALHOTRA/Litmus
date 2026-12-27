# Touchstone

Touchstone is a small, trace-first model evaluation runner. It reads JSONL cases, captures target traces, applies deterministic component-aware code scorers, and writes a Markdown report plus JSONL and SQLite results.

## Install

Requires Python 3.10 or later.

```shell
python -m pip install -e ".[test]"
pytest
```

## Dataset

Each non-empty line in a dataset is a JSON object with a unique `id`, `prompt`, and `expected` string. `expected` is the exact text for `exact` and `contains` checks, or the regular expression for `regex`. Optional case metadata is preserved in the dataset contract.

```json
{"id":"greeting","prompt":"Return exactly: hello","expected":"hello"}
{"id":"digits","prompt":"Return a three-digit number","expected":"^[0-9]{3}$"}
```

## Targets and execution

Create one JSON config per model/endpoint. The target URL is the base URL preceding `/chat/completions` (for example `https://api.example.test/v1`). Keep credentials outside config files and reference an environment variable instead:

```json
{
  "name": "model-a",
  "base_url": "https://api.example.test/v1",
  "model": "model-a",
  "api_key_env": "MODEL_A_API_KEY",
  "timeout_seconds": 60
}
```

Run one or several targets against the same dataset. Repeat `--target` for each model:

```shell
touchstone run --dataset examples/cases.jsonl \
  --target model-a.json --target model-b.json \
  --scorers exact,contains,regex --out results/report.md
```

`examples/cases.jsonl` contains 50 simple synthetic cases for a pipeline smoke test, not a model-quality benchmark. Replace it with your own evaluation dataset for meaningful results.

The command writes `report.md`, `report.jsonl` (trace and score records), and `report.sqlite3` (runs, traces, and scores tables). It exits with status 1 when a score fails or a target errors, and status 2 for invalid input, output errors, or when no selected scorer matches any target component. Target-level request/response failures are captured as failed traces so remaining cases continue. The raw target expects an OpenAI-compatible `POST {base_url}/chat/completions` endpoint returning `choices[0].message.content`; provider-specific adapters and protocols are outside v0.1. Calls run sequentially, with one request per case per target.

## v0.2 retrieval and agent targets

The v0.2 HTTP contracts let a retrieval service or agent expose its own pipeline without binding Touchstone to a provider SDK. RAG targets compose a retrieval endpoint with the existing raw model target. Retrieval requests are `POST` JSON `{ "query": "...", "top_k": 5 }` and return `{ "documents": [{ "id": "...", "content": "...", "score": 0.9 }] }`. Agent requests are `POST` JSON with `case_id`, `prompt`, and `initial_state`; responses contain `output`, optional `steps` (tool name, arguments, result, status, duration), and optional `final_state`. API keys are read from the configured environment variable, never stored in target JSON.

Examples of the target config shapes:

```json
{"kind":"retrieval","name":"search","endpoint":"http://localhost:8001/retrieve","top_k":5}
```

```json
{
  "kind": "rag",
  "name": "local-rag",
  "retrieval": {"endpoint":"http://localhost:8001/retrieve","top_k":5},
  "generation": {
    "name":"model",
    "base_url":"https://api.example.test/v1",
    "model":"model-name",
    "api_key_env":"MODEL_API_KEY"
  }
}
```

```json
{"kind":"agent","name":"support-agent","endpoint":"http://localhost:8002/run"}
```

Traces retain retrieved document IDs, text, rank scores and metadata; RAG request prompts; agent tool calls/results and final environment state; and per-component durations. These artifacts are included in JSONL and SQLite records. The Markdown report shows component-scoped scores and a trace-artifact summary.

Scorers are applied only to traces that contain their component. Generation scorers are `exact`, `contains`, and `regex`; retrieval scorers are `recall@k`, `precision@k`, and `mrr`; agent scorers are `task-success`, `tool-validity`, `step-efficiency`, and `loop-detection`. Dataset `metadata` supplies `relevant_document_ids` for retrieval, optional per-scorer `score_thresholds`, and `expected_outcome` and/or `expected_state` for task success. Agent validation uses `valid_tools` and `max_steps`; loop detection defaults to flagging three identical tool-and-argument calls and can be tuned with `loop_threshold`. Retrieval metrics store their numeric value; without a configured threshold, a successfully computed metric is recorded but does not fail the run.

The component integration tests use deterministic local HTTP fixtures; no live retrieval service, agent framework, or model credentials are required by the test suite. These generic endpoints are integration contracts, not provider-specific adapters.

## v0.3 LLM judge and calibration

The optional `llm-judge` scorer uses an OpenAI-compatible chat-completions endpoint. Add a judge config and include the scorer:

```json
{
  "base_url": "https://api.example.test/v1",
  "model": "judge-model",
  "api_key_env": "JUDGE_API_KEY",
  "component": "generation",
  "pass_threshold": 0.7,
  "rubric": "Assess factual correctness and whether the answer follows the requested format."
}
```

```shell
touchstone run --dataset cases.jsonl --target model.json \
  --scorers exact,contains,llm-judge \
  --judge-config judge.json --out results/judged.md
```

Deterministic code scorers run before `llm-judge` even if the command lists the judge first. Judge responses must contain JSON with a numeric `score` from 0 to 1 and a non-empty `rationale`; malformed responses become failed scores. A case may override the pass threshold with `metadata.score_thresholds["llm-judge"]` or the rubric with `metadata.judge_rubric`. For agent judging, supply `metadata.expected_outcome` and/or `metadata.expected_state`; the configured component selects generation, retrieval, or agent evidence. The judge receives the prompt, expected result, output, and component artifacts as appropriate, but not the human calibration label.

Add `metadata.human_judge_score` in the range 0–1 to labeled cases. The report then includes per-target human agreement summaries: mean absolute error, mean signed bias (positive means the judge scores higher than the human), and mean squared error (Brier-style score). This is descriptive calibration against supplied labels; it does not fit or change the judge. Judge requests send case content and trace artifacts to the configured endpoint, so only use an endpoint approved for that data. Tests use a deterministic local judge fixture and require no live credentials. Replay/cache, scorer plugins, and MCP/A2A targets are documented in the v0.4 section.

## v0.4 cache, replay, plugins, and protocol targets

Add `--cache path/to/cache.sqlite3` to `touchstone run` to reuse successful traces. Cache keys include the complete case and target configuration; target errors are not cached. Cache hits are marked in JSONL and counted in the report. To invalidate cached results, use a different cache path or remove the cache file.

Replay recorded target traces against a dataset without calling the target again:

```shell
touchstone replay --dataset cases.jsonl --traces results/run.jsonl \
  --scorers exact,contains --out results/replayed.md
```

Replay checks that the traces cover every dataset case for each recorded target, then generates new score and trace IDs for the replayed run. `llm-judge` is intentionally unavailable because it requires a remote judge request. Third-party scorers may perform their own I/O; use only trusted plugins when offline behavior is required.

External scorers are discovered from the `touchstone.scorers` Python entry-point group. An entry point must be named after the scorer and load a zero-argument class/factory returning an object with a matching `name`, a `component` string, and a `score(case, trace)` method. For example:

```toml
[project.entry-points."touchstone.scorers"]
my-rule = "my_package.scorers:MyRuleScorer"
```

Two minimal protocol targets are available:

```json
{
  "kind": "mcp",
  "name": "mcp-lookup",
  "endpoint": "http://localhost:8003/mcp",
  "tool_name": "lookup",
  "prompt_argument": "query",
  "arguments": {"collection": "support"}
}
```

The MCP target initializes a Streamable HTTP session and calls the configured tool with the case prompt added under `prompt_argument`. It accepts JSON or a single SSE JSON-RPC response and records the tool result as an agent step. This is a focused tools/call adapter, not a complete MCP client: it does not support stream resumption, server-initiated requests, or resources/prompts.

```json
{
  "kind": "a2a",
  "name": "remote-agent",
  "endpoint": "http://localhost:8004"
}
```

The A2A target sends a blocking text `message/send` over JSON-RPC and captures text from a completed task or returned message. The endpoint should be the JSON-RPC transport URL declared by the remote agent. Agent-card discovery, streaming, task polling, and non-text parts are not implemented. Both targets accept the standard `api_key_env`, `timeout_seconds`, and `headers` options; credentials belong in environment variables, not config files.

The protocol tests use local deterministic fixtures. No live MCP/A2A services, model endpoints, or credentials are required. The MCP request flow follows the [2025-11-25 Streamable HTTP and tools specifications](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) and the A2A target uses the [v0.3 JSON-RPC message/send contract](https://a2a-protocol.org/v0.3.0/specification/).

## v0.1 scope

This section describes the original v0.1 release; later sections document its extensions.

Includes Pydantic contracts for cases, target configuration, traces, scores, and runs; JSONL datasets; a raw HTTP target; exact, substring, and regular-expression code scorers; and a CLI Markdown report with durable JSONL/SQLite results.
