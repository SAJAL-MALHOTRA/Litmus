# Touchstone

**Statistically rigorous, trace-first behavioral regression testing and release gating for AI applications, agents, RAG pipelines, and MCP servers.**

Traditional software tests assume determinism (`2 + 2 = 4`). Most AI eval tools report fixed-sample point averages from uncalibrated LLM judges and block CI on noisy binary thresholds. **Touchstone** focuses on three mathematically grounded primitives in a single, zero-server Python CLI (`pydantic` is its only runtime dependency):

1. **Paired PR Diffs & Multi-Trial Consistency (`touchstone compare --html`)** — Exact combinatorial `pass@k` and `pass^k` ($\binom{c}{k}/\binom{n}{k}$), cluster-robust paired standard errors (with Agresti-Caffo finite-sample continuity bounds on zero-variance runs), exact McNemar's test, token/latency deltas, and a single-file offline HTML trajectory diff & axial-coding failure tagger.
2. **Calibrated LLM-as-a-Judge (`PPI++` & `Rogan-Gladen`)** — Pairs a small human-labeled anchor split with unlabeled runs to produce bias-corrected pass rates, cross-fitted `PPI++` confidence intervals, disjoint-pool Rogan-Gladen bootstrap CIs, and automatic refusal when a judge fails calibration ($\text{TPR}+\text{TNR} \le 1$).
3. **Anytime-Valid Sequential 3-Way CI Gating (`touchstone gate`)** — Predictable plug-in Empirical-Bernstein betting supermartingales with Bonferroni correction (`exit 0=PASS`, `1=FAIL`, `3=UNCERTAIN`). Built for **fast-failing severe regressions** and **high-volume regression suites (200–1,000+ paired cases)**; on small 10–50 case agent suites, use `touchstone compare --html` + `pass^k` rather than expecting early `PASS` from `gate`.

*(Experimental / advisory extensions also included: `kind: "command"` isolated CLI runner, Streamable HTTP MCP `tools/list` hash-diffing, and heuristic metamorphic probes — see [CONTEXT.md](CONTEXT.md) for the exact Stability Matrix.)*

| Reproducible Statistical Ablation ([benchmarks/RESULTS.md](benchmarks/RESULTS.md)) | Baseline / Naive | Touchstone |
| --- | --- | --- |
| False-positive CI block rate on equal models (`92% vs 92%`, `N=120`) | 10.0% | **0.0%** *(returns `UNCERTAIN`, not false `FAIL`)* |
| Confirmed regression (`94% vs 79%`, `N=120`, `max_regression=2%`) | 120/120 calls (0% saved) | **97.0% FAIL, 43.6% calls saved** |
| Lenient judge MAE (40 human anchors + 260 unlabeled) | 0.109 | **0.046** (cross-fitted PPI++, 93.5% CI coverage, 1.85x mult.) |
| Flaky agent consistency (`p=0.80`, 5 trials) | `pass^1 = 84.0%` | **`pass^5 = 44.0%`** exposed |

> **Project status (`v0.5.5` — Feature-Frozen Research & Engineering Release):** Touchstone is feature-frozen at `v0.5.5` as a self-contained, single-dependency statistical evaluation and behavioral regression-testing system. See **[docs/METHODS.md](docs/METHODS.md)** for full equations, assumptions, and failure modes, and **[examples/DEMO_REPORT.md](examples/DEMO_REPORT.md)** for a reproducible 15-case vs. 60-case release-decision walkthrough.

### Architecture Layers

| Layer | Modules / Commands | Role |
| --- | --- | --- |
| **Core runner** | `run`, `replay`, `--cache`, deterministic scorers | Trace capture (JSONL/SQLite), SHA-256 caching, deterministic assertions before judges |
| **Statistical core** | `compare`, `stats.py` (`pass^k`, Student-$t$ clustered SE, McNemar, Holm) | Paired regression inference, case flips, latency/token deltas, offline HTML diff |
| **Sequential gating** | `gate` (`BettingSequentialGate`) | Anytime-valid 3-way `PASS`/`UNCERTAIN`/`FAIL` with seeded stratified shuffling |
| **Advisory calibration** | `calibration.py` (`PPI++`, `Rogan-Gladen`) | Human-anchor judge debiasing, 2-fold cross-fitting, Youden's $J$ refusal |
| **Experimental / extensions** | `command`, `mcp`, `a2a`, `metamorphic`, `embodied` | Advisory CLI/protocol adapters and domain scorer plugins |

> **Design philosophy & key limitations:** Local-first JSONL/SQLite artifacts, zero provider SDK lock-in, and honest uncertainty boundaries. All numbers in [benchmarks/RESULTS.md](benchmarks/RESULTS.md) are **controlled simulation validations**, not empirical production benchmarks; `touchstone gate` requires exchangeable paired cases and ~100–300+ (zero-noise) to 500–1,000+ (noisy) cases to certify `PASS` on equal models.

## Install

Requires Python 3.10 or later (MIT licensed; `pydantic` is the only runtime dependency).

```shell
python -m pip install -e ".[test]"
pytest
```

### 5-second offline smoke test (zero network or API keys)

```shell
touchstone gate \
  --dataset examples/cases.jsonl \
  --baseline examples/echo-baseline.json \
  --candidate examples/echo-candidate.json \
  --scorers exact --max-regression 0.05 --min-cases 10 --batch-size 5 \
  --out results/smoke-gate.md --html results/smoke-diff.html
```

### Testing CLI coding agents (`codex`, `claude`, custom scripts)

Use `kind: "command"` to run any CLI agent inside an isolated temporary copy of a task workspace, track `files_changed` via SHA-256 diff, parse optional JSONL token usage, and grade outcomes deterministically via `verify_cmd` (e.g., `pytest`):

```shell
touchstone gate \
  --dataset evals/coding_cases.jsonl \
  --baseline examples/codex-target.json \
  --candidate examples/claude-code-target.json \
  --scorers task-success --max-regression 0.02 \
  --out results/agent-gate.md --html results/agent-diff.html
```

See [examples/codex-target.json](examples/codex-target.json) and [examples/claude-code-target.json](examples/claude-code-target.json).

### Documentation, Methodology & Reproducible Demo

* **[docs/METHODS.md](docs/METHODS.md)** — Exact equations, estimands, assumptions, CI derivations, and failure modes for every statistical method.
* **[examples/DEMO_REPORT.md](examples/DEMO_REPORT.md)** — Reproducible release-decision walkthrough (`python examples/demo_release_decision.py`) showing how statistical uncertainty changes a model-downgrade decision.
* **[CONTEXT.md](CONTEXT.md)** — Supported core vs. experimental/partial paths and explicit known limits.
* **[docs/ADOPTION.md](docs/ADOPTION.md)** — Staged rollout playbook + [examples/ci_adapter.py](examples/ci_adapter.py) allowlist wrapper.
* **[docs/adr/](docs/adr/)** — Architecture Decision Records (`0001`–`0004`) and **[CHANGELOG.md](CHANGELOG.md)**.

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

## v0.5 multi-trial reliability, calibrated judges, paired comparison, and sequential CI gating

Run multiple independent trials per case with bounded worker concurrency to measure agent consistency via exact unbiased **`pass@k`** and **`pass^k`** ($\binom{c}{k}/\binom{n}{k}$) alongside OpenAI `usage` token accounting:

```shell
touchstone run --dataset cases.jsonl --target prod.json \
  --scorers exact --trials 5 --concurrency 4 --cache cache.sqlite3 \
  --out results/prod.md
```

Compare two recorded runs on identical paired cases with **clustered standard errors**, exact two-sided **McNemar's test**, 80%-power **MDE**, paired `Pass -> Fail` flip lists, and token/latency deltas:

```shell
touchstone compare --baseline results/prod.jsonl --candidate results/cheap.jsonl \
  --out results/compare.md
```

When `metadata.human_judge_score` labels are provided on a subset of cases, Touchstone automatically computes **PPI++** bias-corrected judge estimates (with optimal power-tuning $\hat{\lambda}$ and effective sample multiplier) and **Rogan-Gladen** binary calibration (with TPR/TNR validation, joint bootstrap CIs, and automatic refusal when $\text{TPR}+\text{TNR} \le 1$).

Run an **anytime-valid 3-way sequential CI release gate** (predictable Empirical-Bernstein betting supermartingales with Bonferroni correction across metrics) that stops early on clear passes or regressions—saving CI API calls while eliminating peeking bias:

```shell
# Live streaming gate (stops calling both targets as soon as PASS or FAIL is certified)
touchstone gate --dataset cases.jsonl \
  --baseline prod.json --candidate cheap.json \
  --scorers exact --max-regression 0.02 --alpha 0.05 \
  --min-cases 10 --batch-size 5 --out results/gate.md

# Offline gate over saved JSONL runs
touchstone gate --baseline-traces results/prod.jsonl \
  --candidate-traces results/cheap.jsonl \
  --max-regression 0.02 --out results/gate.md
```

Gate exit codes: `0` = **PASS** (certified within regression tolerance), `1` = **FAIL** (statistically confirmed regression), `2` = invalid input/error, `3` = **UNCERTAIN** (budget exhausted without statistical separation; report prints a power-analysis sample-size recommendation).

Add `--html results/diff.html` to `touchstone compare` or `touchstone gate` to generate a **zero-server static HTML trajectory diff & axial-coding failure tagger** (view flipped cases side-by-side, tag failure modes locally, and export a failure taxonomy JSON or regression JSONL).

### Metamorphic invariance probes & MCP `tools/list` drift

Run oracle-free metamorphic invariance checks without new human gold labels (`paraphrase-polite`, `paraphrase-terse`, `surface-noise`, `rag-distractor`, `rag-reorder`, `effect-noninterference`):

```shell
touchstone metamorphic --dataset cases.jsonl --target agent.json \
  --probes paraphrase-polite,effect-noninterference \
  --max-violation-rate 0.0 --out results/metamorphic.md
```

Snapshot and diff MCP Streamable HTTP `tools/list` contracts in CI to catch both breaking `inputSchema` edits and silent natural-language tool description drift:

```shell
touchstone mcp-snapshot --endpoint http://localhost:8003/mcp --out mcp_v1.json
touchstone mcp-diff --baseline mcp_v1.json --candidate mcp_v2.json \
  --fail-on-description-drift --out results/mcp_drift.md
```

### Reproducible ablation benchmarks

Run the deterministic zero-API-key ablation suite comparing naive fixed-threshold gating vs. Touchstone's anytime-valid sequential gate, `pass^1` vs. `pass^5`, uncalibrated judges vs. PPI++/Rogan-Gladen, and metamorphic non-interference:

```shell
python benchmarks/run_ablation.py --out benchmarks/RESULTS.md
```

See [benchmarks/RESULTS.md](benchmarks/RESULTS.md) and [examples/workflows/touchstone-gate.yml](examples/workflows/touchstone-gate.yml) (copy into `.github/workflows/` to enable the GitHub Actions CI gate).

## v0.1 scope

This section describes the original v0.1 release; later sections document its extensions.

Includes Pydantic contracts for cases, target configuration, traces, scores, and runs; JSONL datasets; a raw HTTP target; exact, substring, and regular-expression code scorers; and a CLI Markdown report with durable JSONL/SQLite results.
