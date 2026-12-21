# Touchstone

Touchstone is a small, trace-first model evaluation runner. The v0.1 runner reads JSONL cases, sends each prompt to one or more OpenAI-compatible chat-completions endpoints, applies deterministic code scorers, and writes a Markdown report plus JSONL and SQLite results.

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

The command writes `report.md`, `report.jsonl` (trace and score records), and `report.sqlite3` (runs, traces, and scores tables). It exits with status 1 when any score fails and status 2 for invalid input or an output error, making it usable as a CI gate while preserving results. Target-level request/response failures are captured as failed traces and scored failures so the remaining cases continue. The raw target expects an OpenAI-compatible `POST {base_url}/chat/completions` endpoint returning `choices[0].message.content`; provider-specific adapters and protocols are outside v0.1. Calls run sequentially, with one request per case per target.

## v0.1 scope

Includes Pydantic contracts for cases, target configuration, traces, scores, and runs; JSONL datasets; a raw HTTP target; exact, substring, and regular-expression code scorers; and a CLI Markdown report with durable JSONL/SQLite results. It does not include retrieval or agent targets, model-graded judges, replay/cache, scorer plugins, or provider adapters.
