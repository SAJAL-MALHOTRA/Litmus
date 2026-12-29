# Changelog

All notable changes to `touchstone-eval` are documented here.

## [0.5.5] - 2026-12-29 *(Final Feature-Frozen Release)*

### Added
- **Mathematical specification (`docs/METHODS.md`):** Documents every estimator's exact equations, estimands, identifying assumptions, confidence intervals, judge calibration formulas, sequential bounds, and failure modes.
- **Exact finite-sample Student-$t$ inference (`student_t_cdf`, `student_t_ppf`):** Used in `compare_runs()` ($df = G - 1$ clusters) and cross-fitted `ppi_calibration()` ($df = n - 2$ anchors) with exact within-fold cross-fitted variance, resolving small-cluster and small-anchor undercoverage.
- **Independent simulation validation suite (`tests/test_statistical_validation.py`):** Monte Carlo coverage proofs for high-ICC clustered data (contrasting naive vs. clustered Student-$t$ CIs), multi-distribution sequential anytime-valid CS coverage, and cross-fitted PPI++ coverage across lenient/strict judge regimes.
- **Reproducible release-decision demonstration (`examples/demo_release_decision.py`, `examples/DEMO_REPORT.md`):** End-to-end 15-case vs. 60-case customer-support model downgrade walkthrough showing how statistical uncertainty changes release decisions.
- **Project freeze:** Architecture layer table, methodology links, and explicit limitations documented in `README.md`.

## [0.5.4] - 2026-12-29

### Fixed
- **Zero-variance `p_value` consistency (`compare_runs`):** Replaced `p_value = 0.0` on zero-variance clustered/multi-trial differences with the exact two-sided cluster sign test (`mcnemar_exact_p(neg_clusters, pos_clusters)`), matching the finite-sample continuity CI.
- **Multiple-comparison correction (`compare_runs`):** Added Holm-Bonferroni step-down `p_value_adjusted` and explicit `comparison_family_size` alongside raw `p_value` in Markdown and JSON reports.
- **Boundary-safe confidence sequence (`BettingSequentialGate.confidence_sequence`):** Included exact `0.0`/`1.0` boundary points in the betting grid and replaced the degenerate `(md, md)` empty-grid fallback with a provably valid time-uniform Hoeffding radius.
- **Representative case ordering (`touchstone gate`):** Added reproducible seeded shuffling (`--seed 0`, `--no-shuffle` opt-out) with stratified round-robin interleaving when `stratum` or `cluster_id` metadata is present.
- **Cluster consistency validation (`compare_runs`):** Raises `ValueError` on conflicting or missing `cluster_id` assignments between baseline and candidate traces instead of silently overwriting.
- **Honest labeling:** Relabeled sequential `UNCERTAIN` case counts as planning estimates (not formal power certificates) and explicitly labeled `benchmarks/RESULTS.md` as controlled simulation validation.

## [0.5.3] - 2026-12-29

### Fixed
- **Zero-variance CI & MDE bounds (`compare_runs`):** Replaced degenerate `[+0.0%, +0.0%]` Wald CIs and `0.0%` MDE on identical runs with Agresti-Caffo finite-sample continuity bounds.
- **Sequential `UNCERTAIN` sample recommendation (`BettingSequentialGate.recommended_cases`):** Eliminated the `~1 paired cases` bug on zero-variance runs; now computes the exact zero-noise sequential stopping floor alongside a variance-floored sequential sample estimate.
- **Mixed-component live gating (`gate_live_targets`) & $O(1)$ variance:** Pre-registers all selected `(component, scorer)` pairs upfront so late-appearing scorers are never silently dropped and Bonferroni correction is exact; replaced the $O(T^2)$ variance scan with $O(1)$ running moments.
- **Judge calibration math (`calibration.py`):** Added 2-fold cross-fitting to `ppi_calibration` (restoring ~95% nominal CI coverage on small anchor sets) and disjoint labeled/unlabeled resampling in `rogan_gladen_calibration`.
- **Metamorphic & benchmark honesty:** Removed circular domain-hardcoded refund strings from `metamorphic.py`, added negation-polarity flip detection ahead of Jaccard similarity, removed the circular metamorphic section from `benchmarks/run_ablation.py`, and documented `BettingSequentialGate`'s exact sample-size operating regime in `README.md` and `CONTEXT.md`.

## [0.5.2] - 2026-12-29

### Added
- **Native CLI coding-agent target (`kind: "command"`):** `CommandTarget` runs subprocess agents (Codex CLI, Claude Code, Gemini CLI, or custom Python scripts) inside an isolated temporary workspace copy, tracks `files_changed` via SHA-256 diff, parses Codex/Claude JSONL `usage` tokens, and runs deterministic `verify_cmd` test verification.
- Ready-to-run target templates: `examples/codex-target.json` and `examples/claude-code-target.json`.

## [0.5.1] - 2026-12-29

### Added
- **MIT `LICENSE`** and package URL metadata in `pyproject.toml`.
- **Offline `echo` target (`kind: "echo"`)** with optional deterministic fault simulation (`fail_every`) plus `examples/echo-baseline.json` and `examples/echo-candidate.json` for zero-network due-diligence smoke tests.
- **`schema_version: "1.0"`** across all structured CLI JSON outputs (`compare`, `gate`, `metamorphic`, `mcp-snapshot`, `mcp-diff`).
- **Governance & adoption docs:** `CONTEXT.md` (Stability Matrix + explicit known limits), `docs/adr/0001`–`0004`, `docs/ADOPTION.md` (staged rollout playbook), and `examples/ci_adapter.py` (phase-enforced scope allowlist wrapper).

## [0.5.0] - 2026-12-29

### Added
- **Multi-trial reliability engine:** `--trials N`, `--concurrency M`, thread-safe trial-aware SQLite cache keys, OpenAI `usage` token accounting, and exact combinatorial unbiased `pass@k` and `pass^k`.
- **Paired regression comparison (`touchstone compare`):** Cluster-robust paired SEs, exact two-sided McNemar's test, 80%-power MDE, `Pass -> Fail` case flip tracking, operational token/latency deltas, and `--html` offline trajectory diff & axial-coding failure tagger.
- **Calibrated LLM-as-a-Judge (`calibration.py`):** `PPI++` bias-corrected estimates (with optimal `lambda_hat` and effective sample multiplier) and `Rogan-Gladen` binary calibration with joint bootstrap CIs and automatic refusal when `TPR + TNR <= 1`.
- **Anytime-valid 3-way sequential CI gate (`touchstone gate`):** Predictable Empirical-Bernstein betting supermartingales with Bonferroni correction (`exit 0=PASS`, `1=FAIL`, `3=UNCERTAIN` + power-analysis sample recommendation), supporting both live early-stopping and offline JSONL gating.
- **Metamorphic testing & MCP drift:** `touchstone metamorphic` (paraphrase, RAG distractor/reorder, typed-effect non-interference) and `touchstone mcp-snapshot` / `touchstone mcp-diff` (`tools/list` schema & silent description hash-diffing).
- **Reproducible ablation suite:** `benchmarks/run_ablation.py`, `benchmarks/RESULTS.md`, and `examples/workflows/touchstone-gate.yml`.

## [0.4.0] - 2026-12-27

- SQLite trace cache (`--cache`), offline `touchstone replay`, `touchstone.scorers` entry-point plugin discovery, minimal Streamable HTTP MCP and A2A targets, and FindingDory offline frame-match proxy scorers.

## [0.3.0] - 2026-12-27

- Optional OpenAI-compatible `llm-judge` scorer (enforced after deterministic scorers) and descriptive judge calibration metrics (MAE, mean bias, Brier score).

## [0.2.0] - 2026-12-27

- HTTP retrieval, RAG, and agent target contracts plus retrieval (`recall@k`, `precision@k`, `mrr`) and agent (`task-success`, `tool-validity`, `step-efficiency`, `loop-detection`) scorers.

## [0.1.0] - 2026-12-27

- Initial trace-first evaluation runner with strict Pydantic contracts, JSONL/SQLite persistence, Markdown reporting, and deterministic generation scorers (`exact`, `contains`, `regex`).
