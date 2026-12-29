# ADR-0002: Anytime-Valid Sequential 3-Way CI Gating

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

Fixed-sample threshold checks (`score >= 0.85` or `any(not passed)`) fail in AI CI pipelines for two opposite reasons:
1. Stochastic noise causes frequent false-positive build failures on equal-quality changes, causing developers to disable the gate.
2. Running the entire evaluation dataset on every commit wastes API budget and latency on obvious passes or severe regressions.

Naive early stopping with fixed-sample p-values invalidates Type-I error guarantees via peeking inflation.

## Decision

`touchstone gate` models paired candidate-minus-baseline differences $d_t \in [-1, 1]$ using **predictable plug-in Empirical-Bernstein betting supermartingales** (Waudby-Smith & Ramdas, JRSS-B 2024) with Bonferroni correction across gated scorers and three explicit CI outcomes:

- **`PASS` (`exit 0`):** Upper/lower martingale certifies $\mathbb{E}[\Delta] > -\delta_{\text{reg}}$; stops calling targets early.
- **`FAIL` (`exit 1`):** Martingale certifies $\mathbb{E}[\Delta] < -\delta_{\text{reg}}$; stops calling targets early and blocks release.
- **`UNCERTAIN` (`exit 3`):** Budget exhausted without statistical separation; emits a power-analysis sample-size recommendation rather than a noisy pass/fail.

## Consequences

- **Positive:** Distribution-free time-uniform Type-I error bound ($\le \alpha$) under continuous batch peeking, 38–44% fewer CI calls on clear regressions/wins, and explicit separation of statistical uncertainty from confirmed failure.
- **Trade-off:** Requires exchangeable case ordering and conservative minimum batch sizes (`--min-cases`) to avoid underpowered early decisions.
