# ADR-0003: Deterministic Checks First & Calibrated Judges (PPI++ / Rogan-Gladen)

- **Status:** Accepted
- **Date:** 2026-12-29

## Context

Uncalibrated LLM-as-a-Judge scores suffer from systematic leniency, verbosity bias, self-preference, and rubric drift. Reporting raw judge averages misleads release decisions and invalidates downstream confidence intervals.

## Decision

1. Deterministic code/state/retrieval/tool scorers **always** execute before `llm-judge` regardless of CLI ordering.
2. Whenever `metadata.human_judge_score` anchors are supplied on a subset of cases, Touchstone automatically computes:
   - **PPI++** (Angelopoulos, Duchi & Zrnic 2024) bias-corrected mean estimates, valid confidence intervals, optimal power-tuning $\hat{\lambda} \in [0, 1]$, and effective human sample multiplier.
   - **Rogan-Gladen** binary pass-rate correction with joint bootstrap confidence intervals propagating both human-anchor calibration error and evaluation sampling variance.
3. If a judge fails calibration ($\text{TPR} + \text{TNR} \le 1$), Touchstone explicitly marks it `UNVERIFIED` and **refuses** to emit a certified corrected pass rate.

## Consequences

- **Positive:** Eliminates silent judge bias when human anchors exist, safely falls back to human-only estimates ($\hat{\lambda} \to 0$) on noisy judges, and keeps `llm-judge` clearly separated from deterministic CI gates.
- **Trade-off:** Requires teams to curate a small human-labeled anchor split (typically 30–50 cases) before trusting calibrated judge intervals.
