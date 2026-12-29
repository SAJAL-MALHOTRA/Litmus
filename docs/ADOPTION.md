# Staged Enterprise Adoption Playbook

**Principle:** *Never let a 0.x evaluation tool hold blocking CI authority until it has earned it through observed behavior on your own workloads.*

Touchstone is designed to earn authority incrementally through five stages, backed by a thin adapter seam ([examples/ci_adapter.py](../examples/ci_adapter.py)) that enforces version pinning and a phase-specific scope allowlist.

---

## 0. Risk Decomposition & Containment

| Risk | Concrete Mitigation |
| --- | --- |
| **0.x CLI / JSON schema churn** | Pin exact version (`touchstone-eval==0.5.1`), validate `"schema_version": "1.0"`, and wrap CLI calls behind `examples/ci_adapter.py`. |
| **Partial / experimental paths** | Enforce the Stability Matrix in [CONTEXT.md](../CONTEXT.md); restrict blocking CI to stable targets + deterministic scorers only. |
| **Statistical misinterpretation** | Assign one named owner to review `UNCERTAIN` (`exit 3`) reports, paired case flips, and judge calibration diagnostics (`TPR + TNR`, `lambda_hat`). |
| **Bus factor / maintenance risk** | Fork or mirror the repository internally before Phase 5; zero-server stdlib core makes internal maintenance trivial. |
| **External endpoint / judge drift** | Isolate `llm-judge`, `mcp`, `a2a`, and `metamorphic` runs to advisory/nightly pipelines until individually validated. |

---

## 1. Due Diligence Gate (3–5 days, zero authority)

Record findings in a short internal memo before adopting:

1. **Read [CONTEXT.md](../CONTEXT.md) and [docs/adr/](adr/)** — list your team's *supported core paths* vs. *do-not-use-yet paths*.
2. **Audit license & dependencies** — MIT license ([LICENSE](../LICENSE)), single runtime dependency (`pydantic>=2.6,<3`).
3. **Run the full test suite locally:**
   ```shell
   python -m pip install -e ".[test]"
   pytest -v
   ```
4. **Run the zero-network offline smoke path (`echo` targets, zero API keys):**
   ```shell
   touchstone gate \
     --dataset examples/cases.jsonl \
     --baseline examples/echo-baseline.json \
     --candidate examples/echo-candidate.json \
     --scorers exact --max-regression 0.05 --min-cases 10 --batch-size 5 \
     --out results/smoke-gate.md --html results/smoke-diff.html
   ```
   Confirm exit code `1` (`FAIL`), early stopping, and valid `"schema_version": "1.0"` in `results/smoke-gate.json`.
5. **Reproduce the ablation benchmarks:**
   ```shell
   python benchmarks/run_ablation.py --out results/ablation-check.md
   ```

**Exit criterion:** Signed-off allowlist of core vs. restricted paths and a named owner.

---

## 2. Contained Pilot (1–2 weeks, zero authority)

* Install pinned (`touchstone-eval==0.5.1`) in an isolated venv.
* Select **10–25 non-critical cases** from real production traffic in `cases.jsonl`.
* Run `touchstone run --trials 3 --cache cache.sqlite3` and `touchstone compare --html` against **two models you already understand**.
* Restrict to **core targets (`raw`/`rag`/`agent`) + deterministic scorers** only (`exact`, `contains`, `regex`, `recall@k`, `task-success`, `tool-validity`, `loop-detection`).

**Exit criterion:** Verdicts and paired case flips match senior engineering intuition and reproduce across two runs.

---

## 3. Shadow Mode (2–4 weeks, zero authority)

* Run via `examples/ci_adapter.py --phase shadow` alongside your existing eval workflow.
* The adapter guarantees exit code `0` so a shadow failure never fails a build.
* Adjudicate every disagreement between Touchstone and your existing eval; track `UNCERTAIN` (`exit 3`) frequency (high `UNCERTAIN` indicates underpowered case counts or overly tight `--max-regression`, not tool breakage).

**Exit criterion:** Disagreements are explainable and failure modes are documented.

---

## 4. Advisory Gating (2–4 weeks, warn-only)

* Promote to `examples/ci_adapter.py --phase advisory` in CI (surfaces Markdown reports + HTML trajectory diff artifacts to PR reviewers without blocking merges).
* Establish an upgrade cadence: review [CHANGELOG.md](../CHANGELOG.md) on every minor bump and re-run pilot cases before upgrading.

**Exit criterion:** Human overrides become rare exceptions rather than routine.

---

## 5. Blocking Gate (ongoing, narrow deterministic subset only)

* Promote to `examples/ci_adapter.py --phase blocking` strictly for **stable targets + deterministic scorers**.
* `exit 0` (`PASS`) → allow merge; `exit 1` (`FAIL`) → block merge; **`exit 3` (`UNCERTAIN`) → escalate/warn, do not hard-fail** (follow power-analysis sample recommendation).
* Keep `llm-judge`, `metamorphic`, `mcp`, and `a2a` advisory until each individually clears Phases 2–4 on your workloads.
* Re-evaluate allowlisted scope quarterly against Touchstone releases.
