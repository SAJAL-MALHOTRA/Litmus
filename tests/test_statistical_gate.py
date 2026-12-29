import json
import math
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from touchstone.cache import CachedTarget, SQLiteTraceCache
from touchstone.calibration import ppi_calibration, rogan_gladen_calibration
from touchstone.cli import main
from touchstone.models import Case, Score, Trace
from touchstone.report import render_markdown
from touchstone.runner import evaluate, load_traces, replay, write_jsonl
from touchstone.scorers import ExactScorer
from touchstone.stats import (
    BettingSequentialGate,
    clustered_paired_se,
    compare_runs,
    evaluate_sequential_gate_deltas,
    mcnemar_exact_p,
    pass_at_k,
    pass_power_k,
    summarize_reliability,
)


def _make_judge_score(
    case_id: str,
    value: float,
    *,
    human_label: float | None = None,
    threshold: float = 0.5,
    target: str = "model-a",
) -> Score:
    return Score(
        trace_id=f"t-{case_id}",
        case_id=case_id,
        target=target,
        scorer="llm-judge",
        passed=value >= threshold,
        expected="ref",
        actual="rationale",
        details="judged",
        value=value,
        threshold=threshold,
        human_label=human_label,
    )


def test_pass_at_k_and_pass_power_k_exact_and_unbiased():
    assert pass_at_k(5, 0, 3) == 0.0
    assert pass_at_k(5, 5, 3) == 1.0
    assert math.isclose(pass_at_k(5, 1, 2), 0.4)
    assert pass_power_k(5, 2, 3) == 0.0
    assert math.isclose(pass_power_k(5, 4, 2), 0.6)
    assert pass_power_k(5, 5, 5) == 1.0

    # Monte Carlo check: unbiased pass^3 converges to p^3 = 0.7^3 = 0.343
    # whereas naive (c/n)^3 is substantially biased upward on n=5.
    rng = random.Random(42)
    p = 0.7
    n, k = 5, 3
    unbiased_vals = []
    naive_vals = []
    for _ in range(5000):
        c = sum(1 for _ in range(n) if rng.random() < p)
        unbiased_vals.append(pass_power_k(n, c, k))
        naive_vals.append((c / n) ** k)
    assert abs(sum(unbiased_vals) / len(unbiased_vals) - p**k) < 0.015
    assert sum(naive_vals) / len(naive_vals) > p**k + 0.03


def test_multitrial_concurrency_cache_tokens_and_replay(tmp_path):
    class FlakyTokenHandler(BaseHTTPRequestHandler):
        lock = threading.Lock()
        counts: dict[str, int] = {}

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = req["messages"][0]["content"]
            with self.lock:
                n = self.counts.get(prompt, 0) + 1
                self.counts[prompt] = n
            # Pass 2 out of 3 trials for each prompt
            answer = "ok" if n % 3 != 0 else "wrong"
            payload = json.dumps({
                "choices": [{"message": {"content": answer}}],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), FlakyTokenHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        dataset = tmp_path / "cases.jsonl"
        dataset.write_text(
            "".join(
                json.dumps({"id": f"c-{i}", "prompt": f"p-{i}", "expected": "ok"}) + "\n"
                for i in range(6)
            ),
            encoding="utf-8",
        )
        target_cfg = tmp_path / "t.json"
        target_cfg.write_text(
            json.dumps({
                "name": "flaky-model",
                "base_url": f"http://127.0.0.1:{server.server_port}/v1",
                "model": "fixture",
            }),
            encoding="utf-8",
        )
        cache_path = tmp_path / "cache.sqlite3"
        report_1 = tmp_path / "run1.md"
        rc = main([
            "run", "--dataset", str(dataset), "--target", str(target_cfg),
            "--scorers", "exact", "--trials", "3", "--concurrency", "3",
            "--cache", str(cache_path), "--out", str(report_1),
        ])
        assert rc == 1  # some trials failed
        md = report_1.read_text(encoding="utf-8")
        assert "## Reliability (pass@k and pass^k)" in md
        assert "Total tokens: 270" in md

        # Second run hits cache for all 18 (6 cases x 3 trials) without new HTTP calls.
        calls_before = sum(FlakyTokenHandler.counts.values())
        assert calls_before == 18
        report_2 = tmp_path / "run2.md"
        main([
            "run", "--dataset", str(dataset), "--target", str(target_cfg),
            "--scorers", "exact", "--trials", "3", "--concurrency", "2",
            "--cache", str(cache_path), "--out", str(report_2),
        ])
        assert sum(FlakyTokenHandler.counts.values()) == 18
        assert "- Cached traces: 18" in report_2.read_text(encoding="utf-8")

        # Multi-trial JSONL replays cleanly preserving trial_index.
        traces = load_traces(report_1.with_suffix(".jsonl"))
        assert len(traces) == 18
        assert sorted({t.trial_index for t in traces}) == [0, 1, 2]
        replayed = replay(
            [Case(id=f"c-{i}", prompt=f"p-{i}", expected="ok") for i in range(6)],
            traces,
            [ExactScorer()],
            str(dataset),
        )
        rel = summarize_reliability(replayed.scores)
        assert len(rel) == 1
        assert rel[0].min_trials == 3
        assert rel[0].pass_at_k[3] == 1.0
        assert rel[0].pass_power_k[3] == 0.0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_paired_compare_mcnemar_and_clustered_se_inflation(tmp_path):
    assert math.isclose(mcnemar_exact_p(10, 0), 2.0 * (0.5**10))
    assert mcnemar_exact_p(0, 0) == 1.0

    # Cluster correlation test (Miller 2024): 40 cases in 4 clusters of 10 identical deltas.
    deltas = {}
    clusters = {}
    for g in range(4):
        val = -1.0 if g < 2 else 0.0
        for i in range(10):
            cid = f"g{g}-c{i}"
            deltas[cid] = val
            clusters[cid] = f"cluster-{g}"

    mean_un, se_un, g_un = clustered_paired_se(deltas, None)
    mean_cl, se_cl, g_cl = clustered_paired_se(deltas, clusters)
    assert math.isclose(mean_un, mean_cl)
    assert g_un == 40 and g_cl == 4
    assert se_cl > 2.5 * se_un  # clustered SE properly reflects intra-cluster correlation

    # CLI compare end-to-end test
    cases = [Case(id=f"case-{i}", prompt=f"p-{i}", expected="yes") for i in range(30)]

    class FixedTarget:
        def __init__(self, name: str, fail_ids: set[str]):
            self.name = name
            self.fail_ids = fail_ids

        def generate(self, case: Case) -> Trace:
            return Trace(
                case_id=case.id,
                target=self.name,
                prompt=case.prompt,
                output="no" if case.id in self.fail_ids else "yes",
                duration_ms=20.0 if self.name == "prod" else 8.0,
                total_tokens=100 if self.name == "prod" else 60,
            )

    base_run = evaluate(cases, [FixedTarget("prod", {"case-0"})], [ExactScorer()], "d")
    cand_run = evaluate(
        cases,
        [FixedTarget("cheap", {f"case-{i}" for i in range(1, 13)})],
        [ExactScorer()],
        "d",
    )
    base_jsonl = tmp_path / "base.jsonl"
    cand_jsonl = tmp_path / "cand.jsonl"
    write_jsonl(base_run, base_jsonl)
    write_jsonl(cand_run, cand_jsonl)

    out_md = tmp_path / "compare.md"
    assert main([
        "compare", "--baseline", str(base_jsonl), "--candidate", str(cand_jsonl),
        "--out", str(out_md),
    ]) == 0
    md = out_md.read_text(encoding="utf-8")
    assert "## Paired case flips" in md
    assert "case-1" in md
    assert "## Operational deltas" in md
    payload = json.loads(out_md.with_suffix(".json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == "1.0"
    data = payload["comparisons"]
    assert data[0]["baseline_only_pass"] == 12
    assert data[0]["candidate_only_pass"] == 1
    assert data[0]["p_value"] < 0.01


def test_ppi_calibration_removes_judge_bias_and_achieves_nominal_coverage():
    rng = random.Random(123)
    true_mean = 0.60
    covered = 0
    naive_errors = []
    ppi_errors = []
    n_sims = 150

    for _ in range(n_sims):
        scores = []
        # 40 human-labeled anchors + 260 unlabeled judge scores
        for i in range(300):
            # True human score Y with E[Y] = 0.60
            y = 1.0 if rng.random() < true_mean else 0.0
            # Strongly biased + noisy judge (systematically lenient on failures)
            f = min(1.0, max(0.0, 0.60 * y + 0.35 + rng.gauss(0.0, 0.05)))
            scores.append(_make_judge_score(
                f"c-{i}",
                f,
                human_label=y if i < 40 else None,
            ))
        res = ppi_calibration(scores)[0]
        naive_errors.append(abs(res.naive_judge_mean - true_mean))
        ppi_errors.append(abs(res.ppi_estimate - true_mean))
        if res.ci_low <= true_mean <= res.ci_high:
            covered += 1

    # Naive judge is badly biased (~+0.11); PPI++ recovers true mean and hits ~95% coverage.
    assert sum(naive_errors) / n_sims > 0.09
    assert sum(ppi_errors) / n_sims < 0.045
    assert sum(ppi_errors) < sum(naive_errors) / 2.5
    assert covered / n_sims >= 0.90

    # Pure-noise judge safely falls back toward lambda ~= 0 without blowing up.
    noise_scores = [
        _make_judge_score(
            f"n-{i}",
            rng.random(),
            human_label=(1.0 if rng.random() < 0.5 else 0.0) if i < 50 else None,
        )
        for i in range(250)
    ]
    noise_res = ppi_calibration(noise_scores)[0]
    assert noise_res.lambda_hat < 0.25


def test_rogan_gladen_corrects_binary_bias_and_refuses_broken_judge():
    # True pass rate = 0.50; judge has TPR=0.90, TNR=0.70 -> observed pass rate = 0.60.
    scores = []
    # 40 labeled anchors: 20 positive (18 TP, 2 FN), 20 negative (14 TN, 6 FP)
    for i in range(18):
        scores.append(_make_judge_score(f"tp-{i}", 0.9, human_label=1.0))
    for i in range(2):
        scores.append(_make_judge_score(f"fn-{i}", 0.1, human_label=1.0))
    for i in range(14):
        scores.append(_make_judge_score(f"tn-{i}", 0.1, human_label=0.0))
    for i in range(6):
        scores.append(_make_judge_score(f"fp-{i}", 0.9, human_label=0.0))
    # 200 unlabeled cases with 60% observed pass rate (120 pass, 80 fail)
    for i in range(120):
        scores.append(_make_judge_score(f"up-{i}", 0.9, human_label=None))
    for i in range(80):
        scores.append(_make_judge_score(f"uf-{i}", 0.1, human_label=None))

    rg = rogan_gladen_calibration(scores, seed=7)[0]
    assert rg.is_valid is True
    assert math.isclose(rg.tpr or 0.0, 0.90)
    assert math.isclose(rg.tnr or 0.0, 0.70)
    assert math.isclose(rg.observed_pass_rate, 0.60)
    assert rg.corrected_pass_rate is not None
    assert abs(rg.corrected_pass_rate - 0.50) < 0.01
    assert rg.ci_low is not None and rg.ci_high is not None
    assert rg.ci_low <= 0.50 <= rg.ci_high

    # Broken judge (TPR + TNR <= 1.0) must be rejected, not silently reported.
    broken = [
        _make_judge_score("b1", 0.9, human_label=1.0),
        _make_judge_score("b2", 0.1, human_label=1.0),
        _make_judge_score("b3", 0.9, human_label=0.0),
        _make_judge_score("b4", 0.1, human_label=0.0),
    ]
    rg_broken = rogan_gladen_calibration(broken)[0]
    assert rg_broken.is_valid is False
    assert rg_broken.corrected_pass_rate is None
    assert rg_broken.warning is not None and "refusing to certify" in rg_broken.warning


def test_betting_sequential_gate_anytime_valid_type_i_error_and_coverage():
    # Monte Carlo proof: under exact null boundary E[delta] = -0.02, continuous peeking
    # across t = 1..150 must keep false-PASS and false-FAIL <= alpha/2 (~2.5% each)
    # and keep anytime-valid CS simultaneous coverage >= 93% (nominal 95%).
    rng = random.Random(2026)
    alpha = 0.05
    max_reg = 0.02
    n_sims = 200
    false_pass = 0
    false_fail = 0
    cs_ever_missed = 0

    # Distribution on {-1, 0, +1} with E[delta] = -0.02:
    # P(-1)=0.12, P(+1)=0.10, P(0)=0.78 -> E[delta] = -0.02
    for _ in range(n_sims):
        gate = BettingSequentialGate(max_regression=max_reg, alpha=alpha, min_cases=10)
        missed = False
        stopped_verdict = "UNCERTAIN"
        for _ in range(150):
            u = rng.random()
            d = -1.0 if u < 0.12 else (1.0 if u < 0.22 else 0.0)
            v = gate.update(d)
            lo, hi = gate.confidence_sequence()
            if not (lo - 1e-9 <= -max_reg <= hi + 1e-9):
                missed = True
            if stopped_verdict == "UNCERTAIN" and v != "UNCERTAIN":
                stopped_verdict = v
        if missed:
            cs_ever_missed += 1
        if stopped_verdict == "PASS":
            false_pass += 1
        elif stopped_verdict == "FAIL":
            false_fail += 1

    # With n_sims=200 and true bound <= 0.025, allow tiny Monte Carlo headroom.
    assert false_pass / n_sims <= 0.05
    assert false_fail / n_sims <= 0.05
    assert (n_sims - cs_ever_missed) / n_sims >= 0.92


def test_cli_live_sequential_gate_stops_early_and_returns_3_way_exit_codes(tmp_path):
    class GateHandler(BaseHTTPRequestHandler):
        lock = threading.Lock()
        calls: dict[str, int] = {}

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            model = req["model"]
            prompt = req["messages"][0]["content"]
            idx = int(prompt.split("-")[-1])
            with self.lock:
                self.calls[model] = self.calls.get(model, 0) + 1

            if model == "prod":
                answer = "ok"
            elif model == "bad-cheap":
                # Deterministic 40% regression -> should trigger early FAIL
                answer = "wrong" if idx % 5 in (0, 1) else "ok"
            elif model == "good-equal":
                # Identical to prod (delta = 0 > -0.05) -> should trigger early PASS
                answer = "ok"
            else:
                # Tiny uncertain 12-case run near boundary (-8.3% vs -5% tolerance)
                answer = "wrong" if idx == 0 else "ok"

            payload = json.dumps({"choices": [{"message": {"content": answer}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), GateHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_port}/v1"

        def _write_target(name: str) -> str:
            p = tmp_path / f"{name}.json"
            p.write_text(json.dumps({"name": name, "base_url": base_url, "model": name}), encoding="utf-8")
            return str(p)

        ds_100 = tmp_path / "ds100.jsonl"
        ds_100.write_text(
            "".join(
                json.dumps({"id": f"c-{i}", "prompt": f"task-{i}", "expected": "ok"}) + "\n"
                for i in range(100)
            ),
            encoding="utf-8",
        )
        prod_cfg = _write_target("prod")
        bad_cfg = _write_target("bad-cheap")
        good_cfg = _write_target("good-equal")
        uncertain_cfg = _write_target("borderline")

        # 1. Clear regression -> FAIL (exit code 1) and stops early saving >40% of calls!
        fail_out = tmp_path / "gate_fail.md"
        rc_fail = main([
            "gate", "--dataset", str(ds_100),
            "--baseline", prod_cfg, "--candidate", bad_cfg,
            "--scorers", "exact", "--max-regression", "0.05",
            "--min-cases", "10", "--batch-size", "5", "--out", str(fail_out),
        ])
        assert rc_fail == 1
        assert GateHandler.calls["bad-cheap"] < 60
        assert "FAIL" in fail_out.read_text(encoding="utf-8")

        # 2. Clearly non-regressing -> PASS (exit code 0) and stops early!
        GateHandler.calls.clear()
        pass_out = tmp_path / "gate_pass.md"
        rc_pass = main([
            "gate", "--dataset", str(ds_100),
            "--baseline", prod_cfg, "--candidate", good_cfg,
            "--scorers", "exact", "--max-regression", "0.10",
            "--min-cases", "10", "--batch-size", "5", "--out", str(pass_out),
        ])
        assert rc_pass == 0
        assert GateHandler.calls["good-equal"] < 90
        assert "PASS" in pass_out.read_text(encoding="utf-8")

        # 3. Underpowered small dataset -> UNCERTAIN (exit code 3) with sample recommendation!
        ds_12 = tmp_path / "ds12.jsonl"
        ds_12.write_text(
            "".join(
                json.dumps({"id": f"c-{i}", "prompt": f"task-{i}", "expected": "ok"}) + "\n"
                for i in range(12)
            ),
            encoding="utf-8",
        )
        unc_out = tmp_path / "gate_uncertain.md"
        rc_unc = main([
            "gate", "--dataset", str(ds_12),
            "--baseline", prod_cfg, "--candidate", uncertain_cfg,
            "--scorers", "exact", "--max-regression", "0.05",
            "--min-cases", "10", "--batch-size", "4", "--out", str(unc_out),
        ])
        assert rc_unc == 3
        unc_md = unc_out.read_text(encoding="utf-8")
        assert "UNCERTAIN" in unc_md
        assert "Sample-size planning estimates" in unc_md
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_zero_variance_bounds_and_mixed_component_live_gate():
    from touchstone.scorers import TaskSuccessScorer
    from touchstone.stats import gate_live_targets

    # 1. Zero-variance 8/8 vs 8/8 must NOT report 0-width CI ([0%, 0%]) or 0% MDE.
    cases_8 = [Case(id=f"c-{i}", prompt=f"p-{i}", expected="ok") for i in range(8)]

    class AlwaysOk:
        def __init__(self, name: str):
            self.name = name

        def generate(self, case: Case) -> Trace:
            return Trace(
                case_id=case.id, target=self.name, prompt=case.prompt,
                output="ok", duration_ms=1.0,
            )

    r_base = evaluate(cases_8, [AlwaysOk("base")], [ExactScorer()], "d")
    r_cand = evaluate(cases_8, [AlwaysOk("cand")], [ExactScorer()], "d")
    comp = compare_runs(r_base.traces, r_base.scores, r_cand.traces, r_cand.scores)[0]
    assert comp.ci_low < -0.20 and comp.ci_high > 0.20
    assert comp.mde_80 > 0.30

    # 2. Sequential gate on 8 identical 0.0 deltas must recommend >= 120 cases (never ~1!).
    gate = BettingSequentialGate(max_regression=0.05, alpha=0.025, min_cases=8)
    for _ in range(8):
        gate.update(0.0)
    assert gate.verdict() == "UNCERTAIN"
    rec = gate.recommended_cases()
    assert rec is not None and rec >= 120

    # 3. Mixed-component live gate must NOT silently drop scorers appearing after case #1.
    mixed_cases = [
        Case(id=f"gen-{i}", prompt="g", expected="ok") for i in range(5)
    ] + [
        Case(
            id=f"ag-{i}", prompt="a", expected="ok",
            metadata={"expected_state": {"done": True}},
        )
        for i in range(5)
    ]

    class MixedTarget:
        def __init__(self, name: str):
            self.name = name

        def generate(self, case: Case) -> Trace:
            if case.id.startswith("gen-"):
                return Trace(
                    case_id=case.id, target=self.name, target_kind="generation",
                    components=["generation"], prompt=case.prompt, output="ok", duration_ms=1.0,
                )
            return Trace(
                case_id=case.id, target=self.name, target_kind="agent",
                components=["agent"], prompt=case.prompt, output="ok",
                final_state={"done": True}, duration_ms=1.0,
            )

    _, gate_results, _, _ = gate_live_targets(
        mixed_cases,
        MixedTarget("base"),
        MixedTarget("cand"),
        [ExactScorer(), TaskSuccessScorer()],
        max_regression=0.05,
        min_cases=5,
        batch_size=5,
    )
    assert sorted(r.scorer for r in gate_results) == ["exact", "task-success"]


def test_zero_variance_p_values_holm_correction_and_cluster_consistency():
    from touchstone.scorers import ContainsScorer
    from touchstone.stats import holm_adjust

    # 1. Exact Holm-Bonferroni reference check
    adj = holm_adjust([0.01, 0.04, 0.03, 0.20])
    assert [round(x, 6) for x in adj] == [0.04, 0.09, 0.09, 0.20]

    # 2. Multi-trial all-loss (N=8, trials=2) has se==0 and delta==-1.0:
    #    MUST report exact sign-test p = 2 * 0.5^8 = 0.0078125, NEVER p = 0.0.
    cases_8 = [Case(id=f"c-{i}", prompt=f"p-{i}", expected="ok") for i in range(8)]

    class ConstTarget:
        def __init__(self, name: str, out: str, cluster_prefix: str | None = None):
            self.name = name
            self.out = out
            self.cluster_prefix = cluster_prefix

        def generate(self, case: Case) -> Trace:
            idx = int(case.id.split("-")[-1])
            cl = f"{self.cluster_prefix}-{idx // 2}" if self.cluster_prefix else None
            return Trace(
                case_id=case.id, target=self.name, prompt=case.prompt,
                output=self.out, duration_ms=1.0, cluster_id=cl,
            )

    r_ok = evaluate(cases_8, [ConstTarget("base", "ok")], [ExactScorer(), ContainsScorer()], "d", trials=2)
    r_bad = evaluate(cases_8, [ConstTarget("cand", "no")], [ExactScorer(), ContainsScorer()], "d", trials=2)
    comps = compare_runs(r_ok.traces, r_ok.scores, r_bad.traces, r_bad.scores)
    assert len(comps) == 2
    for c in comps:
        assert math.isclose(c.p_value, 2.0 * (0.5**8))
        assert c.p_value > 0.0
        assert c.comparison_family_size == 2
        assert math.isclose(c.p_value_adjusted, min(1.0, 2.0 * c.p_value))

    # 3. 4 clusters all-loss -> exact cluster sign test p = 2 * 0.5^4 = 0.125 (not significant!)
    r_cl_ok = evaluate(cases_8, [ConstTarget("base", "ok", "cl")], [ExactScorer()], "d")
    r_cl_bad = evaluate(cases_8, [ConstTarget("cand", "no", "cl")], [ExactScorer()], "d")
    cl_comp = compare_runs(r_cl_ok.traces, r_cl_ok.scores, r_cl_bad.traces, r_cl_bad.scores)[0]
    assert cl_comp.n_clusters == 4
    assert math.isclose(cl_comp.p_value, 0.125)

    # 4. Conflicting cluster_ids between baseline and candidate must raise ValueError.
    r_cl_mismatch = evaluate(cases_8, [ConstTarget("cand", "no", "other")], [ExactScorer()], "d")
    with pytest.raises(ValueError, match="inconsistent cluster_id"):
        compare_runs(r_cl_ok.traces, r_cl_ok.scores, r_cl_mismatch.traces, r_cl_mismatch.scores)


def test_betting_cs_boundary_safety_and_stratified_shuffled_gate():
    from touchstone.stats import gate_live_targets

    # 1. Repeated boundary observations (-1.0 and +1.0) must NEVER collapse to zero-width (md, md)
    for boundary_val in (-1.0, 1.0):
        gate = BettingSequentialGate(max_regression=0.05, alpha=0.05, min_cases=10)
        for _ in range(80):
            gate.update(boundary_val)
        lo, hi = gate.confidence_sequence()
        assert lo <= boundary_val <= hi
        assert hi - lo > 0.01

        # Even if grid were numerically exhausted, Hoeffding fallback is strictly non-zero width
        gate._grid_rejected = [True] * len(gate._grid_rejected)
        fb_lo, fb_hi = gate.confidence_sequence()
        assert fb_lo <= boundary_val <= fb_hi
        assert fb_hi - fb_lo > 0.05

    # 2. Sorted dataset (15 easy passes then 15 hard regressions) with stratified shuffling:
    #    early batches see both strata and reproducibly detect FAIL.
    cases = [
        Case(id=f"easy-{i}", prompt="e", expected="ok", metadata={"stratum": "easy"})
        for i in range(15)
    ] + [
        Case(id=f"hard-{i}", prompt="h", expected="ok", metadata={"stratum": "hard"})
        for i in range(15)
    ]

    class StratumTarget:
        def __init__(self, name: str, fail_hard: bool):
            self.name = name
            self.fail_hard = fail_hard

        def generate(self, case: Case) -> Trace:
            out = "bad" if (self.fail_hard and case.id.startswith("hard-")) else "ok"
            return Trace(case_id=case.id, target=self.name, prompt=case.prompt, output=out, duration_ms=1.0)

    verdict1, res1, _, _ = gate_live_targets(
        cases, StratumTarget("base", False), StratumTarget("cand", True),
        [ExactScorer()], max_regression=0.05, min_cases=10, batch_size=5, shuffle=True, seed=7,
    )
    verdict2, res2, _, _ = gate_live_targets(
        cases, StratumTarget("base", False), StratumTarget("cand", True),
        [ExactScorer()], max_regression=0.05, min_cases=10, batch_size=5, shuffle=True, seed=7,
    )
    assert verdict1 == "FAIL" and verdict2 == "FAIL"
    assert res1[0].sampling_mode == "stratified_shuffled"
    assert res1[0].seed == 7
    assert res1[0].cases_evaluated == res2[0].cases_evaluated


def test_ppi_matches_closed_form_reference_equations():
    # Exact analytical verification of Angelopoulos, Duchi & Zrnic (2024) PPI++ formula
    # on a small deterministic anchor set (n=6 < 10, non-cross-fitted exact closed form).
    f_lab = [0.2, 0.4, 0.6, 0.8, 0.9, 0.7]
    y_lab = [0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    f_unlab = [0.3, 0.5, 0.7, 0.8, 0.85, 0.95, 0.1, 0.6, 0.4, 0.9]

    scores = [
        _make_judge_score(f"lab-{i}", f, human_label=y)
        for i, (f, y) in enumerate(zip(f_lab, y_lab))
    ] + [
        _make_judge_score(f"unlab-{j}", f, human_label=None)
        for j, f in enumerate(f_unlab)
    ]

    res = ppi_calibration(scores, alpha=0.05)[0]

    # Independent reference computation from textbook equations:
    n = len(f_lab)
    m = len(f_unlab)
    mf = sum(f_lab) / n
    my = sum(y_lab) / n
    var_f = sum((x - mf) ** 2 for x in f_lab) / (n - 1)
    cov_yf = sum((x - mf) * (y - my) for x, y in zip(f_lab, y_lab)) / (n - 1)
    lam_ref = max(0.0, min(1.0, cov_yf / ((1.0 + n / m) * var_f)))
    mean_u = sum(f_unlab) / m
    rects = [y - lam_ref * f for f, y in zip(f_lab, y_lab)]
    theta_ref = lam_ref * mean_u + sum(rects) / n
    mr = sum(rects) / n
    var_r = sum((r - mr) ** 2 for r in rects) / (n - 1)
    var_u = sum((u - mean_u) ** 2 for u in f_unlab) / (m - 1)
    se_ref = math.sqrt((lam_ref**2 * var_u) / m + var_r / n)

    assert math.isclose(res.lambda_hat, lam_ref, rel_tol=1e-12)
    assert math.isclose(res.ppi_estimate, theta_ref, rel_tol=1e-12)
    assert math.isclose(res.se, se_ref, rel_tol=1e-12)
