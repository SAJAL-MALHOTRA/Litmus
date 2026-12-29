import importlib.util
import json
from pathlib import Path

from touchstone.cli import main

ROOT = Path(__file__).resolve().parents[1]


def _load_ci_adapter():
    spec = importlib.util.spec_from_file_location("ci_adapter", ROOT / "examples" / "ci_adapter.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_offline_echo_smoke_path_zero_network(tmp_path):
    dataset = ROOT / "examples" / "cases.jsonl"
    baseline = ROOT / "examples" / "echo-baseline.json"
    candidate = ROOT / "examples" / "echo-candidate.json"

    # 1. Offline touchstone run succeeds with zero network or API keys.
    base_md = tmp_path / "base.md"
    assert main([
        "run", "--dataset", str(dataset), "--target", str(baseline),
        "--scorers", "exact", "--out", str(base_md),
    ]) == 0
    assert "| echo-baseline | generation | exact | 50 | 50 | 100.0% | - |" in (
        base_md.read_text(encoding="utf-8")
    )

    # 2. Offline touchstone gate catches the deterministic 33% regression early & tags schema_version.
    gate_md = tmp_path / "gate.md"
    gate_html = tmp_path / "gate.html"
    rc = main([
        "gate", "--dataset", str(dataset),
        "--baseline", str(baseline), "--candidate", str(candidate),
        "--scorers", "exact", "--max-regression", "0.05",
        "--min-cases", "10", "--batch-size", "5",
        "--out", str(gate_md), "--html", str(gate_html),
    ])
    assert rc == 1
    gate_json = json.loads(gate_md.with_suffix(".json").read_text(encoding="utf-8"))
    assert gate_json["schema_version"] == "1.0"
    assert gate_json["verdict"] == "FAIL"
    assert gate_json["results"][0]["cases_evaluated"] < 50
    assert gate_html.exists()

    # 3. Offline metamorphic JSON also carries schema_version.
    meta_md = tmp_path / "meta.md"
    assert main([
        "metamorphic", "--dataset", str(dataset), "--target", str(baseline),
        "--probes", "surface-noise", "--out", str(meta_md),
    ]) == 0
    meta_json = json.loads(meta_md.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta_json["schema_version"] == "1.0"


def test_ci_adapter_enforces_phase_allowlists_and_nonblocking_modes(tmp_path):
    adapter = _load_ci_adapter()
    dataset = ROOT / "examples" / "cases.jsonl"
    baseline = ROOT / "examples" / "echo-baseline.json"
    candidate = ROOT / "examples" / "echo-candidate.json"

    # Shadow and advisory phases never fail builds even on confirmed FAIL.
    for phase in ("shadow", "advisory"):
        out = tmp_path / f"{phase}.md"
        rc = adapter.run_adapter([
            "--phase", phase,
            "--dataset", str(dataset),
            "--baseline", str(baseline),
            "--candidate", str(candidate),
            "--scorers", "exact",
            "--max-regression", "0.05",
            "--out", str(out),
        ])
        assert rc == 0
        payload = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
        assert payload["verdict"] == "FAIL"

    # Blocking phase fails CI (exit 1) on confirmed deterministic regression.
    block_out = tmp_path / "blocking.md"
    assert adapter.run_adapter([
        "--phase", "blocking",
        "--dataset", str(dataset),
        "--baseline", str(baseline),
        "--candidate", str(candidate),
        "--scorers", "exact",
        "--max-regression", "0.05",
        "--out", str(block_out),
    ]) == 1

    # Blocking phase rejects non-allowlisted scorers (llm-judge) with exit 2.
    assert adapter.run_adapter([
        "--phase", "blocking",
        "--dataset", str(dataset),
        "--baseline", str(baseline),
        "--candidate", str(candidate),
        "--scorers", "exact,llm-judge",
        "--out", str(tmp_path / "rejected.md"),
    ]) == 2

    # Blocking phase rejects partial protocol targets (mcp) with exit 2.
    mcp_cfg = tmp_path / "mcp.json"
    mcp_cfg.write_text(json.dumps({
        "kind": "mcp",
        "name": "mcp-svc",
        "endpoint": "http://127.0.0.1:8003/mcp",
        "tool_name": "lookup",
    }), encoding="utf-8")
    assert adapter.run_adapter([
        "--phase", "blocking",
        "--dataset", str(dataset),
        "--baseline", str(baseline),
        "--candidate", str(mcp_cfg),
        "--scorers", "exact",
        "--out", str(tmp_path / "rejected-mcp.md"),
    ]) == 2


def test_enterprise_due_diligence_files_present():
    for rel in (
        "LICENSE",
        "CONTEXT.md",
        "CHANGELOG.md",
        "docs/ADOPTION.md",
        "docs/adr/0001-zero-server-stdlib-core.md",
        "docs/adr/0002-anytime-valid-sequential-gating.md",
        "docs/adr/0003-calibrated-judges-over-raw-likert.md",
        "docs/adr/0004-minimal-protocol-and-plugin-boundaries.md",
    ):
        assert (ROOT / rel).is_file(), f"missing required due-diligence doc: {rel}"
