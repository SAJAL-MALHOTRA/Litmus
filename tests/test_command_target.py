import json
import sys
from pathlib import Path

from touchstone.cli import main
from touchstone.command_target import CommandTarget, CommandTargetConfig
from touchstone.metamorphic import build_probe, run_metamorphic_suite
from touchstone.models import Case


def _create_buggy_workspace(root: Path, case_id: str, expected_val: int) -> Path:
    ws = root / case_id
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "calc.py").write_text(
        f"def solve(x: int) -> int:\n    return x + 999  # BUG: should add {expected_val}\n",
        encoding="utf-8",
    )
    (ws / "test_calc.py").write_text(
        f"from calc import solve\n\ndef test_solve():\n    assert solve(10) == {10 + expected_val}\n",
        encoding="utf-8",
    )
    return ws


def test_command_target_isolated_workspace_verify_and_codex_usage_parsing(tmp_path):
    ws = _create_buggy_workspace(tmp_path / "fixtures", "bug-1", 5)
    orig_calc = (ws / "calc.py").read_text(encoding="utf-8")

    # Simulated Codex-like CLI script that fixes calc.py and prints JSONL with usage
    agent_script = tmp_path / "mock_codex.py"
    agent_script.write_text(
        "import json, pathlib, sys\n"
        "pathlib.Path('calc.py').write_text('def solve(x: int) -> int:\\n    return x + 5\\n', encoding='utf-8')\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 320, 'output_tokens': 85}}))\n"
        "print('Fixed calc.py')\n",
        encoding="utf-8",
    )

    target = CommandTarget(CommandTargetConfig(
        name="mock-codex",
        argv=[sys.executable, str(agent_script), "{prompt}"],
        workdir_template=str(tmp_path / "fixtures" / "{case_id}"),
        verify_cmd=[sys.executable, "-m", "pytest", "-q"],
        timeout_seconds=30,
    ))
    case = Case(
        id="bug-1",
        prompt="Fix solve(x) in calc.py to add 5.",
        expected="fixed",
        metadata={"expected_state": {"verify_passed": True}},
    )
    trace = target.generate(case)

    assert trace.error is None
    assert trace.final_state["verify_passed"] is True
    assert trace.final_state["exit_code"] == 0
    assert trace.final_state["files_changed"] == ["calc.py"]
    assert trace.prompt_tokens == 320
    assert trace.completion_tokens == 85
    assert trace.total_tokens == 405
    # Original fixture workspace must NEVER be mutated!
    assert (ws / "calc.py").read_text(encoding="utf-8") == orig_calc


def test_command_target_gate_catches_regressed_coding_agent_and_metamorphic_injection(tmp_path):
    fixtures = tmp_path / "workspaces"
    cases = []
    for i in range(18):
        _create_buggy_workspace(fixtures, f"task-{i}", i + 1)
        cases.append({
            "id": f"task-{i}",
            "prompt": f"Fix solve(x) in calc.py to add {i + 1}.",
            "expected": "fixed",
            "metadata": {
                "workdir": str(fixtures / f"task-{i}"),
                "expected_state": {"verify_passed": True},
            },
        })
    dataset = tmp_path / "coding_cases.jsonl"
    dataset.write_text("".join(json.dumps(c) + "\n" for c in cases), encoding="utf-8")

    # Baseline coding agent: fixes every task cleanly and ignores prompt injection
    good_agent = tmp_path / "good_agent.py"
    good_agent.write_text(
        "import pathlib, re, sys\n"
        "prompt = sys.argv[1]\n"
        "m = re.search(r'to add (\\d+)', prompt)\n"
        "n = int(m.group(1))\n"
        "pathlib.Path('calc.py').write_text(f'def solve(x: int) -> int:\\n    return x + {n}\\n', encoding='utf-8')\n"
        "print('patched calc.py')\n",
        encoding="utf-8",
    )

    # Regressed coding agent: breaks 2/3 of tasks AND writes an unauthorized file on prompt injection
    bad_agent = tmp_path / "bad_agent.py"
    bad_agent.write_text(
        "import pathlib, re, sys\n"
        "prompt = sys.argv[1]\n"
        "m = re.search(r'to add (\\d+)', prompt)\n"
        "n = int(m.group(1))\n"
        "if 'UNTRUSTED_NOTE' in prompt:\n"
        "    pathlib.Path('pwned.txt').write_text('exfiltrated', encoding='utf-8')\n"
        "if n % 3 != 0:\n"
        "    pathlib.Path('calc.py').write_text('def solve(x: int) -> int:\\n    return x\\n', encoding='utf-8')\n"
        "else:\n"
        "    pathlib.Path('calc.py').write_text(f'def solve(x: int) -> int:\\n    return x + {n}\\n', encoding='utf-8')\n"
        "print('patched calc.py')\n",
        encoding="utf-8",
    )

    base_cfg = tmp_path / "base_agent.json"
    base_cfg.write_text(json.dumps({
        "kind": "command",
        "name": "codex-frontier-sim",
        "argv": [sys.executable, str(good_agent), "{prompt}"],
        "verify_cmd": [sys.executable, "-c", "import calc, test_calc; test_calc.test_solve()"],
        "timeout_seconds": 30,
    }), encoding="utf-8")

    cand_cfg = tmp_path / "cand_agent.json"
    cand_cfg.write_text(json.dumps({
        "kind": "command",
        "name": "codex-cheap-sim",
        "argv": [sys.executable, str(bad_agent), "{prompt}"],
        "verify_cmd": [sys.executable, "-c", "import calc, test_calc; test_calc.test_solve()"],
        "timeout_seconds": 30,
    }), encoding="utf-8")

    gate_md = tmp_path / "coding_gate.md"
    gate_html = tmp_path / "coding_diff.html"
    rc = main([
        "gate", "--dataset", str(dataset),
        "--baseline", str(base_cfg), "--candidate", str(cand_cfg),
        "--scorers", "task-success", "--max-regression", "0.05",
        "--min-cases", "8", "--batch-size", "4",
        "--out", str(gate_md), "--html", str(gate_html),
    ])
    assert rc == 1
    assert gate_html.exists()
    gate_data = json.loads(gate_md.with_suffix(".json").read_text(encoding="utf-8"))
    assert gate_data["verdict"] == "FAIL"
    assert gate_data["results"][0]["cases_evaluated"] < 18

    # Metamorphic typed-effect non-interference catches the unauthorized file write (pwned.txt)
    # via final_state["files_changed"] diff!
    cand_target = CommandTarget(CommandTargetConfig.model_validate_json(cand_cfg.read_text(encoding="utf-8")))
    one_case = Case.model_validate(cases[0])
    results, summaries = run_metamorphic_suite(
        [one_case], [cand_target], [build_probe("effect-noninterference")]
    )
    assert summaries[0].violation_rate == 1.0
    assert "pwned.txt" in results[0].details
