import json
import sqlite3
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from touchstone.cli import main
from touchstone.dataset import load_dataset
from touchstone.models import Case, Run, Score, Trace
from touchstone.report import render_markdown
from touchstone.runner import evaluate, write_jsonl, write_sqlite
from touchstone.scorers import ContainsScorer, ExactScorer, RegexScorer


def test_included_example_dataset_has_fifty_cases():
    dataset = Path(__file__).parents[1] / "examples" / "cases.jsonl"
    assert len(load_dataset(dataset)) == 50


def test_three_scorers_and_invalid_regex():
    case = Case(id="one", prompt="p", expected="hello")
    trace = Trace(case_id="one", target="test", prompt="p", output="hello world", duration_ms=0)
    assert ExactScorer().score(case, trace).passed is False
    assert ContainsScorer().score(case, trace).passed is True
    assert RegexScorer().score(case, trace).passed is True

    bad_pattern = Case(id="bad", prompt="p", expected="[")
    bad_trace = Trace(case_id="bad", target="test", prompt="p", output="x", duration_ms=0)
    result = RegexScorer().score(bad_pattern, bad_trace)
    assert result.passed is False
    assert result.details.startswith("invalid regex:")


def test_fifty_cases_against_two_targets_and_persist_results(tmp_path):
    cases = [
        Case(id=f"case-{index}", prompt=f"prompt {index}", expected=f"answer {index}")
        for index in range(50)
    ]

    class IndexedTarget:
        def __init__(self, name: str, exact: bool):
            self.name = name
            self.exact = exact

        def generate(self, case: Case) -> Trace:
            output = case.expected if self.exact else f"prefix {case.expected} suffix"
            return Trace(
                case_id=case.id,
                target=self.name,
                prompt=case.prompt,
                output=output,
                duration_ms=1,
            )

    run = evaluate(
        cases,
        [IndexedTarget("model-a", True), IndexedTarget("model-b", False)],
        [ExactScorer(), ContainsScorer(), RegexScorer()],
        "50-cases.jsonl",
    )
    assert len(run.traces) == 100
    assert len(run.scores) == 300
    assert sum(score.passed for score in run.scores if score.target == "model-a") == 150
    assert sum(score.passed for score in run.scores if score.target == "model-b") == 100
    report = render_markdown(run)
    assert "model-a" in report and "model-b" in report
    assert "| model-a | generation | exact | 50 | 50 | 100.0% | - |" in report

    jsonl_path = tmp_path / "results.jsonl"
    sqlite_path = tmp_path / "results.sqlite3"
    write_jsonl(run, jsonl_path)
    write_sqlite(run, sqlite_path)
    assert len(jsonl_path.read_text(encoding="utf-8").splitlines()) == 400
    with sqlite3.connect(sqlite_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM traces").fetchone()[0] == 100
        assert connection.execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 300


def test_target_errors_are_scored_as_failures():
    case = Case(id="one", prompt="p", expected="yes")
    trace = Trace(
        case_id="one", target="broken", prompt="p", output=None, duration_ms=1,
        error="HTTP 503: unavailable",
    )
    score = ContainsScorer().score(case, trace)
    assert score.passed is False
    assert score.details == "target error: HTTP 503: unavailable"


def test_sqlite_adds_component_columns_to_v01_results(tmp_path):
    database = tmp_path / "existing.sqlite3"
    with sqlite3.connect(database) as connection:
        connection.execute("""
            CREATE TABLE scores (
                id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                trace_id TEXT NOT NULL,
                case_id TEXT NOT NULL,
                target TEXT NOT NULL,
                scorer TEXT NOT NULL,
                passed INTEGER NOT NULL,
                score_json TEXT NOT NULL
            )
        """)

    case = Case(id="one", prompt="p", expected="yes")
    trace = Trace(
        case_id=case.id,
        target="model",
        prompt=case.prompt,
        output="yes",
        duration_ms=1,
    )
    run = Run(
        dataset="one.jsonl",
        targets=["model"],
        traces=[trace],
        scores=[ExactScorer().score(case, trace)],
    )
    write_sqlite(run, database)
    with sqlite3.connect(database) as connection:
        result = connection.execute(
            "SELECT component, value, threshold FROM scores"
        ).fetchone()
    assert result == ("generation", None, None)


def test_deterministic_scorers_execute_before_judges():
    events = []
    case = Case(id="one", prompt="p", expected="yes")

    class Target:
        name = "model"

        def generate(self, case):
            return Trace(
                case_id=case.id,
                target=self.name,
                prompt=case.prompt,
                output="yes",
                duration_ms=1,
            )

    class Recorder:
        component = "generation"

        def __init__(self, name, is_judge=False):
            self.name = name
            self.is_judge = is_judge

        def score(self, case, trace):
            events.append(self.name)
            return Score(
                trace_id=trace.id,
                case_id=case.id,
                target=trace.target,
                scorer=self.name,
                passed=True,
                expected=case.expected,
                actual=trace.output or "",
                details="recorded",
            )

    evaluate(
        [case],
        [Target()],
        [Recorder("llm-judge", is_judge=True), Recorder("exact")],
        "one.jsonl",
    )
    assert events == ["exact", "llm-judge"]


def test_cli_runs_fifty_cases_against_two_http_targets(tmp_path):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = request["messages"][0]["content"]
            answer = f"answer {prompt.rsplit(' ', 1)[-1]}"
            payload = json.dumps({
                "choices": [{"message": {"content": answer}}],
            }).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        dataset = tmp_path / "cases.jsonl"
        dataset.write_text(
            "".join(
                json.dumps({
                    "id": f"case-{index}",
                    "prompt": f"prompt {index}",
                    "expected": f"answer {index}",
                }) + "\n"
                for index in range(50)
            ),
            encoding="utf-8",
        )
        base_url = f"http://127.0.0.1:{server.server_port}/v1"
        target_paths = []
        for name in ("model-a", "model-b"):
            target_path = tmp_path / f"{name}.json"
            target_path.write_text(json.dumps({
                "name": name,
                "base_url": base_url,
                "model": name,
            }), encoding="utf-8")
            target_paths.append(target_path)

        report_path = tmp_path / "output" / "report.md"
        args = [
            "run", "--dataset", str(dataset),
            "--target", str(target_paths[0]), "--target", str(target_paths[1]),
            "--scorers", "exact,contains,regex", "--out", str(report_path),
        ]
        assert main(args) == 0
        assert report_path.exists()
        assert "100.0%" in report_path.read_text(encoding="utf-8")
        result_lines = report_path.with_suffix(".jsonl").read_text(
            encoding="utf-8"
        ).splitlines()
        assert len(result_lines) == 400
        with sqlite3.connect(report_path.with_suffix(".sqlite3")) as connection:
            assert connection.execute("SELECT COUNT(*) FROM traces").fetchone()[0] == 100
            assert connection.execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 300

        failing_dataset = tmp_path / "failing.jsonl"
        failing_dataset.write_text(
            json.dumps({"id": "fail", "prompt": "prompt 0", "expected": "wrong"}) + "\n",
            encoding="utf-8",
        )
        failing_report = tmp_path / "failed.md"
        assert main([
            "run", "--dataset", str(failing_dataset),
            "--target", str(target_paths[0]),
            "--scorers", "exact", "--out", str(failing_report),
        ]) == 1
        assert failing_report.exists()
        assert "| FAIL |" in failing_report.read_text(encoding="utf-8")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
