import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from touchstone.cache import CachedTarget, SQLiteTraceCache
from touchstone.cli import main
from touchstone.models import Case, Run, Trace
from touchstone.runner import load_traces, replay, write_jsonl
from touchstone.scorers import ExactScorer, build_scorer


class CountingTarget:
    name = "counting"

    def __init__(self):
        self.config = {"revision": 1}
        self.calls = 0

    def generate(self, case):
        self.calls += 1
        return Trace(
            case_id=case.id,
            target=self.name,
            prompt=case.prompt,
            output=case.expected,
            duration_ms=5,
        )


def test_sqlite_cache_reuses_only_matching_successful_traces(tmp_path):
    target = CountingTarget()
    cached = CachedTarget(target, SQLiteTraceCache(tmp_path / "cache.sqlite3"))
    case = Case(id="one", prompt="p", expected="yes")

    first = cached.generate(case)
    second = cached.generate(case)
    assert not first.cached
    assert second.cached
    assert second.id != first.id
    assert second.duration_ms == 0
    assert target.calls == 1

    changed_case = case.model_copy(update={"metadata": {"initial_state": {"x": 1}}})
    cached.generate(changed_case)
    assert target.calls == 2

    target.config["revision"] = 2
    cached.generate(case)
    assert target.calls == 3


def test_run_cli_uses_persistent_cache(tmp_path):
    class Handler(BaseHTTPRequestHandler):
        requests = 0

        def do_POST(self):
            Handler.requests += 1
            payload = json.dumps({
                "choices": [{"message": {"content": "yes"}}],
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
            json.dumps({"id": "one", "prompt": "p", "expected": "yes"}) + "\n",
            encoding="utf-8",
        )
        target = tmp_path / "target.json"
        target.write_text(json.dumps({
            "name": "cached-target",
            "base_url": f"http://127.0.0.1:{server.server_port}/v1",
            "model": "fixture",
        }), encoding="utf-8")
        cache = tmp_path / "cache.sqlite3"

        for report_name in ("first.md", "second.md"):
            assert main([
                "run", "--dataset", str(dataset), "--target", str(target),
                "--scorers", "exact", "--cache", str(cache),
                "--out", str(tmp_path / report_name),
            ]) == 0

        assert Handler.requests == 1
        assert "- Cached traces: 1" in (
            (tmp_path / "second.md").read_text(encoding="utf-8")
        )
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_replay_rescores_saved_traces_and_cli_writes_new_results(tmp_path):
    case = Case(id="one", prompt="p", expected="yes")
    trace = Trace(
        case_id=case.id,
        target="saved-target",
        prompt=case.prompt,
        output="yes",
        duration_ms=10,
    )
    saved_run = Run(
        dataset="original.jsonl",
        targets=[trace.target],
        traces=[trace],
        scores=[],
    )
    source = tmp_path / "source.jsonl"
    write_jsonl(saved_run, source)
    assert load_traces(source) == [trace]

    replayed = replay([case], [trace], [ExactScorer()], "cases.jsonl")
    assert replayed.scores[0].passed
    assert replayed.traces[0].id != trace.id

    dataset = tmp_path / "cases.jsonl"
    dataset.write_text(
        json.dumps({"id": "one", "prompt": "p", "expected": "yes"}) + "\n",
        encoding="utf-8",
    )
    report = tmp_path / "replayed.md"
    assert main([
        "replay", "--dataset", str(dataset), "--traces", str(source),
        "--scorers", "exact", "--out", str(report),
    ]) == 0
    assert "| saved-target | generation | exact | 1 | 1 | 100.0% | - |" in (
        report.read_text(encoding="utf-8")
    )
    records = [
        json.loads(line)
        for line in report.with_suffix(".jsonl").read_text(encoding="utf-8").splitlines()
    ]
    replayed_trace = next(record for record in records if record["type"] == "trace")
    assert replayed_trace["id"] != trace.id


def test_replay_rejects_missing_case_trace():
    cases = [
        Case(id="one", prompt="p", expected="yes"),
        Case(id="two", prompt="q", expected="no"),
    ]
    trace = Trace(
        case_id="one",
        target="saved-target",
        prompt="p",
        output="yes",
        duration_ms=1,
    )
    try:
        replay(cases, [trace], [ExactScorer()], "cases.jsonl")
    except ValueError as exc:
        assert "missing trace" in str(exc)
    else:
        raise AssertionError("replay accepted incomplete target coverage")


def test_scorer_entry_point_factory_is_discovered(monkeypatch):
    class CustomScorer:
        name = "custom-rule"
        component = "generation"

        def score(self, case, trace):
            raise NotImplementedError

    class EntryPoint:
        name = "custom-rule"

        def load(self):
            return CustomScorer

    class EntryPoints:
        def select(self, *, group):
            assert group == "touchstone.scorers"
            return [EntryPoint()]

    monkeypatch.setattr("touchstone.scorers.entry_points", lambda: EntryPoints())
    assert isinstance(build_scorer("custom-rule"), CustomScorer)
