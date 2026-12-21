import json
import sqlite3
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from touchstone.cli import main
from touchstone.models import AgentStep, Case, RetrievedDocument, Trace
from touchstone.scorers import (
    LoopDetectionScorer,
    RecallAtKScorer,
    StepEfficiencyScorer,
    TaskSuccessScorer,
    ToolCallValidityScorer,
)


@contextmanager
def local_pipeline_server():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/retrieve":
                response = {
                    "documents": [
                        {"id": "doc-2", "content": "Unrelated content.", "score": 0.9},
                        {"id": "doc-1", "content": "The answer is 42.", "score": 0.2},
                    ],
                }
            elif self.path == "/v1/chat/completions":
                prompt = body["messages"][0]["content"]
                if "Retrieved documents:" in prompt:
                    assert "[doc-1] The answer is 42." in prompt
                response = {"choices": [{"message": {"content": "42"}}]}
            elif self.path == "/judge/v1/chat/completions":
                assert body["temperature"] == 0
                user_content = json.loads(body["messages"][1]["content"])
                assert "human_judge_score" not in user_content["evidence"]
                response = {
                    "choices": [{
                        "message": {
                            "content": json.dumps({
                                "score": 0.8,
                                "rationale": "The answer matches the expected result.",
                            }),
                        },
                    }],
                }
            elif self.path == "/agent":
                response = {
                    "output": "done",
                    "steps": [
                        {
                            "tool_name": "lookup",
                            "arguments": {"item": "ticket-7"},
                            "result": {"found": True},
                            "status": "success",
                            "duration_ms": 3,
                        },
                        {
                            "tool_name": "close_ticket",
                            "arguments": {"item": "ticket-7"},
                            "result": {"closed": True},
                            "status": "success",
                            "duration_ms": 2,
                        },
                    ],
                    "final_state": {
                        "ticket": {"id": "ticket-7", "closed": True},
                        "completed": True,
                    },
                }
            else:
                self.send_error(404)
                return

            payload = json.dumps(response).encode("utf-8")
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
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def _write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def test_rag_cli_captures_retrieval_and_generation_components(tmp_path):
    with local_pipeline_server() as base_url:
        dataset = tmp_path / "rag.jsonl"
        dataset.write_text(
            json.dumps({
                "id": "rag-case",
                "prompt": "What is the answer?",
                "expected": "42",
                "metadata": {
                    "relevant_document_ids": ["doc-1"],
                    "score_thresholds": {
                        "recall@2": 1,
                        "precision@2": 0.5,
                        "mrr": 0.5,
                    },
                },
            }) + "\n",
            encoding="utf-8",
        )
        target = tmp_path / "rag-target.json"
        _write_json(target, {
            "kind": "rag",
            "name": "local-rag",
            "retrieval": {
                "endpoint": f"{base_url}/retrieve",
                "top_k": 2,
            },
            "generation": {
                "name": "local-model",
                "base_url": f"{base_url}/v1",
                "model": "fixture",
            },
        })
        report_path = tmp_path / "rag-report.md"
        assert main([
            "run", "--dataset", str(dataset), "--target", str(target),
            "--scorers", "exact,recall@2,precision@2,mrr,task-success",
            "--out", str(report_path),
        ]) == 0

        records = [
            json.loads(line)
            for line in report_path.with_suffix(".jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]
        trace = next(record for record in records if record["type"] == "trace")
        scores = [record for record in records if record["type"] == "score"]
        assert trace["components"] == ["retrieval", "generation"]
        assert trace["request_prompt"].startswith("Answer the query")
        assert [doc["id"] for doc in trace["retrieved_documents"]] == ["doc-2", "doc-1"]
        assert set(trace["component_durations_ms"]) == {"retrieval", "generation"}
        assert {score["component"] for score in scores} == {"retrieval", "generation"}
        assert {score["scorer"] for score in scores} == {
            "exact", "recall@2", "precision@2", "mrr",
        }
        values = {score["scorer"]: score["value"] for score in scores}
        assert values == {"exact": None, "recall@2": 1.0, "precision@2": 0.5, "mrr": 0.5}
        assert "doc-2, doc-1" in report_path.read_text(encoding="utf-8")
        with sqlite3.connect(report_path.with_suffix(".sqlite3")) as connection:
            stored = json.loads(
                connection.execute("SELECT trace_json FROM traces").fetchone()[0]
            )
            metric_rows = connection.execute(
                "SELECT scorer, component, value, threshold FROM scores ORDER BY scorer"
            ).fetchall()
        assert stored["retrieved_documents"][0]["id"] == "doc-2"
        assert ("precision@2", "retrieval", 0.5, 0.5) in metric_rows


def test_retrieval_target_emits_only_retrieval_scores(tmp_path):
    with local_pipeline_server() as base_url:
        dataset = tmp_path / "retrieval.jsonl"
        dataset.write_text(
            json.dumps({
                "id": "retrieval-case",
                "prompt": "What is the answer?",
                "expected": "unused",
                "metadata": {"relevant_document_ids": ["doc-1"]},
            }) + "\n",
            encoding="utf-8",
        )
        target = tmp_path / "retrieval-target.json"
        _write_json(target, {
            "kind": "retrieval",
            "name": "local-search",
            "endpoint": f"{base_url}/retrieve",
            "top_k": 2,
        })
        report_path = tmp_path / "retrieval-report.md"
        assert main([
            "run", "--dataset", str(dataset), "--target", str(target),
            "--scorers", "exact,recall@2,precision@2,mrr",
            "--out", str(report_path),
        ]) == 0
        records = [
            json.loads(line)
            for line in report_path.with_suffix(".jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]
        trace = next(record for record in records if record["type"] == "trace")
        scores = [record for record in records if record["type"] == "score"]
        assert trace["output"] is None
        assert trace["components"] == ["retrieval"]
        assert {score["component"] for score in scores} == {"retrieval"}
        assert "exact" not in {score["scorer"] for score in scores}


def test_agent_cli_scores_outcome_tools_efficiency_and_state(tmp_path):
    with local_pipeline_server() as base_url:
        dataset = tmp_path / "agent.jsonl"
        dataset.write_text(
            json.dumps({
                "id": "agent-case",
                "prompt": "Close ticket ticket-7",
                "expected": "unused by agent scorers",
                "metadata": {
                    "expected_outcome": "done",
                    "expected_state": {"ticket": {"closed": True}},
                    "valid_tools": ["lookup", "close_ticket"],
                    "max_steps": 2,
                },
            }) + "\n",
            encoding="utf-8",
        )
        target = tmp_path / "agent-target.json"
        _write_json(target, {
            "kind": "agent",
            "name": "local-agent",
            "endpoint": f"{base_url}/agent",
        })
        report_path = tmp_path / "agent-report.md"
        assert main([
            "run", "--dataset", str(dataset), "--target", str(target),
            "--scorers", "exact,task-success,tool-validity,step-efficiency,loop-detection",
            "--out", str(report_path),
        ]) == 0

        records = [
            json.loads(line)
            for line in report_path.with_suffix(".jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]
        trace = next(record for record in records if record["type"] == "trace")
        scores = [record for record in records if record["type"] == "score"]
        assert trace["target_kind"] == "agent"
        assert [step["tool_name"] for step in trace["agent_steps"]] == [
            "lookup", "close_ticket",
        ]
        assert trace["final_state"]["ticket"]["closed"] is True
        assert len(scores) == 4
        assert all(score["passed"] for score in scores)


def test_loop_detection_rejects_repeated_identical_tool_calls():
    case = Case(
        id="loop",
        prompt="look up ticket",
        expected="unused",
        metadata={"loop_threshold": 2},
    )
    trace = Trace(
        case_id=case.id,
        target="agent",
        target_kind="agent",
        components=["agent"],
        prompt=case.prompt,
        duration_ms=1,
        agent_steps=[
            AgentStep(tool_name="lookup", arguments={"id": "ticket-7"}),
            AgentStep(tool_name="lookup", arguments={"id": "ticket-7"}),
        ],
    )
    score = LoopDetectionScorer().score(case, trace)
    assert score.passed is False
    assert "repeated tool-call loop" in score.details


def test_retrieval_metric_threshold_fails_below_target():
    case = Case(
        id="retrieval-threshold",
        prompt="find relevant docs",
        expected="unused",
        metadata={
            "relevant_document_ids": ["doc-1", "doc-2"],
            "score_thresholds": {"recall@2": 0.75},
        },
    )
    trace = Trace(
        case_id=case.id,
        target="search",
        target_kind="retrieval",
        components=["retrieval"],
        prompt=case.prompt,
        duration_ms=1,
        retrieved_documents=[
            RetrievedDocument(id="doc-1", content="relevant"),
            RetrievedDocument(id="doc-3", content="not relevant"),
        ],
    )
    score = RecallAtKScorer(2).score(case, trace)
    assert score.value == 0.5
    assert score.threshold == 0.75
    assert score.passed is False


def test_agent_scorers_fail_invalid_tools_and_excess_steps():
    case = Case(
        id="agent-limits",
        prompt="finish",
        expected="unused",
        metadata={
            "expected_outcome": "done",
            "expected_state": {"complete": True},
            "valid_tools": ["finish"],
            "max_steps": 1,
        },
    )
    trace = Trace(
        case_id=case.id,
        target="agent",
        target_kind="agent",
        components=["agent"],
        prompt=case.prompt,
        output="done",
        duration_ms=1,
        agent_steps=[
            AgentStep(tool_name="unknown"),
            AgentStep(tool_name="finish"),
        ],
        final_state={"complete": True},
    )
    assert TaskSuccessScorer().score(case, trace).passed
    assert not ToolCallValidityScorer().score(case, trace).passed
    assert not StepEfficiencyScorer().score(case, trace).passed


def test_llm_judge_and_calibration_run_after_deterministic_scorers(tmp_path):
    with local_pipeline_server() as base_url:
        dataset = tmp_path / "judged.jsonl"
        dataset.write_text(
            "".join(
                json.dumps({
                    "id": f"judge-case-{index}",
                    "prompt": "What is the answer?",
                    "expected": "42",
                    "metadata": {"human_judge_score": human_score},
                }) + "\n"
                for index, human_score in enumerate((0.75, 0.9), start=1)
            ),
            encoding="utf-8",
        )
        target = tmp_path / "model-target.json"
        _write_json(target, {
            "name": "local-model",
            "base_url": f"{base_url}/v1",
            "model": "fixture",
        })
        judge_config = tmp_path / "judge.json"
        _write_json(judge_config, {
            "base_url": f"{base_url}/judge/v1",
            "model": "judge-fixture",
            "pass_threshold": 0.7,
            "rubric": "Score correctness.",
        })
        report_path = tmp_path / "judged-report.md"
        assert main([
            "run", "--dataset", str(dataset), "--target", str(target),
            "--scorers", "llm-judge,exact",
            "--judge-config", str(judge_config),
            "--out", str(report_path),
        ]) == 0

        records = [
            json.loads(line)
            for line in report_path.with_suffix(".jsonl").read_text(
                encoding="utf-8"
            ).splitlines()
        ]
        scores = [record for record in records if record["type"] == "score"]
        assert [score["scorer"] for score in scores] == [
            "exact", "llm-judge", "exact", "llm-judge",
        ]
        judge_scores = [score for score in scores if score["scorer"] == "llm-judge"]
        assert all(score["passed"] for score in judge_scores)
        assert [score["human_label"] for score in judge_scores] == [0.75, 0.9]
        report = report_path.read_text(encoding="utf-8")
        assert "| local-model | 2 | 0.075 | -0.025 | 0.006 |" in report
        with sqlite3.connect(report_path.with_suffix(".sqlite3")) as connection:
            labels = connection.execute(
                "SELECT value, human_label FROM scores "
                "WHERE scorer = 'llm-judge' ORDER BY case_id"
            ).fetchall()
        assert labels == [(0.8, 0.75), (0.8, 0.9)]


def test_llm_judge_requires_its_config(tmp_path):
    dataset = tmp_path / "case.jsonl"
    dataset.write_text(
        json.dumps({"id": "one", "prompt": "p", "expected": "yes"}) + "\n",
        encoding="utf-8",
    )
    target = tmp_path / "target.json"
    _write_json(target, {
        "name": "model",
        "base_url": "http://127.0.0.1:8000/v1",
        "model": "fixture",
    })
    assert main([
        "run", "--dataset", str(dataset), "--target", str(target),
        "--scorers", "llm-judge", "--out", str(tmp_path / "out.md"),
    ]) == 2
