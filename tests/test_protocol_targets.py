import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from touchstone.component_targets import build_target
from touchstone.models import Case


def test_mcp_target_initializes_session_and_captures_tool_trace():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if body["method"] == "initialize":
                assert "MCP-Protocol-Version" not in self.headers
                assert "application/json" in self.headers["Accept"]
                assert "text/event-stream" in self.headers["Accept"]
                self._json({
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "serverInfo": {"name": "fixture", "version": "1"},
                    },
                }, session=True)
            elif body["method"] == "notifications/initialized":
                assert self.headers["MCP-Session-Id"] == "fixture-session"
                self.send_response(202)
                self.end_headers()
            elif body["method"] == "tools/call":
                assert self.headers["MCP-Session-Id"] == "fixture-session"
                assert self.headers["MCP-Protocol-Version"] == "2025-11-25"
                assert body["params"] == {
                    "name": "lookup",
                    "arguments": {"collection": "docs", "query": "find answer"},
                }
                result = {
                    "jsonrpc": "2.0",
                    "id": body["id"],
                    "result": {
                        "content": [{"type": "text", "text": "found"}],
                        "isError": False,
                    },
                }
                payload = json.dumps(result).encode()
                event = b"event: message\ndata: " + payload + b"\n\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(event)))
                self.end_headers()
                self.wfile.write(event)
            else:
                self.send_error(404)

        def _json(self, value, session=False):
            payload = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            if session:
                self.send_header("MCP-Session-Id", "fixture-session")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    server, thread, endpoint = _start_server(Handler, "/mcp")
    try:
        target = build_target({
            "kind": "mcp",
            "name": "mcp-fixture",
            "endpoint": endpoint,
            "tool_name": "lookup",
            "prompt_argument": "query",
            "arguments": {"collection": "docs"},
        })
        trace = target.generate(Case(
            id="one", prompt="find answer", expected="found"
        ))
        assert trace.output == "found"
        assert trace.target_kind == "mcp"
        assert trace.agent_steps[0].tool_name == "lookup"
        assert trace.error is None
    finally:
        _stop_server(server, thread)


def test_a2a_target_sends_message_and_captures_completed_task_output():
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["method"] == "message/send"
            assert body["params"]["message"]["role"] == "user"
            assert body["params"]["message"]["parts"] == [
                {"kind": "text", "text": "do the work"}
            ]
            self._json({
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {
                    "id": "task-1",
                    "contextId": "context-1",
                    "status": {"state": "completed"},
                    "artifacts": [{
                        "artifactId": "artifact-1",
                        "parts": [{"kind": "text", "text": "done"}],
                    }],
                },
            })

        def _json(self, value):
            payload = json.dumps(value).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            pass

    server, thread, endpoint = _start_server(Handler, "/a2a")
    try:
        target = build_target({
            "kind": "a2a",
            "name": "a2a-fixture",
            "endpoint": endpoint,
        })
        trace = target.generate(Case(
            id="one", prompt="do the work", expected="done"
        ))
        assert trace.output == "done"
        assert trace.target_kind == "a2a"
        assert trace.final_state == {
            "task_id": "task-1",
            "context_id": "context-1",
            "state": "completed",
        }
        assert trace.error is None
    finally:
        _stop_server(server, thread)


def _start_server(handler, path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_port}{path}"


def _stop_server(server, thread):
    server.shutdown()
    server.server_close()
    thread.join(timeout=2)
