"""Unit tests for scripts/arp-mcp-ctl.py and optional live arp-sdk MCP v2 roundtrip."""

from __future__ import annotations

import importlib.util
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "arp-mcp-ctl.py"


def _load_ctl():
    spec = importlib.util.spec_from_file_location("arp_mcp_ctl", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _FakeMcpState:
    def __init__(self, *, sse: bool = False) -> None:
        self.sse = sse
        self.token = "secret-token-123"
        self.session_id = "sess-test-001"
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.initialized_notified = False


def _start_fake_mcp_server(state: _FakeMcpState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_rpc(self, status: int, body: dict[str, Any] | None, *, session: bool = True) -> None:
            self.send_response(status)
            if session:
                self.send_header("Mcp-Session-Id", state.session_id)
            if body is None:
                self.end_headers()
                return
            if state.sse:
                payload = f"event: message\ndata: {json.dumps(body)}\n\n".encode("utf-8")
                self.send_header("Content-Type", "text/event-stream")
            else:
                payload = json.dumps(body).encode("utf-8")
                self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self) -> None:  # noqa: N802
            if self.headers.get("Authorization") != f"Bearer {state.token}":
                self._send_rpc(401, {"error": "unauthorized"}, session=False)
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            method = req.get("method")
            req_id = req.get("id")
            if method == "initialize":
                self._send_rpc(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"protocolVersion": "2025-03-26", "capabilities": {}, "serverInfo": {"name": "fake"}},
                    },
                )
                return
            if method == "notifications/initialized":
                assert self.headers.get("Mcp-Session-Id") == state.session_id
                state.initialized_notified = True
                self._send_rpc(202, None)
                return
            assert self.headers.get("Mcp-Session-Id") == state.session_id
            if method == "tools/list":
                self._send_rpc(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "tools": [
                                {"name": "robot_v2_discover"},
                                {"name": "robot_v2_read_state"},
                                {"name": "robot_v2_stop"},
                            ]
                        },
                    },
                )
                return
            if method == "tools/call":
                params = req["params"]
                name = params["name"]
                arguments = params["arguments"]
                state.calls.append((name, arguments))
                if name == "robot_v2_discover":
                    outcome = {"status": "ok", "value": [{"robot_id": "hunter-se", "schema": "robot-exec/2"}]}
                elif name == "robot_v2_read_state":
                    outcome = {"status": "ok", "value": {"robot_id": arguments["robot_id"], "pose": {"x": 1.0}}}
                elif name == "robot_v2_open_session":
                    outcome = {"status": "ok", "value": {"session_id": "s-live-1", "namespace_id": "ns-live-1"}}
                elif name == "robot_v2_stop":
                    stop_id = arguments["params"]["stop_request_id"]
                    assert ":" in stop_id, "StopRequestId must be namespace_id:opaque_id"
                    outcome = {
                        "status": "ok",
                        "value": {
                            "stop_request_id": stop_id,
                            "scope": arguments["params"]["scope"],
                        },
                    }
                else:
                    self._send_rpc(
                        200,
                        {"jsonrpc": "2.0", "id": req_id, "result": {"isError": True, "structuredContent": {"error": "unknown"}}},
                    )
                    return
                self._send_rpc(
                    200,
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "isError": False,
                            "structuredContent": outcome,
                            "content": [{"type": "text", "text": json.dumps(outcome)}],
                        },
                    },
                )
                return
            self._send_rpc(400, {"error": f"unexpected method {method}"})

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/mcp/"


@pytest.mark.parametrize("sse", [False, True])
def test_health_discover_state_and_stop(monkeypatch, capsys, sse: bool) -> None:
    ctl = _load_ctl()
    state = _FakeMcpState(sse=sse)
    server, url = _start_fake_mcp_server(state)
    monkeypatch.setenv("ARP_MCP_TOKEN", state.token)
    try:
        assert ctl.main(["--url", url, "health"]) == 0
        health = json.loads(capsys.readouterr().out)
        assert health["ok"] is True
        assert state.initialized_notified is True

        assert ctl.main(["--url", url, "discover", "--robot", "hunter-se"]) == 0
        disc = json.loads(capsys.readouterr().out)
        assert disc["value"][0]["robot_id"] == "hunter-se"

        assert ctl.main(["--url", url, "discover", "--robot", "missing-bot"]) == 1
        assert "not discovered" in capsys.readouterr().err

        assert ctl.main(["--url", url, "state", "--robot", "hunter-se"]) == 0
        st = json.loads(capsys.readouterr().out)
        assert st["value"]["robot_id"] == "hunter-se"

        assert ctl.main(["--url", url, "stop", "--robot", "hunter-se", "--stop-id", "octos:s-1"]) == 0
        stopped = json.loads(capsys.readouterr().out)
        assert stopped["value"] == {"stop_request_id": "octos:s-1", "scope": {"robot": True}}

        assert ctl.main(["--url", url, "stop", "--robot", "rebot-b601-rs", "--resource", "arm", "--stop-id", "octos:s-2"]) == 0
        stopped_arm = json.loads(capsys.readouterr().out)
        assert stopped_arm["value"] == {"stop_request_id": "octos:s-2", "scope": {"resource": "arm"}}

        # Default stop opens a session to obtain a valid gateway namespace_id
        assert ctl.main(["--url", url, "stop", "--robot", "hunter-se"]) == 0
        stopped_default = json.loads(capsys.readouterr().out)
        assert stopped_default["value"]["stop_request_id"].startswith("ns-live-1:stop-")

        # Malformed stop_request_id without ':' fails closed
        assert ctl.main(["--url", url, "stop", "--robot", "hunter-se", "--stop-id", "bad-no-colon"]) == 1
        assert "namespace_id:opaque_id" in capsys.readouterr().err
    finally:
        server.shutdown()
        server.server_close()


def test_fails_closed_when_token_missing_or_unauthorized(monkeypatch, capsys) -> None:
    ctl = _load_ctl()
    monkeypatch.delenv("ARP_MCP_TOKEN", raising=False)
    assert ctl.main(["--url", "http://127.0.0.1:9/mcp/", "health"]) == 1
    assert "unset or empty" in capsys.readouterr().err

    state = _FakeMcpState()
    server, url = _start_fake_mcp_server(state)
    monkeypatch.setenv("ARP_MCP_TOKEN", "wrong-token")
    try:
        assert ctl.main(["--url", url, "health"]) == 1
        assert "HTTP 401" in capsys.readouterr().err
    finally:
        server.shutdown()
        server.server_close()
