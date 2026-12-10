#!/usr/bin/env python3
"""Minimal stdlib CLI for dorobot-org/arp-sdk robot-exec/2 MCP endpoints.

Used by SKILL.md lifecycle steps (preflight, ready_check, emergency_shutdown)
and operators to talk to ``mcp-adapter serve --config host.json`` over MCP
Streamable HTTP (``/mcp/``) with Bearer authentication.

Zero third-party dependencies so it runs in any Python 3.10+ environment.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
import uuid
from typing import Any

PROTOCOL_VERSION = "2025-03-26"
REQUIRED_V2_TOOLS = ("robot_v2_discover", "robot_v2_stop")


class McpClientError(RuntimeError):
    """Raised when the MCP endpoint rejects, fails, or returns an invalid payload."""


def _parse_mcp_body(raw: bytes, content_type: str) -> dict[str, Any]:
    text = raw.decode("utf-8", errors="replace").strip()
    if not text:
        return {}
    if "text/event-stream" in content_type.lower() or text.startswith("event:") or text.startswith("data:"):
        data_lines: list[str] = []
        last_obj: dict[str, Any] | None = None
        for line in text.splitlines():
            if line.startswith("data:"):
                data_lines.append(line[len("data:"):].strip())
            elif not line.strip() and data_lines:
                payload = "\n".join(data_lines).strip()
                data_lines.clear()
                if payload:
                    parsed = json.loads(payload)
                    if isinstance(parsed, dict):
                        last_obj = parsed
        if data_lines:
            payload = "\n".join(data_lines).strip()
            if payload:
                parsed = json.loads(payload)
                if isinstance(parsed, dict):
                    last_obj = parsed
        if last_obj is None:
            raise McpClientError("empty SSE response from MCP server")
        return last_obj
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise McpClientError(f"expected JSON object from MCP server, got {type(parsed).__name__}")
    return parsed


class ArpMcpClient:
    """Tiny MCP Streamable HTTP JSON-RPC client for robot-exec/2 hosts."""

    def __init__(self, url: str, token: str, timeout_s: float = 5.0) -> None:
        self._url = url
        self._token = token
        self._timeout_s = timeout_s
        self._session_id: str | None = None
        self._next_id = 1

    def _post(self, payload: dict[str, Any], *, expect_reply: bool = True) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self._token}",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        req = urllib.request.Request(self._url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id")
                if sid:
                    self._session_id = sid
                if not expect_reply or resp.status == 202:
                    return {}
                raw = resp.read()
                return _parse_mcp_body(raw, resp.headers.get("Content-Type", ""))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise McpClientError(f"HTTP {exc.code} from {self._url}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise McpClientError(f"cannot reach {self._url}: {exc.reason}") from exc

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params
        reply = self._post(payload, expect_reply=True)
        if "error" in reply:
            raise McpClientError(f"JSON-RPC error on {method}: {reply['error']}")
        result = reply.get("result")
        if not isinstance(result, dict):
            raise McpClientError(f"unexpected result for {method}: {reply!r}")
        return result

    def initialize(self) -> dict[str, Any]:
        result = self._rpc(
            "initialize",
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "arp-mcp-ctl", "version": "0.1.0"},
            },
        )
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, expect_reply=False)
        return result

    def list_tools(self) -> list[str]:
        result = self._rpc("tools/list", {})
        tools = result.get("tools", [])
        if not isinstance(tools, list):
            raise McpClientError(f"invalid tools/list response: {result!r}")
        return [str(t["name"]) for t in tools if isinstance(t, dict) and "name" in t]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = self._rpc("tools/call", {"name": name, "arguments": arguments})
        structured = result.get("structuredContent")
        if structured is None:
            content = result.get("content") or []
            if content and isinstance(content[0], dict) and "text" in content[0]:
                try:
                    structured = json.loads(content[0]["text"])
                except json.JSONDecodeError:
                    structured = {"text": content[0]["text"]}
        if result.get("isError"):
            raise McpClientError(f"tool {name} returned error: {structured or result}")
        if isinstance(structured, dict):
            return structured
        return {"result": structured}


def _resolve_token(token_env: str) -> str:
    token = os.environ.get(token_env, "").strip()
    if not token:
        raise McpClientError(f"bearer token env var {token_env!r} is unset or empty")
    return token


def cmd_health(client: ArpMcpClient, _args: argparse.Namespace) -> dict[str, Any]:
    client.initialize()
    tools = client.list_tools()
    missing = [t for t in REQUIRED_V2_TOOLS if t not in tools]
    if missing:
        raise McpClientError(f"MCP endpoint missing required robot-exec/2 tools: {missing}")
    return {"ok": True, "tool_count": len(tools), "tools": sorted(tools)}


def cmd_discover(client: ArpMcpClient, args: argparse.Namespace) -> dict[str, Any]:
    client.initialize()
    outcome = client.call_tool("robot_v2_discover", {"params": {}})
    if args.robot:
        entries = outcome.get("value") if isinstance(outcome.get("value"), list) else []
        found = [e for e in entries if isinstance(e, dict) and e.get("robot_id") == args.robot]
        if not found:
            available = [e.get("robot_id") for e in entries if isinstance(e, dict)]
            raise McpClientError(f"robot_id {args.robot!r} not discovered (available: {available})")
    return outcome


def cmd_state(client: ArpMcpClient, args: argparse.Namespace) -> dict[str, Any]:
    client.initialize()
    return client.call_tool("robot_v2_read_state", {"robot_id": args.robot, "params": {}})


def cmd_stop(client: ArpMcpClient, args: argparse.Namespace) -> dict[str, Any]:
    client.initialize()
    scope: dict[str, Any] = {"resource": args.resource} if args.resource else {"robot": True}
    stop_id = args.stop_id
    if stop_id is None:
        opened = client.call_tool("robot_v2_open_session", {"robot_id": args.robot, "params": {}})
        value = opened.get("value") if isinstance(opened.get("value"), dict) else {}
        namespace_id = value.get("namespace_id")
        if not isinstance(namespace_id, str) or not namespace_id:
            raise McpClientError(f"robot_v2_open_session returned no namespace_id: {opened!r}")
        stop_id = f"{namespace_id}:stop-{uuid.uuid4().hex[:12]}"
    if ":" not in stop_id or not stop_id.split(":", 1)[0] or not stop_id.split(":", 1)[1]:
        raise McpClientError(f"stop_request_id must have form 'namespace_id:opaque_id', got {stop_id!r}")
    return client.call_tool(
        "robot_v2_stop",
        {
            "robot_id": args.robot,
            "params": {"scope": scope, "stop_request_id": stop_id},
        },
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--url",
        default=os.environ.get("ARP_MCP_URL", "http://127.0.0.1:8765/mcp/"),
        help="MCP Streamable HTTP endpoint URL (default: $ARP_MCP_URL or http://127.0.0.1:8765/mcp/)",
    )
    p.add_argument(
        "--token-env",
        default=os.environ.get("ARP_MCP_TOKEN_ENV", "ARP_MCP_TOKEN"),
        help="Environment variable holding the Bearer token (default: ARP_MCP_TOKEN)",
    )
    p.add_argument("--timeout", type=float, default=5.0, help="HTTP timeout in seconds")

    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("health", help="Verify MCP handshake and robot_v2_* tools")

    disc = sub.add_parser("discover", help="Call robot_v2_discover (optionally assert --robot)")
    disc.add_argument("--robot", default=None, help="Require this robot_id to be present")

    st = sub.add_parser("state", help="Call robot_v2_read_state")
    st.add_argument("--robot", required=True, help="Target robot_id")

    stop = sub.add_parser("stop", help="Call robot_v2_stop (robot-wide or per-resource)")
    stop.add_argument("--robot", required=True, help="Target robot_id")
    stop.add_argument("--resource", default=None, help="Optional single resource (default: whole robot)")
    stop.add_argument("--stop-id", default=None, help="Optional explicit stop_request_id")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        token = _resolve_token(args.token_env)
        client = ArpMcpClient(args.url, token, timeout_s=args.timeout)
        handlers = {
            "health": cmd_health,
            "discover": cmd_discover,
            "state": cmd_state,
            "stop": cmd_stop,
        }
        result = handlers[args.command](client, args)
        print(json.dumps(result))
        return 0
    except McpClientError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
