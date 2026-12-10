from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import Future
from pathlib import Path

from fastapi.testclient import TestClient

import octos_spec_bridge
from octos_spec_bridge.http_api import create_app
from octos_spec_bridge.state_cache import StateCache


class FakeDoraLoop:
    """Mirrors the FakeDoraLoop in test_http_api.py; kept local to avoid coupling."""
    def __init__(self, advert):
        self._advert = advert
        self.published: list[dict] = []
        self._pending: dict[str, Future] = {}
        self._cache = StateCache()

    def advert(self): return self._advert
    def set_advert(self, a): self._advert = a
    def register_pending(self, rid):
        fut: Future = Future()
        self._pending[rid] = fut
        return fut
    def cancel_pending(self, rid): self._pending.pop(rid, None)
    def publish_cmd_request(self, e): self.published.append(e)
    def resolve(self, rid, resp):
        f = self._pending.pop(rid, None)
        if f and not f.done():
            f.set_result(resp)


def _list_tools(mcp):
    """Sync wrapper around async list_tools()."""
    return asyncio.run(mcp.list_tools())


def test_build_mcp_server_registers_advert_verbs(sample_advert_with_tiers, tmp_path: Path):
    from octos_spec_bridge.mcp_server import build_mcp_server

    fake = FakeDoraLoop(advert=sample_advert_with_tiers)
    mcp = build_mcp_server(
        dora_loop=fake, state_cache=fake._cache,
        robot_id="r1", cmd_timeout_s=1.0,
        max_allowed_tier="safe_motion",
        skill_dir=tmp_path,
    )
    tools = _list_tools(mcp)
    names = {t.name for t in tools}
    # observe + safe_motion + emergency_override survive; full_actuation dropped
    assert "robot.heartbeat" in names
    assert "robot.estop" in names
    assert "vendor.acme.bot.motion.set_action" in names
    assert "vendor.acme.bot.trick.backflip" not in names
    # synthetics
    assert "get_state" in names
    assert "get_recent_safety_events" in names


def test_mcp_tool_meta_includes_safety_tier(sample_advert_with_tiers, tmp_path: Path):
    from octos_spec_bridge.mcp_server import build_mcp_server

    fake = FakeDoraLoop(advert=sample_advert_with_tiers)
    mcp = build_mcp_server(
        dora_loop=fake, state_cache=fake._cache,
        robot_id="r1", cmd_timeout_s=1.0,
        max_allowed_tier="full_actuation",
        skill_dir=tmp_path,
    )
    tools = _list_tools(mcp)
    by_name = {t.name: t for t in tools}
    # Tools carry the octos safety-tier + bridge-version in _meta (called `meta` on the object)
    assert by_name["robot.heartbeat"].meta == {
        "octos_safety_tier": "observe",
        # Assert against the package version, not a literal — a hardcoded copy
        # here is exactly how BRIDGE_VERSION drifted from pyproject.toml before.
        "octos_bridge_version": octos_spec_bridge.__version__,
    }
    assert by_name["vendor.acme.bot.trick.backflip"].meta["octos_safety_tier"] == "full_actuation"


SKILL_MD_FIXTURE = """---
name: acme-bot
---

# A2 Operator Guide

Common ops:
- Walk via set_action(LOCOMOTION_DEFAULT)
"""


def _list_resources(mcp):
    return asyncio.run(mcp.list_resources())


def _list_prompts(mcp):
    return asyncio.run(mcp.list_prompts())


def test_mcp_resource_registered_from_skill_md(sample_advert_with_tiers, tmp_path: Path):
    from octos_spec_bridge.mcp_server import build_mcp_server
    (tmp_path / "SKILL.md").write_text(SKILL_MD_FIXTURE)
    fake = FakeDoraLoop(advert=sample_advert_with_tiers)
    mcp = build_mcp_server(
        dora_loop=fake, state_cache=fake._cache,
        robot_id="r1", cmd_timeout_s=1.0,
        max_allowed_tier="safe_motion",
        skill_dir=tmp_path,
    )
    resources = _list_resources(mcp)
    assert len(resources) == 1
    r = resources[0]
    assert str(r.uri) == "robot://acme-bot/guide"
    assert r.mimeType == "text/markdown"


def test_mcp_prompt_registered_from_skill_md(sample_advert_with_tiers, tmp_path: Path):
    from octos_spec_bridge.mcp_server import build_mcp_server
    (tmp_path / "SKILL.md").write_text(SKILL_MD_FIXTURE)
    fake = FakeDoraLoop(advert=sample_advert_with_tiers)
    mcp = build_mcp_server(
        dora_loop=fake, state_cache=fake._cache,
        robot_id="r1", cmd_timeout_s=1.0,
        max_allowed_tier="safe_motion",
        skill_dir=tmp_path,
    )
    prompts = _list_prompts(mcp)
    assert len(prompts) == 1
    assert prompts[0].name == "acme-bot-controls"


def test_mcp_no_resource_no_prompt_when_skill_md_missing(sample_advert_with_tiers, tmp_path: Path):
    from octos_spec_bridge.mcp_server import build_mcp_server
    # tmp_path has no SKILL.md — degraded mode
    fake = FakeDoraLoop(advert=sample_advert_with_tiers)
    mcp = build_mcp_server(
        dora_loop=fake, state_cache=fake._cache,
        robot_id="r1", cmd_timeout_s=1.0,
        max_allowed_tier="safe_motion",
        skill_dir=tmp_path,
    )
    assert _list_resources(mcp) == []
    assert _list_prompts(mcp) == []


def test_mcp_endpoint_absent_when_disabled(sample_advert_with_tiers, tmp_path: Path):
    fake = FakeDoraLoop(advert=sample_advert_with_tiers)
    app = create_app(
        dora_loop=fake, state_cache=fake._cache,
        robot_id="r1", cmd_timeout_s=1.0,
        max_allowed_tier="safe_motion",
        mcp_enabled=False,
        skill_dir=tmp_path,
    )
    with TestClient(app) as client:
        r = client.get("/mcp")
        assert r.status_code == 404


def test_mcp_endpoint_present_when_enabled(sample_advert_with_tiers, tmp_path: Path):
    fake = FakeDoraLoop(advert=sample_advert_with_tiers)
    app = create_app(
        dora_loop=fake, state_cache=fake._cache,
        robot_id="r1", cmd_timeout_s=1.0,
        max_allowed_tier="safe_motion",
        mcp_enabled=True,
        skill_dir=tmp_path,
    )
    with TestClient(app) as client:
        # Streamable-HTTP MCP servers respond to GET with 405 or something-not-404;
        # either way it's NOT 404. That's what we assert.
        r = client.get("/mcp")
        assert r.status_code != 404


def test_legacy_and_mcp_return_equivalent_result(sample_advert_with_tiers, tmp_path: Path):
    """Same underlying call — legacy /tools still works while MCP is mounted."""
    fake = FakeDoraLoop(advert=sample_advert_with_tiers)
    app = create_app(
        dora_loop=fake, state_cache=fake._cache,
        robot_id="r1", cmd_timeout_s=2.0,
        max_allowed_tier="safe_motion",
        mcp_enabled=True,
        skill_dir=tmp_path,
    )

    # Resolver thread — feeds the same success payload to both requests
    def _feeder(want: int) -> None:
        seen = 0
        while seen < want:
            if len(fake.published) > seen:
                rid = fake.published[seen]["request_id"]
                fake.resolve(rid, {"ok": True, "code": "0", "msg": "",
                                   "data": {"applied": True}, "request_id": rid})
                seen += 1
            time.sleep(0.01)

    with TestClient(app) as client:
        t = threading.Thread(target=_feeder, args=(2,), daemon=True)
        t.start()

        legacy = client.post("/tools/robot.heartbeat", json={"args": {}}).json()

        # A full round-trip through the MCP client SDK is non-trivial to set up in a
        # TestClient context (streamable-HTTP + session state). The dispatcher-level
        # equivalence is already covered by unit tests. Here we assert that mounting
        # MCP doesn't break legacy — the important integration property.
        t.join(timeout=3.0)
    assert legacy["ok"] is True
    assert legacy["data"] == {"applied": True}


def test_mcp_tool_call_dispatches_verb_and_args(sample_advert_with_tiers, tmp_path: Path):
    """Regression: FastMCP's default `**kwargs` schema derivation treats it as a
    REQUIRED param literally named 'kwargs' and rejects every real tool call
    with a pydantic 'field required' error. This test drives a tools/call
    through the mcp SDK's in-process tool manager to prove that path works
    for both no-args and real-args cases.
    """
    from octos_spec_bridge.mcp_server import build_mcp_server

    fake = FakeDoraLoop(advert=sample_advert_with_tiers)

    def _feeder(want: int) -> None:
        seen = 0
        while seen < want:
            if len(fake.published) > seen:
                rid = fake.published[seen]["request_id"]
                fake.resolve(rid, {"ok": True, "code": "0", "msg": "",
                                   "data": {"echoed": fake.published[seen].get("params")},
                                   "request_id": rid})
                seen += 1
            time.sleep(0.01)

    mcp = build_mcp_server(
        dora_loop=fake, state_cache=fake._cache,
        robot_id="r1", cmd_timeout_s=2.0,
        max_allowed_tier="full_actuation",
        skill_dir=tmp_path,
    )

    t = threading.Thread(target=_feeder, args=(2,), daemon=True)
    t.start()

    # (a) empty args — pre-fix this raised 'Field required (kwargs)'.
    r1 = asyncio.run(mcp.call_tool("robot.heartbeat", {}))
    # FastMCP returns either a list of TextContent or a (contents, dict) tuple —
    # we only care that it did NOT raise / did NOT come back as an error.
    assert r1 is not None

    # (b) real args — must flow through to the vendor node verbatim.
    r2 = asyncio.run(mcp.call_tool("vendor.acme.bot.audio.tts", {"text": "hello"}))
    assert r2 is not None
    t.join(timeout=3.0)

    # Confirm the args reached the dora publish path with the right payload.
    published_verbs = [p["verb"] for p in fake.published]
    assert "robot.heartbeat" in published_verbs
    assert "vendor.acme.bot.audio.tts" in published_verbs
    tts_call = next(p for p in fake.published if p["verb"] == "vendor.acme.bot.audio.tts")
    assert tts_call["params"] == {"text": "hello"}, (
        f"tts args lost in transit: {tts_call['params']}"
    )
