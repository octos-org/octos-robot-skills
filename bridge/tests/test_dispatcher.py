from __future__ import annotations

from concurrent.futures import Future

from octos_spec_bridge.dispatcher import TIER_NAMES, TierOrder, call_tool, known_verbs, tier_map
from octos_spec_bridge.state_cache import StateCache


class _FakeLoop:
    def __init__(self, advert: dict | None) -> None:
        self._advert = advert
        self.published: list[dict] = []
        self._pending: dict[str, Future] = {}

    def advert(self) -> dict | None:
        return self._advert

    def register_pending(self, request_id: str) -> Future:
        fut: Future = Future()
        self._pending[request_id] = fut
        return fut

    def cancel_pending(self, request_id: str) -> None:
        self._pending.pop(request_id, None)

    def publish_cmd_request(self, envelope: dict) -> None:
        self.published.append(envelope)

    def resolve(self, request_id: str, response: dict) -> None:
        fut = self._pending.pop(request_id, None)
        if fut is not None and not fut.done():
            fut.set_result(response)


def test_call_tool_returns_advert_pending_when_no_advert():
    loop = _FakeLoop(advert=None)
    result = call_tool(
        name="robot.heartbeat", args={},
        dora_loop=loop, state_cache=StateCache(),
        robot_id="r1", cmd_timeout_s=1.0, max_allowed_tier="full_actuation",
    )
    assert result == {"ok": False, "code": "ADVERT_PENDING",
                      "msg": "capabilities advert not yet received"}


def test_call_tool_returns_verb_unknown(sample_advert):
    loop = _FakeLoop(advert=sample_advert)
    result = call_tool(
        name="vendor.made.up.verb", args={},
        dora_loop=loop, state_cache=StateCache(),
        robot_id="r1", cmd_timeout_s=1.0, max_allowed_tier="full_actuation",
    )
    assert result["ok"] is False
    assert result["code"] == "VERB_UNKNOWN"


def test_call_tool_synthetic_get_state_bypasses_dora():
    loop = _FakeLoop(advert=None)  # advert not needed for synthetics
    result = call_tool(
        name="get_state", args={},
        dora_loop=loop, state_cache=StateCache(),
        robot_id="r1", cmd_timeout_s=1.0, max_allowed_tier="full_actuation",
    )
    assert result["ok"] is True
    assert result["code"] == "0"
    assert "stream" in result["data"]
    assert loop.published == []


def test_call_tool_happy_path(sample_advert):
    loop = _FakeLoop(advert=sample_advert)
    import threading

    def _respond() -> None:
        # Wait for publish, then resolve
        import time
        for _ in range(50):
            if loop.published:
                break
            time.sleep(0.01)
        req_id = loop.published[0]["request_id"]
        loop.resolve(req_id, {"ok": True, "code": "0", "msg": "",
                              "data": {"applied": True}, "request_id": req_id})

    t = threading.Thread(target=_respond, daemon=True)
    t.start()
    result = call_tool(
        name="robot.heartbeat", args={},
        dora_loop=loop, state_cache=StateCache(),
        robot_id="r1", cmd_timeout_s=2.0, max_allowed_tier="full_actuation",
    )
    t.join(timeout=2.0)
    assert result["ok"] is True
    assert result["data"] == {"applied": True}


def test_call_tool_timeout_cancels_pending(sample_advert):
    loop = _FakeLoop(advert=sample_advert)
    result = call_tool(
        name="robot.heartbeat", args={},
        dora_loop=loop, state_cache=StateCache(),
        robot_id="r1", cmd_timeout_s=0.05, max_allowed_tier="full_actuation",
    )
    assert result["ok"] is False
    assert result["code"] == "BRIDGE_TIMEOUT"
    # Pending was cleaned up
    assert loop._pending == {}


def test_tier_order_monotonic():
    assert TierOrder["observe"] < TierOrder["safe_motion"]
    assert TierOrder["safe_motion"] < TierOrder["full_actuation"]
    assert TierOrder["full_actuation"] < TierOrder["emergency_override"]


def test_tier_names_covers_all():
    assert set(TIER_NAMES) == {"observe", "safe_motion", "full_actuation", "emergency_override"}


def test_known_verbs_returns_verb_set(sample_advert):
    verbs = known_verbs(sample_advert)
    assert "robot.heartbeat" in verbs
    assert "vendor.acme.bot.motion.set_action" in verbs
    assert len(verbs) == 4


def test_tier_map_reads_safety_tier(sample_advert_with_tiers):
    tiers = tier_map(sample_advert_with_tiers)
    assert tiers["robot.heartbeat"] == "observe"
    assert tiers["robot.estop"] == "emergency_override"
    assert tiers["vendor.acme.bot.trick.backflip"] == "full_actuation"


def test_tier_map_defaults_missing_to_full_actuation(sample_advert):
    # sample_advert has no safety_tier fields; every verb should default to full_actuation
    tiers = tier_map(sample_advert)
    for verb in known_verbs(sample_advert):
        assert tiers[verb] == "full_actuation"


def test_call_tool_rejects_above_tier(sample_advert_with_tiers):
    loop = _FakeLoop(advert=sample_advert_with_tiers)
    result = call_tool(
        name="vendor.acme.bot.trick.backflip", args={},
        dora_loop=loop, state_cache=StateCache(),
        robot_id="r1", cmd_timeout_s=1.0, max_allowed_tier="safe_motion",
    )
    assert result["ok"] is False
    assert result["code"] == "TIER_NOT_ALLOWED"
    assert result["data"] == {"tool_tier": "full_actuation", "max_allowed": "safe_motion"}
    # Never published to dora
    assert loop.published == []


def test_call_tool_emergency_override_bypasses_gate(sample_advert_with_tiers):
    loop = _FakeLoop(advert=sample_advert_with_tiers)
    import threading
    import time

    def _respond() -> None:
        for _ in range(50):
            if loop.published:
                break
            time.sleep(0.01)
        req_id = loop.published[0]["request_id"]
        loop.resolve(req_id, {"ok": True, "code": "0", "msg": "",
                              "data": {}, "request_id": req_id})

    t = threading.Thread(target=_respond, daemon=True)
    t.start()
    result = call_tool(
        name="robot.estop", args={"reason": "test"},
        dora_loop=loop, state_cache=StateCache(),
        robot_id="r1", cmd_timeout_s=2.0, max_allowed_tier="observe",  # very strict
    )
    t.join(timeout=2.0)
    assert result["ok"] is True   # bypassed the gate despite tier ceiling


def test_call_tool_missing_tier_treated_as_full_actuation(sample_advert):
    # sample_advert has NO safety_tier fields; every verb → full_actuation
    loop = _FakeLoop(advert=sample_advert)
    result = call_tool(
        name="vendor.acme.bot.audio.tts", args={"text": "hi"},
        dora_loop=loop, state_cache=StateCache(),
        robot_id="r1", cmd_timeout_s=1.0, max_allowed_tier="safe_motion",
    )
    assert result["ok"] is False
    assert result["code"] == "TIER_NOT_ALLOWED"
    assert result["data"]["tool_tier"] == "full_actuation"
