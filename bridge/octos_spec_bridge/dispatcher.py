"""Shared tool-call dispatcher.

Every request from every facade (legacy /tools/<name> and MCP tools/call)
funnels through :func:`call_tool` here. This is the single choke point for:

  * synthetic tool short-circuit (get_state / get_recent_safety_events)
  * advert-arrival gate (ADVERT_PENDING)
  * verb-known gate (VERB_UNKNOWN)
  * safety_tier gate (TIER_NOT_ALLOWED, with emergency_override bypass)
  * dora request/response with timeout (BRIDGE_TIMEOUT)
"""

from __future__ import annotations

import concurrent.futures
import logging
from concurrent.futures import Future
from typing import Any, Protocol

from octos_spec_bridge.state_cache import StateCache
from octos_spec_bridge.translator import (
    cmd_response_to_tool_result,
    tool_call_to_cmd_request,
)

logger = logging.getLogger(__name__)

TIER_NAMES = ("observe", "safe_motion", "full_actuation", "emergency_override")
TierOrder = {name: idx for idx, name in enumerate(TIER_NAMES)}
DEFAULT_MISSING_TIER = "full_actuation"  # fail-closed per spec

SYNTHETIC_TOOL_NAMES = ("get_state", "get_recent_safety_events")


def known_verbs(advert: dict[str, Any]) -> set[str]:
    """Return the set of verbs the vendor node claims to support."""
    return {c.get("verb", "") for c in advert.get("commands", []) if c.get("verb")}


def tier_map(advert: dict[str, Any]) -> dict[str, str]:
    """Return {verb → safety_tier} from the advert, defaulting missing entries fail-closed."""
    result: dict[str, str] = {}
    for cmd in advert.get("commands", []):
        verb = cmd.get("verb")
        if not verb:
            continue
        tier = cmd.get("safety_tier", DEFAULT_MISSING_TIER)
        if tier not in TierOrder:
            logger.warning(
                "verb %r advertised unknown safety_tier %r; defaulting to %s",
                verb, tier, DEFAULT_MISSING_TIER,
            )
            tier = DEFAULT_MISSING_TIER
        result[verb] = tier
    return result


class DoraLoopLike(Protocol):
    def advert(self) -> dict[str, Any] | None: ...
    def register_pending(self, request_id: str) -> Future[dict[str, Any]]: ...
    def cancel_pending(self, request_id: str) -> None: ...
    def publish_cmd_request(self, envelope: dict[str, Any]) -> None: ...


def call_tool(
    *,
    name: str,
    args: dict[str, Any],
    dora_loop: DoraLoopLike,
    state_cache: StateCache,
    robot_id: str,
    cmd_timeout_s: float,
    max_allowed_tier: str,
) -> dict[str, Any]:
    """The one and only dispatcher — both facades funnel through this."""
    # 1. Synthetic short-circuits
    if name == "get_state":
        return {"ok": True, "code": "0", "msg": "",
                "data": state_cache.snapshot(),
                "trace_id": None, "request_id": ""}
    if name == "get_recent_safety_events":
        since = int(args.get("since", 0))
        return {"ok": True, "code": "0", "msg": "",
                "data": {"events": state_cache.events_since(since)},
                "trace_id": None, "request_id": ""}

    # 2. Advert-arrival gate
    advert = dora_loop.advert()
    if advert is None:
        return {"ok": False, "code": "ADVERT_PENDING",
                "msg": "capabilities advert not yet received"}

    # 3. Verb-known gate
    if name not in known_verbs(advert):
        return {"ok": False, "code": "VERB_UNKNOWN",
                "msg": f"verb {name!r} not in capabilities advert"}

    # 4. Safety-tier gate — emergency_override bypasses regardless of ceiling
    verb_tier = tier_map(advert).get(name, DEFAULT_MISSING_TIER)
    if verb_tier != "emergency_override":
        if TierOrder[verb_tier] > TierOrder[max_allowed_tier]:
            return {"ok": False, "code": "TIER_NOT_ALLOWED",
                    "msg": f"tool tier {verb_tier} exceeds MAX_ALLOWED_TIER={max_allowed_tier}",
                    "data": {"tool_tier": verb_tier, "max_allowed": max_allowed_tier}}

    # 5. Dispatch to dora
    envelope = tool_call_to_cmd_request(tool=name, args=args, target=robot_id)
    request_id = envelope["request_id"]
    fut = dora_loop.register_pending(request_id)
    try:
        dora_loop.publish_cmd_request(envelope)
        try:
            response = fut.result(timeout=cmd_timeout_s)
        except concurrent.futures.TimeoutError:
            dora_loop.cancel_pending(request_id)
            return {"ok": False, "code": "BRIDGE_TIMEOUT",
                    "msg": f"no cmd_response within {cmd_timeout_s}s",
                    "request_id": request_id}
        return cmd_response_to_tool_result(response)
    except Exception:
        dora_loop.cancel_pending(request_id)
        raise
