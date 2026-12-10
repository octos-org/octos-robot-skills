"""FastAPI app — HTTP surface octos talks to.

Endpoints:
  GET  /healthz                    — liveness
  GET  /tools                      — tool catalog (advert + synthetics)
  POST /tools/<name>               — invoke a verb (via shared dispatcher)
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Body, FastAPI
from fastapi.responses import JSONResponse

from octos_spec_bridge.dispatcher import (
    DEFAULT_MISSING_TIER,
    SYNTHETIC_TOOL_NAMES,
    DoraLoopLike,
    TierOrder,
    call_tool,
    tier_map,
)
from octos_spec_bridge.state_cache import StateCache
from octos_spec_bridge.translator import synthesize_tool_description

logger = logging.getLogger(__name__)

SYNTHETIC_DESCRIPTIONS = {
    "get_state": (
        "Return the most-recent robot.state payload from the vendor stream "
        "(cached; may be stale by up to 5 s)."
    ),
    "get_recent_safety_events": (
        "Return safety-event payloads with seq greater than 'since' "
        "(ring-buffered, last 128 events)."
    ),
}


def create_app(
    *,
    dora_loop: DoraLoopLike,
    state_cache: StateCache,
    robot_id: str,
    cmd_timeout_s: float,
    max_allowed_tier: str = "safe_motion",
    mcp_enabled: bool = False,
    skill_dir: Path | None = None,
) -> FastAPI:
    mcp = None
    lifespan = None
    if mcp_enabled:
        from octos_spec_bridge.mcp_server import build_mcp_server
        mcp = build_mcp_server(
            dora_loop=dora_loop, state_cache=state_cache,
            robot_id=robot_id, cmd_timeout_s=cmd_timeout_s,
            max_allowed_tier=max_allowed_tier,
            skill_dir=skill_dir,
        )

        @asynccontextmanager
        async def lifespan(app: FastAPI) -> AsyncIterator[None]:
            # FastMCP's streamable_http_app() needs its StreamableHTTPSessionManager
            # started; a plain app.mount() does not cascade sub-app lifespans, so we
            # wire it into ours explicitly.
            assert mcp is not None  # narrowed by enclosing `if mcp_enabled` branch
            from octos_spec_bridge.mcp_server import drain_skill_stops

            try:
                async with mcp.session_manager.run():
                    yield
            finally:
                # A cancelled skill call may still be stopping its skill (SIGINT, grace,
                # SIGKILL): the bridge does not exit before that is done.
                await drain_skill_stops()

    app = FastAPI(title="octos-spec-bridge", lifespan=lifespan)

    @app.get("/healthz")
    def healthz() -> JSONResponse:
        if dora_loop.advert() is None:
            return JSONResponse({"status": "advert_pending"}, status_code=503)
        return JSONResponse({"status": "ok"}, status_code=200)

    @app.get("/tools")
    def list_tools() -> JSONResponse:
        advert = dora_loop.advert()
        if advert is None:
            return JSONResponse({"status": "advert_pending"}, status_code=503)
        tiers = tier_map(advert)
        ceiling = TierOrder[max_allowed_tier]
        tools: list[dict[str, Any]] = []
        for cmd in advert.get("commands", []):
            verb = cmd.get("verb", "")
            if not verb:
                continue
            tier = tiers.get(verb, DEFAULT_MISSING_TIER)
            if tier != "emergency_override" and TierOrder[tier] > ceiling:
                continue  # subtractive filter — LLM never sees tools it can't call
            entry: dict[str, Any] = {
                "name": verb,
                "description": synthesize_tool_description(verb),
                "input_schema": {"type": "object", "additionalProperties": True},
                "safety_tier": tier,
            }
            tools.append(entry)
        for synth in SYNTHETIC_TOOL_NAMES:
            tools.append({
                "name": synth,
                "description": SYNTHETIC_DESCRIPTIONS[synth],
                "input_schema": {"type": "object", "additionalProperties": True},
                "safety_tier": "observe",
            })
        return JSONResponse({"tools": tools}, status_code=200)

    @app.post("/tools/{name:path}")
    def invoke_tool(name: str, payload: dict[str, Any] = Body(default={})) -> JSONResponse:
        args = payload.get("args", {}) or {}
        result = call_tool(
            name=name, args=args,
            dora_loop=dora_loop, state_cache=state_cache,
            robot_id=robot_id, cmd_timeout_s=cmd_timeout_s,
            max_allowed_tier=max_allowed_tier,
        )
        status = 200
        if not result.get("ok", False):
            code = result.get("code", "")
            status = {"ADVERT_PENDING": 503, "VERB_UNKNOWN": 404,
                      "BRIDGE_TIMEOUT": 504}.get(code, 200)
        return JSONResponse(result, status_code=status)

    if mcp_enabled:
        # streamable_http_app() already registers its own route at "/mcp"
        # internally (FastMCP's default streamable_http_path), so mount at
        # root — mounting at "/mcp" here would double up to "/mcp/mcp".
        assert mcp is not None  # branch guaranteed by `if mcp_enabled` above
        app.mount("/", mcp.streamable_http_app())
        logger.info("MCP facade mounted at /mcp (skill_dir=%s)", skill_dir)

    return app
