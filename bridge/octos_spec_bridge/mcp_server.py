"""FastMCP wiring — mounts SPEC-adverted verbs as MCP tools.

Two facades share the dispatcher; this module is the MCP one. Tools whose
tier exceeds MAX_ALLOWED_TIER are omitted from tools/list (emergency_override
verbs always pass). Synthetics (get_state / get_recent_safety_events) are
always exposed at tier `observe`.

A skill's composite tools (skill_dir/manifest.json + an executable
skill_dir/main) are served too, with the contract OctOS uses: `main <tool>`
with the arguments as JSON on stdin, one JSON object {"output", "success"}
on stdout. They are tier-gated the same way: a tool's `safety_tier`, else the
skill's `required_safety_tier` (SKILL.md frontmatter), else fail-closed
full_actuation. Motion inside `main` goes through this bridge's own verbs.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import signal
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.fastmcp.tools.base import Tool
from mcp.server.fastmcp.utilities.func_metadata import ArgModelBase, FuncMetadata
from mcp.types import PromptMessage, TextContent
from pydantic import ConfigDict

from octos_spec_bridge import __version__
from octos_spec_bridge.dispatcher import (
    DEFAULT_MISSING_TIER,
    SYNTHETIC_TOOL_NAMES,
    DoraLoopLike,
    TierOrder,
    call_tool,
    tier_map,
)
from octos_spec_bridge.skill_doc import SkillDoc, load_skill_doc
from octos_spec_bridge.state_cache import StateCache
from octos_spec_bridge.translator import synthesize_tool_description

logger = logging.getLogger(__name__)

# Derived, not hand-maintained: this had drifted from both pyproject.toml and
# __init__.py. `octos_spec_bridge.__version__` is now the single source.
BRIDGE_VERSION = __version__


class _OpenArgs(ArgModelBase):
    """Vendor-verb argument model that accepts arbitrary keys.

    FastMCP's default `func_metadata` inspects the handler's signature and,
    for a `**kwargs` catch-all, generates a schema with a required parameter
    literally named `kwargs` — every tool call then fails pydantic validation.
    We can't enumerate each vendor verb's parameters here (they're advertised,
    not compiled in), so we escape hatch: an `ArgModelBase` with
    `extra="allow"`, plus an override of `model_dump_one_level` that includes
    the extras. FastMCP then unpacks the whole client-provided arguments dict
    into the handler's `**kwargs` verbatim.
    """

    model_config = ConfigDict(extra="allow")

    def model_dump_one_level(self) -> dict[str, Any]:
        return dict(self.__pydantic_extra__ or {})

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


def build_mcp_server(
    *,
    dora_loop: DoraLoopLike,
    state_cache: StateCache,
    robot_id: str,
    cmd_timeout_s: float,
    max_allowed_tier: str,
    skill_dir: Path | None,
) -> FastMCP:
    """Build a FastMCP server; register tools from advert + SKILL.md.

    Resource + prompt registration is added in Task 12.
    """
    if skill_dir is not None:
        # Resolved once, before any file in it is read: SKILL.md (with the default tier)
        # and manifest.json + main must come from the same directory, whatever symlinks
        # and ".." the given path has.
        try:
            skill_dir = Path(skill_dir).resolve()
        except (OSError, RuntimeError) as exc:  # e.g. a symlink loop
            logger.warning("skill_dir=%s cannot be resolved (%s); serving the robot's verbs "
                           "only", skill_dir, exc)
            skill_dir = None
    skill_doc = load_skill_doc(skill_dir) if skill_dir else None
    if skill_doc is None:
        skill_doc = SkillDoc.empty()
        logger.warning(
            "skill_dir=%s has no SKILL.md — MCP facade in degraded mode "
            "(tools only; no resource/prompt/description enrichment)",
            skill_dir,
        )

    server_name = f"octos-spec-bridge-{robot_id}"
    mcp = FastMCP(name=server_name)

    advert = dora_loop.advert()
    if advert is not None:
        _register_advert_verbs(mcp, advert, skill_doc, dora_loop, state_cache,
                               robot_id, cmd_timeout_s, max_allowed_tier)
    else:
        logger.info(
            "advert not yet received at MCP build time; tools/list will be empty until it arrives",
        )

    _register_synthetics(mcp, dora_loop, state_cache, robot_id, cmd_timeout_s, max_allowed_tier)

    if skill_dir is not None:
        before = set(mcp._tool_manager._tools)
        try:
            _register_skill_tools(mcp, skill_dir, skill_doc, max_allowed_tier)
        except Exception:  # a broken skill must never take the robot's verbs down with it
            logger.exception("skill_dir=%s: its tools could not be served", skill_dir)
            for name in set(mcp._tool_manager._tools) - before:  # none of its tools, or all
                del mcp._tool_manager._tools[name]

    _register_skill_docs(mcp, skill_doc)

    return mcp


def _register_skill_docs(mcp: FastMCP, skill_doc: SkillDoc) -> None:
    if not skill_doc.guide_markdown.strip():
        return
    uri = f"robot://{skill_doc.skill_name}/guide"
    guide_text = skill_doc.guide_markdown

    @mcp.resource(uri,
                  name=f"{skill_doc.skill_name} operator guide",
                  mime_type="text/markdown")
    def _guide_resource() -> str:
        return guide_text

    @mcp.prompt(name=f"{skill_doc.skill_name}-controls",
                description=f"Operator guide for driving {skill_doc.skill_name} via this bridge.")
    def _guide_prompt() -> list[PromptMessage]:
        return [PromptMessage(role="user",
                              content=TextContent(type="text", text=guide_text))]


def _register_advert_verbs(
    mcp: FastMCP, advert: dict[str, Any], skill_doc: SkillDoc,
    dora_loop: DoraLoopLike, state_cache: StateCache,
    robot_id: str, cmd_timeout_s: float, max_allowed_tier: str,
) -> None:
    tiers = tier_map(advert)
    ceiling = TierOrder[max_allowed_tier]
    for cmd in advert.get("commands", []):
        verb = cmd.get("verb", "")
        if not verb:
            continue
        tier = tiers.get(verb, DEFAULT_MISSING_TIER)
        if tier != "emergency_override" and TierOrder[tier] > ceiling:
            continue
        description = cmd.get("description") or synthesize_tool_description(verb)
        if snippet := skill_doc.verb_snippets.get(verb):
            description = f"{description}\n\n{snippet}"
        _add_tool(mcp, verb, description, tier,
                  dora_loop, state_cache, robot_id, cmd_timeout_s, max_allowed_tier)


def _register_synthetics(
    mcp: FastMCP,
    dora_loop: DoraLoopLike, state_cache: StateCache,
    robot_id: str, cmd_timeout_s: float, max_allowed_tier: str,
) -> None:
    for verb in SYNTHETIC_TOOL_NAMES:
        _add_tool(mcp, verb, SYNTHETIC_DESCRIPTIONS[verb], "observe",
                  dora_loop, state_cache, robot_id, cmd_timeout_s, max_allowed_tier)


def _add_tool(
    mcp: FastMCP, verb: str, description: str, tier: str,
    dora_loop: DoraLoopLike, state_cache: StateCache,
    robot_id: str, cmd_timeout_s: float, max_allowed_tier: str,
) -> None:
    meta = {"octos_safety_tier": tier, "octos_bridge_version": BRIDGE_VERSION}

    async def _handler(**args: Any) -> list[TextContent]:
        result = call_tool(
            name=verb, args=args,
            dora_loop=dora_loop, state_cache=state_cache,
            robot_id=robot_id, cmd_timeout_s=cmd_timeout_s,
            max_allowed_tier=max_allowed_tier,
        )
        if not result.get("ok", False):
            code = result.get("code", "")
            msg = result.get("msg", "")
            raise ToolError(f"{code}: {msg}" if code else msg)
        payload = json.dumps(result.get("data", {}))
        return [TextContent(type="text", text=payload)]

    # Bypass FastMCP.add_tool — its func_metadata treats `**args` as a required
    # kwarg-named-'args' and every tool call fails validation. See _OpenArgs.
    tool = Tool(
        fn=_handler,
        name=verb,
        title=None,
        description=description,
        parameters={"type": "object", "additionalProperties": True},
        fn_metadata=FuncMetadata(arg_model=_OpenArgs),
        is_async=True,
        context_kwarg=None,
        annotations=None,
        icons=None,
        meta=meta,
    )
    mcp._tool_manager._tools[verb] = tool


SKILL_TOOL_TIMEOUT_S = 120.0
MAX_SKILL_TOOL_TIMEOUT_S = 3600.0
SKILL_TOOL_STOP_GRACE_S = 5.0  # after SIGINT, before SIGKILL
SKILL_TOOL_REAP_S = 2.0  # after SIGKILL: for the exit to be seen and the pipes to close


def manifest_problem(manifest: Any) -> str | None:
    """Why a skill's manifest.json cannot be served, or None. Checked whole before any of
    its tools is registered, so a bad manifest serves nothing rather than half."""
    if not isinstance(manifest, dict):
        return f"must be a JSON object, got {type(manifest).__name__}"
    timeout = manifest.get("timeout_secs", SKILL_TOOL_TIMEOUT_S)
    limit = (f"timeout_secs must be a number of seconds in (0, {MAX_SKILL_TOOL_TIMEOUT_S:.0f}], "
             f"got {str(timeout)[:40]}")  # fmt: skip
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        return limit
    try:
        seconds = float(timeout)  # a huge integer does not fit a float
    except OverflowError:
        return limit
    if not (math.isfinite(seconds) and 0 < seconds <= MAX_SKILL_TOOL_TIMEOUT_S):
        return limit
    tools = manifest.get("tools")
    if not isinstance(tools, list):
        return f"tools must be a list, got {type(tools).__name__}"
    names = set()
    for i, spec in enumerate(tools):
        if not isinstance(spec, dict):
            return f"tools[{i}] must be an object"
        name = spec.get("name")
        if not (isinstance(name, str) and name):
            return f"tools[{i}] needs a name (a non-empty string)"
        if name in names:
            return f"tool {name} is listed twice"
        names.add(name)
        if not isinstance(spec.get("description", ""), str):
            return f"tool {name}: description must be a string"
        schema = spec.get("input_schema")
        if schema is not None and not isinstance(schema, dict):
            return f"tool {name}: input_schema must be an object"
        tier = spec.get("safety_tier")
        if tier is not None and not (isinstance(tier, str) and tier in TierOrder):
            return f"tool {name}: unknown safety_tier {tier!r}"
    return None


def _register_skill_tools(
    mcp: FastMCP, skill_dir: Path, skill_doc: SkillDoc, max_allowed_tier: str,
) -> None:
    """Expose skill_dir/manifest.json's tools; each call runs skill_dir/main.

    The skill directory is resolved first (build_mcp_server already did, for SKILL.md):
    the call runs main with the skill directory as its working directory, where a
    relative path would not lead to it.
    """
    skill_dir = Path(skill_dir).resolve()
    manifest_path, main = skill_dir / "manifest.json", skill_dir / "main"
    if not manifest_path.is_file():
        return
    if not (main.is_file() and os.access(main, os.X_OK)):
        logger.warning("skill_dir=%s has manifest.json but no executable main; "
                       "its tools are not served", skill_dir)
        return
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError) as exc:
        logger.warning("skill_dir=%s: unreadable manifest.json (%s); its tools are not served",
                       skill_dir, exc)
        return
    problem = manifest_problem(manifest)
    if problem:
        logger.warning("skill_dir=%s: manifest.json %s; its tools are not served",
                       skill_dir, problem)
        return
    timeout_s = float(manifest.get("timeout_secs", SKILL_TOOL_TIMEOUT_S))
    ceiling = TierOrder[max_allowed_tier]
    default_tier = skill_doc.required_safety_tier or DEFAULT_MISSING_TIER
    if not (isinstance(default_tier, str) and default_tier in TierOrder):
        logger.warning("skill_dir=%s: SKILL.md required_safety_tier %r is not a safety tier; "
                       "its tools are not served", skill_dir, default_tier)
        return
    for spec in manifest["tools"]:
        name = spec["name"]
        if name in mcp._tool_manager._tools:
            logger.warning("skill tool %s clashes with a robot verb; the verb is kept", name)
            continue
        tier = spec.get("safety_tier") or default_tier
        if tier != "emergency_override" and TierOrder[tier] > ceiling:
            continue
        schema = spec.get("input_schema") or {"type": "object", "additionalProperties": True}
        _add_skill_tool(mcp, name, str(spec.get("description", "")), schema, tier, main, timeout_s)


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # pragma: no cover - a member we may not signal still exists
        return True
    return True


def _signal(proc: asyncio.subprocess.Process, leads_group: bool, sig: int) -> None:
    """One ``sig``: to main's process group if main leads one (it and all it started),
    else to main alone. Never both: a second SIGINT could cut the skill's own stop."""
    with contextlib.suppress(ProcessLookupError):
        if leads_group:
            os.killpg(proc.pid, sig)
        elif proc.returncode is None:
            proc.send_signal(sig)


async def _discard(stream: asyncio.StreamReader | None) -> None:
    """Read ``stream`` to its end and drop it. Once the call is gone nobody reads the
    skill's output: a skill writing a lot as it stops would block, and its pipes would
    never reach their end (Process.wait() also waits for them)."""
    if stream is None:
        return
    with contextlib.suppress(Exception):
        while await stream.read(65536):
            pass


async def _stop_skill(proc: asyncio.subprocess.Process) -> None:
    """Stop the skill and everything it started, and always finish: SIGINT once (to main's
    group, so a skill's own stop handler can stop the robot and hold), SIGKILL for
    whatever is left when the grace period is over, with its output read and dropped
    meanwhile, and every wait bounded."""
    pgid = proc.pid  # start_new_session: main leads its own group
    try:
        leads_group = os.getpgid(proc.pid) == proc.pid
    except ProcessLookupError:
        leads_group = True  # main is gone; its group may not be
    if proc.returncode is not None and not (leads_group and _group_alive(pgid)):
        _close_pipes(proc)
        return
    drains = [asyncio.ensure_future(_discard(s)) for s in (proc.stdout, proc.stderr)]
    loop = asyncio.get_running_loop()
    deadline = loop.time() + SKILL_TOOL_STOP_GRACE_S
    try:
        _signal(proc, leads_group, signal.SIGINT)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(proc.wait(), SKILL_TOOL_STOP_GRACE_S)
        while leads_group and _group_alive(pgid) and loop.time() < deadline:
            await asyncio.sleep(0.05)  # main is gone; what it started may still be stopping
        _signal(proc, leads_group, signal.SIGKILL)
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(proc.wait(), SKILL_TOOL_REAP_S)
        await asyncio.wait(drains, timeout=SKILL_TOOL_REAP_S)  # the pipes close: no fd leak
    except asyncio.CancelledError:
        # The stop itself is being cancelled (e.g. the event loop shutting down before
        # drain_skill_stops could wait): no grace left, so kill now.
        _signal(proc, leads_group, signal.SIGKILL)
        raise
    finally:
        for d in drains:
            d.cancel()
        _close_pipes(proc)


def _close_pipes(proc: asyncio.subprocess.Process) -> None:
    """Close the subprocess transport and so its pipes, even if a process that left the
    group still holds their other ends. asyncio offers this only on the private
    transport; Process.wait() is no substitute, as it may never see the pipes end."""
    transport = getattr(proc, "_transport", None)
    if transport is not None:
        transport.close()


# Stops in progress, held so they are not garbage-collected while they run detached.
_SKILL_STOPS: set[asyncio.Task[None]] = set()


async def drain_skill_stops() -> None:
    """Wait for every skill stop still running (called when the MCP sessions have ended,
    before the bridge exits), so no interrupted skill outlives the bridge."""
    while _SKILL_STOPS:
        await asyncio.gather(*list(_SKILL_STOPS), return_exceptions=True)


def _detach(coro: Coroutine[Any, Any, None]) -> asyncio.Task[None]:
    """Run ``coro`` as a stop of its own: held (not garbage-collected) until it is done,
    and waited for by drain_skill_stops when the bridge shuts down."""
    stop: asyncio.Task[None] = asyncio.ensure_future(coro)
    _SKILL_STOPS.add(stop)
    stop.add_done_callback(_SKILL_STOPS.discard)
    return stop


async def _stop_when_started(spawn: asyncio.Future[asyncio.subprocess.Process]) -> None:
    try:
        proc = await spawn
    except Exception:  # noqa: BLE001 - it never started: nothing to stop
        return
    await _stop_skill(proc)


async def _shielded_stop(proc: asyncio.subprocess.Process) -> None:
    """``_stop_skill`` to the end, whatever happens to the request.

    The stop runs as its own task, and the request only waits for it through
    ``asyncio.shield``. An MCP cancellation arrives through anyio, whose cancellation
    hits every later await in the request's scope: the wait then ends at once, but the
    stop is never cancelled with it and goes on (SIGINT, the grace period, SIGKILL).
    """
    await asyncio.shield(_detach(_stop_skill(proc)))


def _add_skill_tool(
    mcp: FastMCP, name: str, description: str, schema: dict[str, Any], tier: str,
    main: Path, timeout_s: float,
) -> None:
    meta = {"octos_safety_tier": tier, "octos_bridge_version": BRIDGE_VERSION}

    async def _handler(**args: Any) -> list[TextContent]:
        # A subprocess, awaited: `main` usually calls back into this bridge over HTTP,
        # so blocking the event loop here would deadlock.
        spawn = asyncio.ensure_future(asyncio.create_subprocess_exec(
            str(main), name, cwd=str(main.parent),
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,  # its own process group: a stop reaches all it started
        ))
        try:
            proc = await asyncio.shield(spawn)
        except asyncio.CancelledError:
            # Cancelled while main was being started: it may already run, and nothing else
            # holds it. Stop it once it is started, as any cancelled call.
            _detach(_stop_when_started(spawn))
            raise
        try:
            out, err = await asyncio.wait_for(proc.communicate(json.dumps(args).encode()),
                                              timeout_s)
        except asyncio.TimeoutError:
            await _shielded_stop(proc)
            raise ToolError(f"{name}: no answer within {timeout_s:.0f} s; interrupted") from None
        except asyncio.CancelledError:
            # The client gave up on the call: the skill (perhaps a motion) must stop too,
            # by the same interrupt as a timeout, before the cancellation goes on.
            await _shielded_stop(proc)
            raise
        why = err.decode(errors="replace").strip().splitlines()[-1:] or ["no output"]
        lines = [line for line in out.decode(errors="replace").splitlines() if line.strip()]
        try:
            result = json.loads(lines[-1])
        except (IndexError, ValueError):
            result = None
        if not (isinstance(result, dict) and "output" in result
                and isinstance(result.get("success"), bool)):
            raise ToolError(f"{name}: the skill's main gave no result ({why[0]})")
        if proc.returncode != 0:
            raise ToolError(f"{name}: the skill's main exited with status {proc.returncode} "
                            f"({result['output']})")
        if not result["success"]:
            raise ToolError(str(result["output"]))
        return [TextContent(type="text", text=str(result["output"]))]

    tool = Tool(
        fn=_handler,
        name=name,
        title=None,
        description=description,
        parameters=schema,
        fn_metadata=FuncMetadata(arg_model=_OpenArgs),
        is_async=True,
        context_kwarg=None,
        annotations=None,
        icons=None,
        meta=meta,
    )
    mcp._tool_manager._tools[name] = tool
