"""The MCP facade also serves a skill's manifest.json tools, running its `main`.

Same contract as OctOS: `main <tool>` with the tool's arguments as JSON on stdin, one JSON
object {"output": str, "success": bool} on stdout. Tools are tier-gated like advert verbs
(a tool's `safety_tier`, else the skill's `required_safety_tier`, else fail-closed
full_actuation), and an advert verb wins a name clash.
"""

from __future__ import annotations

import asyncio
import json
import signal
import sys
import time
from pathlib import Path

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from octos_spec_bridge.mcp_server import build_mcp_server
from tests.test_mcp_facade import FakeDoraLoop

MAIN = '''#!/usr/bin/env python3
import json, os, signal, sys, time
tool = sys.argv[1]
args = json.loads(sys.stdin.read() or "{}")
if tool == "fail":
    print(json.dumps({"output": "ERROR: nothing there", "success": False}))
elif tool == "garbage":
    print("not json"); print("a traceback line", file=sys.stderr)
elif tool == "hang":
    def stop(*_):
        open(os.environ["STOPPED_FILE"], "w").write("interrupted")
        sys.exit(1)
    signal.signal(signal.SIGINT, stop)
    if "STARTED_FILE" in os.environ:
        open(os.environ["STARTED_FILE"], "w").write(str(os.getpid()))
    time.sleep(60)
elif tool == "stubborn":
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    open(os.environ["STARTED_FILE"], "w").write(str(os.getpid()))
    time.sleep(60)
elif tool == "flood_on_stop":
    def stop(*_):
        sys.stderr.write("x" * 4_000_000)  # far more than a pipe holds
        sys.stderr.flush()
        time.sleep(60)
    signal.signal(signal.SIGINT, stop)
    open(os.environ["STARTED_FILE"], "w").write(str(os.getpid()))
    time.sleep(60)
elif tool == "count_sigint":
    count = [0]
    def stop(*_):
        count[0] += 1
        open(os.environ["COUNT_FILE"], "w").write(str(count[0]))
        if count[0] == 1:
            time.sleep(0.8)  # its own stop takes a while: a second SIGINT would cut it
            sys.exit(0)
    signal.signal(signal.SIGINT, stop)
    open(os.environ["STARTED_FILE"], "w").write(str(os.getpid()))
    time.sleep(60)
elif tool == "escape":
    import subprocess
    grandchild = subprocess.Popen(  # its own session: outside the skill's group, holding stdout
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    open(os.environ["STARTED_FILE"], "w").write(str(grandchild.pid))
    time.sleep(60)
elif tool == "escape_and_exit":
    import subprocess
    grandchild = subprocess.Popen(  # holds stdout from its own session after main has gone
        [sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    open(os.environ["STARTED_FILE"], "w").write(str(grandchild.pid))
elif tool == "ok_then_exit_1":
    print(json.dumps({"output": "moved, then crashed", "success": True}))
    sys.exit(1)
elif tool == "string_success":
    print(json.dumps({"output": "not really", "success": "false"}))
elif tool == "no_output_key":
    print(json.dumps({"success": True}))
elif tool == "sleep":
    time.sleep(1.0)
    print(json.dumps({"output": "slept", "success": True}))
else:
    print("progress line that is not the result")
    print(json.dumps({"output": f"{tool}:{json.dumps(args, sort_keys=True)}", "success": True}))
'''


def _skill(tmp_path: Path, tools, tier="safe_motion", timeout=5, main=MAIN):
    d = tmp_path / "skill"
    d.mkdir()
    tier_line = f"required_safety_tier: {tier}\n" if tier else ""
    front = f"---\nname: test-arm\n{tier_line}---\n"
    (d / "SKILL.md").write_text(front + "\n# Test arm\n")
    (d / "manifest.json").write_text(json.dumps({"name": "test-arm", "timeout_secs": timeout,
                                                 "tools": tools}))  # fmt: skip
    if main is not None:
        (d / "main").write_text(main)
        (d / "main").chmod(0o755)
    return d


def _tool(name, **extra):
    schema = {"type": "object", "properties": {"x": {"type": "number"}}}
    return {"name": name, "description": f"the {name} tool", "input_schema": schema} | extra


def _server(skill_dir, advert, ceiling="safe_motion"):
    fake = FakeDoraLoop(advert=advert)
    return build_mcp_server(dora_loop=fake, state_cache=fake._cache, robot_id="r1",
                            cmd_timeout_s=1.0, max_allowed_tier=ceiling,
                            skill_dir=skill_dir)  # fmt: skip


def _names(mcp):
    return {t.name: t for t in asyncio.run(mcp.list_tools())}


def _call(mcp, name, args):
    async def go():
        return await mcp.call_tool(name, args)

    return asyncio.run(go())


def _text(result):
    blocks = result[0] if isinstance(result, tuple) else result
    return blocks[0].text


def test_manifest_tools_are_listed_with_their_schema_and_tier(sample_advert_with_tiers, tmp_path):
    mcp = _server(_skill(tmp_path, [_tool("get_object_position", safety_tier="observe"),
                                    _tool("point_at")]), sample_advert_with_tiers)  # fmt: skip
    tools = _names(mcp)
    assert tools["get_object_position"].description == "the get_object_position tool"
    assert tools["get_object_position"].inputSchema["properties"] == {"x": {"type": "number"}}
    assert tools["get_object_position"].meta["octos_safety_tier"] == "observe"
    assert tools["point_at"].meta["octos_safety_tier"] == "safe_motion"  # the skill's tier
    assert "robot.heartbeat" in tools  # the advert verbs are still there


def test_a_call_runs_main_with_the_arguments(sample_advert_with_tiers, tmp_path):
    mcp = _server(_skill(tmp_path, [_tool("point_at")]), sample_advert_with_tiers)
    answer = _text(_call(mcp, "point_at", {"x": 0.2, "y": -0.05}))
    assert answer == 'point_at:{"x": 0.2, "y": -0.05}'


def test_an_unsuccessful_answer_is_a_tool_error(sample_advert_with_tiers, tmp_path):
    mcp = _server(_skill(tmp_path, [_tool("fail")]), sample_advert_with_tiers)
    with pytest.raises(ToolError, match="nothing there"):
        _call(mcp, "fail", {})


def test_an_answer_that_is_not_the_contract_is_a_tool_error(sample_advert_with_tiers, tmp_path):
    mcp = _server(_skill(tmp_path, [_tool("garbage")]), sample_advert_with_tiers)
    with pytest.raises(ToolError, match=r"no result.*traceback line"):
        _call(mcp, "garbage", {})


def test_a_hanging_main_is_interrupted_then_reported(sample_advert_with_tiers, tmp_path,
                                                     monkeypatch):  # fmt: skip
    # SIGINT first, so a skill's own stop handler (e.g. so101_route.guarded) can stop the arm
    stopped = tmp_path / "stopped"
    monkeypatch.setenv("STOPPED_FILE", str(stopped))
    mcp = _server(_skill(tmp_path, [_tool("hang")], timeout=1), sample_advert_with_tiers)
    t0 = time.monotonic()
    with pytest.raises(ToolError, match="1 s"):
        _call(mcp, "hang", {})
    assert time.monotonic() - t0 < 10
    assert stopped.read_text() == "interrupted"


@pytest.mark.parametrize(
    "tool_tier, skill_tier, ceiling, listed",
    [
        ("full_actuation", "safe_motion", "safe_motion", False),  # the tool's own tier counts
        (None, "full_actuation", "safe_motion", False),  # else the skill's
        (None, None, "safe_motion", False),  # else fail-closed (full_actuation)
        (None, None, "full_actuation", True),
        ("observe", "full_actuation", "observe", True),
    ],
)
def test_skill_tools_are_tier_gated_like_verbs(sample_advert_with_tiers, tmp_path, tool_tier,
                                               skill_tier, ceiling, listed):  # fmt: skip
    extra = {"safety_tier": tool_tier} if tool_tier else {}
    mcp = _server(_skill(tmp_path, [_tool("move_it", **extra)], tier=skill_tier),
                  sample_advert_with_tiers, ceiling=ceiling)  # fmt: skip
    assert ("move_it" in _names(mcp)) is listed


def test_an_advert_verb_wins_a_name_clash(sample_advert_with_tiers, tmp_path):
    mcp = _server(_skill(tmp_path, [_tool("robot.heartbeat")]), sample_advert_with_tiers)
    assert _names(mcp)["robot.heartbeat"].description != "the robot.heartbeat tool"


def test_a_slow_tool_does_not_block_the_bridge(sample_advert_with_tiers, tmp_path):
    # a skill's main usually calls back into this bridge over HTTP; blocking the event loop
    # while it runs would deadlock. Two 1 s calls must overlap.
    mcp = _server(_skill(tmp_path, [_tool("sleep")]), sample_advert_with_tiers)

    async def both():
        return await asyncio.gather(mcp.call_tool("sleep", {}), mcp.call_tool("sleep", {}))

    t0 = time.monotonic()
    asyncio.run(both())
    assert time.monotonic() - t0 < 1.8


@pytest.mark.parametrize("broken", ["no_main", "bad_manifest", "not_executable"])
def test_a_broken_skill_leaves_the_verbs_working(sample_advert_with_tiers, tmp_path, broken):
    d = _skill(tmp_path, [_tool("point_at")], main=None if broken == "no_main" else MAIN)
    if broken == "bad_manifest":
        (d / "manifest.json").write_text("{not json")
    if broken == "not_executable":
        (d / "main").chmod(0o644)
    tools = _names(_server(d, sample_advert_with_tiers))
    assert "point_at" not in tools and "robot.heartbeat" in tools


def test_without_a_manifest_nothing_changes(sample_advert_with_tiers, tmp_path):
    d = tmp_path / "docs_only"
    d.mkdir()
    (d / "SKILL.md").write_text("---\nname: docs-only\n---\n# docs\n")
    plain = _names(_server(d, sample_advert_with_tiers))
    assert set(plain) == set(_names(_server(None, sample_advert_with_tiers)))


def _started(path, timeout=10.0):
    t0 = time.monotonic()
    while not path.exists():
        assert time.monotonic() - t0 < timeout, "main never started"
        time.sleep(0.02)
    while not path.read_text():
        time.sleep(0.02)
    return int(path.read_text())


def _cancel_after_start(mcp, name, started):
    async def go():
        task = asyncio.ensure_future(mcp.call_tool(name, {}))
        while not started.exists():
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())


def _alive(pid):
    import os

    try:
        os.kill(pid, 0)
        with open(f"/proc/{pid}/stat") as f:  # a zombie is not running
            return f.read().split()[2] != "Z"
    except (ProcessLookupError, FileNotFoundError):  # gone, also between the two checks
        return False


def test_a_cancelled_call_interrupts_the_skill_like_a_timeout(sample_advert_with_tiers, tmp_path,
                                                              monkeypatch):  # fmt: skip
    """The client cancelled: a motion skill must not run on. It gets SIGINT, so its own
    stop handler can stop and hold the arm, before the cancellation goes on."""
    stopped, started = tmp_path / "stopped", tmp_path / "started"
    monkeypatch.setenv("STOPPED_FILE", str(stopped))
    monkeypatch.setenv("STARTED_FILE", str(started))
    mcp = _server(_skill(tmp_path, [_tool("hang")], timeout=60), sample_advert_with_tiers)
    t0 = time.monotonic()
    _cancel_after_start(mcp, "hang", started)
    assert stopped.read_text() == "interrupted" and time.monotonic() - t0 < 10
    assert not _alive(_started(started))


def test_a_cancelled_skill_that_ignores_sigint_is_killed(sample_advert_with_tiers, tmp_path,
                                                         monkeypatch):  # fmt: skip
    from octos_spec_bridge import mcp_server

    started = tmp_path / "started"
    monkeypatch.setenv("STARTED_FILE", str(started))
    monkeypatch.setattr(mcp_server, "SKILL_TOOL_STOP_GRACE_S", 0.5)
    mcp = _server(_skill(tmp_path, [_tool("stubborn")], timeout=60), sample_advert_with_tiers)
    t0 = time.monotonic()
    _cancel_after_start(mcp, "stubborn", started)
    assert time.monotonic() - t0 < 10  # killed after the grace period, not left to finish
    assert not _alive(_started(started))


def test_a_relative_skill_dir_runs_its_tools(sample_advert_with_tiers, tmp_path, monkeypatch):
    _skill(tmp_path, [_tool("point_at")])
    monkeypatch.chdir(tmp_path)
    mcp = _server(Path("skill"), sample_advert_with_tiers)
    assert _text(_call(mcp, "point_at", {"x": 1})) == 'point_at:{"x": 1}'


@pytest.mark.parametrize(
    "manifest, why",
    [
        ({"name": "m", "tools": None}, "tools must be a list"),
        ({"name": "m"}, "tools must be a list"),
        ([{"name": "point_at"}], "must be a JSON object"),
        ({"tools": ["point_at"]}, "tools[0] must be an object"),
        ({"tools": [{"description": "no name"}]}, "needs a name"),
        ({"tools": [{"name": ""}]}, "needs a name"),
        ({"tools": [{"name": "a"}, {"name": "a"}]}, "listed twice"),
        ({"tools": [{"name": "a", "description": 3}]}, "description must be a string"),
        ({"tools": [{"name": "a", "input_schema": []}]}, "input_schema must be an object"),
        ({"tools": [{"name": "a", "safety_tier": "turbo"}]}, "unknown safety_tier"),
        ({"timeout_secs": "soon", "tools": [{"name": "a"}]}, "timeout_secs"),
        ({"timeout_secs": 0, "tools": [{"name": "a"}]}, "timeout_secs"),
        ({"timeout_secs": True, "tools": [{"name": "a"}]}, "timeout_secs"),
    ],
)
def test_a_bad_manifest_serves_no_skill_tools_and_keeps_the_bridge(
    sample_advert_with_tiers, tmp_path, caplog, manifest, why
):
    d = _skill(tmp_path, [_tool("point_at")])
    (d / "manifest.json").write_text(json.dumps(manifest))
    tools = _names(_server(d, sample_advert_with_tiers))
    assert "robot.heartbeat" in tools and not {"a", "point_at"} & set(tools)
    assert why in caplog.text


@pytest.mark.parametrize(
    "tool, why",
    [
        ("ok_then_exit_1", "exited with status 1"),  # a result, then a crash: not a success
        ("string_success", "gave no result"),  # "false" is not a JSON boolean
        ("no_output_key", "gave no result"),
    ],
)
def test_success_needs_exit_status_0_and_a_boolean(sample_advert_with_tiers, tmp_path, tool, why):
    mcp = _server(_skill(tmp_path, [_tool(tool)]), sample_advert_with_tiers)
    with pytest.raises(ToolError, match=why):
        _call(mcp, tool, {})


def test_an_mcp_cancellation_notification_stops_a_skill_that_ignores_sigint(
    sample_advert_with_tiers, tmp_path, monkeypatch
):
    """The real MCP path: the client sends notifications/cancelled, the server cancels the
    request through anyio, whose cancellation hits every later await in that scope. The
    cleanup must still run to SIGKILL after the grace period."""
    import anyio
    from mcp import types
    from mcp.shared.exceptions import McpError
    from mcp.shared.memory import create_connected_server_and_client_session

    from octos_spec_bridge import mcp_server

    started = tmp_path / "started"
    monkeypatch.setenv("STARTED_FILE", str(started))
    monkeypatch.setattr(mcp_server, "SKILL_TOOL_STOP_GRACE_S", 0.5)
    mcp = _server(_skill(tmp_path, [_tool("stubborn")], timeout=60), sample_advert_with_tiers)

    async def go():
        async with create_connected_server_and_client_session(mcp._mcp_server) as client:
            request_id = client._request_id  # the id the next request will carry
            async with anyio.create_task_group() as tg:
                async def call():
                    with pytest.raises(McpError, match="cancelled"):  # the client's answer
                        await client.call_tool("stubborn", {})

                tg.start_soon(call)
                while not started.exists():
                    await anyio.sleep(0.02)
                await anyio.sleep(0.1)
                await client.send_notification(types.ClientNotification(
                    types.CancelledNotification(params=types.CancelledNotificationParams(
                        requestId=request_id, reason="the user gave up"))))  # fmt: skip
                pid = _started(started)
                t0 = time.monotonic()
                while _alive(pid) and time.monotonic() - t0 < 5:
                    await anyio.sleep(0.05)
                alive = _alive(pid)
                tg.cancel_scope.cancel()
        return alive

    assert asyncio.run(go()) is False  # killed after the 0.5 s grace, not left running


@pytest.mark.parametrize(
    "manifest, why",
    [
        ({"tools": [{"name": "a", "safety_tier": ["observe"]}]}, "unknown safety_tier"),
        ({"tools": [{"name": "a", "safety_tier": {"tier": "observe"}}]}, "unknown safety_tier"),
        ({"timeout_secs": 10**400, "tools": [{"name": "a"}]}, "timeout_secs"),
        ({"timeout_secs": 1e308, "tools": [{"name": "a"}]}, "timeout_secs"),
        ({"timeout_secs": 7200, "tools": [{"name": "a"}]}, "timeout_secs"),
    ],
)
def test_a_malformed_manifest_never_stops_the_bridge(sample_advert_with_tiers, tmp_path, caplog,
                                                     manifest, why):  # fmt: skip
    d = _skill(tmp_path, [_tool("point_at")])
    (d / "manifest.json").write_text(json.dumps(manifest))
    tools = _names(_server(d, sample_advert_with_tiers))
    assert "robot.heartbeat" in tools and "a" not in tools and why in caplog.text


@pytest.mark.parametrize("tier", ["safe_moton", "['observe']"])
def test_a_misspelled_skill_tier_serves_no_skill_tools(sample_advert_with_tiers, tmp_path, caplog,
                                                       tier):  # fmt: skip
    tools = _names(_server(_skill(tmp_path, [_tool("point_at")], tier=tier),
                           sample_advert_with_tiers))  # fmt: skip
    assert "robot.heartbeat" in tools and "point_at" not in tools
    assert "is not a safety tier" in caplog.text


def test_frontmatter_that_is_not_a_mapping_keeps_the_bridge(sample_advert_with_tiers, tmp_path):
    d = _skill(tmp_path, [_tool("point_at", safety_tier="observe")])
    (d / "SKILL.md").write_text("---\n- just\n- a list\n---\n# Test arm\n")
    tools = _names(_server(d, sample_advert_with_tiers))
    assert "robot.heartbeat" in tools and "point_at" in tools  # its own tier still applies


def test_an_unexpected_failure_registers_none_of_the_skills_tools(
    sample_advert_with_tiers, tmp_path, monkeypatch, caplog
):
    from octos_spec_bridge import mcp_server

    real, calls = mcp_server._add_skill_tool, []

    def second_fails(mcp, name, *rest):
        calls.append(name)
        if len(calls) == 2:
            raise RuntimeError("boom")
        return real(mcp, name, *rest)

    monkeypatch.setattr(mcp_server, "_add_skill_tool", second_fails)
    tools = _names(_server(_skill(tmp_path, [_tool("first"), _tool("second")]),
                           sample_advert_with_tiers))  # fmt: skip
    assert "robot.heartbeat" in tools and not {"first", "second"} & set(tools)
    assert "could not be served" in caplog.text


def test_closing_right_after_a_cancellation_leaves_no_skill_running(
    sample_advert_with_tiers, tmp_path, monkeypatch
):
    """Cancel, then shut down at once: the event loop cancels the stop still in its grace
    period, and the stop kills the skill then and there instead of leaving it running."""
    import anyio
    from mcp import types
    from mcp.shared.exceptions import McpError
    from mcp.shared.memory import create_connected_server_and_client_session

    started = tmp_path / "started"
    monkeypatch.setenv("STARTED_FILE", str(started))  # the grace stays 5 s: no time for it
    mcp = _server(_skill(tmp_path, [_tool("stubborn")], timeout=60), sample_advert_with_tiers)

    async def go():
        async with create_connected_server_and_client_session(mcp._mcp_server) as client:
            request_id = client._request_id
            async with anyio.create_task_group() as tg:
                async def call():
                    with pytest.raises(McpError, match="cancelled"):
                        await client.call_tool("stubborn", {})

                tg.start_soon(call)
                while not started.exists():
                    await anyio.sleep(0.02)
                await anyio.sleep(0.1)
                await client.send_notification(types.ClientNotification(
                    types.CancelledNotification(params=types.CancelledNotificationParams(
                        requestId=request_id))))  # fmt: skip
                await anyio.sleep(0.2)  # the stop has sent SIGINT and is waiting
        # leaving: asyncio.run cancels whatever is still running, the stop included

    asyncio.run(go())
    pid = _started(started)
    t0 = time.monotonic()
    while _alive(pid) and time.monotonic() - t0 < 2:
        time.sleep(0.05)
    assert not _alive(pid)


def test_draining_waits_for_every_stop_to_finish(sample_advert_with_tiers, tmp_path,
                                                 monkeypatch):  # fmt: skip
    from octos_spec_bridge import mcp_server

    started = tmp_path / "started"
    monkeypatch.setenv("STARTED_FILE", str(started))
    monkeypatch.setattr(mcp_server, "SKILL_TOOL_STOP_GRACE_S", 0.5)
    main = _skill(tmp_path, [_tool("stubborn")], timeout=60) / "main"

    async def go():
        proc = await asyncio.create_subprocess_exec(str(main), "stubborn",
                                                    stdin=asyncio.subprocess.DEVNULL,
                                                    start_new_session=True)  # fmt: skip
        while not started.exists():
            await asyncio.sleep(0.02)
        waiter = asyncio.ensure_future(mcp_server._shielded_stop(proc))
        await asyncio.sleep(0.05)
        waiter.cancel()  # the request is gone; the stop runs on
        await mcp_server.drain_skill_stops()
        return proc.returncode

    assert asyncio.run(go()) is not None  # it waited until the skill was gone
    assert not _alive(_started(started)) and not mcp_server._SKILL_STOPS


def test_the_bridge_drains_skill_stops_when_it_shuts_down(sample_advert_with_tiers, tmp_path,
                                                          monkeypatch):  # fmt: skip
    from fastapi.testclient import TestClient

    from octos_spec_bridge import mcp_server
    from octos_spec_bridge.http_api import create_app
    from tests.test_mcp_facade import FakeDoraLoop as FacadeLoop

    drained = []

    async def spy():
        drained.append(True)

    monkeypatch.setattr(mcp_server, "drain_skill_stops", spy)
    fake = FacadeLoop(advert=sample_advert_with_tiers)
    app = create_app(dora_loop=fake, state_cache=fake._cache, robot_id="r1", cmd_timeout_s=1.0,
                     max_allowed_tier="safe_motion", mcp_enabled=True,
                     skill_dir=_skill(tmp_path, [_tool("point_at")]))  # fmt: skip
    with TestClient(app):
        assert drained == []
    assert drained == [True]


def test_a_skill_dir_through_a_symlink_and_dotdot_is_one_directory(
    sample_advert_with_tiers, tmp_path, monkeypatch
):
    """'link/../skill' is real/skill to the OS (link -> real/deep) but tmp/skill when '..'
    is dropped textually. SKILL.md, the manifest and main must all come from the same
    one: the OS's."""
    real = tmp_path / "real"
    (real / "deep").mkdir(parents=True)
    _skill(real, [_tool("from_real", safety_tier="observe")], tier="observe")
    _skill(tmp_path, [_tool("from_textual")], tier="full_actuation")
    (tmp_path / "link").symlink_to(real / "deep")
    monkeypatch.chdir(tmp_path)
    mcp = _server(Path("link/../skill"), sample_advert_with_tiers, ceiling="observe")
    tools = _names(mcp)
    assert "from_real" in tools and "from_textual" not in tools
    assert tools["from_real"].meta["octos_safety_tier"] == "observe"
    assert _text(_call(mcp, "from_real", {})) == "from_real:{}"


SHELL_MAIN = """#!/bin/sh
# a skill whose main is a shell script that starts the real work as a child
"$PYTHON" -c "
import os, signal, sys, time
if os.environ.get('IGNORE_SIGINT'):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
open(os.environ['STARTED_FILE'], 'w').write(str(os.getpid()))
time.sleep(1.5)
open(os.environ['DONE_FILE'], 'w').write('the child ran on')
" &
wait
"""


@pytest.mark.parametrize("ignore_sigint", [False, True])
def test_a_cancelled_skill_stops_what_its_main_started(sample_advert_with_tiers, tmp_path,
                                                      monkeypatch, ignore_sigint):  # fmt: skip
    """A shell main starts the work as a child process. Cancelling the call must stop the
    child too (SIGINT to the whole process group, then SIGKILL after the grace)."""
    import anyio
    from mcp import types
    from mcp.shared.exceptions import McpError
    from mcp.shared.memory import create_connected_server_and_client_session

    from octos_spec_bridge import mcp_server

    started, done = tmp_path / "started", tmp_path / "done"
    monkeypatch.setenv("STARTED_FILE", str(started))
    monkeypatch.setenv("DONE_FILE", str(done))
    monkeypatch.setenv("PYTHON", sys.executable)
    if ignore_sigint:
        monkeypatch.setenv("IGNORE_SIGINT", "1")
    monkeypatch.setattr(mcp_server, "SKILL_TOOL_STOP_GRACE_S", 0.5)
    mcp = _server(_skill(tmp_path, [_tool("work")], timeout=60, main=SHELL_MAIN),
                  sample_advert_with_tiers)  # fmt: skip

    async def go():
        async with create_connected_server_and_client_session(mcp._mcp_server) as client:
            request_id = client._request_id
            async with anyio.create_task_group() as tg:
                async def call():
                    with pytest.raises(McpError, match="cancelled"):
                        await client.call_tool("work", {})

                tg.start_soon(call)
                while not started.exists() or not started.read_text():
                    await anyio.sleep(0.02)
                await client.send_notification(types.ClientNotification(
                    types.CancelledNotification(params=types.CancelledNotificationParams(
                        requestId=request_id))))  # fmt: skip
                await anyio.sleep(0.1)
                await mcp_server.drain_skill_stops()

    asyncio.run(go())
    child = int(started.read_text())
    time.sleep(2.0)  # past the child's own 1.5 s
    assert not done.exists() and not _alive(child)


def test_a_symlink_loop_as_skill_dir_keeps_the_robot_verbs(sample_advert_with_tiers, tmp_path,
                                                           caplog):  # fmt: skip
    loop = tmp_path / "loop"
    loop.symlink_to(loop)
    tools = _names(_server(loop, sample_advert_with_tiers))
    assert "robot.heartbeat" in tools and "cannot be resolved" in caplog.text


def test_a_main_outside_its_own_group_is_still_stopped(tmp_path, monkeypatch):
    """Should main not lead a process group, the stop still reaches main itself."""
    from octos_spec_bridge import mcp_server

    started = tmp_path / "started"
    monkeypatch.setenv("STARTED_FILE", str(started))
    monkeypatch.setattr(mcp_server, "SKILL_TOOL_STOP_GRACE_S", 0.5)
    main = _skill(tmp_path, [_tool("stubborn")], timeout=60) / "main"

    async def go():
        proc = await asyncio.create_subprocess_exec(str(main), "stubborn",
                                                    stdin=asyncio.subprocess.DEVNULL)  # fmt: skip
        while not started.exists():
            await asyncio.sleep(0.02)
        t0 = time.monotonic()
        await mcp_server._stop_skill(proc)
        return time.monotonic() - t0

    assert asyncio.run(go()) < 5 and not _alive(_started(started))


def test_a_skill_flooding_stderr_while_it_stops_does_not_hang_the_cleanup(
    sample_advert_with_tiers, tmp_path, monkeypatch
):
    """After the call is cancelled nobody reads the skill's output: a skill that then writes
    megabytes to stderr blocks, is killed after the grace, and the cleanup must still end."""
    from octos_spec_bridge import mcp_server

    started = tmp_path / "started"
    monkeypatch.setenv("STARTED_FILE", str(started))
    monkeypatch.setattr(mcp_server, "SKILL_TOOL_STOP_GRACE_S", 0.5)
    mcp = _server(_skill(tmp_path, [_tool("flood_on_stop")], timeout=60), sample_advert_with_tiers)

    async def go():
        task = asyncio.ensure_future(mcp.call_tool("flood_on_stop", {}))
        while not started.exists() or not started.read_text():
            await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)  # a hang fails the test (TimeoutError)
        await asyncio.wait_for(mcp_server.drain_skill_stops(), 10)

    t0 = time.monotonic()
    asyncio.run(go())
    assert time.monotonic() - t0 < 8 and not _alive(_started(started))


def test_a_stopping_skill_gets_one_sigint(sample_advert_with_tiers, tmp_path, monkeypatch):
    """main leads its group: SIGINT goes to the group once, not to the group and to main."""
    started, count = tmp_path / "started", tmp_path / "count"
    monkeypatch.setenv("STARTED_FILE", str(started))
    monkeypatch.setenv("COUNT_FILE", str(count))
    mcp = _server(_skill(tmp_path, [_tool("count_sigint")], timeout=60), sample_advert_with_tiers)
    _cancel_after_start(mcp, "count_sigint", started)
    assert count.read_text() == "1"


def test_one_signal_per_stage_goes_to_the_group_or_to_main(monkeypatch):
    from octos_spec_bridge import mcp_server

    sent = []
    monkeypatch.setattr(mcp_server.os, "killpg", lambda pgid, sig: sent.append(("group", sig)))

    class Main:
        pid, returncode = 4242, None

        def send_signal(self, sig):
            sent.append(("main", sig))

    mcp_server._signal(Main(), True, signal.SIGINT)
    mcp_server._signal(Main(), False, signal.SIGINT)
    assert sent == [("group", signal.SIGINT), ("main", signal.SIGINT)]


DAEMON_MAIN = """#!/bin/sh
# main hands the work to a background child and exits at once; the child keeps stdout
"$PYTHON" -c "
import os, time
open(os.environ['STARTED_FILE'], 'w').write(str(os.getpid()))
time.sleep(3)
open(os.environ['DONE_FILE'], 'w').write('the child ran on')
" &
exit 0
"""


def test_a_child_left_behind_by_an_exited_main_is_stopped(
    sample_advert_with_tiers, tmp_path, monkeypatch
):
    """main is already gone when the call times out (its child holds stdout open): the
    stop still reaches the child through main's process group."""
    from octos_spec_bridge import mcp_server

    started, done = tmp_path / "started", tmp_path / "done"
    monkeypatch.setenv("STARTED_FILE", str(started))
    monkeypatch.setenv("DONE_FILE", str(done))
    monkeypatch.setenv("PYTHON", sys.executable)
    monkeypatch.setattr(mcp_server, "SKILL_TOOL_STOP_GRACE_S", 0.5)
    mcp = _server(_skill(tmp_path, [_tool("work")], timeout=1, main=DAEMON_MAIN),
                  sample_advert_with_tiers)  # fmt: skip
    with pytest.raises(ToolError, match="no answer within 1 s"):
        _call(mcp, "work", {})
    time.sleep(3.0)
    assert not done.exists() and not _alive(_started(started))


def test_an_escaped_process_holding_the_pipes_cannot_hang_the_stop(
    sample_advert_with_tiers, tmp_path, monkeypatch
):
    """A grandchild in its own session (out of the skill's group) keeps stdout open: the
    stop gives up waiting for the pipes after a bounded time instead of hanging."""
    import os as _os

    from octos_spec_bridge import mcp_server

    started = tmp_path / "started"
    monkeypatch.setenv("STARTED_FILE", str(started))
    monkeypatch.setattr(mcp_server, "SKILL_TOOL_STOP_GRACE_S", 0.3)
    monkeypatch.setattr(mcp_server, "SKILL_TOOL_REAP_S", 0.5)
    mcp = _server(_skill(tmp_path, [_tool("escape")], timeout=1), sample_advert_with_tiers)
    t0 = time.monotonic()
    try:
        with pytest.raises(ToolError, match="no answer within 1 s"):
            _call(mcp, "escape", {})
        assert time.monotonic() - t0 < 6
    finally:
        _os.kill(_started(started), signal.SIGKILL)  # the escaped one: not ours to stop


def test_a_cancel_while_the_skill_is_starting_still_stops_it(
    sample_advert_with_tiers, tmp_path, monkeypatch
):
    """The cancellation lands while the subprocess is being started: main exists (here a
    shell that started the work as a child), but the call never got hold of it. Without a
    stop, dropping it kills main at most; the child would run on. It must be stopped."""
    from octos_spec_bridge import mcp_server

    started, done = tmp_path / "started", tmp_path / "done"
    monkeypatch.setenv("STARTED_FILE", str(started))
    monkeypatch.setenv("DONE_FILE", str(done))
    monkeypatch.setenv("PYTHON", sys.executable)
    monkeypatch.setattr(mcp_server, "SKILL_TOOL_STOP_GRACE_S", 0.3)
    real = asyncio.create_subprocess_exec

    async def slow_start(*a, **k):
        proc = await real(*a, **k)
        await asyncio.sleep(1.0)  # started, not yet handed back to the call
        return proc

    monkeypatch.setattr(mcp_server.asyncio, "create_subprocess_exec", slow_start)
    mcp = _server(_skill(tmp_path, [_tool("work")], timeout=60, main=SHELL_MAIN),
                  sample_advert_with_tiers)  # fmt: skip

    async def go():
        task = asyncio.ensure_future(mcp.call_tool("work", {}))
        while not started.exists() or not started.read_text():
            await asyncio.sleep(0.02)
        task.cancel()  # inside slow_start's sleep
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 10)
        await asyncio.sleep(0.2)
        await asyncio.wait_for(mcp_server.drain_skill_stops(), 10)
        await asyncio.sleep(2.0)  # past the child's 1.5 s, the loop still running
        return done.exists(), _alive(_started(started))

    assert asyncio.run(go()) == (False, False)



def _pipes_closed(proc):
    t = proc._transport  # asyncio has no public view of a subprocess's pipe transports
    return all(t.get_pipe_transport(fd) is None or t.get_pipe_transport(fd).is_closing()
               for fd in (1, 2))  # fmt: skip


@pytest.mark.parametrize("tool", ["fail", "escape", "escape_and_exit"])
def test_the_pipes_are_closed_when_the_stop_returns(sample_advert_with_tiers, tmp_path,
                                                    monkeypatch, tool):  # fmt: skip
    """'fail' has already exited (the early return); 'escape' leaves a grandchild in its
    own session holding the pipes (the bounded give-up). Either way: no pipe left open."""
    import os as _os

    from octos_spec_bridge import mcp_server

    started = tmp_path / "started"
    monkeypatch.setenv("STARTED_FILE", str(started))
    monkeypatch.setattr(mcp_server, "SKILL_TOOL_STOP_GRACE_S", 0.3)
    monkeypatch.setattr(mcp_server, "SKILL_TOOL_REAP_S", 0.5)
    main = _skill(tmp_path, [_tool(tool)], timeout=60) / "main"

    async def go():
        proc = await asyncio.create_subprocess_exec(
            str(main), tool, stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE, start_new_session=True)  # fmt: skip
        if tool != "fail":
            while not started.exists() or not started.read_text():
                await asyncio.sleep(0.02)
        if tool != "escape":  # main has exited: the stop takes its early return
            while proc.returncode is None:
                await asyncio.sleep(0.02)
        await mcp_server._stop_skill(proc)
        return _pipes_closed(proc)

    try:
        assert asyncio.run(go())
    finally:
        if tool != "fail":
            _os.kill(_started(started), signal.SIGKILL)
