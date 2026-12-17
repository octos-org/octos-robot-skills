"""skills/so-arm101 manifest + main: the real SO-101's high-level tools for octos and MCP.

get_object_position (observe) comes from the calibrated overhead camera; point_at
(safe_motion) hovers the gripper tip above (x, y) briefly through so101-calibration's
point_at, a dry run unless go is true. main follows the octos app-skill contract: `main
<tool>`, JSON args on stdin, one {"output", "success"} object on stdout.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2")
pytest.importorskip("numpy")

from test_so101_calibration_motion import REST, FakeBridge, _no_settle, _table_file
from test_so101_localization import RED, _fit, _intrinsics_file, _scene, _sweep_log

SKILL = Path(__file__).resolve().parents[1] / "skills" / "so-arm101"
MAIN = SKILL / "main"


def _run(tool, args=None, **env_extra):
    drop = ("SO101_OBJECT_CAMERA", "SO101_TABLE", "SO101_Z_TABLE", "ARM_BRIDGE_URL",
            "SO101_SKILL_PYTHON", "SO101_LOCALIZATION_DIR", "SO101_CALIBRATION_DIR")  # fmt: skip
    env = {k: v for k, v in os.environ.items() if k not in drop} | env_extra
    p = subprocess.run([sys.executable, str(MAIN), tool], input=json.dumps(args or {}),
                       capture_output=True, text=True, env=env, timeout=120)  # fmt: skip
    return json.loads(p.stdout)


def _fake_clock(monkeypatch, pa):
    """point_at's hold runs on time.monotonic: sleeps advance a fake one, so it costs no
    wall time."""
    now = [1000.0]

    def sleep(s):
        now[0] += s

    monkeypatch.setattr(pa.time, "sleep", sleep)
    monkeypatch.setattr(pa.time, "monotonic", lambda: now[0])


def _main_module():
    loader = importlib.machinery.SourceFileLoader("so_arm101_main", str(MAIN))
    spec = importlib.util.spec_from_loader("so_arm101_main", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def test_the_manifest_lists_the_tools_with_their_tiers():
    m = json.loads((SKILL / "manifest.json").read_text())
    tools = {t["name"]: t for t in m["tools"]}
    assert tools["get_object_position"]["safety_tier"] == "observe"
    assert tools["point_at"]["safety_tier"] == "safe_motion"
    assert set(tools["point_at"]["input_schema"]["required"]) == {"x", "y"}
    assert os.access(MAIN, os.X_OK)


def test_get_object_position_comes_from_the_camera(tmp_path):
    camera = _intrinsics_file(tmp_path / "camera_overhead.json")
    cal = tmp_path / "cal.json"
    assert _fit(_sweep_log(tmp_path, camera), camera, cal) == 0
    image = _scene(tmp_path, [(0.185, -0.025, RED)])
    cfg = tmp_path / "object_camera.json"
    cfg.write_text(json.dumps({"calibration": str(cal), "image": str(image), "color": "red"}))
    r = _run("get_object_position", SO101_OBJECT_CAMERA=str(cfg))
    assert r["success"] is True and r["output"].startswith(f"REPLAY of {image} ")  # a saved frame
    x, y = (float(v.split("=")[1]) for v in r["output"].rsplit(": ", 1)[1].split(", "))
    assert (x, y) == pytest.approx((0.185, -0.025), abs=0.003)


@pytest.mark.parametrize(
    "tool, args, env, why",
    [
        ("point_at", {"y": 0.0}, {"SO101_Z_TABLE": "0"}, "x"),
        ("point_at", {"x": 0.2, "y": 0.0}, {}, "SO101_Z_TABLE"),
        ("point_at", {"x": 0.2, "y": 0.0}, {"SO101_Z_TABLE": "nan"}, "SO101_Z_TABLE"),
        ("point_at", {"x": 0.2, "y": 0.0, "go": "yes"}, {"SO101_Z_TABLE": "0"}, "true or false"),
        ("grab_at", {"x": 0.2, "y": 0.0}, {}, "unknown tool"),
        (
            "get_object_position",
            {},
            {"SO101_SKILL_PYTHON": "/nonexistent/python"},
            "SO101_SKILL_PYTHON",
        ),
    ],
)
def test_bad_calls_are_errors_that_say_why(tool, args, env, why):
    r = _run(tool, args, **env)
    assert r["success"] is False and why in r["output"]


def test_an_unreachable_bridge_is_an_error_not_a_crash(tmp_path):
    table = _table_file(tmp_path / "table.json")
    r = _run("point_at", {"x": 0.2, "y": -0.03}, SO101_Z_TABLE="0", SO101_TABLE=str(table),
             ARM_BRIDGE_URL="http://127.0.0.1:9")  # fmt: skip
    assert r["success"] is False and r["output"].startswith("ERROR")


def _call_point_at(tmp_path, monkeypatch, args, dry_run_first=True, fake=None):
    main = _main_module()
    monkeypatch.setenv("TMPDIR", str(tmp_path))  # where the last dry run is remembered
    fake = fake or FakeBridge()
    _no_settle(monkeypatch)
    pa = main._point_at_module()
    monkeypatch.setattr(pa, "settle", lambda s: None)
    _fake_clock(monkeypatch, pa)
    monkeypatch.setenv("SO101_Z_TABLE", "0")
    monkeypatch.setenv("SO101_TABLE", str(_table_file(tmp_path / "table.json")))
    if dry_run_first and args.get("go"):
        dry = {k: v for k, v in args.items() if k != "go"}
        assert main.run("point_at", dry, bridge=FakeBridge())[1]
    return main.run("point_at", args, bridge=fake), fake


def test_point_at_is_a_dry_run_unless_go(tmp_path, monkeypatch):
    (out, ok), fake = _call_point_at(tmp_path, monkeypatch, {"x": 0.2, "y": -0.03})
    assert ok and out.startswith("DRY RUN") and "hold_1" in out
    assert not [v for v, _ in fake.calls if "move" in v or "torque" in v]


def test_point_at_go_points_and_returns_to_rest(tmp_path, monkeypatch):
    (out, ok), fake = _call_point_at(tmp_path, monkeypatch, {"x": 0.2, "y": -0.03, "go": True})
    assert ok and "back at rest" in out
    assert not fake.torque and fake.joints == pytest.approx(REST, abs=0.01)


def test_a_refused_point_at_is_an_error(tmp_path, monkeypatch):
    (out, ok), _ = _call_point_at(tmp_path, monkeypatch, {"x": 0.2, "y": -0.03, "dwell_s": 60})
    assert not ok and out.startswith("ERROR") and "dwell" in out


def test_go_needs_a_matching_dry_run_first(tmp_path, monkeypatch):
    (out, ok), fake = _call_point_at(tmp_path, monkeypatch, {"x": 0.2, "y": -0.03, "go": True},
                                     dry_run_first=False)  # fmt: skip
    assert not ok and "dry run" in out
    assert not [v for v, _ in fake.calls if "move" in v or "torque" in v]


def test_a_dry_run_for_another_target_does_not_count(tmp_path, monkeypatch):
    main = _main_module()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("SO101_Z_TABLE", "0")
    monkeypatch.setenv("SO101_TABLE", str(_table_file(tmp_path / "table.json")))
    _no_settle(monkeypatch)
    assert main.run("point_at", {"x": 0.2, "y": -0.03}, bridge=FakeBridge())[1]
    fake = FakeBridge()
    out, ok = main.run("point_at", {"x": 0.21, "y": -0.03, "go": True}, bridge=fake)  # 10 mm off
    assert not ok and "dry run" in out
    assert not [v for v, _ in fake.calls if "move" in v or "torque" in v]


def test_a_stale_dry_run_does_not_count(tmp_path, monkeypatch):
    main = _main_module()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("SO101_Z_TABLE", "0")
    monkeypatch.setenv("SO101_TABLE", str(_table_file(tmp_path / "table.json")))
    _no_settle(monkeypatch)
    now = [1000.0]
    monkeypatch.setattr(main._point_at_module().time, "time", lambda: now[0])
    assert main.run("point_at", {"x": 0.2, "y": -0.03}, bridge=FakeBridge())[1]
    now[0] += main._point_at_module().DRY_RUN_VALID_S + 1
    out, ok = main.run("point_at", {"x": 0.2, "y": -0.03, "go": True}, bridge=FakeBridge())
    assert not ok and "dry run" in out


def test_one_dry_run_allows_one_go(tmp_path, monkeypatch):
    (out, ok), _ = _call_point_at(tmp_path, monkeypatch, {"x": 0.2, "y": -0.03, "go": True})
    assert ok
    main = _main_module()
    out, ok = main.run("point_at", {"x": 0.2, "y": -0.03, "go": True}, bridge=FakeBridge())
    assert not ok and "dry run" in out  # the next motion needs its own dry run


# ---------------------------------------------------------------- a dry run authorizes one go


def _dry_then_go(tmp_path, monkeypatch, dry, go, dry_env=None, go_env=None, dry_bridge=None,
                 go_bridge=None, between=None):  # fmt: skip
    """A dry run with ``dry`` args (and env), then a go with ``go`` args (and env)."""
    main = _main_module()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("SO101_Z_TABLE", "0")
    monkeypatch.setenv("SO101_TABLE", str(_table_file(tmp_path / "table.json")))
    _no_settle(monkeypatch)
    pa = main._point_at_module()
    monkeypatch.setattr(pa, "settle", lambda s: None)
    _fake_clock(monkeypatch, pa)
    for k, v in (dry_env or {}).items():
        monkeypatch.setenv(k, v)
    assert main.run("point_at", dry, bridge=dry_bridge or FakeBridge())[1]
    if between:
        between(pa)
    for k, v in (go_env or {}).items():
        monkeypatch.setenv(k, v)
    fake = go_bridge or FakeBridge()
    return main.run("point_at", go | {"go": True}, bridge=fake), fake


def _moved(fake):
    return [v for v, _ in fake.calls if "move" in v or "torque" in v]


TARGET = {"x": 0.2, "y": -0.03}


@pytest.mark.parametrize(
    "case, why",
    [
        ({"go_env": {"ARM_BRIDGE_URL": "http://robot-b:8773"}}, "another robot"),
        ({"go_bridge": FakeBridge(floor=0.02)}, "another robot"),  # another arm's limits
        ({"go_env": {"SO101_Z_TABLE": "0.004"}}, "z_table_m"),
        ({"go": TARGET | {"dwell_s": 5}}, "dwell_s"),
        ({"go": TARGET | {"object_height": 0.02}}, "object_height"),
        ({"go": {"x": 0.21, "y": -0.03}}, "another target"),
    ],
)
def test_a_dry_run_authorizes_only_the_same_robot_and_motion(tmp_path, monkeypatch, case, why):
    """A dry run for bridge A, one table height and dwell must not authorize a motion on
    bridge B, or at another height or dwell: the record holds the whole setup."""
    (out, ok), fake = _dry_then_go(
        tmp_path, monkeypatch, TARGET, case.get("go", TARGET),
        dry_env={"ARM_BRIDGE_URL": "http://robot-a:8773"},
        go_env=case.get("go_env"), go_bridge=case.get("go_bridge"),
    )  # fmt: skip
    assert not ok and why in out and not _moved(fake)


def test_a_changed_table_evidence_needs_a_new_dry_run(tmp_path, monkeypatch):
    main = _main_module()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("SO101_Z_TABLE", "0")
    table = _table_file(tmp_path / "table.json")
    monkeypatch.setenv("SO101_TABLE", str(table))
    _no_settle(monkeypatch)
    assert main.run("point_at", TARGET, bridge=FakeBridge())[1]
    data = json.loads(table.read_text())
    table.write_text(json.dumps(data | {"note": "measured again"}))
    fake = FakeBridge()
    out, ok = main.run("point_at", TARGET | {"go": True}, bridge=fake)
    assert not ok and "table_sha256" in out and not _moved(fake)


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda pa, mp: mp.setattr(pa.mtp, "SPEED_DEG_S", 20.0), "(legs)"),  # faster legs
        (lambda pa, mp: mp.setattr(pa.mtp, "GRIPPER_CLOSED", 50.0), "(legs)"),  # gripper target
        (lambda pa, mp: mp.setattr(pa.mtp, "CLEARANCE_M", 0.08), "(legs)"),  # travel height
    ],
)
def test_a_go_runs_only_the_plan_the_dry_run_checked(tmp_path, monkeypatch, change, why):
    """Between the dry run and the go the plan changes (speed, gripper, a joint goal): the
    rounded tip positions may look the same, the commands do not, so nothing moves."""
    (out, ok), fake = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET,
                                   between=lambda pa: change(pa, monkeypatch))  # fmt: skip
    assert not ok and why in out and not _moved(fake)


def test_the_go_sends_exactly_the_planned_legs(tmp_path, monkeypatch):
    (_, ok), fake = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET)
    main = _main_module()
    pa = main._point_at_module()
    from so101_route import Session

    plan = pa.plan_point_at(Session.connect(FakeBridge()), x=0.2, y=-0.03, z_table_m=0.0,
                            table=json.loads((tmp_path / "table.json").read_text()))  # fmt: skip
    sent = [(a["joints"], a["speed_deg_s"]) for v, a in fake.calls
            if v.endswith("move_to_joint_state")]  # fmt: skip
    assert ok and sent == [(leg.goal, leg.speed_deg_s) for leg in (*plan.legs, plan.back)]



def test_concurrent_gos_consume_one_dry_run_once(tmp_path, monkeypatch):
    import threading

    main = _main_module()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    for _ in range(20):
        main._point_at_module().write_dry_run({"time": 1.0, "setup": {}, "route": []})
        start = threading.Barrier(8)
        got = []

        def claim():
            start.wait()
            got.append(main._point_at_module().claim_dry_run())

        threads = [threading.Thread(target=claim) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert sum(r is not None for r in got) == 1
    assert sorted(p.name for p in tmp_path.iterdir()) == []  # no temporary files left


def test_a_failed_go_still_uses_up_the_dry_run(tmp_path, monkeypatch):
    (out, ok), _ = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET | {"dwell_s": 5})
    assert not ok
    main = _main_module()
    fake = FakeBridge()
    out, ok = main.run("point_at", TARGET | {"go": True}, bridge=fake)
    assert not ok and "no dry run" in out and not _moved(fake)


# ---------------------------------------------------------------- deployment


def test_two_venvs_on_one_base_python_re_execute(tmp_path):
    """venv python files are links to one base interpreter: resolved, they are the same
    file, but their packages differ, so the override must still re-execute."""
    base = Path(sys.executable).resolve()
    a, b = tmp_path / "a" / "python", tmp_path / "b" / "python"
    for p in (a, b):
        p.parent.mkdir()
        p.symlink_to(base)
    main = _main_module()
    assert main.needs_reexec(str(b), str(a), None)  # another venv: run under it
    assert not main.needs_reexec(str(a), str(a), None)  # already there
    assert not main.needs_reexec(str(b), str(a), str(b))  # already re-executed: no loop
    assert not main.needs_reexec(None, str(a), None)


def test_the_override_runs_under_the_given_interpreter_once(tmp_path):
    link = tmp_path / "venv" / "python"
    link.parent.mkdir()
    link.symlink_to(Path(sys.executable).resolve())
    r = _run("no_such_tool", SO101_SKILL_PYTHON=str(link))
    assert r["success"] is False and "unknown tool" in r["output"]  # ran, did not loop


def _copy_alone(tmp_path, skill):
    import shutil

    d = tmp_path / "deployed" / skill
    shutil.copytree(SKILL.parent / skill, d)
    return d / "main"


@pytest.mark.parametrize("skill", ["so-arm101", "so101"])
def test_a_skill_copied_on_its_own_says_where_the_locator_must_be(tmp_path, skill):
    main = _copy_alone(tmp_path, skill)
    env = {k: v for k, v in os.environ.items()
           if k not in ("SO101_LOCALIZATION_DIR", "SO101_SKILL_PYTHON")}  # fmt: skip
    env |= {"OBJECT_SOURCE": "camera", "SO101_OBJECT_CAMERA": str(tmp_path / "none.json")}
    p = subprocess.run([sys.executable, str(main), "get_object_position"], input="{}",
                       capture_output=True, text=True, env=env, timeout=60)  # fmt: skip
    r = json.loads(p.stdout)
    assert r["success"] is False and "SO101_LOCALIZATION_DIR" in r["output"]


def test_a_copied_skill_finds_the_locator_it_is_given(tmp_path):
    main = _copy_alone(tmp_path, "so-arm101")
    camera = _intrinsics_file(tmp_path / "camera_overhead.json")
    cal = tmp_path / "cal.json"
    assert _fit(_sweep_log(tmp_path, camera), camera, cal) == 0
    image = _scene(tmp_path, [(0.185, -0.025, RED)])
    cfg = tmp_path / "object_camera.json"
    cfg.write_text(json.dumps({"calibration": str(cal), "image": str(image), "color": "red"}))
    env = {k: v for k, v in os.environ.items() if k != "SO101_SKILL_PYTHON"}
    env |= {"SO101_OBJECT_CAMERA": str(cfg),
            "SO101_LOCALIZATION_DIR": str(SKILL.parent / "so101-localization" / "scripts")}
    p = subprocess.run([sys.executable, str(main), "get_object_position"], input="{}",
                       capture_output=True, text=True, env=env, timeout=120)  # fmt: skip
    assert json.loads(p.stdout)["success"] is True


def test_point_at_in_a_copied_skill_says_where_the_calibration_scripts_must_be(tmp_path):
    main = _copy_alone(tmp_path, "so-arm101")
    env = {k: v for k, v in os.environ.items()
           if k not in ("SO101_CALIBRATION_DIR", "SO101_SKILL_PYTHON")}  # fmt: skip
    env |= {"SO101_Z_TABLE": "0"}
    p = subprocess.run([sys.executable, str(main), "point_at"], input='{"x": 0.2, "y": 0}',
                       capture_output=True, text=True, env=env, timeout=60)  # fmt: skip
    r = json.loads(p.stdout)
    assert r["success"] is False and "SO101_CALIBRATION_DIR" in r["output"]


def test_a_default_given_explicitly_is_the_same_motion(tmp_path, monkeypatch):
    (out, ok), _ = _dry_then_go(tmp_path, monkeypatch, TARGET,
                                TARGET | {"dwell_s": 2.0, "object_height": 0.03})  # fmt: skip
    assert ok and "back at rest" in out


def _table(tmp_path):
    return json.loads(_table_file(tmp_path / "t.json").read_text())


def test_a_refused_return_to_rest_fails_the_dry_run_and_never_powers(tmp_path, monkeypatch):
    """The node will not plan the way back: found before power, not after five legs."""
    main = _main_module()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("SO101_Z_TABLE", "0")
    monkeypatch.setenv("SO101_TABLE", str(_table_file(tmp_path / "table.json")))
    _no_settle(monkeypatch)
    for go in (False, True):
        fake = FakeBridge(refuse_return=True)
        out, ok = main.run("point_at", TARGET | {"go": go}, bridge=fake)
        assert not ok and "will not plan the return to rest" in out, (go, out)
        assert not _moved(fake) and not fake.torque


def test_the_first_leg_is_planned_by_the_node_before_power(tmp_path, monkeypatch):
    main = _main_module()
    pa = main._point_at_module()
    from so101_route import RouteAbort, Session

    fake = FakeBridge()
    real = fake.do_plan_joint_state

    def refuse_first(**kw):
        return {"ok": False, "code": "LIMIT_VIOLATION", "msg": "first leg", "data": {}}

    fake.do_plan_joint_state = refuse_first
    s = Session.connect(fake)
    with pytest.raises(RouteAbort, match="refused before power: the node will not plan clear"):
        pa.plan_point_at(s, x=0.2, y=-0.03, z_table_m=0.0,
                         table=_table(tmp_path))
    fake.do_plan_joint_state = real
    assert not _moved(fake) and not fake.torque


@pytest.mark.parametrize("blocker", ["ESTOPPED", "CONTROLLER_BUSY"])
def test_a_blocker_other_than_torque_off_refuses_before_power(tmp_path, blocker):
    main = _main_module()
    pa = main._point_at_module()
    from so101_route import RouteAbort, Session

    fake = FakeBridge()
    fake.do_plan_named = lambda **kw: fake.ok({"blockers": ["NOT_ENABLED", blocker]})
    with pytest.raises(RouteAbort, match=blocker):
        pa.plan_point_at(Session.connect(fake), x=0.2, y=-0.03, z_table_m=0.0,
                         table=_table(tmp_path))


def test_the_way_back_is_part_of_the_route_check(tmp_path, monkeypatch):
    """A rest pose whose return leg dips below the TCP floor is refused before power."""
    main = _main_module()
    pa = main._point_at_module()
    from so101_route import RouteAbort, Session

    s = Session.connect(FakeBridge())
    checked = []
    real = s.check

    def spy(start, legs):
        checked.append([leg.label for leg in legs])
        return real(start, legs)

    monkeypatch.setattr(s, "check", spy)
    pa.plan_point_at(s, x=0.2, y=-0.03, z_table_m=0.0,
                     table=json.loads(_table_file(tmp_path / "t.json").read_text()))  # fmt: skip
    assert checked and checked[-1][-1] == "return_to_rest"
    monkeypatch.setattr(s, "check", lambda start, legs: ["return_to_rest: below the floor"])
    with pytest.raises(RouteAbort, match="return_to_rest"):
        pa.plan_point_at(s, x=0.2, y=-0.03, z_table_m=0.0,
                         table=_table(tmp_path))


def test_a_start_that_moved_since_the_dry_run_is_refused(tmp_path, monkeypatch):
    go_bridge = FakeBridge()
    go_bridge.joints = dict(REST) | {"shoulder_pan": REST["shoulder_pan"] + 2.0}  # still "at rest"
    (out, ok), fake = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET, go_bridge=go_bridge)
    assert not ok and "not where it was at the dry run" in out and not _moved(fake)


def test_jitter_at_rest_does_not_refuse_the_go(tmp_path, monkeypatch):
    go_bridge = FakeBridge()
    go_bridge.joints = dict(REST) | {"shoulder_pan": REST["shoulder_pan"] + 0.3}
    (out, ok), _ = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET, go_bridge=go_bridge)
    assert ok and "back at rest" in out


def _drifting_bridge(after_reads=1, by=10.02):
    """A node whose arm turns ``by`` degrees at the shoulder right after the state was read
    ``after_reads`` times (a bump between the read and the first plan)."""
    fake = FakeBridge()
    real, reads = fake.do_get_joint_state, [0]

    def read(**kw):
        r = real(**kw)
        reads[0] += 1
        if reads[0] == after_reads:
            fake.joints = fake.joints | {"shoulder_pan": fake.joints["shoulder_pan"] + by}
        return r

    fake.do_get_joint_state = read
    return fake


@pytest.mark.parametrize("go", [False, True])
def test_a_start_that_changes_before_the_first_plan_never_powers(tmp_path, monkeypatch, go):
    """The node's own plan of the first leg reports the joints it reads: 10 deg away from
    the start this plan was made from, so it stops before any power."""
    main = _main_module()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("SO101_Z_TABLE", "0")
    monkeypatch.setenv("SO101_TABLE", str(_table_file(tmp_path / "table.json")))
    _no_settle(monkeypatch)
    if go:
        assert main.run("point_at", TARGET, bridge=FakeBridge())[1]
    fake = _drifting_bridge()
    out, ok = main.run("point_at", TARGET | {"go": go}, bridge=fake)
    assert not ok and "from another start" in out and "shoulder_pan" in out
    assert not _moved(fake) and not fake.torque


def test_a_node_that_reports_no_start_is_refused(tmp_path):
    main = _main_module()
    pa = main._point_at_module()
    from so101_route import RouteAbort, Session

    fake = FakeBridge()
    fake.do_plan_joint_state = lambda **kw: fake.ok({"blockers": ["NOT_ENABLED"]})
    with pytest.raises(RouteAbort, match="no start reported"):
        pa.plan_point_at(Session.connect(fake), x=0.2, y=-0.03, z_table_m=0.0,
                         table=_table(tmp_path))  # fmt: skip


def test_the_return_is_bound_by_the_dry_run(tmp_path, monkeypatch):
    """The authorization holds the return's target and speed: a record with another
    return speed does not authorize this plan."""
    def other_return(pa):
        path = pa.dry_run_file()
        rec = json.loads(path.read_text())
        rec["plan"]["return"]["speed_deg_s"] = 40.0
        path.write_text(json.dumps(rec))

    (out, ok), fake = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET, between=other_return)
    assert not ok and "(return)" in out and not _moved(fake)


def test_a_changed_node_speed_limit_needs_a_new_dry_run(tmp_path, monkeypatch):
    go_bridge = FakeBridge()
    caps = go_bridge.do_robot_get_capabilities

    def faster():
        r = caps()
        r["data"]["limits"] = r["data"]["limits"] | {"max_speed_deg_s": 60.0}
        return r

    go_bridge.do_robot_get_capabilities = faster
    (out, ok), fake = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET, go_bridge=go_bridge)
    assert not ok and "another robot" in out and not _moved(fake)


def test_the_return_runs_as_a_planned_leg_before_torque_off(tmp_path, monkeypatch):
    (_, ok), fake = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET)
    verbs = [v.split(".")[-1] for v, _ in fake.calls]
    tail = verbs[verbs.index("enable_torque"):]
    last_move = len(tail) - 1 - tail[::-1].index("move_to_joint_state")
    assert ok and tail[last_move - 1] == "plan_joint_state"  # the return, planned first
    assert tail[-2:] == ["disable_torque", "release_control"]  # the lease outlasts the arm's


def test_a_pose_that_changes_before_power_moves_nothing(tmp_path, monkeypatch):
    """The arm turns 10 deg after the first leg was planned, before the torque comes on:
    the node's enable reply holds the new pose, so no leg is sent and the arm is held."""
    go_bridge = FakeBridge()

    def bumped():
        pan = go_bridge.joints["shoulder_pan"] + 10.02
        go_bridge.joints = go_bridge.joints | {"shoulder_pan": pan}

    go_bridge.on_enable = bumped
    (out, ok), fake = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET, go_bridge=go_bridge)
    verbs = [v.split(".")[-1] for v, _ in fake.calls]
    assert not ok and "powered at another pose" in out and "shoulder_pan" in out
    assert "move_to_joint_state" not in verbs and "stop" in verbs and fake.torque  # held


def test_an_enable_reply_without_the_held_pose_moves_nothing(tmp_path, monkeypatch):
    go_bridge = FakeBridge()
    real = go_bridge.do_enable_torque

    def no_pose(**kw):
        real(**kw)
        return go_bridge.ok({})

    go_bridge.do_enable_torque = no_pose
    (out, ok), fake = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET, go_bridge=go_bridge)
    assert not ok and "powered at another pose" in out and "no reading" in out
    assert "move_to_joint_state" not in [v.split(".")[-1] for v, _ in fake.calls]


def test_the_go_moves_only_the_approved_legs(tmp_path, monkeypatch):
    """Six legs approved (five out, one back): six moves, no extra named move to rest."""
    (_, ok), fake = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET)
    verbs = [v.split(".")[-1] for v, _ in fake.calls]
    assert ok and verbs.count("move_to_joint_state") == 6 and "move_to_named" not in verbs
    assert verbs[-2:] == ["disable_torque", "release_control"] and not fake.torque


def test_torque_stays_on_unless_the_return_reached_rest():
    from so101_route import RouteAbort, Session

    fake = FakeBridge()
    s = Session.connect(fake)
    fake.torque, fake.joints = True, dict(REST) | {"shoulder_lift": REST["shoulder_lift"] + 8.0}
    with pytest.raises(RouteAbort, match="not at rest after the return"):
        s.torque_off_at_rest()
    assert fake.torque and "disable_torque" not in [v.split(".")[-1] for v, _ in fake.calls]


class _Client:
    """One caller's connection to a shared node (FakeBridge): its own record of calls."""

    def __init__(self, node):
        self.node, self.calls = node, []

    def call(self, verb, **args):
        self.calls.append((verb, dict(args)))
        return self.node.call(verb, **args)


def test_two_approved_gos_cannot_interleave_on_one_arm(tmp_path, monkeypatch):
    """Two clients (their own TMPDIR) of one node each pass a dry run; while the first go
    is moving, the node refuses the second its lease, so it never touches the arm, and the
    first completes."""
    import threading

    main = _main_module()
    pa = main._point_at_module()
    monkeypatch.setenv("SO101_Z_TABLE", "0")
    monkeypatch.setenv("SO101_TABLE", str(_table_file(tmp_path / "table.json")))
    _no_settle(monkeypatch)
    monkeypatch.setattr(pa, "settle", lambda s: None)
    _fake_clock(monkeypatch, pa)
    node = FakeBridge()
    a_dir, b_dir = tmp_path / "a", tmp_path / "b"
    a_dir.mkdir()
    b_dir.mkdir()
    for d in (a_dir, b_dir):
        monkeypatch.setenv("TMPDIR", str(d))
        assert main.run("point_at", TARGET, bridge=_Client(node))[1]

    moving, release = threading.Event(), threading.Event()
    real_move = node.do_move_to_joint_state

    def slow_move(**kw):
        moving.set()
        release.wait(10)
        return real_move(**kw)

    node.do_move_to_joint_state = slow_move
    monkeypatch.setenv("TMPDIR", str(a_dir))
    a, b = _Client(node), _Client(node)
    result = {}
    t = threading.Thread(target=lambda: result.update(
        a=main.run("point_at", TARGET | {"go": True}, bridge=a)))  # fmt: skip
    t.start()
    assert moving.wait(10)
    monkeypatch.setenv("TMPDIR", str(b_dir))
    out, ok = main.run("point_at", TARGET | {"go": True}, bridge=b)
    release.set()
    t.join(10)
    assert not ok and "is not free: CONTROLLER_BUSY" in out and "nothing was done" in out
    assert [v for v, _ in b.calls] == ["robot.get_capabilities", "robot.acquire_control"]
    assert result["a"][1] and "back at rest" in result["a"][0]
    assert node.lease_id is None  # released at the end of the first go


def test_a_go_carries_its_lease_on_every_arm_command(tmp_path, monkeypatch):
    (_, ok), fake = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET)
    assert ok
    acquire = [a for v, a in fake.calls if v == "robot.acquire_control"]
    assert acquire[0] == {"arm": "arm", "holder": "point_at", "ttl_s": 30.0}
    # then renewals of that lease only (here, with instant reads: before the return)
    assert acquire[1:] == [{"lease_id": "lease-1", "ttl_s": 30.0}]
    verbs = [v for v, _ in fake.calls]
    first, last = verbs.index("robot.acquire_control"), len(verbs) - 1
    assert verbs[last] == "robot.release_control"
    held = fake.tokens[first + 1:last]
    covered = [(v, t) for v, t in held if "plan" in v or "move" in v or "torque" in v]
    assert covered and all(t == "lease-1" for _, t in covered)
    # the go's own plans come after the acquire: nothing of the go runs unleased
    assert all("plan" not in v and "torque" not in v for v in verbs[:first])
    assert fake.calls[last][1] == {"lease_id": "lease-1"} and fake.lease_id is None


def test_a_dry_run_takes_no_lease(tmp_path, monkeypatch):
    (_, ok), fake = _call_point_at(tmp_path, monkeypatch, TARGET)
    assert ok and "robot.acquire_control" not in [v for v, _ in fake.calls]


def test_a_dry_run_on_an_arm_leased_by_another_is_refused(tmp_path, monkeypatch):
    fake = FakeBridge()
    fake.lease_id = "someone-else"
    (out, ok), _ = _call_point_at(tmp_path, monkeypatch, TARGET, fake=fake)
    assert not ok and "CONTROLLER_BUSY" in out and not _moved(fake)


def test_a_go_on_a_node_without_leases_is_refused(tmp_path, monkeypatch):
    old = FakeBridge(lease=False)
    (out, ok), _ = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET,
                                dry_bridge=FakeBridge(lease=False), go_bridge=old)
    assert not ok and "grants no motion lease" in out and "Nothing was done" in out
    assert [v for v, _ in old.calls] == ["robot.get_capabilities"]


@pytest.mark.parametrize("case", ["failed leg", "no dry run"])
def test_a_go_that_fails_still_releases_its_lease(tmp_path, monkeypatch, case):
    if case == "failed leg":
        fake = FakeBridge(fail_leg=2)
        (out, ok), _ = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET, go_bridge=fake)
        assert "stopped, arm holding" in out
    else:
        fake = FakeBridge()
        (out, ok), _ = _call_point_at(tmp_path, monkeypatch, TARGET | {"go": True},
                                      dry_run_first=False, fake=fake)
        assert "dry run" in out and not _moved(fake)
    assert not ok
    assert [v for v, _ in fake.calls][-1] == "robot.release_control" and fake.lease_id is None


def test_the_table_file_is_read_once(tmp_path, monkeypatch):
    """The content checked and the hash recorded come from one read of the file."""
    from pathlib import Path as P

    main = _main_module()
    table = _table_file(tmp_path / "table.json")
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setenv("SO101_Z_TABLE", "0")
    monkeypatch.setenv("SO101_TABLE", str(table))
    reads = []
    for name in ("read_bytes", "read_text"):
        real = getattr(P, name)

        def spy(self, *a, _real=real, **k):
            if self == table:
                reads.append(self)
            return _real(self, *a, **k)

        monkeypatch.setattr(P, name, spy)
    assert main.run("point_at", TARGET, bridge=FakeBridge())[1]
    assert len(reads) == 1


# ---------------------------------------------------------------- the robot behind the bridge


def test_a_dry_run_on_another_robot_at_the_same_address_does_not_count(tmp_path, monkeypatch):
    """Two nodes, same bridge address and setup, different robot_id: A's dry run does not
    authorize a go on B (it did: 6 moves)."""
    a, b = FakeBridge(robot_id="so101-a"), FakeBridge(robot_id="so101-b")
    (out, ok), fake = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET, dry_bridge=a,
                                   go_bridge=b)  # fmt: skip
    assert not ok and "another robot" in out and not _moved(fake)
    (out, ok), fake = _dry_then_go(tmp_path, monkeypatch, TARGET, TARGET,
                                   dry_bridge=FakeBridge(robot_id="so101-b"),
                                   go_bridge=FakeBridge(robot_id="so101-b"))  # fmt: skip
    assert ok, out


@pytest.mark.parametrize("robot_id", [None, ""])
def test_a_node_that_names_no_robot_is_refused(tmp_path, monkeypatch, robot_id):
    fake = FakeBridge(robot_id=robot_id)
    (out, ok), _ = _call_point_at(tmp_path, monkeypatch, TARGET, fake=fake)
    assert not ok and "robot_id" in out and not _moved(fake)
