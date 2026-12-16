"""pick_at / place_at: pick an object from the table and put it down elsewhere.

The waypoints come from the node package's planner (so_arm101_node.pick). These tests need
it importable: SO101_NODE_SRC pointing at a so-arm101-dora-node checkout (CI clones one at a
pinned commit), or the package installed. Without it they skip; with SO101_NODE_SRC set to
something that does not import, they fail.

A fake node holds an object on the table: closing the gripper with the TCP at it stops the
jaws on the object (the node reports gripper_blocked), the object then goes where the TCP
goes, and opening the gripper leaves it there.
"""

from __future__ import annotations

import json
import math
import os

import pytest

from test_so101_calibration_motion import REST, FakeBridge, _no_settle, _table_file

np = pytest.importorskip("numpy")

import pick_place as pp  # noqa: E402  (scripts dir is on sys.path via the motion tests)
import point_at as pa  # noqa: E402
import so101_kinematics as kin  # noqa: E402
from so101_route import NS, RouteAbort  # noqa: E402

try:
    pp.import_pick()
except RouteAbort:
    if os.environ.get(pp.NODE_SRC_ENV):
        raise  # pointed at a checkout that does not import: a broken setup, not a skip
    pytest.skip("so_arm101_node.pick not importable (set SO101_NODE_SRC)", allow_module_level=True)

OBJECT = (0.21, -0.10)
PLACE = (0.18, 0.08)
HELD_PCT = 18.9  # the jaws stop here on the object (pinched by hand on the real arm)
OVERLOAD_PAST_PCT = 10.0  # a goal this far past the object trips the gripper's overload
HALF = pp.OBJECT_WIDTH_M / 2
OPEN_SPAN_M = 0.06  # how far the open moving jaw is from the fixed one


def _opening(joints):
    """The direction the moving jaw opens: the TCP -y axis."""
    from so_arm101_node.kinematics import tcp_transform

    t = tcp_transform(joints)
    return -t[0][1], -t[1][1], -t[2][1]


class ObjectBridge(FakeBridge):
    """A node with one object on the table (3 cm tall, as far as the jaws are concerned;
    ``width`` across the jaws, 3 cm by default)."""

    def __init__(self, at=OBJECT, slips_at=None, sag=None, grasp_below=0.03, freeze_after=None,
                 width=pp.OBJECT_WIDTH_M, **kw):  # fmt: skip
        super().__init__(**kw)
        self.half = width / 2  # the object across the jaws
        # where the jaws stop on it: 18.9 % on 3 cm, about 0.81 % more per mm (as measured)
        self.held_pct = HELD_PCT + pp.GRIP_PCT_PER_M * (width - pp.OBJECT_WIDTH_M)
        self.freeze_after = freeze_after  # after this many moves the body stops moving
        self.body_moves = 0
        self.pushed = False
        self.sag = dict(sag or {})  # every move stops this far (deg) from its body goal
        self.grasp_below = grasp_below  # the jaws close on the object only below this
        self.object = list(at) if at is not None else None
        self.held = False
        self.slips_at = slips_at  # the n-th move after the grasp drops the object
        self.moves_held = 0

    def _jaws_across(self, joints):
        """Whether the jaws open across the approach (one each side of the object), not one
        above the other: the moving jaw opens along the TCP -y axis (as on the real arm),
        and that is level and square to the approach."""
        yaw = math.atan2(self.object[1], self.object[0])
        across = (-math.sin(yaw), math.cos(yaw), 0.0)
        return abs(sum(a * b for a, b in zip(_opening(joints), across))) > 0.9

    def _x_axis(self, joints):
        """Where the moving jaw opens from the fixed one (the TCP), level."""
        ox, oy, _ = _opening(joints)
        h = math.hypot(ox, oy) or 1.0
        return ox / h, oy / h

    def _offsets(self, joints):
        """(along the approach, toward the moving jaw, up): the object's middle from the TCP."""
        tip = kin.tip_xyz(joints)
        yaw = math.atan2(self.object[1], self.object[0])
        dx, dy = self.object[0] - tip[0], self.object[1] - tip[1]
        along = dx * math.cos(yaw) + dy * math.sin(yaw)
        xx, xy = self._x_axis(joints)
        return along, dx * xx + dy * xy, tip[2]

    def _near(self, joints, along_tol, across_tol):
        along, across, z = self._offsets(joints)
        return abs(across) < across_tol and abs(along) < along_tol and z < 0.03

    def _fixed_jaw_on_top(self, joints):
        """The open jaws come down with the fixed jaw (the TCP) over the object."""
        along, across, z = self._offsets(joints)
        return abs(across) < self.half and abs(along) < 0.03 and z < 0.03

    def _at_object(self, joints):
        if self.object is None:
            return False
        if not self._jaws_across(joints):
            return False
        # between the open jaws: the fixed jaw beside it, the moving jaw past its far side
        along, across, z = self._offsets(joints)
        return (self.half - 0.002 <= across <= OPEN_SPAN_M - self.half and abs(along) < 0.015
                and z < self.grasp_below)  # fmt: skip

    def _held_at(self, joints):
        """Held against the fixed jaw: its middle half its width toward the moving jaw."""
        tip = kin.tip_xyz(joints)
        xx, xy = self._x_axis(joints)
        return [tip[0] + self.half * xx, tip[1] + self.half * xy]

    def do_move_to_joint_state(self, arm="arm", joints=None, speed_deg_s=None):
        want = (joints or {}).get("gripper", self.joints["gripper"])
        before = dict(self.joints)
        reply = super().do_move_to_joint_state(arm, joints, speed_deg_s)
        if not reply.get("ok"):
            return reply
        for j, off in self.sag.items():  # gravity: the servos settle short of the goal
            self.joints[j] += off
        self.body_moves += 1
        if self.freeze_after is not None and self.body_moves > self.freeze_after:
            self.joints = before | {"gripper": self.joints["gripper"]}  # blocked: it stays
        if (not self.held and self.object is not None and want >= self.held_pct
                and ((self._near(self.joints, 0.03, 0.02) and not self._jaws_across(self.joints))
                     or (self._jaws_across(self.joints)
                         and self._fixed_jaw_on_top(self.joints)))):
            # a jaw comes down on top of the object and shoves it on along the approach
            yaw = math.atan2(self.object[1], self.object[0])
            self.object = [self.object[0] + 0.01 * math.cos(yaw),
                           self.object[1] + 0.01 * math.sin(yaw)]
            self.pushed = True
        if self.held:
            self.moves_held += 1
            if self.slips_at is not None and self.moves_held >= self.slips_at:
                self.held, self.object = False, None  # dropped
        if not self.held and want < self.held_pct and self._at_object(self.joints):
            self.held = True
        if self.held and want >= self.held_pct:  # opened: the object stays where it is
            self.held = False
            self.object = self._held_at(self.joints)
        if self.held:
            self.joints["gripper"] = self.held_pct
            self.object = self._held_at(self.joints)
        blocked = self.held and want < self.held_pct
        if blocked and self.held_pct - want > OVERLOAD_PAST_PCT:  # as on the real arm at 0 %
            return {"ok": False, "code": "HARDWARE_ERROR", "msg": "servo 6 reported overload",
                    "data": {}}  # fmt: skip
        reply["data"] = {"joints": dict(self.joints), "gripper_blocked": blocked}
        return reply


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    _no_settle(monkeypatch)
    monkeypatch.setattr(pa, "settle", lambda s: None)
    table = _table_file(tmp_path / "table.json")
    return {"z_table": 0.0, "table_path": table}


def pick(node, env, go=False, at=OBJECT, **extra):
    args = {"x": at[0], "y": at[1], "go": go} | extra
    return pp.run_pick_tool(args, node, "http://fake", z_table=env["z_table"],
                            table_path=env["table_path"])  # fmt: skip


def place(node, go=False, at=PLACE, **extra):
    return pp.run_place_tool({"x": at[0], "y": at[1], "go": go} | extra, node, "http://fake")


def _moved(node):
    return [v for v, _ in node.calls if "move" in v or "torque" in v]


def _close_pose(node):
    """The joints of the first move that closes the gripper."""
    return next(a["joints"] for v, a in node.calls if v == f"{NS}.move_to_joint_state"
                and a["joints"].get("gripper") == pp.CLOSE_PCT)  # fmt: skip


def _picked(env):
    node = ObjectBridge()
    assert pick(ObjectBridge(), env)[1]
    out, ok = pick(node, env, go=True)
    assert ok, out
    return node


# ---------------------------------------------------------------- pick_at


def test_a_pick_dry_run_moves_nothing_and_shows_the_route(env):
    node = ObjectBridge()
    out, ok = pick(node, env)
    assert ok and out.startswith("DRY RUN (nothing moved)")
    for stage in ("pregrasp", "advance", "close", "lift", "retract"):
        assert f"{stage}_1" in out
    assert not _moved(node)
    assert pa.dry_run_file("pick_at").exists() and not pa.dry_run_file("point_at").exists()


def test_a_pick_go_needs_its_dry_run(env):
    node = ObjectBridge()
    out, ok = pick(node, env, go=True)
    assert not ok and "no dry run" in out and not _moved(node)
    assert pick(ObjectBridge(), env)[1]
    assert not pick(ObjectBridge(), env, go=True, at=(0.24, 0.05))[1]  # another target
    assert not pick(ObjectBridge(), env, go=True)[1]  # that dry run was used up


def test_a_pick_grips_the_object_and_holds_it_powered(env):
    node = _picked(env)
    assert node.held and node.torque and node.joints["gripper"] == HELD_PCT
    tip = kin.tip_xyz(node.joints)
    assert tip[2] > 0.03  # lifted clear
    holding = json.loads(pp.holding_file().read_text())
    assert holding["grasp"][:2] == pytest.approx(list(OBJECT))
    assert holding["grasp"][2] == pytest.approx(0.008)  # low in the object
    assert holding["carry"]["gripper"] == HELD_PCT
    assert holding["robot"]["robot_id"] == "so101-test"
    verbs = [v for v, _ in node.calls]
    assert verbs.index("robot.acquire_control") < verbs.index(f"{NS}.enable_torque")
    assert verbs[-1] == "robot.release_control" and node.lease_id is None
    assert all(t == "lease-1" for v, t in node.tokens if "move" in v or "torque" in v)
    assert f"{NS}.disable_torque" not in verbs  # it stays powered, holding


def test_every_pick_leg_is_planned_by_the_node_before_it_moves(env):
    node = _picked(env)
    verbs = [v.removeprefix(f"{NS}.") for v, _ in node.calls]
    moves = [i for i, v in enumerate(verbs) if v == "move_to_joint_state"]
    assert moves and all(verbs[i - 1] == "plan_joint_state" for i in moves)
    plans = [a for v, a in node.calls if v == f"{NS}.plan_joint_state"]
    sent = [a for v, a in node.calls if v == f"{NS}.move_to_joint_state"]
    assert all(p == m for p, m in zip(plans[-len(sent):], sent, strict=True))


def test_a_pick_that_closes_on_nothing_stops_and_holds(env):
    assert pick(ObjectBridge(at=None), env)[1]
    node = ObjectBridge(at=None)
    out, ok = pick(node, env, go=True)
    assert not ok and "close_1: the gripper closed on nothing" in out
    assert "stopped, arm holding" in out and node.torque
    verbs = [v.removeprefix(f"{NS}.") for v, _ in node.calls]
    assert "lift" not in " ".join(a.get("label", "") for _, a in node.calls)
    assert verbs[verbs.index("stop") + 1:].count("move_to_joint_state") == 0
    assert not pp.holding_file().exists()


def test_a_pick_that_drops_the_object_while_lifting_stops(env):
    assert pick(ObjectBridge(), env)[1]
    node = ObjectBridge(slips_at=1)
    out, ok = pick(node, env, go=True)
    assert not ok and "no longer between the jaws" in out
    assert not pp.holding_file().exists()


@pytest.mark.parametrize(("extra", "why"), [
    ({"object_height": 0.0}, "object_height"),
    ({"object_height": 0.08}, "object_height"),
    ({"object_height": float("nan")}, "object_height"),
])  # fmt: skip
def test_a_bad_object_height_is_refused(env, extra, why):
    node = ObjectBridge()
    out, ok = pick(node, env, **extra)
    assert not ok and why in out and not _moved(node)


@pytest.mark.parametrize("at", [(0.6, 0.0), (0.0, 0.0), (float("nan"), 0.1)])
def test_an_impossible_pick_is_refused_before_moving(env, at):
    node = ObjectBridge()
    out, ok = pick(node, env, at=at)
    assert not ok and out.startswith("ERROR") and not _moved(node)


def test_a_table_not_known_clear_refuses_the_pick(env, tmp_path):
    table = tmp_path / "contact.json"
    table.write_text(json.dumps({"status": "contact"}))
    out, ok = pick(ObjectBridge(), env | {"table_path": table})
    assert not ok and "Part B" in out


def test_a_pick_starts_only_at_rest_with_torque_off(env):
    node = ObjectBridge()
    node.joints["elbow_flex"] += 20.0
    out, ok = pick(node, env)
    assert not ok and "at rest" in out and not _moved(node)


def test_a_node_without_leases_refuses_the_go(env):
    assert pick(ObjectBridge(lease=False), env)[1]
    node = ObjectBridge(lease=False)
    out, ok = pick(node, env, go=True)
    assert not ok and "grants no motion lease" in out and not _moved(node)


def test_the_planner_must_be_importable(env, monkeypatch):
    def missing():
        raise RouteAbort("the node's pick planner (so_arm101_node.pick) is not importable; "
                         f"set {pp.NODE_SRC_ENV}")  # fmt: skip

    monkeypatch.setattr(pp, "import_pick", missing)
    out, ok = pick(ObjectBridge(), env)
    assert not ok and pp.NODE_SRC_ENV in out


# ---------------------------------------------------------------- place_at


def test_place_needs_something_held(env):
    out, ok = place(ObjectBridge())
    assert not ok and "nothing is held" in out


def test_a_place_puts_the_object_down_and_ends_at_rest(env):
    node = _picked(env)
    out, ok = place(node)
    assert ok and out.startswith("DRY RUN (nothing moved)") and node.held
    n = len(node.tokens)
    out, ok = place(node, go=True)
    assert ok, out
    assert not node.held and node.object == pytest.approx(list(PLACE), abs=0.003)
    body = [j for j in REST if j != "gripper"]
    assert not node.torque  # back at rest (the gripper left open), torque off
    assert {j: node.joints[j] for j in body} == pytest.approx({j: REST[j] for j in body}, abs=0.01)
    assert not pp.holding_file().exists()
    assert node.calls[-1][0] == "robot.release_control"
    leased = [t for v, t in node.tokens[n:] if "move" in v or "torque" in v]
    assert leased and all(t == "lease-2" for t in leased)


def test_a_place_go_needs_its_dry_run(env):
    node = _picked(env)
    out, ok = place(node, go=True)
    assert not ok and "no dry run" in out and node.held
    assert place(node)[1]
    assert not place(node, go=True, at=(0.24, 0.05))[1]  # another spot
    assert node.held and node.torque


def test_a_place_goes_only_from_where_pick_left_the_arm(env):
    node = _picked(env)
    node.joints["shoulder_pan"] += 5.0  # someone moved it
    out, ok = place(node)
    assert not ok and "not where pick_at left it" in out


def test_a_place_refuses_an_empty_gripper(env):
    node = _picked(env)
    node.joints["gripper"] = pp.CLOSE_PCT  # what a close on nothing reads now
    holding = json.loads(pp.holding_file().read_text())
    holding["carry"]["gripper"] = pp.CLOSE_PCT
    pp.holding_file().write_text(json.dumps(holding))
    out, ok = place(node)
    assert not ok and "closed on nothing" in out


def test_a_place_on_another_robot_is_refused(env):
    _picked(env)
    other = ObjectBridge(robot_id="so101-other")
    out, ok = place(other)
    assert not ok and "another robot" in out and not _moved(other)


def test_a_stale_pick_is_not_placed(env, monkeypatch):
    node = _picked(env)
    later = pp.time.time() + pp.HOLDING_VALID_S + 1
    monkeypatch.setattr(pp.time, "time", lambda: later)
    out, ok = place(node)
    assert not ok and "older than" in out


def test_a_place_that_loses_the_object_on_the_way_stops(env):
    node = _picked(env)
    assert place(node)[1]
    node.slips_at = node.moves_held + 1
    out, ok = place(node, go=True)
    assert not ok and "no longer between the jaws" in out and node.torque
    assert pp.holding_file().exists()  # nothing was placed


# ---------------------------------------------------------------- the command line


def test_the_command_line_is_the_tools(env, capsys):
    node = ObjectBridge()
    argv = ["pick_at", "--x", str(OBJECT[0]), "--y", str(OBJECT[1]), "--table",
            str(env["table_path"])]  # fmt: skip
    assert pp.main([*argv, "--go"], bridge=node) == 1  # no dry run yet
    assert "no dry run" in capsys.readouterr().out and not _moved(node)
    assert pp.main(argv, bridge=ObjectBridge()) == 0
    assert pp.main([*argv, "--go"], bridge=node) == 0 and node.held
    place_argv = ["place_at", "--x", str(PLACE[0]), "--y", str(PLACE[1])]
    assert pp.main(place_argv, bridge=node) == 0
    assert pp.main([*place_argv, "--go"], bridge=node) == 0 and not node.torque


def test_a_pose_that_changes_before_power_moves_nothing(env):
    """The arm is turned after the dry run's plan was re-made and before the torque comes on:
    the pose the node holds is not the plan's start, so no leg is sent."""
    assert pick(ObjectBridge(), env)[1]
    node = ObjectBridge()
    node.on_enable = lambda: node.joints.update(shoulder_pan=node.joints["shoulder_pan"] + 8)
    out, ok = pick(node, env, go=True)
    assert not ok and "another pose than this plan's start" in out
    assert f"{NS}.move_to_joint_state" not in [v for v, _ in node.calls]


def test_the_whole_route_is_checked_against_the_nodes_floor_before_power(env, monkeypatch):
    """A route below the node's TCP floor is refused by the route check before anything is
    powered, not by the node halfway down. (The planner grips no lower than the floor it is
    told; here it is not told, so its 8 mm grasp is under the node's 20 mm floor.)"""
    real = pa.robot_record

    def without_floor(s, bridge_id):
        rec = real(s, bridge_id)
        limits = {k: v for k, v in rec["limits"].items() if k != "tcp_floor_m"}
        return rec | {"limits": limits}

    monkeypatch.setattr(pa, "robot_record", without_floor)
    node = ObjectBridge(floor=0.02)
    out, ok = pick(node, env)
    assert not ok and "route refused before moving" in out and not _moved(node)


# ---------------------------------------------------------------- the so-arm101 skill's tools


def _main(env, monkeypatch):
    from test_so_arm101_skill import _main_module

    monkeypatch.setenv("SO101_Z_TABLE", "0")
    monkeypatch.setenv("SO101_TABLE", str(env["table_path"]))
    return _main_module()


def test_the_manifest_lists_pick_at_and_place_at():
    from test_so_arm101_skill import SKILL

    tools = {t["name"]: t for t in json.loads((SKILL / "manifest.json").read_text())["tools"]}
    for name in ("pick_at", "place_at"):
        assert tools[name]["safety_tier"] == "safe_motion"
        assert set(tools[name]["input_schema"]["required"]) == {"x", "y"}
        assert "go" in tools[name]["input_schema"]["properties"]


def test_the_skill_picks_and_places_through_its_main(env, monkeypatch):
    main = _main(env, monkeypatch)
    target = {"x": OBJECT[0], "y": OBJECT[1]}
    assert main.run("pick_at", target, bridge=ObjectBridge())[1]
    node = ObjectBridge()
    out, ok = main.run("pick_at", target | {"go": True}, bridge=node)
    assert ok and "holding it" in out and node.held
    spot = {"x": PLACE[0], "y": PLACE[1]}
    assert main.run("place_at", spot, bridge=node)[1]
    out, ok = main.run("place_at", spot | {"go": True}, bridge=node)
    assert ok and "back at rest, torque off" in out and not node.torque


def test_pick_at_needs_the_table_height(env, monkeypatch):
    main = _main(env, monkeypatch)
    monkeypatch.delenv("SO101_Z_TABLE")
    out, ok = main.run("pick_at", {"x": OBJECT[0], "y": OBJECT[1]}, bridge=ObjectBridge())
    assert not ok and "SO101_Z_TABLE" in out


@pytest.mark.parametrize("tool", ["pick_at", "place_at"])
def test_a_copied_skill_says_where_the_calibration_scripts_must_be(tmp_path, tool):
    import subprocess
    import sys

    from test_so_arm101_skill import _copy_alone

    main = _copy_alone(tmp_path, "so-arm101")
    env = {k: v for k, v in os.environ.items()
           if k not in ("SO101_CALIBRATION_DIR", "SO101_SKILL_PYTHON")}  # fmt: skip
    env |= {"SO101_Z_TABLE": "0"}
    p = subprocess.run([sys.executable, str(main), tool], input='{"x": 0.2, "y": 0}',
                       capture_output=True, text=True, env=env, timeout=60)  # fmt: skip
    r = json.loads(p.stdout)
    assert r["success"] is False and "SO101_CALIBRATION_DIR" in r["output"]



# ---------------------------------------------------------------- grasping low, then checking

SAG = {"shoulder_lift": -2.0, "elbow_flex": -2.0}  # about 8 mm high at the grasp, as on the arm


def test_the_fake_sag_leaves_the_tip_high_at_the_grasp(env):
    """The test's premise: this sag, within the node's 2 deg settle tolerance, leaves the tip
    well above the grasp (the real arm stopped 8 mm high and closed above the object)."""
    goal = {"shoulder_pan": 28.0, "shoulder_lift": -26.0, "elbow_flex": 60.0, "wrist_flex": 22.0,
            "wrist_roll": -2.2}  # fmt: skip
    sagged = goal | {j: goal[j] + v for j, v in SAG.items()}
    assert kin.tip_xyz(sagged)[2] - kin.tip_xyz(goal)[2] > 0.005


def test_the_grasp_aims_low_in_the_object(env):
    """8 mm above the table (the floor's 5 mm plus 3), not the object's mid-height: a tip
    that settles 8 mm high still closes on the lower half of a 3 cm object."""
    assert pick(ObjectBridge(), env)[1]
    node = ObjectBridge()
    assert pick(node, env, go=True)[1]
    holding = json.loads(pp.holding_file().read_text())
    assert holding["grasp"][2] == pytest.approx(0.008)


def test_a_grasp_that_settles_high_still_grips_low_in_the_object(env):
    """The real arm's sag: the tip stops about 8 mm above the planned 8 mm, below 70 % of
    the object, and the jaws close on it. No extra move is sent."""
    out, ok = pick(ObjectBridge(sag=SAG, grasp_below=0.021), env)
    assert ok
    legs = out.split("Route: ")[1].split("; ")
    node = ObjectBridge(sag=SAG, grasp_below=0.021)
    out, ok = pick(node, env, go=True)
    assert ok, out
    assert node.held
    moves = [a for v, a in node.calls if v == f"{NS}.move_to_joint_state"]
    assert len(moves) == len(legs)  # one move per planned leg, nothing added


@pytest.mark.parametrize(("sag", "why"), [
    ({"shoulder_lift": -6.0, "elbow_flex": -6.0}, "above"),  # far too high
    ({"shoulder_pan": 3.0}, "across the jaws"),  # 12 mm to the side at 23 cm
    ({"shoulder_lift": -2.0, "elbow_flex": -6.0}, "along the approach"),
    ({"elbow_flex": -4.0}, "above 21 mm"),  # ~22 mm: below the 3 cm top, above 70 % of it
])  # fmt: skip
def test_a_grasp_not_around_the_object_stops_before_the_close(env, sag, why):
    assert pick(ObjectBridge(sag=sag), env)[1]
    node = ObjectBridge(sag=sag)
    out, ok = pick(node, env, go=True)
    assert not ok and "not around the object" in out and why in out
    assert "stopped, arm holding" in out
    closes = [a for v, a in node.calls if v == f"{NS}.move_to_joint_state"
              and a["joints"].get("gripper") == pp.CLOSE_PCT]  # fmt: skip
    assert not closes and not node.held


def test_the_grasp_stays_above_the_nodes_floor(env):
    """With a 10 mm floor the grasp goes to 13 mm (floor + 3), not 8."""
    assert pick(ObjectBridge(floor=0.01), env)[1]
    node = ObjectBridge(floor=0.01)
    assert pick(node, env, go=True)[1]
    assert json.loads(pp.holding_file().read_text())["grasp"][2] == pytest.approx(0.013)


def test_a_place_that_settles_high_lets_go_a_little_higher(env):
    node = ObjectBridge(sag=SAG, grasp_below=0.021)
    assert pick(ObjectBridge(sag=SAG, grasp_below=0.021), env)[1]
    assert pick(node, env, go=True)[1]
    assert place(node)[1]
    out, ok = place(node, go=True)
    assert ok, out
    # no correction on the way down either: the same sag lands the object about 1 cm along
    # the approach from the spot (HANDOFF's grasp tolerance is +-1 cm to start with)
    assert math.dist(node.object, PLACE) < 0.012



# ---------------------------------------------------------------- which way the jaws open


def test_the_jaws_open_across_the_approach(env):
    """The moving jaw opens along the TCP -y axis (seen on the real arm at the pregrasp); the
    grasp turns the wrist so that axis is level and square to the approach, and the jaws
    straddle the object."""
    assert pick(ObjectBridge(), env)[1]
    node = ObjectBridge()
    out, ok = pick(node, env, go=True)
    assert ok, out
    assert not node.pushed
    close = _close_pose(node)
    yaw = math.atan2(OBJECT[1], OBJECT[0])
    across = (-math.sin(yaw), math.cos(yaw), 0.0)
    assert abs(sum(a * b for a, b in zip(_opening(close), across))) > 0.95


@pytest.mark.parametrize("at", [OBJECT, (0.21, 0.10), (0.24, 0.0)])
def test_the_wrist_turns_the_shorter_way(env, at):
    """Either sign of the jaw direction straddles the object; the plan takes the roll closer
    to the start's (here, at most a quarter turn)."""
    out, ok = pick(ObjectBridge(at=at), env, at=at)
    assert ok, out
    node = ObjectBridge(at=at)
    assert pick(node, env, go=True, at=at)[1]
    close = _close_pose(node)
    assert abs(close["wrist_roll"] - REST["wrist_roll"]) <= 90 + 1


def test_when_one_jaw_side_cannot_be_planned_the_other_is_used(env, monkeypatch):
    """The two jaw signs are separate plans: if the roll limits rule out one, the pick goes
    ahead with the other instead of being refused."""
    real = pp.import_pick()
    yaw = math.atan2(OBJECT[1], OBJECT[0])
    across = (-math.sin(yaw), math.cos(yaw), 0.0)
    refused = []

    def plan_pick(grasp, *args, **kwargs):
        x, z = grasp.jaw, grasp.approach  # the moving jaw opens along -y = x cross z
        opening = (x[1] * z[2] - x[2] * z[1], x[2] * z[0] - x[0] * z[2], x[0] * z[1] - x[1] * z[0])
        if sum(a * b for a, b in zip(opening, across)) > 0:
            refused.append(grasp.jaw)
            raise real.PlanError("wrist_roll past its limit")
        return real.plan_pick(grasp, *args, **kwargs)

    class OneSided:
        def __getattr__(self, name):
            return plan_pick if name == "plan_pick" else getattr(real, name)

    monkeypatch.setattr(pp, "import_pick", OneSided)
    out, ok = pick(ObjectBridge(), env)
    assert ok, out
    node = ObjectBridge()
    out, ok = pick(node, env, go=True)
    assert ok, out
    assert refused and not node.pushed
    assert sum(a * b for a, b in zip(_opening(_close_pose(node)), across)) < -0.95  # the other


# ---------------------------------------------------------------- reading jitter at the go


class Jitter(ObjectBridge):
    """Joint readings that move by an encoder tick or so between the dry run and the go."""

    shift: dict[str, float] | None = None

    def do_get_joint_state(self, *args, **kwargs):
        r = super().do_get_joint_state(*args, **kwargs)
        joints = r["data"]["arms"]["arm"]["joints"]
        for j, d in (self.shift or {}).items():
            joints[j] += d
        return r


TICK = 360 / 4096
JITTER = {"shoulder_pan": TICK, "wrist_flex": -TICK, "wrist_roll": 2 * TICK}


def test_reading_jitter_between_the_dry_run_and_the_pick_go_does_not_refuse_it(env):
    """On the real arm a go was refused as 'the plan made now differs from the dry run's
    (legs)': the inverse kinematics start from the joints read, and a reading a tick off
    moved every goal by a hair. Within the start tolerance the go plans from the dry run's
    start, so its legs are the dry run's."""
    assert pick(ObjectBridge(), env)[1]
    node = Jitter()
    node.shift = JITTER
    out, ok = pick(node, env, go=True)
    assert ok, out


def test_reading_jitter_between_the_dry_run_and_the_place_go_does_not_refuse_it(env):
    assert pick(ObjectBridge(), env)[1]
    node = Jitter()
    assert pick(node, env, go=True)[1]
    assert place(node)[1]
    node.shift = JITTER
    out, ok = place(node, go=True)
    assert ok, out


def test_a_start_past_the_tolerance_still_refuses_the_go(env):
    assert pick(ObjectBridge(), env)[1]
    node = ObjectBridge()
    node.joints["shoulder_pan"] += pa.START_TOLERANCE_DEG + 0.5  # turned by hand, limp
    out, ok = pick(node, env, go=True)
    assert not ok and "not where it was at the dry run" in out, out
    assert not _moved(node)


# ---------------------------------------------------------------- one jaw moves


def test_the_fixed_jaw_comes_down_beside_the_object(env):
    """Only one jaw moves, and the TCP is at the fixed one. On the real arm, with the TCP over
    the object's middle, the fixed jaw came down on top of it. The TCP now goes half the
    object's width plus a clearance to the side, away from where the moving jaw opens."""
    assert pick(ObjectBridge(), env)[1]
    node = ObjectBridge()
    out, ok = pick(node, env, go=True)
    assert ok, out
    assert node.held and not node.pushed
    probe = ObjectBridge()
    along, across, _ = probe._offsets(_close_pose(node))  # from the object where it was
    assert across == pytest.approx(pp.FIXED_JAW_OFFSET_M, abs=0.002)
    assert abs(along) < 0.003


def test_with_the_tcp_over_the_middle_the_fixed_jaw_pushes_the_object(env, monkeypatch):
    """What happened on the real arm, in the fake: no clearance, the fixed jaw lands on it."""
    monkeypatch.setattr(pp, "FIXED_JAW_OFFSET_M", 0.0)  # the TCP over the middle
    assert pick(ObjectBridge(), env)[1]
    node = ObjectBridge()
    out, ok = pick(node, env, go=True)
    assert not ok and "closed on nothing" in out and node.pushed


def test_the_jaws_must_stop_closer_than_the_clearance():
    assert pp.GRASP_ACROSS_TOL_M < pp.FIXED_JAW_CLEAR_M


def test_a_tip_that_stops_toward_the_object_does_not_close(env):
    """A tip that settles more than the across tolerance toward the object would put the
    fixed jaw on it: the check stops before the close."""
    roll_sag = {"shoulder_pan": 2.0}  # about 7 mm sideways at this reach
    assert pick(ObjectBridge(sag=roll_sag), env)[1]
    node = ObjectBridge(sag=roll_sag)
    out, ok = pick(node, env, go=True)
    assert not ok and "across the jaws" in out and "nothing was closed" in out, out
    assert not node.held


def test_the_object_is_let_go_with_its_middle_at_the_place(env):
    """Held against the fixed jaw, its middle is half its width from the TCP: the place puts
    the TCP back by that much, so the object lands where it was asked to."""
    node = _picked(env)
    assert place(node)[1]
    out, ok = place(node, go=True)
    assert ok, out
    assert math.dist(node.object, PLACE) < 0.003, node.object


# ---------------------------------------------------------------- how hard the gripper closes


def test_a_held_object_reads_above_the_empty_gripper():
    """Holding the 3 cm object on the real arm the gripper read 17.1 %: well clear of empty."""
    assert pp.CLOSE_PCT < pp.EMPTY_GRIPPER_PCT < 17.1 - 1.0


def test_the_gripper_closes_only_a_little_past_the_object(env):
    """On the real arm a close toward 0 % pushed 19 % past the object and tripped the gripper
    servo's overload. The goal is now a few percent past where the jaws meet the object."""
    assert 3.0 < HELD_PCT - pp.CLOSE_PCT < OVERLOAD_PAST_PCT
    node = _picked(env)
    assert node.held and node.joints["gripper"] == HELD_PCT


def test_closing_all_the_way_trips_the_overload_in_the_fake(env, monkeypatch):
    monkeypatch.setattr(pp, "CLOSE_PCT", 0.0)
    assert pick(ObjectBridge(), env)[1]
    out, ok = pick(ObjectBridge(), env, go=True)
    assert not ok and "overload" in out, out


def test_a_close_on_nothing_stops_at_the_close_goal(env):
    """With nothing between the jaws the gripper reaches its goal (14 %, not 0 %): the node
    does not report it blocked, and the pick stops."""
    node = ObjectBridge(at=None)
    assert pick(ObjectBridge(), env)[1]
    out, ok = pick(node, env, go=True)
    assert not ok and "closed on nothing" in out, out
    assert node.joints["gripper"] == pp.CLOSE_PCT <= pp.EMPTY_GRIPPER_PCT


@pytest.mark.parametrize("turn_deg", [0, 15, 30, 45, 60, 75, 90])
def test_the_fixed_jaw_clears_the_object_however_it_is_turned(turn_deg):
    """A square object turned by ``turn_deg`` reaches HALF * (|cos| + |sin|) across the jaws
    (21 mm for the 3 cm cube at 45 deg): the fixed jaw, FIXED_JAW_OFFSET_M from its middle,
    stays FIXED_JAW_CLEAR_M clear of it at every turn."""
    t = math.radians(turn_deg)
    reach = HALF * (abs(math.cos(t)) + abs(math.sin(t)))
    assert pp.FIXED_JAW_OFFSET_M - reach >= pp.FIXED_JAW_CLEAR_M - 1e-9
    assert pp.GRASP_ACROSS_TOL_M < pp.FIXED_JAW_CLEAR_M


# ---------------------------------------------------------------- onto a raised surface (a plate)


def _place_legs(node, start):
    return [a["joints"] for v, a in node.calls[start:] if v == f"{NS}.move_to_joint_state"]


def test_a_place_onto_a_plate_lets_go_above_its_floor_and_opens_only_partly(env):
    node = _picked(env)
    n = len(node.calls)
    assert place(node, surface_height=0.02)[1]
    out, ok = place(node, go=True, surface_height=0.02)
    assert ok, out
    legs = _place_legs(node, n)
    release = next(j for j in legs if j["gripper"] > pp.CLOSE_PCT)
    tip_z = kin.tip_xyz(release)[2]
    assert tip_z == pytest.approx(pp.GRASP_LOW_M + 0.02 + pp.PLACE_DROP_M, abs=0.002)
    assert release["gripper"] == pp.RELEASE_PCT < pp.OPEN_PCT
    carry = max(kin.tip_xyz(j)[2] for j in legs[:legs.index(release)])
    assert carry >= tip_z + pp.CARRY_CLEAR_M - 0.002  # carried high enough to clear a rim
    assert not node.torque


def test_a_table_place_still_opens_only_to_the_release(env):
    node = _picked(env)
    n = len(node.calls)
    assert place(node)[1]
    assert place(node, go=True)[1]
    release = next(j for j in _place_legs(node, n) if j["gripper"] > pp.CLOSE_PCT)
    assert release["gripper"] == pp.RELEASE_PCT
    assert kin.tip_xyz(release)[2] == pytest.approx(pp.GRASP_LOW_M + pp.PLACE_DROP_M, abs=0.002)


@pytest.mark.parametrize("bad", [-0.01, pp.MAX_SURFACE_M + 0.001, float("nan"), "high"])
def test_a_surface_out_of_range_is_refused_before_moving(env, bad):
    node = _picked(env)
    n = len(node.calls)
    out, ok = place(node, surface_height=bad)
    assert not ok and "surface_height" in out
    assert not [v for v, _ in node.calls[n:] if "move" in v]


def test_a_place_go_is_bound_to_the_dry_runs_surface(env):
    node = _picked(env)
    assert place(node)[1]  # dry run onto the table
    out, ok = place(node, go=True, surface_height=0.02)
    assert not ok and "dry run" in out


# ---------------------------------------------------------------- review fixes (#27)


@pytest.mark.parametrize("height", ["bad", None, True, float("nan"), float("inf"), 0.0, 0.08])
def test_a_bad_object_height_on_a_go_keeps_the_dry_run_and_takes_no_lease(env, height):
    """Checked before the go claims the dry run or touches the node: a bad value says so,
    and the valid dry run is still there for a correct go."""
    assert pick(ObjectBridge(), env)[1]
    node = ObjectBridge()
    out, ok = pick(node, env, go=True, object_height=height)
    assert not ok and "object_height" in out, out
    assert node.calls == [] and pa.dry_run_file("pick_at").exists()
    assert pick(ObjectBridge(), env, go=True)[1]


def test_the_place_dry_run_record_is_strict_json(env):
    node = _picked(env)
    assert place(node)[1]
    text = pa.dry_run_file("place_at").read_text()

    def no_constant(name):
        raise AssertionError(f"{name} in the dry-run record")

    record = json.loads(text, parse_constant=no_constant)
    assert record["plan"]["check"] == [-1, None]


@pytest.mark.parametrize(("field", "value"), [("time", "yesterday"), ("grasp", [0.2, "y", 0.01]),
                                              ("grasp", [0.2, 0.1]), ("carry", None)])  # fmt: skip
def test_a_damaged_holding_record_is_an_error_not_a_crash(env, field, value):
    node = _picked(env)
    holding = json.loads(pp.holding_file().read_text())
    holding[field] = value
    pp.holding_file().write_text(json.dumps(holding))
    out, ok = place(node)
    assert not ok and "unreadable" in out, out


def test_a_new_pick_that_fails_leaves_no_older_holding_record(env):
    pp.holding_file().write_text(json.dumps({"time": 0, "grasp": [0.2, 0.1, 0.01],
                                             "robot": {}, "carry": {}}))  # fmt: skip
    assert pick(ObjectBridge(at=None), env)[1]  # nothing on the table: the jaws close on air
    out, ok = pick(ObjectBridge(at=None), env, go=True)
    assert not ok and "closed on nothing" in out, out
    assert not pp.holding_file().exists()


def test_each_tool_call_reads_the_capabilities_once(env):
    node = ObjectBridge()
    assert pick(node, env)[1]
    assert sum(v == "robot.get_capabilities" for v, _ in node.calls) == 1
    held = _picked(env)
    n = len(held.calls)
    assert place(held)[1]
    assert sum(v == "robot.get_capabilities" for v, _ in held.calls[n:]) == 1


def test_a_side_the_node_refuses_falls_back_to_the_other(env, monkeypatch):
    """The shorter-turn side is tried first; if the node's route check refuses it, the
    other side is checked instead (the fake's wrist roll is widened so both sides plan, as
    the real arm's -152..158 deg allows at some targets)."""
    real, seen = pp._checked, []

    def refuse_first(s, start, legs):
        seen.append(legs)
        if len(seen) == 1:
            raise RouteAbort("route refused before moving:\n  first side refused")
        return real(s, start, legs)

    import test_so101_calibration_motion as motion

    monkeypatch.setitem(motion.BOUNDS, "wrist_roll", [-175.0, 175.0])  # both sides reachable
    monkeypatch.setattr(pp, "_checked", refuse_first)
    out, ok = pick(ObjectBridge(), env)
    assert ok and len(seen) == 2 and seen[0] != seen[1], out


def test_both_sides_refused_reports_the_first_refusal(env, monkeypatch):
    def refuse(s, start, legs):
        raise RouteAbort("route refused before moving:\n  refused")

    monkeypatch.setattr(pp, "_checked", refuse)
    out, ok = pick(ObjectBridge(), env)
    assert not ok and "route refused before moving" in out


@pytest.mark.parametrize("bad", ["high", None, True, float("nan"), -0.01, pp.MAX_SURFACE_M + 0.001])
def test_a_bad_surface_on_a_go_keeps_the_dry_run_and_takes_no_lease(env, bad):
    node = _picked(env)
    assert place(node)[1]
    n = len(node.calls)
    out, ok = place(node, go=True, surface_height=bad)
    assert not ok and "surface_height" in out, out
    assert node.calls[n:] == [] and pa.dry_run_file("place_at").exists()
    assert place(node, go=True)[1]
