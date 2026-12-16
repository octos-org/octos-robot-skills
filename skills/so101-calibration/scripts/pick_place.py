#!/usr/bin/env python3
"""Pick an object up from the table and put it down elsewhere: the motion behind the
so-arm101 skill's pick_at and place_at tools.

- pick_at(x, y): from rest with torque off, the gripper wide open, the tip goes to a point
  APPROACH_M back from the object along an approach tilted APPROACH_ELEVATION_DEG below
  the horizontal, toward the base's z axis (how so_arm101_node.pick plans for a real
  table: straight down is mostly out of reach). It descends along that line to low in the
  object (GRASP_LOW_M), checks from the joints the node reports that the tip is around the
  object, closes until the node reports the gripper blocked (the object is between the
  jaws), lifts and backs out. It ends holding the object, powered.
- place_at(x, y[, surface_height]): from exactly that pose, still holding, over to (x, y)
  at TRANSFER_Z_M (higher for a raised surface), down until the object rests on the table
  or on a surface ``surface_height`` above it, e.g. a plate's floor (PLACE_DROP_M above
  it), open to RELEASE_PCT, straight up, and back to rest with torque off.

The waypoints come from the node package's own planner (so_arm101_node.pick: plan_pick,
plan_place, thin), imported from SO101_NODE_SRC (a so-arm101-dora-node checkout) or the
installed package. Every leg is planned by the node before it moves (Session.run_leg).

As for point_at: each tool is a dry run unless ``go``; a go needs a dry run of exactly
that motion on the same robot from the last DRY_RUN_VALID_S (one dry run, one go), holds
the node's motion lease from its first plan to its last command, and its state reads keep
the lease and their deadlines. Any refusal or failure stops and holds; nothing improvises
a recovery move.

Between the two tools the arm holds the object, powered, with no lease. pick_at records
where it left the arm (the holding record); place_at goes only from that pose, on the same
robot, with the gripper still closed on something.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mark_table_points as mtp
import point_at as pa
from handeye_sweep import table_problem
from so101_route import Bridge, Leg, RouteAbort, Session

NODE_SRC_ENV = "SO101_NODE_SRC"
APPROACH_ELEVATION_DEG = -60.0  # below the horizontal, pointing away from the base
APPROACH_M = 0.05  # pregrasp distance back along the approach
LIFT_M = 0.04
TRANSFER_Z_M = 0.06  # TCP height while carrying
PLACE_DROP_M = 0.005  # the object is let go this far above the table
OPEN_PCT = 100.0
# The release opens only this far (the jaws meet the 3 cm object at 18.9 %): a fully open
# moving jaw swings wide and could catch a plate's rim.
RELEASE_PCT = 40.0
# A raised surface (a plate's floor) at most this high; the carry stays CARRY_CLEAR_M above
# the release, so the held object clears a rim up to about MAX_SURFACE_M + 2 cm.
MAX_SURFACE_M = 0.03
CARRY_CLEAR_M = 0.03
# The jaws pinched on the 3 cm object by hand read 18.9 % open. Closing toward 0 % left the
# servo pushing 19 % short of its goal at the gripper's torque cap once it met the object, and
# on the real arm that tripped the servo's overload protection within the node's 1.5 s settle
# (after which every read failed). So it closes only a little past the object: the node still
# reports gripper_blocked (more than its 3 % from the goal), and the servo pushes gently.
CLOSE_PCT = 14.0
# A gripper reading at or below this holds nothing: closed on nothing it stops at its goal
# (CLOSE_PCT); on the real arm, holding the 3 cm object it read 17.1 % (squeezed past the
# 18.9 % it reads pinched by hand).
EMPTY_GRIPPER_PCT = CLOSE_PCT + 1.5
MAX_OBJECT_HEIGHT_M = 0.05
THIN_STRIDE_DEG = 8.0
HOLDING_VALID_S = 600.0  # place_at must follow its pick_at this soon
# Under gravity the servos settle up to the node's 2 deg tolerance short of a goal: at a
# mid-height grasp that left the tip 8 mm high and the jaws closed above a 3 cm object (and
# commanding past the goal to cancel it is a goal the node's settle check calls NOT_REACHED).
# So the grasp aims low in the object, and before the close the tip the encoders report must
# be around the object: below GRASP_TOP_FRACTION of it, and sideways within GRASP_ACROSS_TOL_M
# across the approach (across the jaws) and GRASP_ALONG_TOL_M along it (deeper or shallower
# between the fingers; the sag moves the tip mostly that way).
GRASP_LOW_M = 0.008  # the grasp, above the table (never above the object's mid-height)
FLOOR_MARGIN_M = 0.003  # and at least this above the node's TCP floor, while that fits
# A short object (half its height under the two above) is gripped at half its height, but
# never below the node's TCP floor: on the floor itself if need be (chosen 2026-12-16 over
# refusing short objects). There the arm can settle a few mm lower; on the real arm a 10 mm
# box gripped at the 5 mm floor went to 2.5 mm, which the node's floor watch reports as
# below_floor (it does not stop the move). An object whose top is less than
# MIN_JAW_OVERLAP_M above that grip is refused: the jaws would close over it.
MIN_JAW_OVERLAP_M = 0.003
GRASP_ACROSS_TOL_M = 0.004  # less than FIXED_JAW_CLEAR_M: the fixed jaw stays off the object
GRASP_ALONG_TOL_M = 0.015
GRASP_TOP_FRACTION = 0.7
# Only one jaw moves. The TCP is at the fixed jaw, and the moving jaw opens away from it along
# the TCP -y axis. With the TCP over the object's middle the fixed jaw came down on top of it
# (on the real arm). So the TCP goes beside the object, on the side away from where the moving
# jaw opens: FIXED_JAW_OFFSET_M from its middle, its half-diagonal plus FIXED_JAW_CLEAR_M, so
# the fixed jaw clears it however it is turned (a cube at 45 deg reaches 21 mm across, past
# the 20 mm of half its width plus the clearance). The open moving jaw is swung about 90 deg
# out of the way. Closing, it pushes the object flat against the fixed jaw, where it is held
# with its middle half its width from the TCP (which place_at allows for).
OBJECT_WIDTH_M = 0.03
FIXED_JAW_CLEAR_M = 0.005
FIXED_JAW_OFFSET_M = OBJECT_WIDTH_M / 2 * math.sqrt(2) + FIXED_JAW_CLEAR_M
# Other widths (``object_width``, the object across the jaws). Pinched by hand the jaws read
# 17.5 % on a 30 mm box, 21.9 % on its 35 mm side and 27.9 % on a 42 mm round box (18.9 % on
# the 30 mm cube): about 0.81 % per mm. The close goal moves with the width by that slope, so
# it stays 3.5 to 4.9 % past each of them. Holding the 30 mm box at 20 % with the goal at 14 %
# (6 % past) tripped the gripper's overload three times in one carry; the 42 mm box at 14 %
# would be 14 % past. The fixed jaw comes down the object's own half-diagonal plus
# FIXED_JAW_CLEAR_M from its middle. Widths outside what was measured are refused.
GRIP_PCT_PER_M = 806.0
MIN_OBJECT_WIDTH_M = 0.02
MAX_OBJECT_WIDTH_M = 0.045


def close_pct(width: float) -> float:
    """The gripper's close goal (%) for an object ``width`` (m) across the jaws."""
    return CLOSE_PCT + GRIP_PCT_PER_M * (width - OBJECT_WIDTH_M)


def empty_pct(close: float) -> float:
    """At or below this reading a gripper closed toward ``close`` holds nothing."""
    return close + (EMPTY_GRIPPER_PCT - CLOSE_PCT)


def jaw_offset(width: float) -> float:
    """How far the fixed jaw (the TCP) comes down from the middle of an object ``width``
    across: its half-diagonal plus FIXED_JAW_CLEAR_M."""
    return FIXED_JAW_OFFSET_M + (width - OBJECT_WIDTH_M) / 2 * math.sqrt(2)


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def import_pick() -> Any:
    """so_arm101_node.pick, from SO101_NODE_SRC if set (a so-arm101-dora-node checkout)."""
    src = os.environ.get(NODE_SRC_ENV)
    if src and str(Path(src).absolute()) not in sys.path:
        sys.path.insert(0, str(Path(src).absolute()))
    try:
        return importlib.import_module("so_arm101_node.pick")
    except ImportError as e:
        raise RouteAbort(
            f"the node's pick planner (so_arm101_node.pick) is not importable ({e}); set "
            f"{NODE_SRC_ENV} to a so-arm101-dora-node checkout; nothing was done"
        ) from None


def holding_file() -> Path:
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    return tmp / f"so_arm101_holding_{os.getuid()}.json"


def _profile(
    pick: Any, limits: dict[str, Any], *, open_pct: float = OPEN_PCT,
    transfer_z: float = TRANSFER_Z_M, grasp_pct: float | None = None,
) -> Any:  # fmt: skip
    """The planner profile: ``open_pct`` is how far the gripper opens (the pregrasp for a
    pick, the release for a place), ``transfer_z`` the TCP height while carrying,
    ``grasp_pct`` the close goal, held while carrying (default CLOSE_PCT)."""
    top = float(limits.get("max_speed_deg_s", 30.0))
    speeds = {stage: min(v, top) for stage, v in pick.Profile().speeds.items()}
    return pick.Profile(
        approach_m=APPROACH_M, staging_z=None, transfer_z=transfer_z, lift_m=LIFT_M,
        open_pct=open_pct, pregrasp_pct=OPEN_PCT,
        grasp_pct=CLOSE_PCT if grasp_pct is None else grasp_pct, speeds=speeds,
    )  # fmt: skip


def _grasp(
    pick: Any, x: float, y: float, z: float, side: int = 1,
    at: tuple[float, float, float] | None = None,
) -> Any:  # fmt: skip
    """The grasp of an object at (x, y, z), with the TCP ``at`` (default there too): the
    approach tilted APPROACH_ELEVATION_DEG down toward the object, and the moving jaw opening
    across it (level, square to the approach; ``side`` picks which way, see _jaw_side).

    On the real arm the moving jaw opens along the TCP's -y axis (seen at the pregrasp),
    not along x: the planner's ``jaw`` sets the TCP x axis, so it is given approach x open
    (the x that makes -y the opening, with z the approach)."""
    e, yaw = math.radians(APPROACH_ELEVATION_DEG), math.atan2(y, x)
    a = (math.cos(e) * math.cos(yaw), math.cos(e) * math.sin(yaw), math.sin(e))
    ox, oy = _jaw_side(x, y, side)
    x_axis = (-a[2] * oy, a[2] * ox, a[0] * oy - a[1] * ox)  # a x (ox, oy, 0)
    return pick.Grasp(at or (x, y, z), approach=a, jaw=x_axis, free_yaw=True)


def _jaw_side(x: float, y: float, side: int) -> tuple[float, float]:
    """The level unit vector, square to the approach toward (x, y), that the moving jaw
    opens along (to the robot's left for side 1)."""
    yaw = math.atan2(y, x)
    return -side * math.sin(yaw), side * math.cos(yaw)


def _opening(t: Any) -> tuple[float, float, float]:
    """The direction the moving jaw opens, from a TCP pose: its -y axis."""
    return -t[0][1], -t[1][1], -t[2][1]


def _bounds(pick: Any, s: Session) -> Any:
    return pick.usable_bounds({j: tuple(b) for j, b in s.bounds.items()}, s.margin_deg)


def _legs(waypoints: list[Any]) -> tuple[Leg, ...]:
    seen: dict[str, int] = {}
    legs = []
    for w in waypoints:
        seen[w.stage] = seen.get(w.stage, 0) + 1
        legs.append(Leg(f"{w.stage}_{seen[w.stage]}", {j: float(v) for j, v in w.joints.items()},
                        float(w.speed_deg_s)))  # fmt: skip
    return tuple(legs)


@dataclass(frozen=True)
class Plan:
    """What a dry run checks and a go executes, unchanged in between."""

    start: dict[str, float]
    legs: tuple[Leg, ...]
    watch_from: int  # from this leg on the gripper must report blocked (holding)
    watch_to: int  # up to (not including) this leg
    target: tuple[float, float, float]  # the object's middle at the grasp, or where it goes
    tcp: tuple[float, float, float]  # where the TCP (the fixed jaw) is then
    check: int  # after this leg the tip must be around the object (-1: no check)
    top_z: float  # ... and below this height
    on_floor: bool = False  # the grip is within FLOOR_MARGIN_M of the node's TCP floor


def plan_record(plan: Plan) -> dict[str, Any]:
    return {
        "start": dict(plan.start),
        "legs": [
            {"label": leg.label, "goal": dict(leg.goal), "speed_deg_s": leg.speed_deg_s}
            for leg in plan.legs
        ],
        "watch": [plan.watch_from, plan.watch_to],
        "check": [plan.check, plan.top_z if plan.check >= 0 else None],
        "target": list(plan.target),
        "tcp": list(plan.tcp),
    }


def describe(plan: Plan) -> list[str]:
    import so101_kinematics as kin

    return [f"{leg.label}: tip {[round(v, 3) for v in kin.tip_xyz(leg.goal)]}, gripper "
            f"{leg.goal.get('gripper', 0):.0f}%" for leg in plan.legs]  # fmt: skip


def _checked(s: Session, start: dict[str, float], legs: tuple[Leg, ...]) -> None:
    problems = s.check(start, list(legs))
    if problems:
        raise RouteAbort("route refused before moving:\n  " + "\n  ".join(problems))


def _target_problem(x: Any, y: Any) -> str | None:
    if not (_finite(x) and _finite(y)):
        return f"x and y must be finite numbers of metres, got ({x}, {y})"
    return mtp.points_problem([(float(x), float(y))])


def _planning_start(live: dict[str, float], seed: Any) -> dict[str, float]:
    """The joints to solve the route from: a go's dry run's start (``seed``), so the inverse
    kinematics, which start from these joints, give the dry run's legs again even though
    the joints read now differ by a tick; else the joints read now. The plan's start stays
    the joints read now, and the go is refused unless they are within the start tolerance
    of the dry run's (pa.plan_problem)."""
    if not isinstance(seed, dict):
        return live
    try:
        seed = {j: float(seed[j]) for j in live}
    except (KeyError, TypeError, ValueError):
        return live
    return seed if all(map(_finite, seed.values())) else live


def plan_pick_at(
    s: Session, *, x: float, y: float, z_table_m: float, table: dict[str, Any] | None,
    object_height: float = pa.OBJECT_HEIGHT_M, object_width: float = OBJECT_WIDTH_M,
    seed: Any = None, limits: dict[str, Any] | None = None,
) -> Plan:  # fmt: skip
    """Plan the pick and have the node check its first leg, unpowered; RouteAbort on any
    refusal. ``object_width``: the object across the jaws (m), which sets the close goal and
    where the fixed jaw comes down. ``seed``: a go's dry-run start (see _planning_start).
    ``limits``: the node's, as the tool already read them for the dry-run record (read here
    if not given)."""
    if not (_finite(object_height) and 0 < object_height <= MAX_OBJECT_HEIGHT_M):
        raise RouteAbort(f"object_height must be 0..{MAX_OBJECT_HEIGHT_M} m, got "
                         f"{object_height}")  # fmt: skip
    if not (_finite(object_width) and MIN_OBJECT_WIDTH_M <= object_width <= MAX_OBJECT_WIDTH_M):
        raise RouteAbort(f"object_width must be {MIN_OBJECT_WIDTH_M}..{MAX_OBJECT_WIDTH_M} m "
                         f"(the widths the close goal is measured for), got {object_width}")
    problem = _target_problem(x, y) or table_problem(table, z_table_m)
    if problem:
        raise RouteAbort(f"refused before moving: {problem}")
    pick = import_pick()
    start = {j: float(v) for j, v in s.require_at_rest_with_torque_off()["joints"].items()}
    origin = _planning_start(start, seed)
    if limits is None:
        limits = pa.robot_record(s, "")["limits"]
    floor = limits.get("tcp_floor_m")
    floor_rel = (floor if _finite(floor) else 0.0) - z_table_m  # above the table
    low = max(GRASP_LOW_M, floor_rel + FLOOR_MARGIN_M)
    grip = max(floor_rel, min(low, object_height / 2))
    if object_height - grip < MIN_JAW_OVERLAP_M:
        raise RouteAbort(f"refused before moving: the object is too short to grip: its top is "
                         f"{(object_height - grip) * 1000:.0f} mm above the lowest grip "
                         f"({grip * 1000:.0f} mm, the node's floor), under "
                         f"{MIN_JAW_OVERLAP_M * 1000:.0f} mm")  # fmt: skip
    target = (float(x), float(y), z_table_m + grip)
    # The jaws straddle the object either way round (the TCP, at the fixed jaw, beside it on
    # the side away from where the moving jaw opens): take the side whose wrist roll is
    # closer to the start's (the shorter turn), or the other if the planner or the node's
    # route check refuses that one.
    plans, errors = [], []
    for side in (1, -1):
        jx, jy = _jaw_side(target[0], target[1], side)
        off = jaw_offset(object_width)
        tcp = (target[0] - off * jx, target[1] - off * jy, target[2])
        profile = _profile(pick, limits, grasp_pct=close_pct(object_width))
        try:
            wps = pick.plan_pick(_grasp(pick, target[0], target[1], tcp[2], side=side, at=tcp),
                                 origin, _bounds(pick, s), profile)  # fmt: skip
        except pick.PlanError as e:
            errors.append(str(e))
            continue
        turn = abs(wps[-1].joints["wrist_roll"] - origin["wrist_roll"])
        plans.append((turn, side, tcp, wps))
    if not plans:
        raise RouteAbort(f"refused before moving: {errors[0]}")
    refusals = []
    for _, side, tcp, waypoints in sorted(plans, key=lambda p: p[0]):
        legs = _legs(pick.thin(waypoints, THIN_STRIDE_DEG))
        try:
            _checked(s, start, legs)
        except RouteAbort as e:
            refusals.append(e)
            continue
        break
    else:
        raise refusals[0]
    close = next(i for i, leg in enumerate(legs) if leg.label.startswith("close_"))
    pa._preflight(s, legs[0], start)
    return Plan(start=start, legs=legs, watch_from=close, watch_to=len(legs), target=target,
                tcp=tcp,
                check=close - 1, top_z=z_table_m + GRASP_TOP_FRACTION * object_height,
                on_floor=grip < floor_rel + FLOOR_MARGIN_M)


def holding_problem(st: dict[str, Any], holding: dict[str, Any]) -> str | None:
    """Why the arm is not as pick_at left it (powered, still, at its pose, gripper closed on
    something), or None."""
    if not (st.get("torque") is True and st.get("moving") is False
            and st.get("hold_confirmed") is True):  # fmt: skip
        return (f"the arm is not holding still (torque {st.get('torque')}, moving "
                f"{st.get('moving')}, hold_confirmed {st.get('hold_confirmed')})")  # fmt: skip
    problem = pa.start_problem(holding["carry"], st.get("joints"))
    if problem:
        return f"the arm is not where pick_at left it: {problem}"
    gripper = (st.get("joints") or {}).get("gripper")
    if not _finite(gripper) or gripper <= empty_pct(holding.get("close_pct", CLOSE_PCT)):
        return f"the gripper is closed on nothing ({gripper}%)"
    return None


def plan_place_at(
    s: Session, holding: dict[str, Any], *, x: float, y: float, seed: Any = None,
    surface_height: float = 0.0, limits: dict[str, Any] | None = None,
) -> Plan:  # fmt: skip
    """Plan the place from where pick_at left the arm and have the node check its first
    leg; RouteAbort on any refusal. ``seed``: a go's dry-run start (see _planning_start);
    ``surface_height``: what the object is set down on, above the table (m); ``limits``:
    the node's, as the tool already read them (read here if not given)."""
    if not (_finite(surface_height) and 0.0 <= surface_height <= MAX_SURFACE_M):
        raise RouteAbort(f"refused before moving: surface_height must be 0..{MAX_SURFACE_M} m, "
                         f"got {surface_height}")  # fmt: skip
    problem = _target_problem(x, y)
    if problem:
        raise RouteAbort(f"refused before moving: {problem}")
    pick = import_pick()
    st = s.state()
    problem = holding_problem(st, holding)
    if problem:
        raise RouteAbort(f"refused before moving: {problem}")
    start = {j: float(v) for j, v in st["joints"].items()}
    if limits is None:
        limits = pa.robot_record(s, "")["limits"]
    gx, gy, gz = holding["grasp"]
    target = (float(x), float(y), gz + surface_height + PLACE_DROP_M)
    profile = _profile(pick, limits, open_pct=RELEASE_PCT,
                       transfer_z=max(TRANSFER_Z_M, target[2] + CARRY_CLEAR_M),
                       grasp_pct=holding.get("close_pct", CLOSE_PCT))  # fmt: skip
    try:
        origin = _planning_start(start, seed)

        def plan(tcp: tuple[float, float, float]) -> list[Any]:
            return pick.plan_place(tcp, origin, _grasp(pick, gx, gy, gz), _bounds(pick, s),
                                   profile, dict(s.rest))  # fmt: skip

        # The object is held against the fixed jaw, its middle half its width from the TCP
        # where the moving jaw opens: put the TCP that far back from the target, that way as
        # it points at a release planned for the target (the wrist roll is kept; the pan
        # turns it, by under a degree over that shift).
        at = next(w for w in plan(target) if w.stage == "release")
        ox, oy, _ = _opening(pick.tcp_transform(at.joints))
        h = math.hypot(ox, oy)
        if h < 0.5:
            raise RouteAbort("refused before moving: the jaws do not open across at the "
                             "release")  # fmt: skip
        half = holding.get("object_width", OBJECT_WIDTH_M) / 2
        tcp = (target[0] - half * ox / h, target[1] - half * oy / h, target[2])
        waypoints = pick.thin(plan(tcp), THIN_STRIDE_DEG)
    except pick.PlanError as e:
        raise RouteAbort(f"refused before moving: {e}") from None
    legs = _legs(waypoints)
    release = next(i for i, leg in enumerate(legs) if leg.label.startswith("release_"))
    _checked(s, start, legs)
    pa._preflight(s, legs[0], start)
    return Plan(start=start, legs=legs, watch_from=0, watch_to=release, target=target, tcp=tcp,
                check=-1, top_z=math.inf)


@contextlib.contextmanager
def _keeping_the_lease(s: Session) -> Any:
    if s.lease_id is None:
        raise RouteAbort("refused: a go must hold the node's motion lease (use the tools, "
                         "which also bind it to a dry run); nothing was done")  # fmt: skip
    s.renew_every_s = s.read_cap_s = pa.LEASE_RENEW_S
    try:
        yield
    finally:
        s.renew_every_s = s.read_cap_s = None


def _around_the_object(s: Session, plan: Plan, leg: Leg) -> None:
    """Before the close: the tip, from the joints the node reports, must be within
    GRASP_ACROSS_TOL_M of the grasp across the approach, GRASP_ALONG_TOL_M along it, and below
    ``plan.top_z``, or the jaws would close beside or above the object. Stops and holds
    otherwise (no correction move: the node's settle check decides where a goal is reached)."""
    import so101_kinematics as kin

    actual = s.last_move.get("joints") or {}
    if not all(_finite(actual.get(j)) for j in kin.BODY_JOINTS):
        raise RouteAbort(f"{leg.label}: the node reported no joints to check the grasp")
    tip = kin.tip_xyz(actual)
    yaw = math.atan2(plan.target[1], plan.target[0])  # the approach's heading
    dx, dy = tip[0] - plan.tcp[0], tip[1] - plan.tcp[1]
    along = dx * math.cos(yaw) + dy * math.sin(yaw)
    across = -dx * math.sin(yaw) + dy * math.cos(yaw)
    problems = []
    if abs(across) > GRASP_ACROSS_TOL_M:
        problems.append(f"{abs(across) * 1000:.0f} mm sideways across the jaws (at most "
                        f"{GRASP_ACROSS_TOL_M * 1000:.0f})")  # fmt: skip
    if abs(along) > GRASP_ALONG_TOL_M:
        problems.append(f"{abs(along) * 1000:.0f} mm sideways along the approach (at most "
                        f"{GRASP_ALONG_TOL_M * 1000:.0f})")  # fmt: skip
    if tip[2] > plan.top_z:
        problems.append(f"{tip[2] * 1000:.0f} mm up, above {plan.top_z * 1000:.0f} mm")
    if problems:
        raise RouteAbort(f"{leg.label}: the tip stopped not around the object ("
                         + ", ".join(problems) + "); nothing was closed")  # fmt: skip


def _run_legs(s: Session, plan: Plan) -> None:
    for i, leg in enumerate(plan.legs):
        s.run_leg(leg)
        if i == plan.check:
            _around_the_object(s, plan, leg)
        if plan.watch_from <= i < plan.watch_to and s.last_move.get("gripper_blocked") is not True:
            what = ("the gripper closed on nothing" if i == plan.watch_from and plan.watch_from
                    else "the object is no longer between the jaws")  # fmt: skip
            raise RouteAbort(f"{leg.label}: {what}")


def _execute_pick(s: Session, plan: Plan) -> dict[str, float]:
    """Power, run the legs (the gripper must report blocked from the close on), return the
    pose it holds the object at. Only from run_pick_tool, under the lease."""
    with _keeping_the_lease(s), s.guarded():
        holding = s.enable_torque()
        problem = pa.start_problem(plan.start, holding)
        if problem:
            raise RouteAbort(f"powered at another pose than this plan's start: {problem}")
        _run_legs(s, plan)
        return {j: float(v) for j, v in s.state()["joints"].items()}


def _execute_place(s: Session, plan: Plan) -> None:
    """Run the legs (holding until the release), back at rest, torque off. Only from
    run_place_tool, under the lease."""
    with _keeping_the_lease(s), s.guarded():
        _run_legs(s, plan)
        s.renew_lease()
        s.torque_off_at_rest()


# -- the tools: a dry run, or a go bound to one -----------------------------------------


def _read_table(path: Path, label: str) -> tuple[Any, str | None] | str:
    try:  # read once: the content checked and the hash recorded are the same bytes
        raw = path.read_bytes()
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        return f"ERROR: cannot read {label} {path}: {exc}"
    try:
        return json.loads(raw), hashlib.sha256(raw).hexdigest()
    except ValueError as exc:
        return f"ERROR: cannot read {label} {path}: {exc}"


def _bound_go(tool: str, go: bool, rec: Any, setup: dict[str, Any], plan: Plan) -> str | None:
    """For a dry run, record it; for a go, why it is not authorized (or None)."""
    record = json.loads(json.dumps(plan_record(plan), allow_nan=False))
    if not go:
        pa.write_dry_run({"time": time.time(), "setup": setup, "plan": record}, tool)
        return None
    problem = pa.dry_run_problem(rec, setup) or pa.plan_problem((rec or {}).get("plan"), record)
    if problem:
        minutes = pa.DRY_RUN_VALID_S / 60
        return (f"ERROR: {problem}. Run {tool} with go false (a dry run) for exactly this "
                f"motion first; a go needs a matching dry run from the last {minutes:.0f} "
                "minutes, and each dry run allows one go")
    return None


def _dry_run_start(rec: Any) -> Any:
    plan = rec.get("plan") if isinstance(rec, dict) else None
    return plan.get("start") if isinstance(plan, dict) else None


def _args_problem(args: dict[str, Any]) -> str | None:
    if not all(_finite(args.get(k)) for k in ("x", "y")):
        return "ERROR: needs numeric x and y (meters)"
    if not isinstance(args.get("go", False), bool):
        return f"ERROR: go must be true or false, got {args.get('go')!r}"
    return None


def run_pick_tool(
    args: dict[str, Any], bridge: Any, bridge_id: str, *, z_table: float, table_path: Path,
    table_label: str = "the table file",
) -> tuple[str, bool]:  # fmt: skip
    """pick_at: a dry run, or (``args["go"]``) a go bound to one: (message, success)."""
    problem = _args_problem(args)
    if problem:
        return problem, False
    if not _finite(z_table):
        return "ERROR: pick_at needs the table's height in the base frame (m)", False
    read = _read_table(table_path, table_label)
    if isinstance(read, str):
        return read, False
    table, table_sha = read
    height = args.get("object_height", pa.OBJECT_HEIGHT_M)
    if not (_finite(height) and 0 < height <= MAX_OBJECT_HEIGHT_M):
        return (f"ERROR: object_height must be a number of meters, above 0 and at most "
                f"{MAX_OBJECT_HEIGHT_M}, got {height!r}; nothing was done"), False  # fmt: skip
    width = args.get("object_width", OBJECT_WIDTH_M)
    if not (_finite(width) and MIN_OBJECT_WIDTH_M <= width <= MAX_OBJECT_WIDTH_M):
        return (f"ERROR: object_width must be a number of meters, {MIN_OBJECT_WIDTH_M}.."
                f"{MAX_OBJECT_WIDTH_M} (the widths the close goal is measured for), got "
                f"{width!r}; nothing was done"), False  # fmt: skip
    go = args.get("go", False)
    rec = pa.claim_dry_run("pick_at") if go else None
    try:
        s = Session.connect(bridge, args.get("arm"))
        with s.leased("pick_at", pa.LEASE_TTL_S) if go else contextlib.nullcontext():
            robot = pa.robot_record(s, bridge_id)
            setup = {"robot": robot, "motion": json.loads(json.dumps({
                "x": float(args["x"]), "y": float(args["y"]), "object_height": float(height),
                "object_width": float(width),
                "z_table_m": z_table, "table": str(table_path.absolute()),
                "table_sha256": table_sha}))}  # fmt: skip
            plan = plan_pick_at(s, x=float(args["x"]), y=float(args["y"]), z_table_m=z_table,
                                table=table, object_height=height, object_width=width,
                                seed=_dry_run_start(rec), limits=robot["limits"])  # fmt: skip
            problem = _bound_go("pick_at", go, rec, setup, plan)
            if problem:
                return problem, False
            if not go:
                return (f"DRY RUN (nothing moved): would pick the object at "
                        f"({plan.target[0]:.3f}, {plan.target[1]:+.3f}) m, gripping it "
                        f"{plan.target[2] * 1000:.0f} mm above the base, closing the "
                        f"gripper to {close_pct(width):.1f} % for {width * 1000:.0f} mm "
                        f"across, and hold it; the "
                        f"fixed jaw (the tip) comes down beside it at ({plan.tcp[0]:.3f}, "
                        f"{plan.tcp[1]:+.3f}). "
                        + ("The grip is at the node's TCP floor: the tip may settle a few mm "
                           "lower, which the node reports as below_floor. " if plan.on_floor
                           else "")
                        + "Route: "
                        f"{'; '.join(describe(plan))}"), True  # fmt: skip
            # an older pick's record must not outlive a new pick that fails partway
            holding_file().unlink(missing_ok=True)
            carry = _execute_pick(s, plan)
    except RouteAbort as exc:
        return f"ERROR: {exc}", False
    holding = {"time": time.time(), "robot": robot, "grasp": list(plan.target),
               "object_height": float(height), "object_width": float(width),
               "close_pct": close_pct(width), "carry": carry}  # fmt: skip
    pa._write_json_atomically(holding_file(), holding)
    return (f"picked the object at ({plan.target[0]:.3f}, {plan.target[1]:+.3f}) m: holding it "
            f"(gripper {carry.get('gripper', 0):.0f}%), powered; place it with place_at"), True


# The circle the camera check asks about: on the table, room for the cube and the jaws; inside
# something (a plate), the cube's own footprint (its 21 mm half-diagonal plus a few mm), since
# an 11 cm plate's floor is about as wide as the table circle and the check refused it.
TABLE_CLEAR_M = 0.04
ONTO_CLEAR_M = 0.027
LOCALIZATION_DIR_ENV = "SO101_LOCALIZATION_DIR"
MAX_ONTO_CHARS = 200


def _localization_scripts() -> str | None:
    """Put so101-localization's scripts on sys.path (``SO101_LOCALIZATION_DIR``, else the
    skill beside this one); an error message if they are not there."""
    d = Path(os.environ.get(LOCALIZATION_DIR_ENV)
             or Path(__file__).resolve().parents[2] / "so101-localization" / "scripts")  # fmt: skip
    if not (d / "object_position.py").is_file():
        return (f"the so101-localization scripts are not at {d}; set {LOCALIZATION_DIR_ENV} to "
                "that skill's scripts directory")  # fmt: skip
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
    return None


def place_clear(
    args: dict[str, Any], surface: float, width: float = OBJECT_WIDTH_M
) -> tuple[str | None, str]:
    """(refusal, "") when the place target is not clear, or (None, note) when the place may go
    on. With a camera (SO101_OBJECT_CAMERA) the vision model must see the circle around the
    target as bare table, or inside ``onto`` (e.g. "the red plate"), before the dry run and
    again before the go: on the real arm a cube was set down on the rim of a plate left on
    the table. ``check_clear`` false skips it, and says so; without a camera there is
    nothing to check (also said). The arguments are checked already (place_problem). A held
    object wider than the cube (``width``, from pick_at's object_width) widens the circle by
    how much its half-diagonal exceeds the cube's; a narrower one keeps it."""
    if not args.get("check_clear", True):
        return None, " (place target not checked: check_clear false)"
    if not os.environ.get("SO101_OBJECT_CAMERA"):
        return None, " (place target not checked: no camera configured)"
    problem = _localization_scripts()
    if problem:
        return f"ERROR: refused before moving: {problem}", ""
    from object_position import camera_place_clear

    onto = args.get("onto")
    extra = max(0.0, (width - OBJECT_WIDTH_M) / 2 * math.sqrt(2))
    radius = (ONTO_CLEAR_M if onto else TABLE_CLEAR_M) + extra
    said, clear = camera_place_clear(float(args["x"]), float(args["y"]), surface_height=surface,
                                     onto=onto, radius=radius)
    if not clear:
        return (f"ERROR: refused before moving: the place target is not clear ({said}); "
                "clear it, choose another place, or pass check_clear false if it is wrong"), ""
    return None, " (place target checked: clear)"


def place_problem(args: dict[str, Any]) -> str | None:
    """place_at's arguments other than the held object (an error message, or None): checked
    before anything else, so a bad one costs no camera frame, no dry run and no lease."""
    problem = _args_problem(args)
    if problem:
        return problem
    check = args.get("check_clear", True)
    if not isinstance(check, bool):
        return f"ERROR: check_clear must be true or false, got {check!r}"
    onto = args.get("onto")
    if onto is not None and not (isinstance(onto, str) and onto.strip()
                                 and len(onto) <= MAX_ONTO_CHARS):  # fmt: skip
        return f"ERROR: onto must be a description up to {MAX_ONTO_CHARS} characters, got {onto!r}"
    surface = args.get("surface_height", 0.0)
    if not (_finite(surface) and 0.0 <= surface <= MAX_SURFACE_M):
        return (f"ERROR: refused before moving: surface_height must be 0..{MAX_SURFACE_M} m, "
                f"got {surface!r}; nothing was done")  # fmt: skip
    return None


def _holding_record_problem(holding: dict[str, Any]) -> str | None:
    """What is wrong with a holding record's fields, or None."""
    if not _finite(holding.get("time")):
        return "no pick time"
    grasp = holding.get("grasp")
    if not (isinstance(grasp, list) and len(grasp) == 3 and all(_finite(v) for v in grasp)):
        return "no grasp position"
    if not isinstance(holding.get("robot"), dict) or not isinstance(holding.get("carry"), dict):
        return "no robot or carry pose"
    return None


def run_place_tool(args: dict[str, Any], bridge: Any, bridge_id: str) -> tuple[str, bool]:
    """place_at: a dry run, or (``args["go"]``) a go bound to one: (message, success). The
    skill's tool and the command line both come here: argument checks, then the held object,
    then the camera's clear check (place_clear), then the dry run or the go bound to one."""
    problem = place_problem(args)
    if problem:
        return problem, False
    try:
        holding = json.loads(holding_file().read_text())
    except (OSError, ValueError):
        holding = None
    if not isinstance(holding, dict) or not all(k in holding for k in ("robot", "grasp", "carry")):
        return "ERROR: nothing is held: run pick_at (go true) first", False
    problem = _holding_record_problem(holding)
    if problem:
        return (f"ERROR: the pick's record is unreadable ({problem}); check the arm, put the "
                "object down by hand if needed, and pick again"), False  # fmt: skip
    if not 0 <= time.time() - holding["time"] <= HOLDING_VALID_S:
        return (f"ERROR: the pick is older than {HOLDING_VALID_S / 60:.0f} minutes; check the "
                "arm, put the object down by hand if needed, and pick again"), False  # fmt: skip
    surface = float(args.get("surface_height", 0.0))
    width = holding.get("object_width", OBJECT_WIDTH_M)
    refusal, note = place_clear(args, surface, width if _finite(width) else OBJECT_WIDTH_M)
    if refusal:
        return refusal, False
    go = args.get("go", False)
    rec = pa.claim_dry_run("place_at") if go else None
    try:
        s = Session.connect(bridge, args.get("arm"))
        with s.leased("place_at", pa.LEASE_TTL_S) if go else contextlib.nullcontext():
            robot = pa.robot_record(s, bridge_id)
            if robot != holding["robot"]:
                raise RouteAbort("the pick was made on another robot, bridge or arm setup")
            setup = {"robot": robot, "motion": {"x": float(args["x"]), "y": float(args["y"]),
                                                "surface_height": surface,
                                                "check_clear": args.get("check_clear", True),
                                                "onto": args.get("onto"),
                                                "picked_at": holding["time"]}}  # fmt: skip
            plan = plan_place_at(s, holding, x=float(args["x"]), y=float(args["y"]),
                                 seed=_dry_run_start(rec), surface_height=surface,
                                 limits=robot["limits"])  # fmt: skip
            problem = _bound_go("place_at", go, rec, setup, plan)
            if problem:
                return problem, False
            if not go:
                on = f" on a surface {surface * 1000:.0f} mm up" if surface else ""
                return (f"DRY RUN (nothing moved): would place the object at "
                        f"({plan.target[0]:.3f}, {plan.target[1]:+.3f}) m{on}, open to "
                        f"{RELEASE_PCT:.0f} %, and go back to rest. "
                        f"Route: {'; '.join(describe(plan))}{note}"), True  # fmt: skip
            _execute_place(s, plan)
    except RouteAbort as exc:
        return f"ERROR: {exc}", False
    holding_file().unlink(missing_ok=True)
    return (f"placed the object at ({plan.target[0]:.3f}, {plan.target[1]:+.3f}) m; back at "
            f"rest, torque off{note}"), True


def main(argv: list[str] | None = None, bridge: Any = None) -> int:
    """The command line: the same dry runs and gos as the tools, never a go of its own."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("tool", choices=["pick_at", "place_at"])
    p.add_argument("--go", action="store_true",
                   help="move the arm (a designated person must be present); needs a matching "
                        "dry run (run without --go) from the last 10 minutes")  # fmt: skip
    p.add_argument("--arm", help="arm name (default: the only arm)")
    p.add_argument("--bridge", default="http://127.0.0.1:8773")
    p.add_argument("--x", type=float, required=True)
    p.add_argument("--y", type=float, required=True)
    p.add_argument("--object-height", type=float, default=pa.OBJECT_HEIGHT_M)
    p.add_argument("--object-width", type=float, default=OBJECT_WIDTH_M,
                   help="pick_at: the object across the jaws (m)")
    p.add_argument("--surface-height", type=float, default=0.0,
                   help="place_at: what the object is set down on, above the table (m)")
    p.add_argument("--onto", help="place_at: what it is set down inside, e.g. 'the red plate'")
    p.add_argument("--no-check-clear", action="store_true",
                   help="place_at: skip the camera's clear check (said in the answer, and bound "
                        "to the dry run like the rest)")  # fmt: skip
    p.add_argument("--z-table", type=float, default=0.0, help="known table height (m)")
    p.add_argument("--table", type=Path, default=Path("data/stage5/table_height.json"))
    a = p.parse_args(argv)
    args = {"x": a.x, "y": a.y, "go": a.go, "arm": a.arm}
    bridge = bridge or Bridge(a.bridge)
    if a.tool == "pick_at":
        out, ok = run_pick_tool(args | {"object_height": a.object_height,
                                        "object_width": a.object_width}, bridge, a.bridge,
                                z_table=a.z_table, table_path=a.table)  # fmt: skip
    else:
        out, ok = run_place_tool(args | {"surface_height": a.surface_height, "onto": a.onto,
                                         "check_clear": not a.no_check_clear},
                                 bridge, a.bridge)  # fmt: skip
    print(out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
