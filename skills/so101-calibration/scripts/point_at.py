#!/usr/bin/env python3
"""Point at an object on the table: hover the gripper tip above it briefly, then go to rest.

The motion behind the so-arm101 skill's `point_at` tool, for an agent: no person needs to
reach in, so instead of waiting for a confirmation (as mark_table_points.py does) it holds
for a short fixed time (``dwell_s``, at most MAX_DWELL_S) and returns to rest. Everything
else is mark_table_points' supervised route: a dry run unless ``go``, at rest with torque
off to start, a clear Part B result, every leg planned by the node, a verified hold
watched for drift, and on any failure a stop that leaves the arm holding.

The skill tool and this script's command line both go through ``run_tool``: a go needs a
dry run of exactly this motion on the same robot (the node's ``robot_id``) from the last
DRY_RUN_VALID_S, and holds the node's motion lease throughout. The library's ``point_at``
is the dry run only; the motion (``_execute``) refuses to power the arm outside a lease.

The tip hovers ``clearance`` (default 2 cm) above the object's top, so ``object_height``
plus ``clearance`` must stay within the marking hover range (at most 5 cm above the table,
below the 6.5 cm travel height). Targets that would bring a joint within
EXTRA_MARGIN_DEG of the node's own joint margin are refused as too far.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mark_table_points as mtp
import so101_kinematics as kin
from handeye_sweep import SEED, table_problem
from so101_route import NS, Bridge, Leg, ReadDeadline, RouteAbort, Session, settle

POLL_S = mtp.POLL_S
DEFAULT_CLEARANCE_M = 0.02
DEFAULT_DWELL_S = 2.0
MAX_DWELL_S = 10.0
EXTRA_MARGIN_DEG = 3.0  # beyond the node's joint margin: no target right at a limit
START_TOLERANCE_DEG = 1.0  # joint readings at rest: the start a plan was made from
DRY_RUN_VALID_S = 600.0  # a go must follow a matching dry run this recent
# The go's lease: each command renews it, so this bounds the gap between two commands
# (the longest is a hold of at most MAX_DWELL_S, watched) and one move.
LEASE_TTL_S = 30.0
# State reads do not renew the lease: during a hold it is renewed this often, and no read
# may take longer, so it never runs out between two renewals.
LEASE_RENEW_S = LEASE_TTL_S / 3
HOLD_CONFIRM_S = 10.0  # for the node to report the hold settled (normally under 2 s)
SAME_TARGET_M = 0.001
OBJECT_HEIGHT_M = 0.03


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def reach_problem(s: Session, x: float, y: float, heights: list[float]) -> str | None:
    """Why a gripper-down pose above (x, y) would come within the margins of a joint limit."""
    roll = s.rest["wrist_roll"]
    seed = SEED | {"wrist_roll": roll}
    margin = s.margin_deg + EXTRA_MARGIN_DEG
    for z in heights:
        q = kin.solve_vertical((x, y, z), seed, wrist_roll=roll)
        for joint, (lo, hi) in s.bounds.items():
            if joint in q and not lo + margin <= q[joint] <= hi - margin:
                return (
                    f"({x:.3f}, {y:+.3f}) m is too far: {joint} would be {q[joint]:.1f} deg at "
                    f"{z * 1000:.0f} mm, within {margin:.0f} deg of its limit [{lo}, {hi}]"
                )
    return None


@dataclass(frozen=True)
class Plan:
    """What a dry run checks and a go executes, unchanged in between."""

    start: dict[str, float]  # the joints, at rest, when it was planned
    legs: tuple[Leg, ...]
    holds: tuple[int, ...]
    back: Leg  # the return to rest: a joint move with its own speed, then torque off
    rest: dict[str, float]
    target_xy_m: tuple[float, float]
    hover_m: float
    dwell_s: float


def plan_record(plan: Plan) -> dict[str, Any]:
    """The plan as JSON, unrounded: a go is authorized only by this exact record."""
    return {
        "start": dict(plan.start),
        "legs": [
            {"label": leg.label, "goal": dict(leg.goal), "speed_deg_s": leg.speed_deg_s}
            for leg in plan.legs
        ],
        "holds": list(plan.holds),
        "return": {"goal": dict(plan.back.goal), "speed_deg_s": plan.back.speed_deg_s},
        "return_to": dict(plan.rest),
        "target_xy_m": list(plan.target_xy_m),
        "hover_m": plan.hover_m,
        "dwell_s": plan.dwell_s,
    }


def start_problem(was: dict[str, float], now: dict[str, Any]) -> str | None:
    """Why the joints ``now`` are not the start ``was`` a plan was made from, or None."""
    if not isinstance(now, dict):
        return "no start reported"
    joints = [j for j in kin.BODY_JOINTS if j in was]
    missing = [j for j in joints if not _finite(now.get(j))]
    if missing:
        return f"no reading for {missing}"
    off = {j: round(float(now[j]) - was[j], 2) for j in joints
           if abs(float(now[j]) - was[j]) > START_TOLERANCE_DEG}  # fmt: skip
    return f"moved {off} deg (limit {START_TOLERANCE_DEG})" if off else None


def _preflight(s: Session, first: Leg, start: dict[str, float]) -> None:
    """Before any power: the node must plan the first leg from the start this plan was
    made from (the joints it reads now, as its plan reports them), and plan the return to
    rest. A blocker other than the torque being off (still the case here) refuses."""
    asks = [
        (f"{NS}.plan_joint_state",
         {"joints": {j: float(v) for j, v in first.goal.items()},
          "speed_deg_s": first.speed_deg_s}, first.label),
        (f"{NS}.plan_named", {"name": "rest"}, "the return to rest"),
    ]  # fmt: skip
    for verb, kwargs, what in asks:
        r = s.call(verb, arm=s.arm, **kwargs)
        blockers = set((r.get("data") or {}).get("blockers") or [])
        if not r.get("ok") or blockers - {"NOT_ENABLED"}:
            why = r.get("msg") or f"blockers {sorted(blockers)}"
            raise RouteAbort(f"refused before power: the node will not plan {what}: "
                             f"{r.get('code')} {why}")  # fmt: skip
        if verb.endswith("plan_joint_state"):
            problem = start_problem(start, (r.get("data") or {}).get("start"))
            if problem:
                raise RouteAbort(
                    f"refused before power: the node plans {what} from another start than "
                    f"this plan's: {problem}"
                )


def plan_point_at(
    s: Session,
    *,
    x: float,
    y: float,
    z_table_m: float,
    table: dict[str, Any] | None,
    object_height: float = 0.03,
    clearance: float = DEFAULT_CLEARANCE_M,
    dwell_s: float = DEFAULT_DWELL_S,
) -> Plan:
    """Plan the motion and have the node check it, without moving or powering the arm:
    every leg and the return to rest checked against the joint margins and TCP floor,
    then the first leg and the return planned by the node itself. RouteAbort on any
    refusal."""
    if not (_finite(x) and _finite(y)):
        raise RouteAbort(f"x and y must be finite numbers of metres, got ({x}, {y})")
    if not (_finite(object_height) and object_height > 0 and _finite(clearance) and clearance > 0):
        raise RouteAbort("object_height and clearance must be positive numbers of metres")
    if not (_finite(dwell_s) and 0 < dwell_s <= MAX_DWELL_S):
        raise RouteAbort(f"dwell_s must be 0..{MAX_DWELL_S:.0f} s, got {dwell_s}")
    hover = round(object_height + clearance, 4)
    problem = (
        mtp.points_problem([(x, y)])
        or table_problem(table, z_table_m)
        or mtp.hover_problem(hover, z_table_m, table)
        or reach_problem(s, x, y, [z_table_m + mtp.CLEARANCE_M, z_table_m + hover])
    )
    if problem:
        raise RouteAbort(f"refused before moving: {problem}")
    start = s.require_at_rest_with_torque_off()["joints"]
    legs, holds = mtp.build_route(s, z_table_m, [(x, y)], hover)
    # The way back is a leg of its own: checked here from where it starts (the last leg's
    # goal) against the margins and the floor, bound by the dry run with its speed, and
    # planned by the node from the actual pose before it moves.
    back = Leg("return_to_rest", dict(s.rest), legs[-1].speed_deg_s)
    problems = s.check(start, [*legs, back])
    if problems:
        raise RouteAbort("route refused before moving:\n  " + "\n  ".join(problems))
    start = {j: float(v) for j, v in start.items()}
    _preflight(s, legs[0], start)
    return Plan(
        start=start,
        legs=tuple(legs),
        holds=tuple(holds),
        back=back,
        rest={j: float(v) for j, v in s.rest.items()},
        target_xy_m=(float(x), float(y)),
        hover_m=hover,
        dwell_s=float(dwell_s),
    )


def describe(plan: Plan) -> list[str]:
    return [f"{leg.label}: tip {[round(v, 3) for v in kin.tip_xyz(leg.goal)]}"
            for leg in (*plan.legs, plan.back)]  # fmt: skip


def _execute(s: Session, plan: Plan, z_table_m: float, settle_s: float = 0.4) -> list[float]:
    """Run exactly ``plan`` (as checked): power, each leg planned by the node then moved,
    the hold confirmed and watched, back to rest and torque off. Returns the tip held.

    Called only by run_tool, after it bound the go to a dry run, and inside ``s.leased()``:
    without the node's lease nothing is powered. State reads do not renew the lease, so
    from power to torque off it is renewed before any read once LEASE_RENEW_S have passed
    since its last renewal, and no read or renewal waits longer than LEASE_RENEW_S: it
    never goes 2 * LEASE_RENEW_S (< LEASE_TTL_S) unrenewed. Confirming the hold has
    HOLD_CONFIRM_S, and the hold itself ends ``dwell_s`` after it starts: no state read
    starts after, or runs past, either deadline (a read that would is a stop and hold)."""
    if s.lease_id is None:
        raise RouteAbort("refused: a go must hold the node's motion lease (use run_tool, "
                         "which also binds it to a dry run); nothing was done")  # fmt: skip
    tip: list[float] | None = None
    s.renew_every_s = s.read_cap_s = LEASE_RENEW_S
    try:
        with s.guarded():
            holding = s.enable_torque()  # inside the cleanup scope: a lost reply may power
            # The node holds the arm where it is now: that must still be this plan's start,
            # or nothing is moved (the guard stops and holds).
            problem = start_problem(plan.start, holding)
            if problem:
                raise RouteAbort(f"powered at another pose than this plan's start: {problem}")
            for i, leg in enumerate(plan.legs):
                s.run_leg(leg)
                if i not in plan.holds:
                    continue
                settle(settle_s)
                with _read_deadline(s, HOLD_CONFIRM_S, "confirming the hold"):
                    _, tip = mtp.verified_hold(s, z_table_m, plan.hover_m)
                _dwell(s, tip, z_table_m, plan.dwell_s)
            s.renew_lease()  # a full ttl for the return
            s.run_leg(plan.back)  # at the bound speed, planned by the node from where it is
            s.torque_off_at_rest()  # no further move: confirm it is at rest, then torque off
    finally:
        s.renew_every_s = s.read_cap_s = None
    assert tip is not None  # every plan has a hold
    return tip


@contextlib.contextmanager
def _read_deadline(s: Session, seconds: float, what: str) -> Iterator[float]:
    """No state read starts after ``seconds`` from now, or runs past it. Yields the
    deadline (monotonic)."""
    deadline = time.monotonic() + seconds
    s.read_deadline, s.read_deadline_what = deadline, what
    try:
        yield deadline
    finally:
        s.read_deadline = None


def _dwell(s: Session, tip: list[float], z_table_m: float, dwell_s: float) -> None:
    """Hold for ``dwell_s`` on the monotonic clock, the hold checked all through: the first
    check always runs, no later one starts after the deadline, a check's read may only use
    the time left, and sleeps of at most POLL_S never pass it. A read the deadline cuts
    short ends the hold there, once a check has passed: it never lasts past ``dwell_s``."""
    checked = False
    with _read_deadline(s, dwell_s, "the hold") as deadline:
        while not (checked and time.monotonic() >= deadline):
            try:
                problem = mtp.hold_drift_problem(s, tip, z_table_m)
            except ReadDeadline:
                if checked:
                    return  # the hold is over; the last check stood
                raise
            if problem:
                raise RouteAbort(problem)
            checked = True
            left = deadline - time.monotonic()
            if left > 0:
                time.sleep(min(POLL_S, left))


def point_at(
    s: Session,
    *,
    x: float,
    y: float,
    z_table_m: float,
    table: dict[str, Any] | None,
    object_height: float = 0.03,
    clearance: float = DEFAULT_CLEARANCE_M,
    dwell_s: float = DEFAULT_DWELL_S,
) -> dict[str, Any]:
    """The dry run of pointing the tip ``clearance`` above an object at (x, y): the plan,
    checked by the node, unpowered; RouteAbort on any refusal. There is no go here: a go is
    run_tool's, bound to a dry run and holding the node's lease."""
    plan = plan_point_at(
        s, x=x, y=y, z_table_m=z_table_m, table=table,
        object_height=object_height, clearance=clearance, dwell_s=dwell_s,
    )  # fmt: skip
    return {"target_xy_m": [x, y], "hover_m": plan.hover_m, "route": describe(plan),
            "plan": plan_record(plan), "dry_run": True}  # fmt: skip


# -- the one way to run it: a dry run, or a go bound to one ----------------------------
#
# The so-arm101 skill's point_at tool and this script's command line both come through
# run_tool(): a go is refused unless a dry run of exactly this motion, on this robot, passed
# in the last DRY_RUN_VALID_S, and it holds the node's motion lease from its first plan to
# its last command.


def dry_run_file(tool: str = "point_at") -> Path:
    """Where ``tool``'s last dry run is remembered (each tool has its own record)."""
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    return tmp / f"so_arm101_{tool}_dry_run_{os.getuid()}.json"


def _write_json_atomically(path: Path, data: Any) -> None:
    """Replace ``path`` in one step, so a reader never sees half of it."""
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))  # strict JSON: no NaN or Infinity
    os.replace(tmp, path)


def write_dry_run(record: dict[str, Any], tool: str = "point_at") -> None:
    """Replace the dry-run record in one step, so a reader never sees half of it."""
    _write_json_atomically(dry_run_file(tool), record)


def claim_dry_run(tool: str = "point_at") -> dict[str, Any] | None:
    """Take the dry-run record, or None. The rename is atomic: of two concurrent gos, one
    gets it and the other finds nothing, so one dry run allows at most one go."""
    path = dry_run_file(tool)
    claimed = path.with_name(f"{path.name}.{uuid.uuid4().hex}.claimed")
    try:
        os.rename(path, claimed)
    except FileNotFoundError:
        return None
    try:
        record = json.loads(claimed.read_text())
    except (OSError, ValueError):
        return None
    finally:
        claimed.unlink(missing_ok=True)
    return record if isinstance(record, dict) else None


def robot_record(s: Session, bridge_id: str) -> dict[str, Any]:
    """The robot a dry run was made for: the node's robot_id, its bridge, arm, rest pose,
    joint ranges and limits (speed cap, margins, floor, tracking). A go must match it."""
    if isinstance(s.capabilities, dict):  # as connect() read them
        caps = {"ok": True, "data": s.capabilities}
    else:
        caps = s.bridge.call("robot.get_capabilities")
    data = (caps.get("data") or {}) if caps.get("ok") else {}
    limits = data.get("limits")
    if not isinstance(limits, dict):
        raise RouteAbort(f"robot.get_capabilities gave no limits: {caps.get('msg')}")
    robot_id = data.get("robot_id")
    if not isinstance(robot_id, str) or not robot_id:
        raise RouteAbort(
            "the node advertises no robot_id, so a dry run cannot be bound to this robot "
            "(another robot behind the same bridge address would pass); nothing was done"
        )
    robot = {"robot_id": robot_id, "bridge": bridge_id, "arm": s.arm, "rest": s.rest,
             "bounds": s.bounds, "limits": limits}  # fmt: skip
    return json.loads(json.dumps(robot))  # as a record holds it


def motion_setup(
    args: dict[str, Any], bridge_id: str, s: Session, z_table: float, table_path: Path,
    table_sha: str | None,
) -> dict[str, Any]:  # fmt: skip
    """Everything a dry run checked and a go would use: the robot (robot_record) and the
    motion (target, object height, dwell, table height and the Part B evidence file's
    content). A go must match it."""
    motion = {"x": float(args["x"]), "y": float(args["y"]),
              "object_height": float(args.get("object_height", OBJECT_HEIGHT_M)),
              "dwell_s": float(args.get("dwell_s", DEFAULT_DWELL_S)),
              "z_table_m": z_table, "table": str(table_path.absolute()),
              "table_sha256": table_sha}  # fmt: skip
    return {"robot": robot_record(s, bridge_id), "motion": json.loads(json.dumps(motion))}


def plan_problem(was: Any, now: dict[str, Any]) -> str | None:
    """Why the plan made now is not the dry run's: every leg's joint goals (gripper
    included), speeds, the holds, the return target, hover and dwell must be identical;
    the start may differ by the joint readings' jitter at rest."""
    if not isinstance(was, dict):
        return "the dry run recorded no plan"
    if set(was) != set(now):
        return "the dry run's plan has other fields"
    for key in sorted(now):
        if key == "start":
            problem = start_problem(was["start"], now["start"])
            if problem:
                return f"the arm is not where it was at the dry run: {problem}"
        elif was[key] != now[key]:
            return f"the plan made now differs from the dry run's ({key})"
    return None


def dry_run_problem(rec: Any, setup: dict[str, Any]) -> str | None:
    """Why the claimed dry-run record does not authorize this go, or None."""
    if not isinstance(rec, dict):
        return "no dry run to go with"
    if not 0 <= time.time() - float(rec.get("time", 0)) <= DRY_RUN_VALID_S:
        return f"the dry run is older than {DRY_RUN_VALID_S / 60:.0f} minutes"
    then = rec.get("setup") or {}
    if then.get("robot") != setup["robot"]:
        return "the dry run was for another robot, bridge or arm setup"
    was, now = dict(then.get("motion") or {}), dict(setup["motion"])
    target_was = [was.pop("x", None), was.pop("y", None)]
    target_now = [now.pop("x"), now.pop("y")]
    if not all(_finite(a) and abs(a - b) <= SAME_TARGET_M
               for a, b in zip(target_was, target_now)):  # fmt: skip
        return "the dry run was for another target"
    if was != now:
        changed = sorted(k for k in set(was) | set(now) if was.get(k) != now.get(k))
        return f"the dry run was for another motion setup ({', '.join(changed)})"
    return None


def run_tool(
    args: dict[str, Any], bridge: Any, bridge_id: str, *, z_table: float, table_path: Path,
    table_label: str = "the table file",
) -> tuple[str, bool]:  # fmt: skip
    """A dry run, or (``args["go"]``) a go bound to one: (message, success)."""
    if not all(_finite(args.get(k)) for k in ("x", "y")):
        return "ERROR: point_at needs numeric x and y (meters)", False
    go = args.get("go", False)
    if not isinstance(go, bool):
        return f"ERROR: go must be true or false, got {go!r}", False
    if not _finite(z_table):
        return "ERROR: point_at needs the table's height in the base frame (m)", False
    try:  # read once: the content checked and the hash recorded are the same bytes
        raw = table_path.read_bytes()
    except FileNotFoundError:
        raw = None
    except OSError as exc:
        return f"ERROR: cannot read {table_label} {table_path}: {exc}", False
    try:
        table = None if raw is None else json.loads(raw)
    except ValueError as exc:
        return f"ERROR: cannot read {table_label} {table_path}: {exc}", False
    table_sha = None if raw is None else hashlib.sha256(raw).hexdigest()
    rec = claim_dry_run() if go else None  # taken first: one dry run, at most one go
    kwargs = {k: args[k] for k in ("object_height", "dwell_s") if k in args}
    try:
        s = Session.connect(bridge, args.get("arm"))
        # A go owns the arm from its first plan to its last command (the node's lease);
        # a dry run powers nothing and takes no lease.
        with s.leased("point_at", LEASE_TTL_S) if go else contextlib.nullcontext():
            setup = motion_setup(args, bridge_id, s, z_table, table_path, table_sha)
            # Planned and checked by the node, unpowered, for a dry run and a go alike.
            plan = plan_point_at(s, x=float(args["x"]), y=float(args["y"]), z_table_m=z_table,
                                 table=table, **kwargs)  # fmt: skip
            record = json.loads(json.dumps(plan_record(plan)))  # as a record holds it
            if not go:
                write_dry_run({"time": time.time(), "setup": setup, "plan": record})
                x, y = plan.target_xy_m
                return (f"DRY RUN (nothing moved): would point at ({x:.3f}, {y:+.3f}) m with "
                        f"the tip {plan.hover_m * 1000:.0f} mm above the table. Route: "
                        f"{'; '.join(describe(plan))}"), True  # fmt: skip
            problem = dry_run_problem(rec, setup) or plan_problem((rec or {}).get("plan"), record)
            if problem:
                return (
                    f"ERROR: {problem}. Run point_at with go false (a dry run) for exactly "
                    f"this motion first; a go needs a matching dry run from the last "
                    f"{DRY_RUN_VALID_S / 60:.0f} minutes, and each dry run allows one go"
                ), False
            t = _execute(s, plan, z_table)  # the very plan just compared with the dry run's
    except RouteAbort as exc:
        return f"ERROR: {exc}", False
    x, y = plan.target_xy_m
    return (f"pointed at ({x:.3f}, {y:+.3f}) m: the tip held at ({t[0]:.3f}, {t[1]:+.3f}) m, "
            f"{t[2] * 1000:.0f} mm above the table; back at rest, torque off"), True  # fmt: skip


def main(argv: list[str] | None = None, bridge: Any = None) -> int:
    """The command line: the same dry run / go as the skill tool (run_tool), never a go of
    its own. A go needs a dry run of exactly this motion first, and the node's lease."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--go", action="store_true",
                   help="move the arm (a designated person must be present); needs a matching "
                        "dry run (run without --go) from the last 10 minutes")  # fmt: skip
    p.add_argument("--arm", help="arm name (default: the only arm)")
    p.add_argument("--bridge", default="http://127.0.0.1:8773")
    p.add_argument("--x", type=float, required=True)
    p.add_argument("--y", type=float, required=True)
    p.add_argument("--object-height", type=float, default=OBJECT_HEIGHT_M)
    p.add_argument("--dwell", type=float, default=DEFAULT_DWELL_S)
    p.add_argument("--z-table", type=float, required=True, help="known table height (m)")
    p.add_argument("--table", type=Path, default=Path("data/stage5/table_height.json"))
    a = p.parse_args(argv)
    args = {"x": a.x, "y": a.y, "object_height": a.object_height, "dwell_s": a.dwell,
            "go": a.go, "arm": a.arm}  # fmt: skip
    out, ok = run_tool(args, bridge or Bridge(a.bridge), a.bridge, z_table=a.z_table,
                       table_path=a.table)  # fmt: skip
    print(out)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
