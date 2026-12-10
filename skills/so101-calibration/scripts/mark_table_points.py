#!/usr/bin/env python3
"""Mark known table points with the gripper tip, as ground truth for table localization.

Supervised motion through the so-arm101 bridge, with the same rules as Parts B and C: a dry
run unless ``--go`` (a designated person at the arm), the arm at rest with torque off to
start, every leg planned by the node before it moves, and any failure or Ctrl-C sends stop
(the abort says whether the node confirmed the hold).

For each point the gripper, pointing down, moves above it, lowers to ``--hover`` above the
table and holds. The tip position is then measured (forward kinematics of the joint angles
read back): that, not the commanded point, is the ground truth. The arm does not move on
until ``--confirm-file`` holds the token printed for that hold: a person marks the table
under the tip and steps away, then the token is written into the file, and the arm rises
and goes to the next point. Nobody is invited in before the node confirms a settled hold
with the tip where it should be, and the hold is watched while the person marks: if the
tip moves more than 2 mm before the token arrives, that mark is not kept and the run
stops. There is no timer that
moves the arm while a hand may be under it; with no confirmation within
``--confirm-timeout`` the run stops and the arm holds.

Results go to ``--out`` (also on an abort, with the points marked so far). Then put the
object on each mark and compare the localization with ``tip_xyz_m``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import secrets
import stat
import sys
import time
from pathlib import Path
from typing import Any, Callable

import so101_kinematics as kin
from handeye_fit import write_json_atomic
from handeye_sweep import SEED, table_problem
from so101_route import Bridge, Leg, RouteAbort, Session, settle

DEFAULT_POINTS_M = [(0.155, 0.02), (0.185, -0.025), (0.215, -0.07), (0.215, 0.02), (0.155, -0.07)]
CLEAR_XY_M = (0.155, 0.000)
CLEARANCE_M = 0.065  # travel height above the table between points (Part C's upper level)
HOVER_M = 0.010  # tip height above the table while a person marks the point
HOVER_RANGE_M = (0.005, 0.05)
REACH_X_M = (0.10, 0.30)
REACH_Y_M = 0.15
SPEED_DEG_S = 12.0
GRIPPER_CLOSED = 1.0
POLL_S = 0.2
CONFIRM_TIMEOUT_MAX_S = 3600.0
HOLD_STATE_READS = 10  # re-reads (POLL_S apart) for the node to report a settled hold
MIN_HOLD_CLEARANCE_M = 0.005  # never invite a person in with the tip closer to the table
HOLD_HEIGHT_TOLERANCE_M = 0.004  # measured hover height vs the commanded one
MAX_CONFIRM_BYTES = 256  # a token is a short line; a longer file never confirms
HOLD_DRIFT_TOLERANCE_M = 0.002  # tip movement while waiting that still keeps the mark


def parse_points(text: str | None) -> list[tuple[float, float]]:
    if text is None:
        return list(DEFAULT_POINTS_M)
    try:
        points = [tuple(float(c) for c in p.split(",")) for p in text.split()]
    except ValueError as e:
        raise SystemExit(f"--points expects 'x,y x,y ...' in metres, got {text!r}") from e
    if not points or any(len(p) != 2 for p in points):
        raise SystemExit(f"--points expects 'x,y x,y ...' in metres, got {text!r}")
    return [(p[0], p[1]) for p in points]


def points_problem(points: list[tuple[float, float]]) -> str | None:
    for x, y in points:
        if not (math.isfinite(x) and math.isfinite(y)):
            return f"point ({x}, {y}) is not finite"
        if not (REACH_X_M[0] <= x <= REACH_X_M[1] and abs(y) <= REACH_Y_M):
            return (
                f"point ({x}, {y}) m is outside the marking area "
                f"(x {REACH_X_M[0]}..{REACH_X_M[1]}, |y| <= {REACH_Y_M})"
            )
    return None


def hover_problem(hover_m: float, z_table_m: float, table: dict[str, Any] | None) -> str | None:
    if not (math.isfinite(hover_m) and HOVER_RANGE_M[0] <= hover_m <= HOVER_RANGE_M[1]):
        return f"--hover must be {HOVER_RANGE_M[0]}..{HOVER_RANGE_M[1]} m, got {hover_m}"
    clear = float((table or {}).get("clear_down_to_m") or 0.0)
    if z_table_m + hover_m < clear:
        return (
            f"the hover height ({(z_table_m + hover_m) * 1000:.1f} mm) is below the height "
            f"Part B verified clear ({clear * 1000:.1f} mm)"
        )
    return None


def build_route(
    s: Session, z_table_m: float, points: list[tuple[float, float]], hover_m: float
) -> tuple[list[Leg], list[int]]:
    """Legs (clear, then above/hold/up per point, then clear) and the indices of the holds."""
    roll = s.rest["wrist_roll"]
    seed = SEED | {"wrist_roll": roll}

    def pose(x: float, y: float, z: float) -> dict[str, float]:
        nonlocal seed
        q = kin.solve_vertical((x, y, z), seed, wrist_roll=roll)
        seed = q
        return q | {"gripper": GRIPPER_CLOSED}

    travel = z_table_m + CLEARANCE_M
    clear = Leg("clear_above_rest", pose(*CLEAR_XY_M, travel), SPEED_DEG_S)
    legs = [clear]
    holds = []
    for k, (x, y) in enumerate(points, start=1):
        legs.append(Leg(f"above_{k}", pose(x, y, travel), SPEED_DEG_S))
        holds.append(len(legs))
        legs.append(Leg(f"hold_{k}", pose(x, y, round(z_table_m + hover_m, 4)), SPEED_DEG_S))
        legs.append(Leg(f"up_{k}", pose(x, y, travel), SPEED_DEG_S))
    legs.append(Leg("back_to_clear", clear.goal, SPEED_DEG_S))
    return legs, holds


def hold_token(k: int) -> str:
    """A fresh acknowledgment for hold k: only this text in the confirm file continues."""
    return f"point-{k}-{secrets.token_hex(3)}"


def same_file(a: Path, b: Path) -> bool:
    return os.path.realpath(a) == os.path.realpath(b)


def paths_problem(confirm: Path, out: Path, table: Path) -> str | None:
    """The confirm file must not be a file this run writes or reads (it would confirm itself)."""
    for other, option in ((out, "--out"), (table, "--table")):
        if same_file(confirm, other):
            return f"--confirm-file must not be the same file as {option} ({other})"
    return None


def timeout_problem(timeout_s: float) -> str | None:
    if not (math.isfinite(timeout_s) and 0 < timeout_s <= CONFIRM_TIMEOUT_MAX_S):
        return f"--confirm-timeout must be 0..{CONFIRM_TIMEOUT_MAX_S:.0f} s, got {timeout_s}"
    return None


def verified_hold(
    s: Session, z_table_m: float, hover_m: float
) -> tuple[dict[str, float], list[float]]:
    """Joints and tip of a hold the node confirms, with the tip where it should be.

    Before anyone is invited to the arm: torque on, not moving, hold confirmed (re-read a
    few times while the node settles), and the measured tip at least MIN_HOLD_CLEARANCE_M
    above the table and within HOLD_HEIGHT_TOLERANCE_M of the hover height.
    """
    st: dict[str, Any] = {}
    for _ in range(HOLD_STATE_READS):
        st = s.state()
        if (
            st.get("torque") is True
            and st.get("moving") is False
            and st.get("hold_confirmed") is True
        ):
            break
        settle(POLL_S)
    else:
        raise RouteAbort(
            f"no confirmed hold (torque {st.get('torque')}, moving {st.get('moving')}, "
            f"hold_confirmed {st.get('hold_confirmed')}); nobody is invited to the arm"
        )
    q = st["joints"]
    tip = [round(v, 5) for v in kin.tip_xyz(q)]
    clearance = tip[2] - z_table_m
    if clearance < MIN_HOLD_CLEARANCE_M or abs(clearance - hover_m) > HOLD_HEIGHT_TOLERANCE_M:
        raise RouteAbort(
            f"the measured tip is {clearance * 1000:.1f} mm above the table, expected "
            f"{hover_m * 1000:.0f} mm (at least {MIN_HOLD_CLEARANCE_M * 1000:.0f}); nobody is "
            "invited to the arm"
        )
    return q, tip


def hold_drift_problem(s: Session, tip: list[float], z_table_m: float) -> str | None:
    """Why the hold measured at ``tip`` no longer stands (one state read), or None."""
    st = s.state()
    if not (
        st.get("torque") is True and st.get("moving") is False and st.get("hold_confirmed") is True
    ):
        return (
            f"the hold was lost while marking (torque {st.get('torque')}, moving "
            f"{st.get('moving')}, hold_confirmed {st.get('hold_confirmed')})"
        )
    now = kin.tip_xyz(st["joints"])
    drift = math.dist(now, tip)
    clearance = now[2] - z_table_m
    if drift > HOLD_DRIFT_TOLERANCE_M or clearance < MIN_HOLD_CLEARANCE_M:
        return (
            f"the tip moved {drift * 1000:.1f} mm while marking (now {clearance * 1000:.1f} mm "
            f"above the table; at most {HOLD_DRIFT_TOLERANCE_M * 1000:.0f} mm is kept)"
        )
    return None


def read_confirmation(path: Path) -> str | None:
    """The confirm file's text, read without ever blocking; only a regular file counts.

    A named pipe (or a device) at the path would block an ordinary open() or read() until
    a writer appears, and the hold would go unwatched meanwhile. It is opened non-blocking
    and anything but a regular file (pipe, directory, device, socket) is ignored.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        data = os.read(fd, MAX_CONFIRM_BYTES + 1)
    except OSError:
        return None
    finally:
        os.close(fd)
    if len(data) > MAX_CONFIRM_BYTES:  # too long: a token may only be a prefix of it
        return None
    return data.decode("utf-8", errors="replace").strip()


def wait_for_confirmation(
    path: Path, token: str, timeout_s: float, check_hold: Callable[[], None]
) -> None:
    """Return once ``path`` holds exactly ``token`` (then remove it); never move meanwhile.

    The caller removes any earlier file before showing the token, so nothing written
    before this hold (during travel, or for another point) can confirm it. ``check_hold``
    raises if the hold no longer stands; it runs at every poll and once more when the token
    arrives, so a mark is kept only if the tip stayed put until it was confirmed. The
    deadline is checked before and after every step that does I/O (a bridge state read, the
    file read), so nothing starts once it has passed; the token counts only if its read and
    that last hold check both finished before it. The read never blocks.
    """
    deadline = time.monotonic() + timeout_s

    def expire() -> None:
        if time.monotonic() >= deadline:
            raise RouteAbort(f"no confirmation ({token!r} in {path}) within {timeout_s:.0f} s")

    while True:
        expire()
        check_hold()
        expire()
        text = read_confirmation(path)
        expire()
        if text == token:
            check_hold()
            expire()
            path.unlink()
            return
        time.sleep(POLL_S)


def run(
    s: Session,
    *,
    go: bool,
    z_table_m: float,
    points: list[tuple[float, float]],
    hover_m: float,
    confirm: Path,
    confirm_timeout_s: float,
    out: Path,
    settle_s: float = 0.4,
) -> dict[str, Any]:
    start = s.require_at_rest_with_torque_off()["joints"]
    legs, holds = build_route(s, z_table_m, points, hover_m)
    problems = s.check(start, legs)
    if problems:
        raise RouteAbort("route refused before moving:\n  " + "\n  ".join(problems))
    route = [f"{leg.label}: tip {[round(v, 3) for v in kin.tip_xyz(leg.goal)]}" for leg in legs]
    result: dict[str, Any] = {"z_table_m": z_table_m, "hover_m": hover_m, "route": route}
    if not go:
        return result | {"dry_run": True}

    marked: list[dict[str, Any]] = []  # confirmed by the person only
    record = result | {
        "status": "in_progress",
        "points": marked,
        "pending": None,  # the hold waiting for confirmation, not yet a mark
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    write_json_atomic(out, record)

    def on_abort(event: dict[str, Any]) -> None:
        write_json_atomic(out, record | {"status": "aborted", "abort": event})

    confirm.unlink(missing_ok=True)  # a leftover file must not skip the first point
    with s.guarded(on_abort=on_abort):
        s.enable_torque()  # inside the cleanup scope: a lost reply may still power the arm
        for i, leg in enumerate(legs):
            s.run_leg(leg)
            if i not in holds:
                continue
            settle(settle_s)
            q, tip = verified_hold(s, z_table_m, hover_m)
            k = holds.index(i)
            record["pending"] = {
                "point": k + 1,
                "target_xy_m": list(points[k]),
                "tip_xyz_m": tip,
                "q_meas_deg": q,
            }
            write_json_atomic(out, record)
            token = hold_token(k + 1)
            confirm.unlink(missing_ok=True)  # nothing from before this hold counts
            print(
                f"HOLDING at point {k + 1}: tip ({tip[0]:.4f}, {tip[1]:.4f}) m, "
                f"{tip[2] * 1000:.1f} mm up. Mark the table under the tip, step away, then "
                f"write {token} into {confirm} to continue.",
                flush=True,
            )

            def check_hold(k: int = k, tip: list[float] = tip) -> None:
                problem = hold_drift_problem(s, tip, z_table_m)
                if problem:
                    record["pending"]["invalid"] = problem
                    raise RouteAbort(f"point {k + 1}: {problem}; the mark is not recorded")

            wait_for_confirmation(confirm, token, confirm_timeout_s, check_hold)
            marked.append(record["pending"])
            record["pending"] = None
            write_json_atomic(out, record)
        s.finish_at_rest()
    done = record | {
        "status": "done",
        "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    write_json_atomic(out, done)
    return done | {"dry_run": False}


def main(argv: list[str] | None = None, bridge: Any = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--go", action="store_true", help="move the arm (a designated person must be present)"
    )
    p.add_argument("--arm", help="arm name (default: the only arm)")
    p.add_argument("--bridge", default="http://127.0.0.1:8773")
    p.add_argument("--z-table", type=float, required=True, help="known table height (m)")
    p.add_argument("--table", type=Path, default=Path("data/stage5/table_height.json"))
    p.add_argument("--points", help="'x,y x,y ...' in metres (default: 5 points over the grid)")
    p.add_argument("--hover", type=float, default=HOVER_M, help="tip height while marking (m)")
    p.add_argument("--confirm-file", type=Path, default=Path("data/localization/mark_next"))
    p.add_argument("--confirm-timeout", type=float, default=600.0, help="seconds per point")
    p.add_argument("--out", type=Path, default=Path("data/localization/marked_points.json"))
    args = p.parse_args(argv)

    # -- everything below is checked before the arm can move ----------------
    points = parse_points(args.points)
    table = json.loads(args.table.read_text()) if args.table.is_file() else None
    problem = (
        points_problem(points)
        or table_problem(table, args.z_table)
        or hover_problem(args.hover, args.z_table, table)
        or timeout_problem(args.confirm_timeout)
        or paths_problem(args.confirm_file, args.out, args.table)
    )
    if problem:
        print(f"ABORT before any motion: {problem}")
        return 1
    try:
        s = Session.connect(bridge or Bridge(args.bridge), args.arm)
        result = run(
            s,
            go=args.go,
            z_table_m=args.z_table,
            points=points,
            hover_m=args.hover,
            confirm=args.confirm_file,
            confirm_timeout_s=args.confirm_timeout,
            out=args.out,
        )
    except RouteAbort as e:
        print(f"ABORT: {e}")
        return 1
    if result["dry_run"]:
        print("[DRY-RUN] nothing moved. Route (each leg is also planned by the node first):")
        print("\n".join(f"  {line}" for line in result["route"]))
        return 0
    print(f"DONE: {len(result['points'])} points marked -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
