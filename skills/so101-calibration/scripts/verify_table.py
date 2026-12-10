# Copyright 2026 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Derived from Google's measure_table.py (descent plan, 3 mm steps, 4-probe baseline and the
# sag / load / stall contact rules). Changed for octos-robot-skills: motion only through the
# so-arm101 bridge, and no touch-down: the descent stops above the node's TCP floor. See
# ../NOTICE.
"""Part B (no-touch): check that the space over the table is clear, without touching it.

The so-arm101 node refuses any tip below its floor (TCP_Z_FLOOR_M, 5 mm above the arm's
mounting surface), and this skill does not change that. So instead of probing down until
contact, as Google's Part B does, this only checks clearance: the gripper, pointing down
over the table patch,
descends in 3 mm steps to just above the floor while sag (commanded - measured tip height)
and load (sum of |load| on shoulder_lift, elbow_flex, wrist_flex) are compared with a
baseline from the first 4 probes. If contact shows up on the way down (Google's thresholds),
the table is higher than assumed: the run stops descending, records the height, and exits
2. With no contact it records ``status: clear`` and ``clear_down_to_m`` (the last probe) and
exits 0. That is a bound (the table is at or below it), not a measurement: Part C needs the
known table height (``--z-table``, e.g. 0 when the arm is clamped on the table top).

Dry run by default: checks the whole route against the node's rules and prints it; moves
nothing. ``--go`` runs it (a designated person must be at the arm). Start condition: the arm
at rest with torque off. End: back to rest (planned), torque off. Any failure or Ctrl-C
after the torque request sends stop; the abort says whether the node confirmed the hold.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path
from typing import Any

import numpy as np
import so101_kinematics as kin
from handeye_fit import write_json_atomic
from so101_route import Bridge, Leg, RouteAbort, Session, settle

# Google's table_touchdown settings (patch, 3 mm steps, <= 12 deg/s, contact thresholds),
# moved into base_link (table = mounting surface = 0).
PATCH_XY_M = (0.200, 0.000)
CLEAR_XY_M = (0.155, 0.000)
Z_APPROACH_M = 0.040
Z_DESCENT_START_M = 0.030
STEP_M = 0.003
FLOOR_MARGIN_M = 0.003  # stop this far above the node's floor
SPEED_DEG_S = 12.0
GRIPPER_CLOSED = 1.0  # percent open
BASELINE_PROBES = 4
MIN_SAG_INCREASE_M = 0.0028
MIN_LOAD_INCREASE_PCT = 11.0  # Google's 110 raw Present_Load units (0.1 % each)
MIN_STALL_STEPS = 2
STALL_Z_DROP_M = 0.0006
LOAD_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
SEED = {"shoulder_pan": -15.0, "shoulder_lift": -20.0, "elbow_flex": 42.0, "wrist_flex": 68.0}


def build_route(s: Session) -> tuple[list[Leg], list[float]]:
    """Legs rest -> clear -> hover -> descent probes, and the probe heights."""
    roll = s.rest["wrist_roll"]
    seed = SEED | {"wrist_roll": roll}

    def pose(x: float, y: float, z: float) -> dict[str, float]:
        return kin.solve_vertical((x, y, z), seed, wrist_roll=roll) | {"gripper": GRIPPER_CLOSED}

    if s.floor_m is None:
        raise RouteAbort("the node reports no TCP floor; refusing a no-touch descent without one")
    z_stop = s.floor_m + FLOOR_MARGIN_M
    heights = []
    z = Z_DESCENT_START_M
    while z >= z_stop - 1e-9:
        heights.append(round(z, 4))
        z -= STEP_M
    if len(heights) <= BASELINE_PROBES:
        raise RouteAbort("the descent is too short for a baseline above the floor")
    legs = [
        Leg("clear_above_rest", pose(*CLEAR_XY_M, Z_APPROACH_M), SPEED_DEG_S),
        Leg("hover_above_patch", pose(*PATCH_XY_M, Z_APPROACH_M), SPEED_DEG_S),
    ]
    legs += [
        Leg(f"probe_{i + 1}_z{h * 1000:.0f}mm", pose(*PATCH_XY_M, h), SPEED_DEG_S)
        for i, h in enumerate(heights)
    ]
    return legs, heights


def contact_check(probes: list[dict[str, Any]]) -> str | None:
    """Google's contact rules on the probes so far (the newest last)."""
    if len(probes) <= BASELINE_PROBES:
        return None
    base = probes[:BASELINE_PROBES]
    p = probes[-1]
    sag_excess = p["sag_m"] - float(np.mean([b["sag_m"] for b in base]))
    if sag_excess >= MIN_SAG_INCREASE_M:
        return f"sag {sag_excess * 1000:.1f} mm above baseline"
    loads = [b["load_pct"] for b in base]
    if p["load_pct"] is not None and None not in loads:
        load_excess = p["load_pct"] - float(np.mean(loads))
        if load_excess >= MIN_LOAD_INCREASE_PCT:
            return f"load {load_excess:.1f} % above baseline"
    stalls = 0
    for prev, cur in zip(probes[BASELINE_PROBES - 1 : -1], probes[BASELINE_PROBES:]):
        stalls = stalls + 1 if prev["z_meas_m"] - cur["z_meas_m"] < STALL_Z_DROP_M else 0
    if stalls >= MIN_STALL_STEPS:
        return f"tip stopped descending for {stalls} steps"
    return None


def run(s: Session, *, go: bool, settle_s: float = 0.2) -> dict[str, Any]:
    start = s.require_at_rest_with_torque_off()["joints"]
    legs, heights = build_route(s)
    problems = s.check(start, legs)
    plan_lines = [f"{leg.label}: tip z {kin.tip_xyz(leg.goal)[2] * 1000:.1f} mm" for leg in legs]
    if problems:
        raise RouteAbort("route refused before moving:\n  " + "\n  ".join(problems))
    result: dict[str, Any] = {
        "mode": "no-touch",
        "patch_xy_m": list(PATCH_XY_M),
        "floor_m": s.floor_m,
        "probe_heights_m": heights,
        "route": plan_lines,
    }
    if not go:
        return result | {"dry_run": True}

    probes: list[dict[str, Any]] = []
    contact = None
    with s.guarded():
        s.enable_torque()  # inside the cleanup scope: a lost reply may still have powered the arm
        for leg in legs[:2]:
            s.run_leg(leg)
        hover = legs[1]
        for leg, z_cmd in zip(legs[2:], heights):
            s.run_leg(leg)
            settle(settle_s)
            st = s.state()
            z_meas = kin.tip_xyz(st["joints"])[2]
            loads = st.get("load") or {}
            load_vals = [loads.get(j) for j in LOAD_JOINTS]
            probes.append(
                {
                    "probe": len(probes) + 1,
                    "z_cmd_m": z_cmd,
                    "z_meas_m": round(z_meas, 5),
                    "sag_m": round(z_cmd - z_meas, 5),
                    "load_pct": None
                    if None in load_vals
                    else round(sum(abs(v) for v in load_vals), 1),
                    "joints": st["joints"],
                }
            )
            contact = contact_check(probes)
            if contact:
                break
        s.run_leg(Leg("back_up_to_hover", hover.goal, hover.speed_deg_s))
        s.run_leg(Leg("back_to_clear", legs[0].goal, legs[0].speed_deg_s))
        s.finish_at_rest()

    # A descent without contact only proves the space is clear down to its last probe: it is
    # a bound on the table height (table <= that height), not a measurement of it.
    last = probes[-1]["z_meas_m"]
    return result | {
        "dry_run": False,
        "status": "contact" if contact else "clear",
        "contact_detected": contact is not None,
        "contact_reason": contact,
        "contact_z_m": last if contact else None,
        "clear_down_to_m": None if contact else last,
        "probes": probes,
        "checked_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }


def main(argv: list[str] | None = None, bridge: Any = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--go", action="store_true", help="move the arm (a designated person must be present)"
    )
    p.add_argument("--arm", help="arm name (default: the only arm)")
    p.add_argument("--bridge", default="http://127.0.0.1:8773")
    p.add_argument("--out", type=Path, default=Path("data/stage5/table_height.json"))
    args = p.parse_args(argv)
    if args.go:
        # A new live check first invalidates any earlier result, so Part C can never use a
        # stale "clear" if this run fails or is killed.
        stamp = {"started_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
        write_json_atomic(args.out, {"status": "in_progress", **stamp})
    try:
        s = Session.connect(bridge or Bridge(args.bridge), args.arm)
        result = run(s, go=args.go)
    except RouteAbort as e:
        if args.go:
            write_json_atomic(args.out, {"status": "aborted", "reason": str(e), **stamp})
        print(f"ABORT: {e}")
        return 1
    if result["dry_run"]:
        print(
            "[DRY-RUN] nothing moved. Route (each leg is also planned by the node before it moves):"
        )
        print("\n".join(f"  {line}" for line in result["route"]))
        return 0
    write_json_atomic(args.out, result)
    if result["contact_detected"]:
        print(
            f"CONTACT at z = {result['contact_z_m'] * 1000:.1f} mm ({result['contact_reason']}): "
            "something is higher than expected over the patch. "
            f"Recorded in {args.out}; check the setup before Part C."
        )
        return 2
    print(
        f"CLEAR down to {result['clear_down_to_m'] * 1000:.1f} mm over the patch -> {args.out}. "
        "This bounds the table height; give the known height to Part C with --z-table."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
