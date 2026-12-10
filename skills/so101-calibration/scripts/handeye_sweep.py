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
# Derived from Google's calibrate_handeye.py (grid of vertical poses at two clearances above
# the table, serpentine order, measured-FK tip with the detected marker pixel per pose, abort
# after 3 consecutive detector misses). Changed for octos-robot-skills: motion only through
# the so-arm101 bridge; samples recorded with their image size and fitted by handeye_fit.py.
# See ../NOTICE.
"""Part C: the hand-eye sweep (moves the arm), then the fit (handeye_fit.py).

The gripper, pointing down, visits Google's grid of 9 (x, y) points at 0.035 m and 0.065 m
above the table (serpentine order). At each pose the measured joints give the tip position
(forward kinematics of the node's URDF chain) and the overhead camera gives the marker
pixel (detect_marker.py). Samples are logged to a run log of its own and, after the
arm is back at rest with torque off, fitted with ``handeye_fit.py``.

Dry run by default: checks the whole route against the node's rules and prints it; moves
nothing. ``--go`` runs it (a designated person must be at the arm). Start condition: the arm
at rest with torque off. Before any motion it checks the Part B result (``status: clear``,
consistent with the known ``--z-table``) and the camera (intrinsics for this device and image
size, one test frame). Any failure or Ctrl-C after the torque request sends stop; the abort
says whether the node confirmed the hold. Three detector misses in a row end the sweep and
return the arm to rest; an early-ended sweep is not fitted unless ``--accept-partial``. Every
run writes its own log. ``--no-camera`` rehearses the motion only (simulation backends).
"""

from __future__ import annotations

import argparse
import datetime as dt
import functools
import hashlib
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import so101_kinematics as kin
from so101_route import Bridge, Leg, RouteAbort, Session, settle

# Google's handeye_calib settings, in base_link (table = z_table_m, 0 by default).
GRID_XY_M = [
    (0.155, 0.02),
    (0.155, -0.025),
    (0.155, -0.07),
    (0.185, -0.07),
    (0.185, -0.025),
    (0.185, 0.02),
    (0.215, 0.02),
    (0.215, -0.025),
    (0.215, -0.07),
]
CLEARANCES_M = (0.035, 0.065)
CLEAR_XY_M = (0.155, 0.000)
SPEED_DEG_S = 15.0
GRIPPER_CLOSED = 1.0
MAX_CONSECUTIVE_MISSES = 3
SEED = {"shoulder_pan": 0.0, "shoulder_lift": -35.0, "elbow_flex": 55.0, "wrist_flex": 70.0}

# locate(pose_idx) -> {"marker_uv_px": [u, v], "image_size": [w, h], ...} or None (no marker)
Locator = Callable[[int], "dict[str, Any] | None"]


def build_route(s: Session, z_table_m: float) -> list[tuple[Leg, dict[str, Any] | None]]:
    """(leg, grid info) pairs: clear above rest, then every grid pose (info None for transit)."""
    roll = s.rest["wrist_roll"]
    seed = SEED | {"wrist_roll": roll}
    route: list[tuple[Leg, dict[str, Any] | None]] = []
    clear = kin.solve_vertical((*CLEAR_XY_M, z_table_m + CLEARANCES_M[-1]), seed, wrist_roll=roll)
    route.append((Leg("clear_above_rest", clear | {"gripper": GRIPPER_CLOSED}, SPEED_DEG_S), None))
    idx = 0
    for level, dz in enumerate(CLEARANCES_M):
        if dz <= 0.030:
            raise RouteAbort(f"clearance {dz} m is too close to the table")
        xy = GRID_XY_M if level % 2 == 0 else list(reversed(GRID_XY_M))
        for x, y in xy:
            idx += 1
            target = (x, y, round(z_table_m + dz, 4))
            pose = kin.solve_vertical(target, seed, wrist_roll=roll)
            seed = pose
            leg = Leg(f"grid_pose_{idx}", pose | {"gripper": GRIPPER_CLOSED}, SPEED_DEG_S)
            route.append(
                (leg, {"pose_idx": idx, "target_tip_xyz_m": list(target), "clearance_m": dz})
            )
    return route


def camera_locator(
    device: str, controls: list[str], size: tuple[int, int], config: Path
) -> Locator:
    """Grab a fresh overhead frame and run the two-cue detector (detect_marker.py)."""
    import detect_marker as dm

    cfg = json.loads(config.read_text())

    def locate(pose_idx: int) -> dict[str, Any] | None:
        frame = dm.grab_frame(device, size, controls, warmup=5)  # checks the frame size
        res = dm.detect_gripper_marker(frame, cfg)
        if not res["detected"]:
            return None
        best = res["accepted"][0]
        return {
            "marker_uv_px": best["centroid_px"],
            "white_surround_fraction": best["white_surround_fraction"],
            "image_size": [int(frame.shape[1]), int(frame.shape[0])],
        }

    return locate


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


INTRINSIC_MODELS = {"standard": (4, 5, 8, 12, 14), "rational": (4, 5, 8, 12, 14), "fisheye": (4,)}


def intrinsics_problem(data: dict[str, Any], size: tuple[int, int]) -> str | None:
    """Everything the fit will need from the intrinsics, checked before the arm moves."""
    import numpy as np

    model = data.get("model")
    if model not in INTRINSIC_MODELS:
        return f"unknown lens model {model!r}"
    try:
        k = np.array(data["camera_matrix"], dtype=float)
        d = np.array(data["dist_coeffs"], dtype=float).ravel()
    except (KeyError, TypeError, ValueError) as e:
        return f"camera matrix or distortion coefficients unreadable: {e}"
    if k.shape != (3, 3) or not np.all(np.isfinite(k)):
        return f"camera matrix must be a finite 3x3 matrix, got shape {k.shape}"
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    if fx <= 0 or fy <= 0 or not (0 < cx < size[0] and 0 < cy < size[1]):
        return f"implausible camera matrix (fx {fx}, fy {fy}, cx {cx}, cy {cy})"
    if not np.allclose(k[2], [0, 0, 1]) or k[1, 0] != 0:
        return "camera matrix must have [0, 0, 1] as its last row"
    if d.size not in INTRINSIC_MODELS[model] or not np.all(np.isfinite(d)):
        return f"{d.size} distortion coefficients do not fit the {model} model, or are not finite"
    return None


def table_problem(table: dict[str, Any] | None, z_table_m: float) -> str | None:
    """Part C needs a Part B result that says the space is clear, consistent with z_table_m."""
    if not _finite(z_table_m):
        return f"--z-table must be a finite number of metres, got {z_table_m!r}"
    if table is None:
        return "no Part B result: run verify_table.py first"
    if table.get("status") != "clear":
        return (
            f"Part B did not end clear (status {table.get('status')!r}"
            + (
                f", contact at {table['contact_z_m'] * 1000:.1f} mm"
                if table.get("contact_z_m")
                else ""
            )
            + "): check the setup and run Part B again"
        )
    if not _finite(table.get("clear_down_to_m")):
        return f"the Part B result has no finite clear_down_to_m ({table.get('clear_down_to_m')!r})"
    clear = float(table["clear_down_to_m"])
    if z_table_m > clear:
        return (
            f"--z-table {z_table_m * 1000:.1f} mm is above the height Part B verified clear "
            f"({clear * 1000:.1f} mm): the table cannot be there"
        )
    if z_table_m + min(CLEARANCES_M) < clear:
        return (
            f"the lowest sweep pose ({(z_table_m + min(CLEARANCES_M)) * 1000:.1f} mm) is below the "
            f"height Part B verified clear ({clear * 1000:.1f} mm)"
        )
    return None


def camera_problem(
    intrinsics: Path, device: str, size: tuple[int, int]
) -> tuple[str | None, dict[str, Any], bytes]:
    """Validate the intrinsics for this capture before any motion.

    Returns (problem, record, snapshot): the snapshot is the exact bytes that were checked;
    the run writes them next to its log and the fit uses that copy, so a file replaced
    during the sweep cannot change the result.
    """
    import handeye_fit
    import numpy as np

    if not intrinsics.is_file():
        return f"no camera intrinsics at {intrinsics}", {}, b""
    snapshot = intrinsics.read_bytes()
    try:
        recorded = json.loads(snapshot)
    except ValueError as e:
        return f"camera intrinsics {intrinsics} unreadable: {e}", {}, b""
    problem = intrinsics_problem(recorded, size)
    record = {
        "intrinsics": str(intrinsics),
        "intrinsics_sha256": hashlib.sha256(snapshot).hexdigest(),
        "intrinsics_device": recorded.get("device"),
        "intrinsics_image_size": recorded.get("image_size"),
        "device": device,
        "image_size": list(size),
    }
    if problem:
        return f"camera intrinsics {intrinsics}: {problem}", record, b""
    if list(recorded.get("image_size") or []) != list(size):
        return (
            (
                f"intrinsics are for {recorded.get('image_size')}, the capture is "
                f"{size[0]}x{size[1]}"
            ),
            record,
            b"",
        )
    if recorded.get("device") and recorded["device"] != device:
        return f"intrinsics were made for {recorded['device']}, not {device}", record, b""
    try:  # the same OpenCV call the fit makes, on the image centre
        intr = handeye_fit.intrinsics_from_record(
            recorded | {"source": str(intrinsics), "sha256": ""}
        )
        out = handeye_fit.undistort_pixels(np.array([[size[0] / 2, size[1] / 2]]), intr)
        if not np.all(np.isfinite(out)):
            raise ValueError("non-finite result")
    except Exception as e:  # noqa: BLE001
        return f"camera intrinsics {intrinsics} cannot undistort a pixel: {e}", record, b""
    return None, record, snapshot


def new_log_path(out_dir: Path, rehearsal: bool) -> Path:
    """A log file of its own for every run, so a later run never replaces earlier evidence."""
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    kind = "rehearsal" if rehearsal else "sweep"
    path = out_dir / f"handeye_{kind}_{stamp}.jsonl"
    n = 1
    while path.exists():
        n += 1
        path = out_dir / f"handeye_{kind}_{stamp}_{n}.jsonl"
    return path


def run(
    s: Session,
    *,
    go: bool,
    z_table_m: float,
    locate: Locator | None,
    log_path: Path,
    start_info: dict[str, Any] | None = None,
    settle_s: float = 0.4,
) -> dict[str, Any]:
    start = s.require_at_rest_with_torque_off()["joints"]
    route = build_route(s, z_table_m)
    legs = [leg for leg, _ in route]
    problems = s.check(start, legs)
    if problems:
        raise RouteAbort("route refused before moving:\n  " + "\n  ".join(problems))
    lines = [f"{leg.label}: tip {[round(v, 3) for v in kin.tip_xyz(leg.goal)]}" for leg in legs]
    result: dict[str, Any] = {"z_table_m": z_table_m, "route": lines, "grid_poses": len(route) - 1}
    if not go:
        return result | {"dry_run": True}

    log_path.parent.mkdir(parents=True, exist_ok=True)
    samples: list[dict[str, Any]] = []
    misses = 0
    ended_early = None
    with log_path.open("x") as log:  # never replaces an earlier run's evidence

        def write(event: dict[str, Any]) -> None:
            log.write(json.dumps(event) + "\n")
            log.flush()

        write(
            {
                "event": "start",
                "z_table_m": z_table_m,
                "arm": s.arm,
                "utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                **(start_info or {}),
            }
        )
        with s.guarded(on_abort=write):
            s.enable_torque()  # inside the cleanup scope: a lost reply may still power the arm
            for leg, info in route:
                s.run_leg(leg)
                if info is None or locate is None:
                    continue
                settle(settle_s)
                q_meas = s.state()["joints"]
                found = locate(info["pose_idx"])  # camera errors end up in guarded()
                if found is None:
                    misses += 1
                    write({"event": "detector_miss", "pose_idx": info["pose_idx"]})
                    if misses >= MAX_CONSECUTIVE_MISSES:
                        ended_early = f"{misses} detector misses in a row"
                        break
                    continue
                misses = 0
                sample = (
                    info
                    | found
                    | {
                        "q_meas_deg": q_meas,
                        "tip_xyz_m": [round(v, 5) for v in kin.tip_xyz(q_meas)],
                    }
                )
                samples.append(sample)
                write({"event": "calibration_sample", **sample})
            s.run_leg(Leg("back_to_clear", legs[0].goal, SPEED_DEG_S))
            s.finish_at_rest()
        write({"event": "end", "samples": len(samples), "ended_early": ended_early})
    return result | {"dry_run": False, "samples": len(samples), "ended_early": ended_early}


def main(
    argv: list[str] | None = None,
    bridge: Any = None,
    locate: Locator | None = None,
    grab: Callable[[], Any] | None = None,
) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--go", action="store_true", help="move the arm (a designated person must be present)"
    )
    p.add_argument("--arm", help="arm name (default: the only arm)")
    p.add_argument("--bridge", default="http://127.0.0.1:8773")
    p.add_argument(
        "--z-table",
        type=float,
        required=True,
        help="known table height (m, base_link), e.g. 0 for an arm clamped on the table top",
    )
    p.add_argument(
        "--table",
        type=Path,
        default=Path("data/stage5/table_height.json"),
        help="Part B result; must be 'clear' and consistent with --z-table",
    )
    p.add_argument("--device", help="overhead camera (/dev/v4l/by-id/...)")
    p.add_argument("--ctrl", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    p.add_argument(
        "--marker-config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "config" / "marker_detect.json",
    )
    p.add_argument("--camera", type=Path, help="camera_<name>.json (required unless --no-camera)")
    p.add_argument("--no-camera", action="store_true", help="rehearse the motion only (simulation)")
    p.add_argument(
        "--mount-z-offset",
        type=float,
        help="marker height above the gripper tip (m), measured on this arm with the gripper "
        "pointing down; required with a camera (Google's mount: 0.098)",
    )
    p.add_argument(
        "--accept-partial",
        action="store_true",
        help="fit and publish even if the sweep ended early (otherwise it does not publish)",
    )
    p.add_argument(
        "--reg-lambda",
        type=float,
        default=1.0,
        help="Tikhonov weight for the fit (default 1, validated on known table points; "
        "Google's 500 biases table points by up to ~1-2 cm)",
    )
    p.add_argument("--out-dir", type=Path, default=Path("data/stage5"))
    p.add_argument("--calibration", type=Path, default=Path("config/handeye_calibration.json"))
    args = p.parse_args(argv)
    size = (int(args.size[0]), int(args.size[1]))

    # -- everything below is checked before the arm can move ----------------
    table = json.loads(args.table.read_text()) if args.table.is_file() else None
    problem = table_problem(table, args.z_table)
    if problem:
        print(f"ABORT before any motion: {problem}")
        return 1
    reference = None  # the frame grabbed to check the camera, kept as the sweep's reference
    start_info: dict[str, Any] = {
        "table_evidence": str(args.table),
        "table_status": table["status"],
        "table_clear_down_to_m": table["clear_down_to_m"],
    }
    if not args.no_camera:
        from handeye_fit import mount_problem, reg_lambda_problem  # same rules as the fit

        problem = mount_problem(args.mount_z_offset) or reg_lambda_problem(args.reg_lambda)
        if problem:
            print(f"ABORT before any motion: {problem}")
            return 1
        start_info["mount_z_offset_m"] = args.mount_z_offset
        start_info["reg_lambda"] = args.reg_lambda
        if not args.device or not args.camera:
            print(
                "ABORT before any motion: give --device and --camera (intrinsics), "
                "or --no-camera for a motion rehearsal"
            )
            return 1
        problem, cam, snapshot = camera_problem(args.camera, args.device, size)
        if problem:
            print(f"ABORT before any motion: {problem}")
            return 1
        start_info |= {"camera": cam, "controls": args.ctrl}
        if grab is None and locate is None:
            import detect_marker as dm

            grab = functools.partial(dm.grab_frame, args.device, size, args.ctrl, warmup=5)
        if locate is None:
            locate = camera_locator(args.device, args.ctrl, size, args.marker_config)
        if grab is not None:
            try:  # one test frame: the camera opens, the controls apply, the size is right
                reference = grab()
            except (SystemExit, Exception) as e:  # noqa: BLE001
                print(f"ABORT before any motion: camera check failed: {e}")
                return 1
    log_path = new_log_path(args.out_dir, rehearsal=args.no_camera)
    intrinsics_used = None
    if args.go and not args.no_camera:
        # The exact intrinsics checked above, frozen next to this run's log; the fit uses them.
        intrinsics_used = log_path.with_suffix(".intrinsics.json")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        with intrinsics_used.open("xb") as f:
            f.write(snapshot)
        start_info["camera"]["intrinsics_snapshot"] = str(intrinsics_used)
        if reference is not None:
            # The camera position this sweep calibrates, before the arm moves: table points
            # are later accepted only from a frame taken at this same position.
            import cv2

            ok, png = cv2.imencode(".png", reference)
            if not ok:
                print("ABORT before any motion: the reference frame could not be encoded")
                return 1
            reference_path = log_path.with_suffix(".reference.png")
            with reference_path.open("xb") as f:
                f.write(png.tobytes())
            start_info["camera"]["reference_frame"] = str(reference_path.resolve())
            start_info["camera"]["reference_frame_sha256"] = hashlib.sha256(
                png.tobytes()
            ).hexdigest()
    try:
        s = Session.connect(bridge or Bridge(args.bridge), args.arm)
        result = run(
            s,
            go=args.go,
            z_table_m=args.z_table,
            locate=None if args.no_camera else locate,
            log_path=log_path,
            start_info=start_info,
        )
    except RouteAbort as e:
        print(f"ABORT: {e}")
        return 1
    if result["dry_run"]:
        print(
            f"[DRY-RUN] nothing moved. {result['grid_poses']} grid poses "
            f"at z_table = {args.z_table:+.4f} m:"
        )
        print("\n".join(f"  {line}" for line in result["route"]))
        return 0
    print(
        f"sweep done: {result['samples']} samples -> {log_path}"
        + (f" (ended early: {result['ended_early']})" if result["ended_early"] else "")
    )
    if args.no_camera:
        return 0
    if result["ended_early"] and not args.accept_partial:
        print(
            f"NOT FITTED: the sweep ended early ({result['ended_early']}); "
            f"{args.calibration} is unchanged. Re-run, or fit this log explicitly with "
            "--accept-partial."
        )
        return 1
    import handeye_fit

    return handeye_fit.main(
        [
            "fit",
            "--samples",
            str(log_path),
            "--z-table",
            str(args.z_table),
            "--camera",
            str(intrinsics_used),  # the snapshot checked before motion, not the live file
            "--mount-z-offset",
            str(args.mount_z_offset),
            "--reg-lambda",
            str(args.reg_lambda),
            "--out",
            str(args.calibration),
        ]
    )


if __name__ == "__main__":
    sys.exit(main())
