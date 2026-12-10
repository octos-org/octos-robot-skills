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
# Modified for octos-robot-skills: fit_projective_handeye and pixel_to_world_at_z come
# from Google's calibrate_handeye.py; added hold-out error, acceptance check, optional
# undistortion with camera intrinsics and an unproject command. See ../NOTICE.
"""Offline 3D hand-eye fit for a fixed/overhead camera (Part C of the skill, no motion).

Fits Google's perspective-regularised 3x4 projective matrix M that maps the gripper
tip in the robot base frame to the marker's pixel in the overhead image:

    [u*w, v*w, w]^T = M @ [X_tip, Y_tip, Z_tip, 1]^T,   with M[2, 3] = 1

from samples recorded by the hand-eye sweep (each: ``tip_xyz_m`` from forward
kinematics and ``marker_uv_px`` from detect_marker.py). A 3x4 projective matrix
models a pinhole camera, so for a lens with real distortion pass ``--camera
camera_overhead.json``: marker pixels are first mapped to an ideal pinhole image
with the same camera matrix, and ``unproject`` applies the same correction.

M maps the *tip* to the *marker* pixel, and the marker sits ``mount_z_offset_m`` above the
tip (the gripper points down in every pose). An object point at height z therefore
appears where the marker would be with the tip at z - mount_z_offset_m: that is the plane
``unproject`` intersects. Measure the offset on the arm (Google's mount: 0.098 m, the
wrist-roll origin). On one real setup (marker 75 mm above the tip) ignoring it moved table
objects by 4-12 mm, and using 0.098 instead moved them by 1-4 mm.

  fit        fit M from samples, check the acceptance criteria, write the calibration
  unproject  pixel (u, v) -> robot (X, Y) of an object point at height z (default: table)
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Acceptance criteria of the skill (Google's SKILL.md, step 4).
MAX_RMSE_REPROJECTION_PX = 8.0
MAX_HOLDOUT_REPROJECTION_PX = 15.0
MAX_RMSE_LOCALIZATION_MM = 3.0
MIN_SAMPLES = 8
# The tips must spread in all three directions, or the 3x4 projection is not determined
# (e.g. a sweep at a single height): the smallest principal standard deviation of the tip
# positions must be at least this. Google's grid has about 25 mm.
MIN_SPREAD_M = 0.005
# Tips within this distance of each other (transitively) are the same pose measured again;
# repeats add no geometry. Google's grid poses are >= 30 mm apart.
POSE_MERGE_M = 0.001
# Relative singular value below which the homogeneous design is treated as rank-deficient.
RANK_TOL = 1e-8
DEFAULT_IMAGE_SIZE = (1280, 720)
# Tikhonov weight on M[2, 0..2]. Google uses 500, which keeps the sampled heights accurate
# but biases the extrapolation to the object plane (8-10 cm below the sampled marker heights)
# by up to 13-18 mm on a simulated sweep; 1 keeps known table points within 3 mm (tested).
DEFAULT_REG_LAMBDA = 1.0
GOOGLE_REG_LAMBDA = 500.0
MOUNT_Z_MAX_M = 0.2  # a marker on the SO-101 wrist sits well below this above the tip


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def mount_problem(mount_z_m: Any, what: str = "--mount-z-offset") -> str | None:
    """The marker's height above the gripper tip: a measured, plausible number of metres."""
    if mount_z_m is None:
        return (
            f"give {what}: the marker's height above the gripper tip in metres, measured on "
            "this arm with the gripper pointing down (Google's mount: 0.098)"
        )
    if not _finite_number(mount_z_m) or not 0.0 < mount_z_m <= MOUNT_Z_MAX_M:
        return (
            f"{what} must be the marker's height above the tip in metres "
            f"(0 < h <= {MOUNT_Z_MAX_M}), got {mount_z_m!r}"
        )
    return None


def reg_lambda_problem(reg_lambda: Any) -> str | None:
    if not _finite_number(reg_lambda) or reg_lambda < 0:
        return f"--reg-lambda must be a finite number >= 0, got {reg_lambda!r}"
    return None


def logged_mount(path: Path) -> tuple[bool, Any]:
    """(found, value) of mount_z_offset_m in a sweep log's start event."""
    if path.suffix != ".jsonl":
        return False, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("event") == "start" and "mount_z_offset_m" in row:
                return True, row["mount_z_offset_m"]
    return False, None


def logged_camera(path: Path) -> dict[str, Any] | None:
    """The camera record in a sweep log's start event (device, intrinsics hash), or None."""
    if path.suffix != ".jsonl" or not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row.get("event") == "start":
                cam = row.get("camera")
                return cam if isinstance(cam, dict) and cam.get("intrinsics_sha256") else None
    return None


def _same_device(a: str, b: str) -> bool:
    return a == b or os.path.realpath(a) == os.path.realpath(b)


def sweep_camera_check(
    samples_path: Path, intr: dict[str, Any] | None
) -> tuple[str | None, dict[str, Any] | None]:
    """(problem, sweep camera) for fitting ``samples_path`` with the intrinsics ``intr``.

    When the sweep log names its camera, the intrinsics must be given and be byte for byte
    the ones the sweep checked before moving (its frozen snapshot), for the same device. The sweep
    camera returned is what the calibration may later be verified against; None when the
    samples do not say which camera recorded them.
    """
    cam = logged_camera(samples_path)
    if cam is None:
        return None, None
    snapshot = cam.get("intrinsics_snapshot") or "the snapshot beside the sweep log"
    if intr is None:  # raw pixels would skip the lens the sweep was checked with
        return f"this sweep recorded its camera intrinsics; fit with --camera {snapshot}", None
    if intr["sha256"] != cam["intrinsics_sha256"]:
        return (
            f"{intr['source']} is not the intrinsics this sweep was recorded with "
            f"(sha256 {intr['sha256'][:12]}, the sweep checked "
            f"{cam['intrinsics_sha256'][:12]}); fit with {snapshot}"
        ), None
    if intr.get("device") and cam.get("device") and not _same_device(intr["device"], cam["device"]):
        return f"the intrinsics are for {intr['device']}, the sweep used {cam['device']}", None
    return None, {"device": cam.get("device"), "intrinsics_sha256": cam["intrinsics_sha256"]}


def resolve_mount(flag: float | None, samples_path: Path) -> tuple[float, str]:
    """The measured marker height for a fit: --mount-z-offset or the sweep log, never a default."""
    found, logged = logged_mount(samples_path)
    if found:
        problem = mount_problem(logged, "the sweep log's mount_z_offset_m")
        if problem:
            raise SystemExit(problem)
    if flag is not None:
        problem = mount_problem(flag)
        if problem:
            raise SystemExit(problem)
        if found and abs(flag - logged) > 1e-9:
            raise SystemExit(
                f"--mount-z-offset {flag} differs from the sweep log's {logged}; "
                "use the value measured for that sweep"
            )
        return float(flag), "--mount-z-offset"
    if found:
        return float(logged), "sweep log"
    raise SystemExit(mount_problem(None) or "")


def pixel_to_world_at_z(
    proj_matrix: np.ndarray, u: float, v: float, z_plane_m: float
) -> tuple[float, float]:
    """Closed-form ray-plane intersection: pixel (u, v) to robot (X, Y) at Z = z_plane_m.

    No "in front of the camera" test: a 3x4 fit is no physical camera. Its scale and sign
    are arbitrary and its third row is weakly fixed by the sweep, so the sign of its
    projective depth away from the samples means nothing (see ray_to_plane for the camera
    model, which has a real lens to be in front of).
    """
    m = np.asarray(proj_matrix, dtype=float)
    a = np.array(
        [
            [m[0, 0] - u * m[2, 0], m[0, 1] - u * m[2, 1]],
            [m[1, 0] - v * m[2, 0], m[1, 1] - v * m[2, 1]],
        ]
    )
    b = np.array(
        [
            u * (m[2, 2] * z_plane_m + m[2, 3]) - (m[0, 2] * z_plane_m + m[0, 3]),
            v * (m[2, 2] * z_plane_m + m[2, 3]) - (m[1, 2] * z_plane_m + m[1, 3]),
        ]
    )
    xy = np.linalg.solve(a, b)
    return float(xy[0]), float(xy[1])


def object_xy(
    proj_matrix: np.ndarray, u: float, v: float, z_object_m: float, mount_z_offset_m: float
) -> tuple[float, float]:
    """Robot (X, Y) of an object point at height z_object_m seen at undistorted pixel (u, v).

    M maps the tip to the marker pixel, the marker mount_z_offset_m above the tip, so the
    object point is where the marker would be with the tip mount_z_offset_m lower.
    """
    return pixel_to_world_at_z(proj_matrix, u, v, z_object_m - mount_z_offset_m)


def project(proj_matrix: np.ndarray, xyz: list[float]) -> tuple[float, float]:
    p = np.asarray(proj_matrix, dtype=float) @ np.array([*xyz, 1.0], dtype=float)
    return float(p[0] / p[2]), float(p[1] / p[2])


def solve_projective(samples: list[dict[str, Any]], reg_lambda: float) -> np.ndarray:
    """Least-squares M (M[2,3] = 1) with Tikhonov rows reg_lambda * M[2, 0..2] = 0."""
    rows, rhs = [], []
    for s in samples:
        x, y, z = (float(v) for v in s["tip_xyz_m"])
        u, v = (float(c) for c in s["marker_uv_px"])
        rows.append([x, y, z, 1.0, 0.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u * z])
        rhs.append(u)
        rows.append([0.0, 0.0, 0.0, 0.0, x, y, z, 1.0, -v * x, -v * y, -v * z])
        rhs.append(v)
    for col in (8, 9, 10):
        reg = [0.0] * 11
        reg[col] = float(reg_lambda)
        rows.append(reg)
        rhs.append(0.0)
    theta, *_ = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)
    return np.array([[*theta[0:4]], [*theta[4:8]], [*theta[8:11], 1.0]], dtype=float)


def pose_groups(samples: list[dict[str, Any]]) -> list[list[int]]:
    """Sample indices grouped by physical pose (repeated measurements of one pose together).

    Two samples are the same pose when they share a ``pose_idx`` (a stable id from the
    sweep) or their tips are within POSE_MERGE_M of each other, transitively. Grouping by
    distance, not by rounding into fixed buckets, so near-identical repeats are never split
    by a bucket boundary.
    """
    parent = list(range(len(samples)))

    def find(k: int) -> int:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def union(a: int, b: int) -> None:
        parent[find(a)] = find(b)

    tips = np.array([s["tip_xyz_m"] for s in samples], dtype=float).reshape(-1, 3)
    by_id: dict[Any, int] = {}
    for k, s in enumerate(samples):
        pid = s.get("pose_idx")
        if pid is not None:
            if pid in by_id:
                union(k, by_id[pid])
            else:
                by_id[pid] = k
    for k in range(len(samples)):
        close = np.flatnonzero(np.linalg.norm(tips[k + 1 :] - tips[k], axis=1) <= POSE_MERGE_M)
        for j in close:
            union(k, k + 1 + int(j))
    groups: dict[int, list[int]] = {}
    for k in range(len(samples)):
        groups.setdefault(find(k), []).append(k)
    return list(groups.values())


def _design_singular_values(pts: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Singular values of the normalised homogeneous DLT design (12 unknowns), largest first."""
    pts = (pts - pts.mean(axis=0)) / max(float(pts.std()), 1e-12)
    uv = (uv - uv.mean(axis=0)) / max(float(uv.std()), 1e-12)
    rows = []
    for (x, y, z), (u, v) in zip(pts, uv):
        rows.append([x, y, z, 1, 0, 0, 0, 0, -u * x, -u * y, -u * z, -u])
        rows.append([0, 0, 0, 0, x, y, z, 1, -v * x, -v * y, -v * z, -v])
    return np.linalg.svd(np.array(rows, dtype=float), compute_uv=False)


def geometry_problem(
    samples: list[dict[str, Any]], reg_lambda: float = DEFAULT_REG_LAMBDA
) -> str | None:
    """Why these samples cannot determine a 3D projection, or None if they can.

    - enough distinct poses (repeats of one pose add no geometry);
    - the tips spread in all three directions (not one plane, e.g. one height);
    - the unregularised projection is determined: in the design built from the pixels the
      fitted M predicts, only the solution's own singular value may vanish. Using predicted
      pixels makes this independent of detection noise (e.g. poses on two lines fail).
    """
    groups = pose_groups(samples)
    if len(groups) < MIN_SAMPLES:
        return (
            f"need at least {MIN_SAMPLES} distinct poses, got {len(groups)} "
            f"({len(samples)} samples; repeated poses count once)"
        )
    distinct = [samples[g[0]] for g in groups]
    pts = np.array([s["tip_xyz_m"] for s in distinct], dtype=float)
    spread = np.linalg.svd(pts - pts.mean(axis=0), compute_uv=False) / math.sqrt(len(pts))
    if spread[-1] < MIN_SPREAD_M:
        z_range = float(np.ptp(pts[:, 2]))
        return (
            f"degenerate sample geometry: the tips lie (almost) on one plane (smallest spread "
            f"{spread[-1] * 1000:.1f} mm < {MIN_SPREAD_M * 1000:.0f} mm; heights span "
            f"{z_range * 1000:.1f} mm). Sample at least two heights."
        )
    m = solve_projective(samples, reg_lambda)
    predicted = np.array([project(m, list(p)) for p in pts])
    sv = _design_singular_values(pts, predicted)
    if sv[-2] < RANK_TOL * sv[0]:
        return (
            "degenerate sample geometry: the poses do not determine the 3x4 projection "
            f"(design rank deficient, singular values {sv[-3] / sv[0]:.1e}, {sv[-2] / sv[0]:.1e}). "
            "Spread the poses over the workspace instead of along a few lines."
        )
    return None


def fit_projective_handeye(
    samples: list[dict[str, Any]],
    mount_z_offset_m: float = 0.098,
    reg_lambda: float = DEFAULT_REG_LAMBDA,
) -> dict[str, Any]:
    """Google's fit: M plus per-pose pixel and table-plane errors and their RMSE.

    Raises ValueError for sample geometry that cannot determine the projection.
    """
    problem = geometry_problem(samples, reg_lambda)
    if problem:
        raise ValueError(problem)
    m = solve_projective(samples, reg_lambda)
    per_pose = []
    for s in samples:
        xt, yt, zt = (float(v) for v in s["tip_xyz_m"])
        u_obs, v_obs = (float(c) for c in s["marker_uv_px"])
        u_hat, v_hat = project(m, [xt, yt, zt])
        x_hat, y_hat = pixel_to_world_at_z(m, u_obs, v_obs, zt)
        per_pose.append(
            {
                "pose_idx": s.get("pose_idx"),
                "tip_xyz_m": [round(xt, 4), round(yt, 4), round(zt, 4)],
                "obs_uv_px": [round(u_obs, 2), round(v_obs, 2)],
                "pred_uv_px": [round(u_hat, 2), round(v_hat, 2)],
                "reproj_error_px": round(math.hypot(u_hat - u_obs, v_hat - v_obs), 2),
                "table_xy_error_mm": round(math.hypot(x_hat - xt, y_hat - yt) * 1000.0, 2),
            }
        )
    rmse_px = math.sqrt(np.mean([e["reproj_error_px"] ** 2 for e in per_pose]))
    rmse_mm = math.sqrt(np.mean([e["table_xy_error_mm"] ** 2 for e in per_pose]))
    return {
        "projection_matrix_3x4": m.tolist(),
        "mount_z_offset_m": mount_z_offset_m,
        "reg_lambda": reg_lambda,
        "num_samples": len(samples),
        "rmse_reprojection_px": round(rmse_px, 2),
        "rmse_localization_mm": round(rmse_mm, 2),
        "per_pose_errors": per_pose,
    }


def holdout_rmse_px(samples: list[dict[str, Any]], reg_lambda: float = DEFAULT_REG_LAMBDA) -> float:
    """Leave-one-pose-out reprojection RMSE: every measurement of a pose is predicted by a fit
    on all the other poses (repeats of the held-out pose are held out with it)."""
    groups = pose_groups(samples)
    if len(groups) < MIN_SAMPLES + 1:
        raise ValueError(f"need at least {MIN_SAMPLES + 1} distinct poses for a hold-out error")
    sq = []
    for group in groups:
        held = set(group)
        train = [s for k, s in enumerate(samples) if k not in held]
        problem = geometry_problem(train, reg_lambda)
        if problem:
            raise ValueError(f"hold-out fold without pose {group[0]}: {problem}")
        m = solve_projective(train, reg_lambda)
        for k in group:
            u_hat, v_hat = project(m, [float(v) for v in samples[k]["tip_xyz_m"]])
            u_obs, v_obs = (float(c) for c in samples[k]["marker_uv_px"])
            sq.append((u_hat - u_obs) ** 2 + (v_hat - v_obs) ** 2)
    return float(math.sqrt(np.mean(sq)))


def acceptance(fit: dict[str, Any], holdout_px: float | None) -> dict[str, Any]:
    checks = {
        "rmse_reprojection_px": [
            fit["rmse_reprojection_px"],
            "<=",
            MAX_RMSE_REPROJECTION_PX,
            fit["rmse_reprojection_px"] <= MAX_RMSE_REPROJECTION_PX,
        ],
        "holdout_reprojection_px": [
            holdout_px,
            "<",
            MAX_HOLDOUT_REPROJECTION_PX,
            holdout_px is not None and holdout_px < MAX_HOLDOUT_REPROJECTION_PX,
        ],
        "rmse_localization_mm": [
            fit["rmse_localization_mm"],
            "<",
            MAX_RMSE_LOCALIZATION_MM,
            fit["rmse_localization_mm"] < MAX_RMSE_LOCALIZATION_MM,
        ],
    }
    return {
        "passed": all(c[3] for c in checks.values()),
        "checks": {
            k: {"value": v, "op": op, "limit": lim, "ok": ok}
            for k, (v, op, lim, ok) in checks.items()
        },
    }


# ---------------------------------------------------------------- lens distortion


def load_intrinsics(path: Path) -> dict[str, Any]:
    raw = path.read_bytes()
    data = json.loads(raw)
    return {
        "source": str(path),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "model": data["model"],
        "camera_matrix": np.array(data["camera_matrix"], dtype=float),
        "dist_coeffs": np.array(data["dist_coeffs"], dtype=float),
        "image_size": [int(v) for v in data["image_size"]],
        "device": data.get("device"),
    }


def intrinsics_record(intr: dict[str, Any]) -> dict[str, Any]:
    """The intrinsics as stored inside a calibration, so it never depends on a mutable file."""
    return {
        "source": intr["source"],
        "sha256": intr["sha256"],
        "model": intr["model"],
        "camera_matrix": np.asarray(intr["camera_matrix"]).tolist(),
        "dist_coeffs": np.asarray(intr["dist_coeffs"]).tolist(),
        "image_size": list(intr["image_size"]),
        "device": intr.get("device"),
    }


def intrinsics_from_record(rec: dict[str, Any]) -> dict[str, Any]:
    return rec | {
        "camera_matrix": np.array(rec["camera_matrix"], dtype=float),
        "dist_coeffs": np.array(rec["dist_coeffs"], dtype=float),
    }


def undistort_pixels(uv: np.ndarray, intr: dict[str, Any]) -> np.ndarray:
    """Map distorted pixels to an ideal pinhole image with the same camera matrix."""
    import cv2

    pts = np.asarray(uv, dtype=np.float64).reshape(-1, 1, 2)
    k, d = intr["camera_matrix"], intr["dist_coeffs"]
    if intr["model"] == "fisheye":
        out = cv2.fisheye.undistortPoints(pts, k, d, P=k)
    else:
        out = cv2.undistortPoints(pts, k, d, P=k)
    return out.reshape(-1, 2)


# ---------------------------------------------------------------- samples


def load_samples(path: Path) -> list[dict[str, Any]]:
    """Samples from a JSON list, or the ``calibration_sample`` events of a sweep log (.jsonl)."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        samples = [r for r in rows if r.get("event") == "calibration_sample"]
    else:
        samples = json.loads(text)
    for s in samples:
        if "tip_xyz_m" not in s or "marker_uv_px" not in s:
            raise SystemExit(f"{path}: every sample needs tip_xyz_m and marker_uv_px")
    return samples


def image_size_problem(samples: list[dict[str, Any]], expected: tuple[int, int]) -> str | None:
    """Samples must all come from images of the expected size, with pixels inside them."""
    sizes = {tuple(int(v) for v in s["image_size"]) for s in samples if "image_size" in s}
    if len(sizes) > 1:
        return "samples come from mixed image sizes: " + ", ".join(
            f"{w}x{h}" for w, h in sorted(sizes)
        )
    if sizes and next(iter(sizes)) != tuple(expected):
        ((w, h),) = sizes
        return (
            f"samples were recorded at {w}x{h}, but the calibration is for "
            f"{expected[0]}x{expected[1]} images (intrinsics or --image-size)"
        )
    w, h = expected
    for s in samples:
        u, v = (float(c) for c in s["marker_uv_px"])
        if not (0 <= u < w and 0 <= v < h):
            return (
                f"sample {s.get('pose_idx')}: pixel ({u:.1f}, {v:.1f}) is outside the {w}x{h} image"
            )
    return None


def with_pixels(samples: list[dict[str, Any]], uv: np.ndarray) -> list[dict[str, Any]]:
    return [s | {"marker_uv_px": [float(u), float(v)]} for s, (u, v) in zip(samples, uv)]


# ---------------------------------------------------------------- commands


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    """Write via a temporary file and rename, so a reader never sees a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # A temporary file of its own per write (in the same directory, so the rename is atomic):
    # concurrent writers never publish each other's content.
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            f.write(json.dumps(data, indent=2) + "\n")
        os.replace(tmp_name, path)
    except BaseException:
        Path(tmp_name).unlink(missing_ok=True)
        raise
    if not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"could not write {path}")


DIAGNOSTIC_NOTE = (
    "fitted with joint offsets: the camera matches corrected joint angles, but the arm still "
    "moves by its uncorrected readings, so this is no calibration and nothing may locate "
    "with it. Put the offsets into the arm's calibration, sweep and mark again, and fit "
    "without --fit-joint-offsets"
)


def diagnostic_path(out: Path) -> Path:
    """Where a joint-offset fit goes: beside the calibration, never in its place."""
    return out.with_name(out.stem + ".joint-offsets.json")


def rejected_path(out: Path) -> Path:
    return out.with_name(f"{out.stem}.rejected{out.suffix}")


def cmd_fit(args: argparse.Namespace) -> int:
    problem = reg_lambda_problem(args.reg_lambda)
    if problem:
        raise SystemExit(problem)
    mount, mount_source = resolve_mount(args.mount_z_offset, args.samples)
    samples = load_samples(args.samples)
    raw_uv = np.array([s["marker_uv_px"] for s in samples], dtype=float)
    intr = load_intrinsics(args.camera) if args.camera else None
    problem, sweep_camera = sweep_camera_check(args.samples, intr)
    if problem:
        print(f"NOT ACCEPTED: {problem}\nnothing written; {args.out} is unchanged")
        return 1
    if intr:
        expected = tuple(intr["image_size"])
    else:
        recorded = {tuple(s["image_size"]) for s in samples if "image_size" in s}
        expected = next(iter(recorded)) if len(recorded) == 1 else tuple(args.image_size)
    problem = image_size_problem(samples, expected)
    if problem:
        print(f"NOT ACCEPTED: {problem}\nnothing written; {args.out} is unchanged")
        return 1
    fit_samples = with_pixels(samples, undistort_pixels(raw_uv, intr)) if intr else samples
    try:
        fit = fit_projective_handeye(fit_samples, mount, args.reg_lambda)
        holdout = (
            round(holdout_rmse_px(fit_samples, args.reg_lambda), 2)
            if len(samples) > MIN_SAMPLES
            else None
        )
    except ValueError as e:
        print(f"NOT ACCEPTED: {e}\nnothing written; {args.out} is unchanged")
        return 1

    result = fit | {
        "holdout_reprojection_px": holdout,
        "acceptance": acceptance(fit, holdout),
        "pixels": "undistorted with camera intrinsics" if intr else "raw",
        "camera_intrinsics": intrinsics_record(intr) if intr else None,
        "sweep_camera": sweep_camera,  # what a live camera is verified against later
        "image_size": [int(v) for v in expected],
        "z_table_m": args.z_table,
        "mount_z_offset_source": mount_source,
        "samples_file": str(args.samples),
        "calibrated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    acc = result["acceptance"]
    # Only an accepted fit may replace the calibration; a rejected one is kept beside it.
    target = args.out if acc["passed"] else rejected_path(args.out)
    write_json_atomic(target, result)

    print(f"fit {fit['num_samples']} samples ({result['pixels']} pixels) -> {target}")
    for name, c in acc["checks"].items():
        print(
            f"  {name:24s} {c['value']} (limit {c['op']} {c['limit']})  "
            f"{'PASS' if c['ok'] else 'FAIL'}"
        )
    if acc["passed"]:
        print("ACCEPTED")
        return 0
    print(f"NOT ACCEPTED; {args.out} is unchanged")
    return 1


# ---------------------------------------------------------------- camera-pose model
#
# Google's 3x4 fit maps the tip to the marker pixel and assumes the marker sits straight
# above the tip (``mount_z_offset_m``). A marker on the wrist-camera plate sits several
# centimetres in front of it: the 3x4 fit absorbs that at the sampled heights (its own
# checks pass) and misplaces table points by about that much. This model fits the overhead
# camera's pose (with the known intrinsics) and the marker's position in the gripper frame,
# from the joint angles the sweep logs (``q_meas_deg``), so table points come out right.

CAMERA_MODEL = "camera_pose"
MARKER_REFERENCE_TIP_M = (0.185, 0.0, 0.035)  # a Part C pose: gripper down, pan 0
MARKER_OFFSET_MAX_M = 0.2
CAMERA_HEIGHT_RANGE_M = (0.2, 2.0)
DEFAULT_PRIOR_SIGMA_M = 0.010
DEFAULT_HEIGHT_SIGMA_M = 0.015
MIN_CAMERA_ABOVE_TABLE_M = 0.2
MAX_CAMERA_DISTANCE_M = 2.0
JOINT_OFFSET_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")  # the gripper's pitch
DEFAULT_JOINT_SIGMA_DEG = 10.0  # a soft bound: calibration errors of a few degrees
DEFAULT_TABLE_SIGMA_M = 0.002  # how well a sticker lands under the tip, and FK's tip
MIN_TABLE_MARKS = 6  # distinct marks; each is held out once, the camera refitted on the others
# Rows whose tips are this close are one physical mark (observed more than once): they
# count once, weigh as one mark in the fit, and are held out together.
SAME_MARK_M = 0.010
SAME_MARK_PX = 10.0  # likewise for the sticker's pixel: one sticker is one mark
# The marks must spread over the sweep's workspace: the area of their convex hull, as a
# fraction of the hull of the sweep's tip positions on the table.
MIN_MARK_COVERAGE = 0.5
# The marks' pixels must come from the camera position the sweep saw: their frame is
# compared with the sweep's reference frame (a homography between them, from matched
# features), and the image corners may not move more than this. Frames from one camera
# position differ by about 0.2 px; a 40 mm move of a camera 0.65 m up shifts them ~40 px.
MAX_CAMERA_SHIFT_PX = 1.0
MIN_FRAME_INLIERS = 50  # fewer matched features than this: the frames cannot be compared
MAX_TABLE_LOO_RMSE_MM = 3.0  # Google's localization limit, on held-out table points
PIXEL_SIGMA_ITERATIONS = 20
MIN_PIXEL_SIGMA_PX = 0.05  # detections are never better than this; avoids a zero weight
MAX_TABLE_UNCERTAINTY_MM = 3.0  # Google's localization limit, here for table points
TABLE_CHECK_XY_M = [(x, y) for x in (0.155, 0.185, 0.215) for y in (0.02, -0.025, -0.07)]


def _reference_gripper_pose() -> np.ndarray:
    import so101_kinematics as kin

    seed = {"shoulder_pan": 0.0, "shoulder_lift": -35.0, "elbow_flex": 55.0, "wrist_flex": 70.0}
    q = kin.solve_vertical(MARKER_REFERENCE_TIP_M, seed | {"wrist_roll": 0.0}, wrist_roll=0.0)
    return kin.fk(q)


def marker_in_gripper(offset_m: tuple[float, float, float] | list[float]) -> np.ndarray:
    """The marker in the gripper frame, from its offset to the tip (forward, left, up in m)
    measured with the gripper pointing straight down and the arm facing forward (pan 0)."""
    return _reference_gripper_pose()[:3, :3].T @ np.asarray(offset_m, dtype=float)


def marker_offset(p_gripper: np.ndarray) -> np.ndarray:
    """The inverse of marker_in_gripper: (forward, left, up) to the tip, gripper down."""
    return _reference_gripper_pose()[:3, :3] @ np.asarray(p_gripper, dtype=float)


def marker_offset_problem(offset: Any) -> str | None:
    if offset is None:
        return None
    vals = list(offset)
    if len(vals) != 3 or not all(_finite_number(v) for v in vals):
        return f"--marker-offset needs three finite numbers (forward, left, up in m), got {vals}"
    if not (0.0 < vals[2] <= MARKER_OFFSET_MAX_M) or max(abs(vals[0]), abs(vals[1])) > 0.2:
        return (
            f"--marker-offset {vals} is implausible: the marker must be above the tip "
            f"(0 < up <= {MARKER_OFFSET_MAX_M} m) and within 0.2 m of it sideways"
        )
    return None


def camera_height_problem(height: Any) -> str | None:
    if height is None:
        return None
    lo, hi = CAMERA_HEIGHT_RANGE_M
    if not _finite_number(height) or not lo <= height <= hi:
        return f"--camera-height must be {lo}..{hi} m above the table, got {height!r}"
    return None


def _rotation(rvec: np.ndarray) -> np.ndarray:
    import cv2

    r, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
    return r


def _project_pinhole(points: np.ndarray, rvec: np.ndarray, tvec: np.ndarray, k: np.ndarray):
    cam = points @ _rotation(rvec).T + tvec
    uv = cam @ np.asarray(k).T
    return uv[:, :2] / uv[:, 2:3]


def camera_centre(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    return -_rotation(rvec).T @ np.asarray(tvec, dtype=float)


def ray_to_plane(
    rvec, tvec, k, u: float, v: float, z_m: float, in_front: bool = False
) -> tuple[float, float]:
    """Robot (X, Y) where the ray through undistorted pixel (u, v) meets the plane Z = z_m.

    With ``in_front`` the plane must be met in front of the lens, else ValueError.
    """
    r = _rotation(rvec)
    c = camera_centre(rvec, tvec)
    d = r.T @ (np.linalg.inv(np.asarray(k)) @ np.array([u, v, 1.0]))
    if abs(d[2]) < 1e-12:
        raise ValueError("the ray is parallel to the plane")
    s = (z_m - c[2]) / d[2]
    if in_front and not s > 0.0:  # d points out of the lens: s <= 0 is behind it
        raise ValueError(f"the plane z = {z_m} m meets this pixel's ray behind the camera")
    return float(c[0] + s * d[0]), float(c[1] + s * d[1])


def _levenberg_marquardt(fun, x0: np.ndarray, iterations: int = 200) -> np.ndarray:
    x = np.asarray(x0, dtype=float)
    r = fun(x)
    cost = float(r @ r)
    lam = 1e-3
    for _ in range(iterations):
        jac = np.empty((r.size, x.size))
        for j in range(x.size):
            h = 1e-6 * max(1.0, abs(x[j]))
            dx = np.zeros_like(x)
            dx[j] = h
            jac[:, j] = (fun(x + dx) - r) / h
        a = jac.T @ jac
        g = jac.T @ r
        while True:
            step = np.linalg.solve(a + lam * np.diag(np.diag(a) + 1e-12), -g)
            r_new = fun(x + step)
            c_new = float(r_new @ r_new)
            if c_new < cost:
                x, r, cost = x + step, r_new, c_new
                lam = max(lam / 10.0, 1e-12)
                break
            lam *= 10.0
            if lam > 1e12:
                return x
        if np.linalg.norm(step) < 1e-12 * (1.0 + np.linalg.norm(x)):
            break
    return x


def sample_gripper_frames(samples: list[dict[str, Any]]) -> list[np.ndarray]:
    import so101_kinematics as kin

    frames = []
    for s in samples:
        q = s.get("q_meas_deg")
        if not isinstance(q, dict):
            raise SystemExit(
                "the camera fit needs q_meas_deg (the joint angles handeye_sweep.py logs) "
                "in every sample"
            )
        frames.append(kin.fk(q))
    return frames


def camera_priors(
    marker_offset_prior: list[float] | None,
    camera_height_m: float | None,
    sigma_m: float,
    height_sigma_m: float,
    z_table_m: float,
    pixel_sigma_px: float = 1.0,
    table_xy_m: np.ndarray | None = None,
    table_uv_px: np.ndarray | None = None,
    table_sigma_m: float = DEFAULT_TABLE_SIGMA_M,
) -> dict[str, Any]:
    """The weights of the camera fit: every residual is divided by its own sigma.

    ``table_xy_m`` / ``table_uv_px``: table points marked with the tip (forward kinematics)
    and their stickers' undistorted pixels, compared on the table plane (``table_sigma_m``).
    """
    return {
        "table_xy_m": None if table_xy_m is None else np.asarray(table_xy_m, float),
        "table_uv_px": None if table_uv_px is None else np.asarray(table_uv_px, float),
        "table_sigma_m": table_sigma_m,
        "z_table_m": z_table_m,
        "sigma_m": sigma_m,
        "height_sigma_m": height_sigma_m,
        "pixel_sigma_px": pixel_sigma_px,
        "marker_in_gripper": None
        if marker_offset_prior is None
        else marker_in_gripper(marker_offset_prior),
        # base frame: the measured lens height above the table, plus the table's height
        "camera_z_m": None if camera_height_m is None else camera_height_m + z_table_m,
    }


def _with_offsets(q: dict[str, float], offsets) -> dict[str, float]:
    return q | {j: q[j] + float(o) for j, o in zip(JOINT_OFFSET_JOINTS, offsets)}


def _gripper_frames(poses, x) -> list[np.ndarray]:
    """4x4 gripper frames: given as such, or (joint offsets fitted) from the logged joint
    angles corrected by the offsets in x[9:12]."""
    if poses and isinstance(poses[0], dict):
        import so101_kinematics as kin

        return [kin.fk(_with_offsets(q, x[9:12])) for q in poses]
    return poses


def _camera_residuals(frames, uv, k, priors):
    """Every residual in units of its sigma: the pixel residuals of the samples (pixel
    sigma), then the measurements' residuals (their own sigmas), then the table points'
    misses on the table plane (table sigma)."""

    def residuals(x):
        markers = np.array([(t @ np.r_[x[6:9], 1.0])[:3] for t in _gripper_frames(frames, x)])
        r = (_project_pinhole(markers, x[:3], x[3:6], k) - uv).ravel() / priors["pixel_sigma_px"]
        extra = []
        if priors.get("marker_in_gripper") is not None:
            extra += list((x[6:9] - priors["marker_in_gripper"]) / priors["sigma_m"])
        if priors.get("camera_z_m") is not None:
            cz = camera_centre(x[:3], x[3:6])[2]
            extra.append((cz - priors["camera_z_m"]) / priors["height_sigma_m"])
        if priors.get("table_uv_px") is not None:  # the camera alone: no marker involved
            tips = _table_tips(priors, x)
            for (u, v), (tx, ty), n in zip(priors["table_uv_px"], tips, priors["table_repeats"]):
                gx, gy = ray_to_plane(x[:3], x[3:6], k, u, v, priors["z_table_m"])
                sigma = priors["table_sigma_m"] * math.sqrt(n)  # a mark weighs one, however seen
                extra += [(gx - tx) / sigma, (gy - ty) / sigma]
        if priors.get("joint_sigma_deg") is not None:
            extra += list(np.asarray(x[9:12]) / priors["joint_sigma_deg"])
        return np.r_[r, extra]

    return residuals


def _use_table_points(priors, points, fit_offsets: bool) -> None:
    """Point the fit's table residuals at ``points`` (all of them, or all but one held-out
    mark). Each row is weighted by how often its mark appears, so every mark weighs one."""
    priors["table_xy_m"] = np.array([p["xy_m"] for p in points], float) if points else None
    priors["table_uv_px"] = np.array([p["uv_px"] for p in points], float) if points else None
    counts: dict[Any, int] = {}
    for p in points:
        counts[p["mark"]] = counts.get(p["mark"], 0) + 1
    priors["table_repeats"] = [counts[p["mark"]] for p in points]
    priors["table_q"] = [p["q_meas_deg"] for p in points] if fit_offsets and points else None


def _table_tips(priors, x) -> np.ndarray:
    """The fit table points' tip positions: as recorded, or from their joint angles with the
    fitted joint offsets."""
    if priors.get("table_q") is None:
        return priors["table_xy_m"]
    import so101_kinematics as kin

    return np.array([kin.tip_xyz(_with_offsets(q, x[9:12]))[:2] for q in priors["table_q"]])


def _numeric_jacobian(fun, x: np.ndarray) -> np.ndarray:
    f0 = np.asarray(fun(x), dtype=float)
    jac = np.empty((f0.size, x.size))
    for j in range(x.size):
        h = 1e-6 * max(1.0, abs(x[j]))
        dx = np.zeros_like(x)
        dx[j] = h
        jac[:, j] = (np.asarray(fun(x + dx), dtype=float) - f0) / h
    return jac


# A direction this much weaker than the strongest (columns scaled to unit norm) is not
# fitted. The Jacobian is numeric, so an exact degeneracy shows up near 1e-5, not 0.
UNRESOLVED_RCOND = 1e-4


def parameter_covariance(jac: np.ndarray) -> np.ndarray | None:
    """(J^T J)^-1 for residuals already in units of their own sigma, or None when some
    parameter direction is not resolved by the data at all.

    Columns are scaled before the SVD so units (radians, metres) do not decide what counts
    as weak; nothing is truncated, so a weak direction shows up as a large variance instead
    of silently contributing zero (as a pseudoinverse cutoff would).
    """
    scale = np.linalg.norm(jac, axis=0)
    if not np.all(np.isfinite(scale)) or np.any(scale == 0.0):
        return None
    _, sv, vt = np.linalg.svd(jac / scale, full_matrices=False)
    if sv[-1] <= UNRESOLVED_RCOND * sv[0]:
        return None
    cov = (vt.T / sv**2) @ vt
    return cov / np.outer(scale, scale)


def table_uncertainty_mm(x, frames, uv, k, priors, z_table_m: float) -> float:
    """2-sigma uncertainty of table points over Part C's grid, from the fit's covariance.

    The sweep sees the marker only at its sampled heights; the table is below them. The
    covariance is that of the objective the solver minimized, with the same weights
    (``priors``: the pixel sigma the fit settled on, the measurements' own sigmas, so a loose
    measurement stays loose). It is propagated to the table position of a fixed pixel at
    each grid point; the largest 2-sigma radius is returned (infinite if unresolved).
    """
    res = _camera_residuals(frames, uv, k, priors)
    cov = parameter_covariance(_numeric_jacobian(res, x))
    if cov is None:
        return math.inf
    worst = 0.0
    for gx, gy in TABLE_CHECK_XY_M:
        uv0 = _project_pinhole(np.array([[gx, gy, z_table_m]]), x[:3], x[3:6], k)[0]

        def table_xy(xx, uv0=uv0):
            return np.array(ray_to_plane(xx[:3], xx[3:6], k, uv0[0], uv0[1], z_table_m))

        jg = _numeric_jacobian(table_xy, x)
        c = jg @ cov @ jg.T
        worst = max(worst, 2.0 * math.sqrt(max(float(np.linalg.eigvalsh(c).max()), 0.0)))
    return 1000.0 * worst


def camera_plausibility_problem(
    camera_xyz: np.ndarray, axis_world: np.ndarray, offset: np.ndarray, z_table_m: float
) -> str | None:
    """Why a fitted camera and marker cannot be the real ones, or None."""
    if camera_xyz[2] - z_table_m < MIN_CAMERA_ABOVE_TABLE_M:
        return (
            f"the camera must be above the table: it came out {camera_xyz[2] - z_table_m:+.3f} m "
            "from it"
        )
    if axis_world[2] > -0.5:
        return f"the camera must look down at the table (optical axis {np.round(axis_world, 2)})"
    if not (0.0 < offset[2] <= MARKER_OFFSET_MAX_M) or max(abs(offset[0]), abs(offset[1])) > 0.2:
        return (
            f"the marker came out {np.round(offset * 1000, 1)} mm from the tip, not on the gripper"
        )
    if math.hypot(camera_xyz[0], camera_xyz[1]) > MAX_CAMERA_DISTANCE_M:
        return f"the camera came out too far from the arm ({np.round(camera_xyz, 2)} m)"
    return None


def group_marks(points: list[dict[str, Any]]) -> list[int]:
    """The physical mark of each table-point row: rows with the same ``point`` label, whose
    tips are within SAME_MARK_M or whose sticker pixels are within SAME_MARK_PX (chained)
    are one mark observed more than once (see ``mark_conflict``)."""
    parent = list(range(len(points)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(points):
        for j in range(i):
            b = points[j]
            close = math.dist(a["xy_m"], b["xy_m"]) < SAME_MARK_M
            same_pixel = math.dist(a["uv_px"], b["uv_px"]) < SAME_MARK_PX
            if close or same_pixel or a.get("point") == b.get("point"):
                parent[root(i)] = root(j)
    ids: dict[int, int] = {}
    return [ids.setdefault(root(i), len(ids) + 1) for i in range(len(points))]


def _numeric_key(value: Any) -> Any:
    """``value`` with every number as a float, so 0, 0.0 and -0.0 compare equal."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return float(value) + 0.0  # -0.0 + 0.0 is 0.0
    if isinstance(value, dict):
        return tuple(sorted((str(k), _numeric_key(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_numeric_key(v) for v in value)
    return repr(value)


def _without_exact_repeats(points: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """The rows without exact copies (the same tip, pixel and joint angles as numbers; the
    label does not matter), and how many were dropped. A copied row is the same
    observation again: it must not add weight to its mark, in the fit or in the held-out
    RMS, however its numbers are written (0 or 0.0)."""
    seen: set[Any] = set()
    kept = []
    for p in points:
        key = _numeric_key([p["xy_m"], p["uv_px"], p.get("q_meas_deg")])
        if key not in seen:
            seen.add(key)
            kept.append(p)
    return kept, len(points) - len(kept)


def mark_conflict(points: list[dict[str, Any]], marks: list[int]) -> str | None:
    """Rows of one mark must agree: a sticker pixel with two tip positions, or a tip with
    two stickers, is a wrong correspondence, refused rather than averaged or split."""
    for i, a in enumerate(points):
        for j in range(i):
            b = points[j]
            if marks[i] != marks[j]:
                continue
            tips = math.dist(a["xy_m"], b["xy_m"])
            pixels = math.dist(a["uv_px"], b["uv_px"])
            if tips > SAME_MARK_M or pixels > SAME_MARK_PX:
                return (
                    f"rows {b.get('point')} and {a.get('point')} are one mark (same label, tip "
                    f"or sticker pixel) but disagree: tips {tips * 1000:.1f} mm and pixels "
                    f"{pixels:.1f} px apart (limits {SAME_MARK_M * 1000:.0f} mm, "
                    f"{SAME_MARK_PX:.0f} px); each sticker needs one tip and one pixel"
                )
    return None


def convex_hull(xy: Any) -> list[tuple[float, float]]:
    """Counter-clockwise convex hull (Andrew's monotone chain, float64), no collinear points."""
    pts = sorted({(float(x), float(y)) for x, y in xy})
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[float, float]] = []
    upper: list[tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def polygon_area(poly: list[tuple[float, float]]) -> float:
    """Area of a simple polygon (shoelace), float64; 0 for fewer than three points."""
    if len(poly) < 3:
        return 0.0
    s = sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]))
    return abs(s) / 2.0


def clip_convex(subject: list[tuple[float, float]],
                clip: list[tuple[float, float]]) -> list[tuple[float, float]]:  # fmt: skip
    """The part of convex ``subject`` inside convex counter-clockwise ``clip``
    (Sutherland-Hodgman, float64)."""
    out = list(subject)
    for (ax, ay), (bx, by) in zip(clip, clip[1:] + clip[:1]):
        if not out:
            break

        def side(p, ax=ax, ay=ay, bx=bx, by=by):
            return (bx - ax) * (p[1] - ay) - (by - ay) * (p[0] - ax)  # > 0: inside (left)

        src, out = out, []
        for cur, nxt in zip(src, src[1:] + src[:1]):
            s0, s1 = side(cur), side(nxt)
            if s0 >= 0:
                out.append(cur)
            if (s0 >= 0) != (s1 >= 0):
                t = s0 / (s0 - s1)
                out.append((cur[0] + t * (nxt[0] - cur[0]), cur[1] + t * (nxt[1] - cur[1])))
    return out


def mark_coverage(points: list[dict[str, Any]], samples: list[dict[str, Any]]) -> float:
    """How much of the sweep's workspace the marks span: the area the convex hull of the
    marks (one position each) shares with the hull of the sweep's tip positions on the
    table, over the sweep hull's area (0..1). Marks outside the sweep add nothing.

    Computed in float64 with an explicit polygon clip: OpenCV's float32 intersection can
    report a small, partly overlapping hull as covering everything."""
    marks: dict[Any, list[list[float]]] = {}
    for p in points:
        marks.setdefault(p["mark"], []).append(p["xy_m"])
    centres = convex_hull(np.mean(v, axis=0) for v in marks.values())
    sweep = convex_hull(s["tip_xyz_m"][:2] for s in samples)
    area = polygon_area(sweep)
    if area <= 0 or len(centres) < 3:
        return 0.0
    return min(1.0, polygon_area(clip_convex(centres, sweep)) / area)


def camera_acceptance(fit: dict[str, Any]) -> dict[str, Any]:
    """Google's limits, plus table accuracy and physical plausibility of the camera fit."""
    acc = acceptance(fit, fit["holdout_reprojection_px"])
    unc = fit["table_uncertainty_mm"]  # None: a direction the data does not resolve
    problem = fit["plausibility_problem"]
    acc["checks"]["table_uncertainty_mm"] = {
        "value": "unresolved" if unc is None else unc, "op": "<=",
        "limit": MAX_TABLE_UNCERTAINTY_MM,
        "ok": unc is not None and unc <= MAX_TABLE_UNCERTAINTY_MM,
    }  # fmt: skip
    acc["checks"]["physically_plausible"] = {
        "value": problem or "yes", "op": "==", "limit": "yes", "ok": problem is None,
    }  # fmt: skip
    loo = fit.get("table_loo_rmse_mm")
    if loo is not None:  # held-out marks: a direct measurement, whatever the fit believes
        acc["checks"]["table_loo_rmse_mm"] = {
            "value": loo, "op": "<=", "limit": MAX_TABLE_LOO_RMSE_MM,
            "ok": loo <= MAX_TABLE_LOO_RMSE_MM,
        }  # fmt: skip
        coverage = fit.get("table_mark_coverage")
        acc["checks"]["table_mark_coverage"] = {
            "value": coverage, "op": ">=", "limit": MIN_MARK_COVERAGE,
            "ok": coverage is not None and coverage >= MIN_MARK_COVERAGE,
        }  # fmt: skip
    acc["passed"] = all(c["ok"] for c in acc["checks"].values())
    return acc


def _solve_camera(frames, uv, k, priors, starts):
    """Best x over the starts; x = rvec(3), tvec(3), marker in gripper(3)[, joint offsets(3)].

    A start is a marker position (the camera from PnP, offsets from zero) or a full x.
    """
    import cv2

    residuals = _camera_residuals(frames, uv, k, priors)
    n_offsets = len(JOINT_OFFSET_JOINTS) if priors.get("joint_sigma_deg") is not None else 0

    best = None
    for p0 in starts:
        if len(p0) > 3:
            x = _levenberg_marquardt(residuals, np.asarray(p0, dtype=float))
            cost = float(residuals(x) @ residuals(x))
            if best is None or cost < best[0]:
                best = (cost, x)
            continue
        zero = np.zeros(9 + n_offsets)
        markers = np.array([(t @ np.r_[p0, 1.0])[:3] for t in _gripper_frames(frames, zero)])
        ok, rv, tv = cv2.solvePnP(markers, uv.astype(np.float64), np.asarray(k), None)
        if not ok:
            continue
        x = _levenberg_marquardt(residuals, np.r_[rv.ravel(), tv.ravel(), p0, np.zeros(n_offsets)])
        cost = float(residuals(x) @ residuals(x))
        if best is None or cost < best[0]:
            best = (cost, x)
    if best is None:
        raise ValueError("no camera pose found for these samples")
    return best[1]


def fit_camera_handeye(
    samples: list[dict[str, Any]],
    k: np.ndarray,
    marker_offset_prior: list[float] | None = None,
    camera_height_m: float | None = None,
    sigma_m: float = DEFAULT_PRIOR_SIGMA_M,
    height_sigma_m: float = DEFAULT_HEIGHT_SIGMA_M,
    z_table_m: float = 0.0,
    table_points: list[dict[str, Any]] | None = None,
    table_sigma_m: float = DEFAULT_TABLE_SIGMA_M,
    joint_sigma_deg: float | None = None,
) -> dict[str, Any]:
    """Camera pose + marker in the gripper frame from samples with undistorted pixels.

    ``camera_height_m`` is the lens height above the table, as measured; the fit compares
    it with the camera's base-frame height minus ``z_table_m``. ``table_points`` (undistorted
    ``uv_px``, ``xy_m`` on the table) constrain the camera directly; each is also held out
    once (the camera refitted on the others) and its miss measured, as an independent check.
    ``joint_sigma_deg``: also fit offsets of the gripper's pitch joints (JOINT_OFFSET_JOINTS),
    soft-bounded by that sigma; the samples and table points then need ``q_meas_deg``.
    """
    problem = geometry_problem(samples)  # enough distinct poses, spread in 3D (two heights)
    if problem:
        raise ValueError(problem)
    fit_offsets = joint_sigma_deg is not None
    frames = sample_gripper_frames(samples)  # also checks that every sample has q_meas_deg
    if fit_offsets:
        frames = [s["q_meas_deg"] for s in samples]
    uv = np.array([s["marker_uv_px"] for s in samples], dtype=float)
    used = list(table_points or [])
    used, repeated = _without_exact_repeats(used)
    if any("mark" not in p for p in used):
        marks = group_marks(used)
        problem = mark_conflict(used, marks)
        if problem:
            raise ValueError(problem)
        used = [p | {"mark": m} for p, m in zip(used, marks)]
    priors = camera_priors(
        marker_offset_prior,
        camera_height_m,
        sigma_m,
        height_sigma_m,
        z_table_m,
        table_xy_m=np.array([p["xy_m"] for p in used], float) if used else None,
        table_uv_px=np.array([p["uv_px"] for p in used], float) if used else None,
        table_sigma_m=table_sigma_m,
    )
    if fit_offsets:
        priors["joint_sigma_deg"] = joint_sigma_deg
    _use_table_points(priors, used, fit_offsets)
    guesses = [(0, 0, 0.09), (0.05, 0, 0.09), (-0.05, 0, 0.09), (0, 0.05, 0.09),
               (0, -0.05, 0.09), (0.08, 0, 0.12)]  # fmt: skip
    starts = [marker_in_gripper(g) for g in guesses]
    if marker_offset_prior is not None:
        starts.insert(0, priors["marker_in_gripper"])
    x = _solve_camera(frames, uv, k, priors, starts)
    # The pixels are weighted by the noise they show, as the uncertainty assumes: refit
    # with the pixel sigma from the residuals until the two agree (a fixed point).
    n_px = 2 * len(samples)
    for _ in range(PIXEL_SIGMA_ITERATIONS):
        r = _camera_residuals(frames, uv, k, priors)(x)[:n_px] * priors["pixel_sigma_px"]
        sigma = max(math.sqrt(float(r @ r) / max(n_px - x.size, 1)), MIN_PIXEL_SIGMA_PX)
        if abs(sigma - priors["pixel_sigma_px"]) <= 1e-3 * sigma:
            break
        priors["pixel_sigma_px"] = sigma
        x = _solve_camera(frames, uv, k, priors, [x])
    markers = np.array([(t @ np.r_[x[6:9], 1.0])[:3] for t in _gripper_frames(frames, x)])
    pred = _project_pinhole(markers, x[:3], x[3:6], k)
    per_pose = []
    for s, m, p, o in zip(samples, markers, pred, uv):
        xh, yh = ray_to_plane(x[:3], x[3:6], k, o[0], o[1], m[2])
        per_pose.append(
            {
                "pose_idx": s.get("pose_idx"),
                "marker_xyz_m": [round(float(v), 4) for v in m],
                "obs_uv_px": [round(float(o[0]), 2), round(float(o[1]), 2)],
                "pred_uv_px": [round(float(p[0]), 2), round(float(p[1]), 2)],
                "reproj_error_px": round(float(np.hypot(*(p - o))), 2),
                "table_xy_error_mm": round(1000.0 * math.hypot(xh - m[0], yh - m[1]), 2),
            }
        )
    rmse_px = math.sqrt(np.mean([e["reproj_error_px"] ** 2 for e in per_pose]))
    rmse_mm = math.sqrt(np.mean([e["table_xy_error_mm"] ** 2 for e in per_pose]))
    # held out by pose: every repeat of a pose leaves the fit together, then is predicted
    errs = []
    for group in pose_groups(samples):
        keep = [j for j in range(len(samples)) if j not in group]
        xi = _solve_camera([frames[j] for j in keep], uv[keep], k, priors, [x])
        for i in group:
            mi = (_gripper_frames([frames[i]], xi)[0] @ np.r_[xi[6:9], 1.0])[:3]
            pi = _project_pinhole(mi.reshape(1, 3), xi[:3], xi[3:6], k)[0]
            errs.append(float(np.hypot(*(pi - uv[i]))))
    centre = camera_centre(x[:3], x[3:6])
    axis = _rotation(x[:3]).T @ np.array([0.0, 0.0, 1.0])
    unc = table_uncertainty_mm(x, frames, uv, k, priors, z_table_m)
    offset = marker_offset(x[6:9])

    def miss(p, xx):  # (tip, located, error in mm) of table point p under the fit xx
        gx, gy = ray_to_plane(xx[:3], xx[3:6], k, p["uv_px"][0], p["uv_px"][1], z_table_m)
        tip = p["xy_m"]
        if fit_offsets:  # where the corrected joint angles put the tip
            tip = _table_tips({"table_q": [p["q_meas_deg"]]}, xx)[0]
        return tip, (gx, gy), (1000.0 * (gx - tip[0]), 1000.0 * (gy - tip[1]))

    table_out = []
    held_out: dict[Any, tuple[float, float]] = {}  # mark -> its rows' held-out misses
    for mark in dict.fromkeys(p["mark"] for p in used):
        # held out: the camera refitted without every row of this mark, then predicted
        rest = dict(priors)
        _use_table_points(rest, [p for p in used if p["mark"] != mark], fit_offsets)
        xi = _solve_camera(frames, uv, k, rest, [x])
        for i, p in enumerate(used):
            if p["mark"] == mark:
                held_out[i] = miss(p, xi)[2]
    mark_loo: dict[Any, list[float]] = {}
    for i, p in enumerate(used):
        lx, ly = held_out[i]
        mark_loo.setdefault(p["mark"], []).append(math.hypot(lx, ly))
        tip, (gx, gy), (dx, dy) = miss(p, x)
        table_out.append(
            {
                "point": p.get("point"),
                "mark": p["mark"],
                "xy_m": [float(v) for v in p["xy_m"]],
                "tip_xy_m": [round(float(v), 5) for v in tip],  # with the joint offsets, if fitted
                "located_xy_m": [round(gx, 5), round(gy, 5)],
                "error_xy_mm": [round(dx, 2), round(dy, 2)],
                "error_mm": round(math.hypot(dx, dy), 2),  # in the fit
                "loo_error_xy_mm": [round(lx, 2), round(ly, 2)],
                "loo_error_mm": round(math.hypot(lx, ly), 2),  # held out
            }
        )
    # one held-out miss per mark (the RMS over its rows): repeated rows add no weight
    loo = [math.sqrt(np.mean(np.square(v))) for v in mark_loo.values()]
    coverage = mark_coverage(used, samples) if used else None
    return {
        "model": CAMERA_MODEL,
        "camera_rvec": [float(v) for v in x[:3]],
        "camera_tvec": [float(v) for v in x[3:6]],
        "camera_xyz_m": [round(float(v), 5) for v in camera_centre(x[:3], x[3:6])],
        "marker_in_gripper_m": [float(v) for v in x[6:9]],
        "marker_offset_m": [round(float(v), 5) for v in marker_offset(x[6:9])],
        "priors": {
            "marker_offset_m": None if marker_offset_prior is None else list(marker_offset_prior),
            "camera_height_m": camera_height_m,
            "sigma_m": sigma_m,
            "height_sigma_m": height_sigma_m,
            "table_sigma_m": table_sigma_m if used else None,
            "joint_sigma_deg": joint_sigma_deg,
        },
        "joint_offsets_deg": {j: round(float(v), 3) for j, v in zip(JOINT_OFFSET_JOINTS, x[9:12])}
        if fit_offsets
        else None,
        "num_samples": len(samples),
        "pixel_sigma_px": priors["pixel_sigma_px"],  # the weight the fit and uncertainty use
        "rmse_reprojection_px": round(rmse_px, 3),
        "rmse_localization_mm": round(rmse_mm, 3),
        "holdout_reprojection_px": round(math.sqrt(np.mean(np.square(errs))), 2),
        "table_uncertainty_mm": round(unc, 2) if math.isfinite(unc) else None,  # None: unresolved
        "plausibility_problem": camera_plausibility_problem(centre, axis, offset, z_table_m),
        "table_points": table_out or None,
        "table_marks": len(mark_loo) if used else None,
        "table_repeated_rows_dropped": repeated if table_points else None,
        "table_mark_coverage": coverage,  # unrounded: the acceptance compares this value
        "table_loo_rmse_mm": round(math.sqrt(np.mean(np.square(loo))), 2) if loo else None,
        "per_pose_errors": per_pose,
    }


@dataclass(frozen=True)
class ObjectCalibration:
    """An accepted hand-eye calibration, ready to turn object pixels into table points."""

    path: Path
    matrix: np.ndarray | None  # Google's 3x4 model
    mount_z_offset_m: float | None
    z_table_m: float | None
    image_size: tuple[int, int] | None
    intrinsics: dict[str, Any] | None
    device: str | None = None  # the camera it was made with, if known
    camera: tuple[np.ndarray, np.ndarray] | None = None  # (rvec, tvec): the camera-pose model

    def check_pixel(self, u: float, v: float) -> None:
        if self.image_size:
            w, h = self.image_size
            if not (0 <= u < w and 0 <= v < h):
                raise SystemExit(f"pixel ({u}, {v}) is outside the calibrated {w}x{h} image")

    def xy(self, u: float, v: float, z_m: float) -> tuple[float, float]:
        """Robot (X, Y) of an object point at height z_m seen at raw image pixel (u, v)."""
        self.check_pixel(u, v)
        if self.intrinsics:
            ((u, v),) = undistort_pixels(np.array([[u, v]], dtype=float), self.intrinsics)
        if self.camera is not None:  # a real camera: intersect the object's own plane
            assert self.intrinsics is not None
            rvec, tvec = self.camera
            k = self.intrinsics["camera_matrix"]
            return ray_to_plane(rvec, tvec, k, float(u), float(v), float(z_m), in_front=True)
        assert self.matrix is not None and self.mount_z_offset_m is not None
        return object_xy(self.matrix, float(u), float(v), float(z_m), self.mount_z_offset_m)


def calibration_device(cal: dict[str, Any]) -> str | None:
    """The camera whose sweep a calibration was fitted from, or None if that is unknown.

    Only the sweep log knows which camera recorded the samples; the intrinsics file only
    says which camera it was made for. A calibration records the sweep's camera once the
    fit has checked the intrinsics against it; for an older file, the sweep log it names
    is read and must have been recorded with the same intrinsics (same hash).
    """
    rec = cal.get("camera_intrinsics") or {}
    if "sweep_camera" in cal:  # and fitted with exactly the intrinsics that sweep recorded
        sweep = cal["sweep_camera"] or {}
        if not sweep.get("device") or rec.get("sha256") != sweep.get("intrinsics_sha256"):
            return None
        return str(sweep["device"])
    cam = logged_camera(Path(str(cal.get("samples_file") or "")))
    if cam is None or not rec.get("sha256") or rec["sha256"] != cam["intrinsics_sha256"]:
        return None
    return str(cam["device"]) if cam.get("device") else None


def load_object_calibration(path: Path, mount_z_offset: float | None = None) -> ObjectCalibration:
    """Load a calibration for object unprojection: accepted, with a measured marker height.

    ``mount_z_offset`` confirms the measured marker height for an older calibration that
    does not record where its value came from; it may not override a recorded measurement.
    """
    cal = json.loads(Path(path).read_text())
    if cal.get("joint_offsets_deg") or cal.get("diagnostic"):
        raise SystemExit(
            f"{path} is a joint-offset diagnosis, not a calibration: {DIAGNOSTIC_NOTE}"
        )
    if not (cal.get("acceptance") or {}).get("passed"):
        raise SystemExit(f"{path} is not accepted; refusing to use it")
    size = cal.get("image_size")
    if cal.get("model") == CAMERA_MODEL:
        if mount_z_offset is not None:
            raise SystemExit(
                f"{path} is a camera-pose calibration: it models the marker's position, so "
                "it takes no --mount-z-offset"
            )
        if not cal.get("camera_intrinsics"):
            raise SystemExit(f"{path} has no camera intrinsics")
        return ObjectCalibration(
            path=Path(path),
            matrix=None,
            mount_z_offset_m=None,
            z_table_m=cal.get("z_table_m"),
            image_size=(int(size[0]), int(size[1])) if size else None,
            intrinsics=intrinsics_from_record(cal["camera_intrinsics"]),
            device=calibration_device(cal),
            camera=(np.array(cal["camera_rvec"], float), np.array(cal["camera_tvec"], float)),
        )
    mount = cal.get("mount_z_offset_m")
    if "mount_z_offset_source" not in cal:
        # Older calibrations stored Google's 0.098 by default, measured or not.
        if mount_z_offset is None:
            raise SystemExit(
                f"{path} does not record that its mount_z_offset_m ({mount}) was "
                "measured (older fits stored 0.098 by default): refit with --mount-z-offset, "
                "or confirm the measured value with unproject --mount-z-offset"
            )
        mount = mount_z_offset
    elif mount_z_offset is not None and mount_z_offset != mount:
        raise SystemExit(
            f"--mount-z-offset {mount_z_offset} differs from the measured "
            f"mount_z_offset_m {mount} recorded in {path}"
        )
    problem = mount_problem(mount, "mount_z_offset_m")
    if problem:
        raise SystemExit(f"{path}: {problem}")
    return ObjectCalibration(
        path=Path(path),
        matrix=np.array(cal["projection_matrix_3x4"], dtype=float),
        mount_z_offset_m=float(mount),
        z_table_m=cal.get("z_table_m"),
        image_size=(int(size[0]), int(size[1])) if size else None,
        intrinsics=intrinsics_from_record(cal["camera_intrinsics"])
        if cal.get("camera_intrinsics")
        else None,
        device=calibration_device(cal),
    )


def kin_joints() -> tuple[str, ...]:
    import so101_kinematics as kin

    return tuple(kin.BODY_JOINTS)


def camera_shift_px(reference: np.ndarray, frame: np.ndarray) -> float | None:
    """How far ``frame``'s camera moved from ``reference``'s: the largest displacement of an
    image corner under the homography between them (grayscale images, same size), from
    ORB features matched across the two and RANSAC. Objects placed or moved between the
    frames are outliers. None when too few features match to tell."""
    import cv2

    orb = cv2.ORB_create(nfeatures=4000)
    k1, d1 = orb.detectAndCompute(reference, None)
    k2, d2 = orb.detectAndCompute(frame, None)
    if d1 is None or d2 is None:
        return None
    matches = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(d1, d2)
    if len(matches) < MIN_FRAME_INLIERS:
        return None
    a = np.float32([k1[m.queryIdx].pt for m in matches])
    b = np.float32([k2[m.trainIdx].pt for m in matches])
    h, inliers = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
    if h is None or int(inliers.sum()) < MIN_FRAME_INLIERS:
        return None
    rows, cols = reference.shape[:2]
    corners = np.float32([[0, 0], [cols - 1, 0], [cols - 1, rows - 1], [0, rows - 1]])
    moved = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), h).reshape(-1, 2) - corners
    return float(np.max(np.hypot(moved[:, 0], moved[:, 1])))


def _read_image(path: Path) -> tuple[str, Any]:
    """(sha256, grayscale image) from ONE read of the file: the hash checked is the hash of
    the pixels used, even if the file is replaced meanwhile. The image is None if the
    bytes are not one."""
    import cv2

    raw = Path(path).read_bytes()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    return hashlib.sha256(raw).hexdigest(), img


def read_table_points(path: Path) -> dict[str, Any]:
    """The table-points file, read once: its points, frame and frame hash all come from this
    one read (SystemExit if it is not a JSON object)."""
    try:
        data = json.loads(Path(path).read_bytes())
    except (OSError, ValueError) as e:
        raise SystemExit(f"{path}: cannot read the table points ({e})") from e
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: must be a JSON object")
    return data


def table_session_check(
    samples_path: Path, table_path: Path, image_size: tuple[int, int],
    data: dict[str, Any] | None = None,
) -> tuple[str | None, dict[str, Any] | None]:
    """(problem, record): are the table points' pixels from the camera position of the sweep?

    The sweep saves a reference frame before it moves (``camera.reference_frame`` in its
    start event, with its sha256). The table-points file names the overhead frame its
    ``uv_px`` were read from (``frame``, relative to the file). The two frames are compared
    (``camera_shift_px``): marks from another camera position, earlier or later, are
    refused, however well they fit. ``data`` is the table-points file as read once for the
    fit (``read_table_points``); each frame is read once, hashed and decoded from those bytes.
    """
    cam = logged_camera(samples_path) or {}
    ref = cam.get("reference_frame")
    if not ref:
        return (
            "the sweep log records no reference frame, so the table points cannot be tied to "
            "its camera position; re-run the sweep (it saves one) and read the marks' pixels "
            "from a frame taken after it without touching the camera"
        ), None
    ref = Path(ref)
    if not ref.is_file():
        return f"the sweep's reference frame {ref} is missing", None
    ref_sha, a = _read_image(ref)
    if ref_sha != cam.get("reference_frame_sha256"):
        return f"the sweep's reference frame {ref} is not the one the sweep saved", None
    if data is None:
        data = read_table_points(table_path)
    frame, recorded = data.get("frame"), data.get("frame_sha256")
    if not isinstance(frame, str) or not frame:
        return (
            f"{table_path} does not name the overhead frame its pixels were read from "
            '("frame": path relative to the file)'
        ), None
    if not (isinstance(recorded, str) and len(recorded) == 64
            and all(c in "0123456789abcdef" for c in recorded)):  # fmt: skip
        return (
            f"{table_path} does not record the sha256 of its frame as it was when the pixels "
            'were read ("frame_sha256")'
        ), None
    frame_path = Path(table_path).parent / frame
    if not frame_path.is_file():
        return f"{table_path}: frame {frame_path} not found", None
    frame_sha, b = _read_image(frame_path)
    if frame_sha != recorded:
        return (
            f"{frame_path} is not the photo the pixels were read from (its sha256 differs from "
            f"the recorded frame_sha256): it was replaced or edited since; read the pixels "
            "again from this photo"
        ), None
    for name, img in ((ref, a), (frame_path, b)):
        if img is None or (img.shape[1], img.shape[0]) != tuple(image_size):
            got = None if img is None else [img.shape[1], img.shape[0]]
            return f"{name}: not a {image_size[0]}x{image_size[1]} image (got {got})", None
    shift = camera_shift_px(a, b)
    if shift is None:
        return (
            f"{frame_path} and the sweep's reference frame {ref} share too few features to "
            "tell whether the camera moved between them"
        ), None
    if shift > MAX_CAMERA_SHIFT_PX:
        return (
            f"the camera moved between the sweep and {frame_path}: the image corners shift "
            f"{shift:.1f} px (limit {MAX_CAMERA_SHIFT_PX} px); mark and photograph the points "
            "at the sweep's camera position, or sweep again"
        ), None
    return None, {
        "reference_frame": str(ref),
        "reference_frame_sha256": cam["reference_frame_sha256"],
        "frame": str(frame_path),
        "frame_sha256": recorded,
        "camera_shift_px": round(shift, 3),
    }


def load_table_points(
    path: Path, z_table_m: float, image_size: tuple[int, int],
    data: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Table points for fit-camera, validated (raw pixels; SystemExit on any problem).

    File: {"z_table_m": z (optional), "points": [{"point": k, "xy_m": [x, y] (the tip's table
    position, from mark_table_points.py), "uv_px": [u, v] (the mark's raw pixel in the
    overhead image), "q_meas_deg": {...} (optional; needed for --fit-joint-offsets)}, ...]}.
    Rows are grouped into physical marks (``group_marks``); every mark is used in the fit
    and held out once, all its rows together, to judge it.
    """
    if data is None:
        data = read_table_points(path)
    z = data.get("z_table_m")
    if z is not None and not (_finite_number(z) and abs(float(z) - z_table_m) < 1e-6):
        raise SystemExit(f"{path}: z_table_m {z} differs from --z-table {z_table_m}")
    points = data.get("points")
    if not isinstance(points, list):
        raise SystemExit(f"{path}: needs a list of points")
    w, h = image_size
    out = []
    for i, p in enumerate(points, start=1):
        name = p.get("point", i)
        xy, uv = p.get("xy_m"), p.get("uv_px")
        if not all(
            isinstance(c, list) and len(c) == 2 and all(_finite_number(v) for v in c)
            for c in (xy, uv)
        ):
            raise SystemExit(f"{path}: point {name} needs xy_m and uv_px, two finite numbers each")
        if "role" in p:
            raise SystemExit(
                f"{path}: point {name} has a role: there are no fit/check roles any more, "
                "every point is used in the fit and held out once to judge it"
            )
        if not (0 <= uv[0] < w and 0 <= uv[1] < h):
            raise SystemExit(f"{path}: point {name}: pixel {uv} is outside the {w}x{h} image")
        q = p.get("q_meas_deg")
        out.append({"point": name, "xy_m": xy, "uv_px": uv, "q_meas_deg": q})
    marks = group_marks(out)
    problem = mark_conflict(out, marks)
    if problem:
        raise SystemExit(f"{path}: {problem}")
    for p, mark in zip(out, marks):
        p["mark"] = mark
    marks = len({p["mark"] for p in out})
    if marks < MIN_TABLE_MARKS:
        raise SystemExit(
            f"{path}: needs at least {MIN_TABLE_MARKS} distinct marks (has {marks} in "
            f"{len(out)} rows; rows with the same point label or tips within "
            f"{SAME_MARK_M * 1000:.0f} mm are one mark), spread over the workspace: each "
            "mark is held out once to judge the fit"
        )
    return out


def cmd_fit_camera(args: argparse.Namespace) -> int:
    offset = list(args.marker_offset) if args.marker_offset is not None else None
    problem = (
        marker_offset_problem(offset)
        or camera_height_problem(args.camera_height)
        or (None if _finite_number(args.prior_sigma) and args.prior_sigma > 0
            else f"--prior-sigma must be > 0 m, got {args.prior_sigma}")
        or (None if _finite_number(args.table_sigma) and args.table_sigma > 0
            else f"--table-sigma must be > 0 m, got {args.table_sigma}")
        or (None if _finite_number(args.joint_sigma) and args.joint_sigma > 0
            else f"--joint-sigma must be > 0 degrees, got {args.joint_sigma}")
    )  # fmt: skip
    if problem:
        raise SystemExit(problem)
    if args.fit_joint_offsets and args.table_points is None:
        raise SystemExit(
            "--fit-joint-offsets needs --table-points: without marks on the table the offsets "
            "trade off against the camera and the marker"
        )
    if problem:
        raise SystemExit(problem)
    if args.z_table is None or not _finite_number(args.z_table):
        raise SystemExit(
            "give --z-table (the table's height in the base frame): --camera-height is "
            "measured above the table, and the table accuracy is checked there"
        )
    samples = load_samples(args.samples)
    intr = load_intrinsics(args.camera)
    problem, sweep_camera = sweep_camera_check(args.samples, intr)
    if problem:
        print(f"NOT ACCEPTED: {problem}\nnothing written; {args.out} is unchanged")
        return 1
    expected = tuple(intr["image_size"])
    problem = image_size_problem(samples, expected)
    if problem:
        print(f"NOT ACCEPTED: {problem}\nnothing written; {args.out} is unchanged")
        return 1
    raw_uv = np.array([s["marker_uv_px"] for s in samples], dtype=float)
    fit_samples = with_pixels(samples, undistort_pixels(raw_uv, intr))
    table = None
    session = None
    if args.table_points is not None:
        data = read_table_points(args.table_points)  # once: points, frame and hash together
        table = load_table_points(args.table_points, args.z_table, expected, data)
        problem, session = table_session_check(args.samples, args.table_points, expected, data)
        if problem:
            print(f"NOT ACCEPTED: {problem}\nnothing written; {args.out} is unchanged")
            return 1
        if args.fit_joint_offsets:
            missing = [
                p["point"]
                for p in table
                if not isinstance(p["q_meas_deg"], dict)
                or not all(_finite_number(p["q_meas_deg"].get(j)) for j in kin_joints())
            ]
            if missing:
                raise SystemExit(
                    f"--fit-joint-offsets needs q_meas_deg (the joint angles mark_table_points.py "
                    f"records) for every table point; missing for {missing}"
                )
        ideal = undistort_pixels(np.array([p["uv_px"] for p in table], float), intr)
        table = [p | {"uv_px": [float(u), float(v)]} for p, (u, v) in zip(table, ideal)]
    try:
        fit = fit_camera_handeye(
            fit_samples,
            intr["camera_matrix"],
            offset,
            args.camera_height,
            sigma_m=args.prior_sigma,
            height_sigma_m=args.prior_sigma * 1.5,
            z_table_m=args.z_table,
            table_points=table,
            table_sigma_m=args.table_sigma,
            joint_sigma_deg=args.joint_sigma if args.fit_joint_offsets else None,
        )
    except ValueError as e:
        print(f"NOT ACCEPTED: {e}\nnothing written; {args.out} is unchanged")
        return 1
    result = fit | {
        "acceptance": camera_acceptance(fit),
        "pixels": "undistorted with camera intrinsics",
        "camera_intrinsics": intrinsics_record(intr),
        "sweep_camera": sweep_camera,  # what a live camera is verified against later
        "image_size": [int(v) for v in expected],
        "z_table_m": args.z_table,
        "samples_file": str(args.samples),
        "table_points_file": None if args.table_points is None else str(args.table_points),
        "table_points_session": session,  # their frame, checked against the sweep's camera
        "calibrated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    acc = result["acceptance"]
    if args.fit_joint_offsets:
        # The camera here is fitted to corrected joint angles the arm does not use: it is
        # a diagnosis of the arm, never a calibration (see diagnostic_path).
        target = diagnostic_path(args.out)
        result["acceptance"] = acc | {"passed": False, "fit_checks_passed": acc["passed"]}
        result["diagnostic"] = DIAGNOSTIC_NOTE
    else:
        target = args.out if acc["passed"] else rejected_path(args.out)
    write_json_atomic(target, result)
    cam = result["camera_xyz_m"]
    off = result["marker_offset_m"]
    print(f"camera fit {fit['num_samples']} samples -> {target}")
    print(f"  camera at ({cam[0]:.3f}, {cam[1]:.3f}, {cam[2]:.3f}) m; marker "
          f"{off[0] * 1000:.0f} mm forward, {off[1] * 1000:.0f} mm left, {off[2] * 1000:.0f} mm "
          "above the tip (gripper down)")  # fmt: skip
    for name, c in acc["checks"].items():
        print(
            f"  {name:24s} {c['value']} (limit {c['op']} {c['limit']})  "
            f"{'PASS' if c['ok'] else 'FAIL'}"
        )
    if args.fit_joint_offsets:
        offsets = ", ".join(f"{j} {v:+.2f}" for j, v in result["joint_offsets_deg"].items())
        print(f"DIAGNOSTIC ONLY (joint offsets {offsets} degrees): {DIAGNOSTIC_NOTE}")
        print(f"{args.out} is unchanged")
        return 1
    if acc["passed"]:
        print("ACCEPTED")
        return 0
    print(f"NOT ACCEPTED; {args.out} is unchanged")
    return 1


def cmd_unproject(args: argparse.Namespace) -> int:
    cal = load_object_calibration(args.calibration, args.mount_z_offset)
    cal.check_pixel(*args.uv)
    z = args.z if args.z is not None else cal.z_table_m
    if z is None:
        raise SystemExit("give --z (the calibration has no z_table_m)")
    if not _finite_number(z):
        raise SystemExit(f"the plane height must be a finite number of metres, got {z}")
    try:
        x, y = cal.xy(*args.uv, z)
    except ValueError as e:
        raise SystemExit(f"cannot unproject: {e}") from e
    out = {"uv_px": list(args.uv), "z_m": z, "mount_z_offset_m": cal.mount_z_offset_m}
    if cal.camera is not None:
        out["model"] = CAMERA_MODEL
    print(json.dumps(out | {"xy_m": [round(x, 5), round(y, 5)]}))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="fit M from recorded samples and check acceptance")
    f.add_argument(
        "--samples",
        type=Path,
        required=True,
        help="handeye_samples.json (list) or a handeye_sweep_<UTC>.jsonl run log",
    )
    f.add_argument("--camera", type=Path, help="camera_<name>.json: undistort marker pixels first")
    f.add_argument(
        "--image-size",
        type=int,
        nargs=2,
        default=DEFAULT_IMAGE_SIZE,
        metavar=("W", "H"),
        help="image size of the samples when neither the samples nor --camera give it",
    )
    f.add_argument("--z-table", type=float, help="measured table height (m, base frame), recorded")
    f.add_argument(
        "--mount-z-offset",
        type=float,
        help="marker height above the gripper tip (m), measured on the arm (Google's mount: "
        "0.098, the wrist-roll origin); required unless the sweep log records it",
    )
    f.add_argument(
        "--reg-lambda",
        type=float,
        default=DEFAULT_REG_LAMBDA,
        help=f"Tikhonov weight on M[2, 0..2] (default {DEFAULT_REG_LAMBDA}; Google: "
        f"{GOOGLE_REG_LAMBDA}, which biases table points)",
    )
    f.add_argument("--out", type=Path, default=Path("config/handeye_calibration.json"))
    f.set_defaults(func=cmd_fit)
    c = sub.add_parser(
        "fit-camera", help="fit the camera pose and the marker's position on the gripper"
    )
    c.add_argument("--samples", type=Path, required=True, help="a handeye_sweep_<UTC>.jsonl log")
    c.add_argument("--camera", type=Path, required=True, help="camera_<name>.json intrinsics")
    c.add_argument("--z-table", type=float, help="measured table height (m, base frame)")
    c.add_argument(
        "--marker-offset", type=float, nargs=3, metavar=("FWD", "LEFT", "UP"),
        help="measured marker position relative to the tip (m), gripper pointing down",
    )  # fmt: skip
    c.add_argument(
        "--camera-height", type=float,
        help="measured lens height above the table (m); needs --z-table",
    )  # fmt: skip
    c.add_argument(
        "--prior-sigma", type=float, default=DEFAULT_PRIOR_SIGMA_M,
        help="trust in the marker measurement (m); the camera height gets 1.5x",
    )  # fmt: skip
    c.add_argument(
        "--table-points", type=Path,
        help="marked table points with their marks' pixels (JSON); each is also held out once",
    )  # fmt: skip
    c.add_argument(
        "--table-sigma", type=float, default=DEFAULT_TABLE_SIGMA_M,
        help="trust in a marked table point (m): sticker placement and the tip's FK",
    )  # fmt: skip
    c.add_argument(
        "--fit-joint-offsets", action="store_true",
        help="diagnose the arm: also fit offsets of shoulder_lift, elbow_flex and wrist_flex "
        "(needs table points with q_meas_deg). Writes <out>.joint-offsets.json, never --out: "
        "the offsets belong in the arm's calibration, then refit without this option",
    )  # fmt: skip
    c.add_argument(
        "--joint-sigma", type=float, default=DEFAULT_JOINT_SIGMA_DEG,
        help="soft bound on the joint offsets (degrees)",
    )  # fmt: skip
    c.add_argument("--out", type=Path, default=Path("config/handeye_calibration.json"))
    c.set_defaults(func=cmd_fit_camera)
    u = sub.add_parser("unproject", help="pixel -> robot (X, Y) of an object point at height z")
    u.add_argument("--calibration", type=Path, required=True)
    u.add_argument("--uv", type=float, nargs=2, required=True, metavar=("U", "V"))
    u.add_argument(
        "--z",
        type=float,
        help="height of the object point (m, e.g. a cube's top); default: the calibration's "
        "z_table_m",
    )
    u.add_argument(
        "--mount-z-offset",
        type=float,
        help="confirm the measured marker height for an older calibration that does not "
        "record it; must match a recorded measurement",
    )
    u.set_defaults(func=cmd_unproject)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
