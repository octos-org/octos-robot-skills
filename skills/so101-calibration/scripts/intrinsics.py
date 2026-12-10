#!/usr/bin/env python3
"""Camera intrinsic calibration with a printed checkerboard (OpenCV).

Three subcommands:

  capture    open a V4L2 camera, set its controls, and auto-save checkerboard
             views that are sharp, still, not clipped and different from the
             views already saved
  calibrate  detect corners in the saved views, fit the intrinsics with one or
             more distortion models, and write camera_<name>.json
  undistort  write an undistorted copy of an image using a camera_<name>.json,
             for a visual check (straight lines should come out straight)

Distortion models:

  standard   cv2.calibrateCamera, k1 k2 p1 p2 k3
  rational   cv2.calibrateCamera + CALIB_RATIONAL_MODEL, k1..k6 p1 p2
  fisheye    cv2.fisheye.calibrate, equidistant model, k1..k4

The reported error is the RMS reprojection error over all corners of all
views, in pixels, computed the same way for every model.

This script only reads cameras. It never talks to the arm or the serial port.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any
from pathlib import Path

# OpenCV's V4L2 backend waits this many seconds for each frame (its default is 10); bounded
# before any capture so a silent camera fails fast. A value the user set is kept.
V4L_SELECT_TIMEOUT_S = 2
os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", str(V4L_SELECT_TIMEOUT_S))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

MODELS = ("standard", "rational", "fisheye")
DEFAULT_PATTERN = (9, 6)  # inner corners (cols, rows) of a 10 x 7 squares board
DEFAULT_SQUARE_MM = 25.0
TARGET_RMS_PX = 0.5
COVERAGE_GRID = 4  # image split into 4 x 4 cells for the coverage check
# Run the calibration optimiser to convergence. OpenCV's default (30 iterations) can stop
# early: OpenCV 4.14 left a synthetic fit at 0.63 px that converges to 0.07 px.
FIT_CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 200, 1e-9)

# ---------------------------------------------------------------- detection


def board_points(pattern: tuple[int, int], square_mm: float) -> np.ndarray:
    """3D corner positions on the board plane (z = 0), in mm, row-major."""
    cols, rows = pattern
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return grid


def detect_corners(gray: np.ndarray, pattern: tuple[int, int]) -> np.ndarray | None:
    """Return (N, 2) float32 sub-pixel corners, or None if the board is not found."""
    flags = cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
    ok, corners = cv2.findChessboardCornersSB(gray, pattern, flags)
    if ok:
        return corners.reshape(-1, 2).astype(np.float32)
    ok, corners = cv2.findChessboardCorners(
        gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE
    )
    if not ok:
        return None
    term = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), term)
    return corners.reshape(-1, 2).astype(np.float32)


def board_quality(gray: np.ndarray, pattern: tuple[int, int], corners: np.ndarray) -> dict:
    """Edge sharpness (px, lower is sharper) and clipping inside the board."""
    sharp = cv2.estimateChessboardSharpness(gray, pattern, corners.reshape(-1, 1, 2))
    sharp = sharp[0] if isinstance(sharp[0], tuple) else sharp
    hull = cv2.convexHull(corners.astype(np.int32))
    mask = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    inside = gray[mask > 0]
    return {
        "sharpness_px": float(sharp[0]),
        "black_level": float(sharp[1]),
        "white_level": float(sharp[2]),
        "clipped_fraction": float(np.mean(inside >= 254)) if inside.size else 0.0,
    }


def pose_signature(
    corners: np.ndarray, pattern: tuple[int, int], size: tuple[int, int]
) -> np.ndarray:
    """A small vector describing where the board is and how it is tilted.

    centre x/y and apparent size (all relative to the image), plus the length
    ratios of opposite board edges, which change with tilt about each axis.
    """
    cols, rows = pattern
    c = corners.reshape(rows, cols, 2)
    w, h = size
    centre = c.reshape(-1, 2).mean(0) / (w, h)
    area = cv2.contourArea(cv2.convexHull(c.reshape(-1, 2))) / (w * h)
    top = np.linalg.norm(c[0, -1] - c[0, 0])
    bottom = np.linalg.norm(c[-1, -1] - c[-1, 0])
    left = np.linalg.norm(c[-1, 0] - c[0, 0])
    right = np.linalg.norm(c[-1, -1] - c[0, -1])
    tilt_x = math.log(top / bottom)
    tilt_y = math.log(left / right)
    return np.array([centre[0], centre[1], math.sqrt(area), tilt_x, tilt_y])


def is_novel(sig: np.ndarray, saved: list[np.ndarray], min_distance: float) -> bool:
    return all(np.linalg.norm(sig - s) >= min_distance for s in saved)


def coverage(
    all_corners: list[np.ndarray], size: tuple[int, int], grid: int = COVERAGE_GRID
) -> float:
    """Fraction of grid x grid image cells that contain at least one corner."""
    w, h = size
    hit = np.zeros((grid, grid), bool)
    for corners in all_corners:
        ix = np.clip((corners[:, 0] / w * grid).astype(int), 0, grid - 1)
        iy = np.clip((corners[:, 1] / h * grid).astype(int), 0, grid - 1)
        hit[iy, ix] = True
    return float(hit.mean())


# ---------------------------------------------------------------- fitting


@dataclass
class Fit:
    model: str
    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    rms_px: float
    per_view_rms_px: list[float] = field(default_factory=list)


def project(model: str, obj: np.ndarray, rvec, tvec, K: np.ndarray, D: np.ndarray) -> np.ndarray:
    if model == "fisheye":
        pts, _ = cv2.fisheye.projectPoints(
            obj.reshape(-1, 1, 3).astype(np.float64), rvec, tvec, K, D
        )
    else:
        pts, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
    return pts.reshape(-1, 2)


def fit(
    model: str, obj_pts: list[np.ndarray], img_pts: list[np.ndarray], size: tuple[int, int]
) -> Fit:
    """Fit one distortion model. obj_pts (N, 3) mm, img_pts (N, 2) px, size (w, h)."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    term = FIT_CRITERIA
    if model == "fisheye":
        obj = [o.reshape(1, -1, 3).astype(np.float64) for o in obj_pts]
        img = [i.reshape(1, -1, 2).astype(np.float64) for i in img_pts]
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        _, K, D, rvecs, tvecs = cv2.fisheye.calibrate(
            obj, img, size, None, None, flags=flags, criteria=term
        )
    else:
        obj = [o.astype(np.float32) for o in obj_pts]
        img = [i.reshape(-1, 1, 2).astype(np.float32) for i in img_pts]
        flags = cv2.CALIB_RATIONAL_MODEL if model == "rational" else 0
        _, K, D, rvecs, tvecs = cv2.calibrateCamera(
            obj, img, size, None, None, flags=flags, criteria=term
        )

    sq_errors, per_view = [], []
    for o, i, r, t in zip(obj_pts, img_pts, rvecs, tvecs):
        d2 = np.sum((project(model, o, r, t, K, D) - i.reshape(-1, 2)) ** 2, axis=1)
        sq_errors.append(d2)
        per_view.append(float(math.sqrt(d2.mean())))
    rms = float(math.sqrt(np.concatenate(sq_errors).mean()))
    return Fit(model, K, D.reshape(-1), rms, per_view)


def fit_with_rejection(
    model: str,
    obj_pts: list[np.ndarray],
    img_pts: list[np.ndarray],
    size: tuple[int, int],
    reject_factor: float,
    min_views: int,
) -> tuple[Fit, list[int]]:
    """Fit, then drop views whose error exceeds reject_factor x median, once, and refit.

    Returns the fit and the indices (into the input lists) of the rejected views.
    reject_factor <= 0 disables rejection.
    """
    first = fit(model, obj_pts, img_pts, size)
    if reject_factor <= 0:
        return first, []
    median = float(np.median(first.per_view_rms_px))
    bad = [k for k, e in enumerate(first.per_view_rms_px) if e > reject_factor * median]
    if not bad or len(obj_pts) - len(bad) < min_views:
        return first, []
    keep = [k for k in range(len(obj_pts)) if k not in bad]
    second = fit(model, [obj_pts[k] for k in keep], [img_pts[k] for k in keep], size)
    return second, bad


def view_errors(model: str, K: np.ndarray, D: np.ndarray, obj: np.ndarray, img: np.ndarray):
    """Squared reprojection errors of one view whose pose is solved with fixed intrinsics."""
    pts = img.reshape(-1, 1, 2).astype(np.float64)
    if model == "fisheye":
        und = cv2.fisheye.undistortPoints(pts, K, D)
        _, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), und, np.eye(3), None)
    else:
        _, rvec, tvec = cv2.solvePnP(obj.astype(np.float64), pts, K, D)
    return np.sum((project(model, obj, rvec, tvec, K, D) - img.reshape(-1, 2)) ** 2, axis=1)


def make_folds(n: int, folds: int = 5, seed: int = 0) -> list[list[int]] | None:
    """Split view indices 0..n-1 into ``folds`` shuffled folds, or None if too few views.

    The folds are made once and shared by every model, so the models are compared on
    exactly the same held-out views.
    """
    if folds < 2 or n < 2 * folds:
        return None
    order = np.random.default_rng(seed).permutation(n)
    return [sorted(int(k) for k in fold) for fold in np.array_split(order, folds)]


def holdout_rms(
    model: str,
    obj_pts: list[np.ndarray],
    img_pts: list[np.ndarray],
    size: tuple[int, int],
    folds: list[list[int]],
    reject_factor: float = 0.0,
    min_views: int = 10,
) -> float:
    """k-fold held-out RMS error: fit on the other folds, measure on the held-out fold.

    A model with more terms always fits the training views at least as well; the
    held-out error shows whether it also predicts views it has not seen. Outlier
    rejection (``reject_factor``) runs inside each training fold only; every held-out
    view is scored, so a model cannot look better by dropping the views it predicts badly.
    """
    sq = []
    for held in folds:
        held_set = set(held)
        train = [k for k in range(len(obj_pts)) if k not in held_set]
        f, _ = fit_with_rejection(
            model,
            [obj_pts[k] for k in train],
            [img_pts[k] for k in train],
            size,
            reject_factor,
            min_views,
        )
        for k in held:
            sq.append(view_errors(model, f.camera_matrix, f.dist_coeffs, obj_pts[k], img_pts[k]))
    return float(math.sqrt(np.concatenate(sq).mean()))


# Tie-break order: the most widely supported, fewest-surprises model first.
SIMPLICITY = ("standard", "fisheye", "rational")


def choose_model(scores: dict[str, float], tolerance: float = 0.05) -> str:
    """The simplest model whose score is within `tolerance` (relative) of the best."""
    best = min(scores.values())
    for model in SIMPLICITY:
        if model in scores and scores[model] <= best * (1 + tolerance):
            return model
    return min(scores, key=scores.__getitem__)


def fold_radius_px(model: str, K: np.ndarray, D: np.ndarray, max_radius_px: float) -> float | None:
    """Image radius (px from the principal point) where the radial distortion stops
    increasing, i.e. where the model folds back on itself; None if it does not
    fold within max_radius_px. Points beyond a fold cannot be undistorted.
    """
    f = float(K[0, 0] + K[1, 1]) / 2
    if model == "fisheye":
        t = np.linspace(0, math.pi / 2, 100001)[:-1]
        k1, k2, k3, k4 = (float(v) for v in D[:4])
        r = t * (1 + k1 * t**2 + k2 * t**4 + k3 * t**6 + k4 * t**8)
    else:
        x = np.linspace(0, 10, 200001)
        x2 = x * x
        k = np.zeros(8)
        coeffs = np.asarray(D, float).ravel()
        k[: min(8, coeffs.size)] = coeffs[:8]
        k1, k2, _p1, _p2, k3, k4, k5, k6 = k
        num = 1 + k1 * x2 + k2 * x2**2 + k3 * x2**3
        den = 1 + k4 * x2 + k5 * x2**2 + k6 * x2**3
        with np.errstate(divide="ignore", invalid="ignore"):
            r = x * num / den
    r_px = r * f
    falling = np.flatnonzero(~(np.diff(r_px) > 0))
    if falling.size == 0:
        return None
    peak = float(r_px[falling[0]])
    return peak if peak < max_radius_px else None


def corner_radius_px(K: np.ndarray, size: tuple[int, int]) -> float:
    w, h = size
    c = K[:2, 2]
    corners = np.array([[0, 0], [w, 0], [0, h], [w, h]], float)
    return float(np.linalg.norm(corners - c, axis=1).max())


# ---------------------------------------------------------------- camera I/O


def parse_controls(items: list[str]) -> dict[str, str]:
    controls = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            raise SystemExit(f"--ctrl expects name=value, got {item!r}")
        controls[key] = value
    return controls


def apply_controls(
    device: str, controls: dict[str, str], deadline: float | None = None
) -> dict[str, str]:
    """Set V4L2 controls (in the order given) and return what the driver reports back.

    With ``deadline`` (time.monotonic()), every v4l2-ctl call gets only the time left, so a
    hung driver cannot hold the caller past it.
    """
    if not controls:
        return {}
    if shutil.which("v4l2-ctl") is None:
        raise SystemExit("v4l2-ctl not found (apt install v4l-utils)")

    def v4l2_ctl(args: list[str], **kw: Any) -> subprocess.CompletedProcess:
        timeout = None
        if deadline is not None:
            timeout = deadline - time.monotonic()
            if timeout <= 0:
                raise SystemExit(f"{device}: no time left for v4l2-ctl {' '.join(args)}")
        try:
            return subprocess.run(
                ["v4l2-ctl", "-d", device, *args], check=True, timeout=timeout, **kw
            )
        except subprocess.TimeoutExpired as e:
            raise SystemExit(
                f"{device}: v4l2-ctl {' '.join(args)} did not finish within the camera time limit"
            ) from e

    for key, value in controls.items():
        v4l2_ctl(["-c", f"{key}={value}"])
    out = v4l2_ctl(["-C", ",".join(controls)], capture_output=True, text=True).stdout
    readback = {}
    for line in out.splitlines():
        key, _, value = line.partition(":")
        readback[key.strip()] = value.strip()
    return readback


def open_camera(device: str, size: tuple[int, int], fourcc: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {device}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if actual != size:
        raise SystemExit(
            f"{device}: asked for {size[0]}x{size[1]}, driver gave {actual[0]}x{actual[1]}"
        )
    return cap


MAX_BAD_FRAMES = 30
STARTUP_TIMEOUT_S = 10.0  # stream start, controls and draining the queued frames
DEFAULT_V4L_BUFFERS = 4  # OpenCV's V4L2 buffer count when the backend does not report one


def queued_buffers(cap: cv2.VideoCapture) -> int:
    """How many frames the driver may already hold when the controls change."""
    n = cap.get(cv2.CAP_PROP_BUFFERSIZE)
    return int(n) if n and n > 0 else DEFAULT_V4L_BUFFERS


def read_frame(cap: cv2.VideoCapture) -> np.ndarray | None:
    """One frame, or None for a dropped or corrupt frame.

    Some UVC cameras send empty MJPEG buffers right after the stream starts;
    OpenCV 4.5 raises on those instead of returning ok=False.
    """
    try:
        ok, frame = cap.read()
    except cv2.error:
        return None
    return frame if ok and frame is not None and frame.size else None


VIEW_PREFIX = "view_"
# Settings that must match when views are appended to an existing set.
SESSION_KEYS = ("device_path", "image_size", "fourcc", "pattern_inner_corners", "controls")


def next_view_index(paths: list[Path]) -> int:
    """One past the highest existing view number, so a gap never leads to an overwrite."""
    numbers = [
        int(p.stem[len(VIEW_PREFIX) :]) for p in paths if p.stem[len(VIEW_PREFIX) :].isdigit()
    ]
    return max(numbers) + 1 if numbers else 0


def settings_mismatch(existing: dict, new: dict, keys: tuple[str, ...] = SESSION_KEYS) -> list[str]:
    """Human-readable differences between two capture settings, for the keys given."""
    return [
        f"{key}: existing {existing.get(key)!r}, now {new.get(key)!r}"
        for key in keys
        if existing.get(key) != new.get(key)
    ]


def write_image(path: Path, image: np.ndarray, note: str = "") -> None:
    """Write an image and confirm a non-empty file is on disk; exit with an error otherwise.

    ``cv2.imwrite`` returns False instead of raising (missing directory, full disk,
    unknown extension), so its result must be checked before anything reports success.
    """
    if not cv2.imwrite(str(path), image) or not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"could not write {path}{note}")


def save_view(path: Path, frame: np.ndarray) -> None:
    """Write one view and make sure it is on disk before it is counted."""
    write_image(path, frame, "; nothing more is saved")


# ---------------------------------------------------------------- subcommands


def cmd_capture(args: argparse.Namespace) -> int:
    pattern = tuple(args.pattern)
    size = tuple(args.size)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    existing = sorted(out.glob(f"{VIEW_PREFIX}*.png"))
    if existing and not args.append:
        raise SystemExit(
            f"{out} already has {len(existing)} views; use --append or a new directory"
        )
    meta_path = out / "capture.json"
    previous_meta: dict | None = None
    if existing:
        if not meta_path.exists():
            raise SystemExit(f"{out} has views but no capture.json; cannot check the settings")
        previous_meta = json.loads(meta_path.read_text())
    requested = {
        "device_path": args.device,
        "image_size": list(size),
        "fourcc": args.fourcc,
        "pattern_inner_corners": list(pattern),
    }
    if previous_meta is not None:
        diff = settings_mismatch(previous_meta, requested, tuple(requested))
        if diff:
            raise SystemExit(
                "refusing to append views taken with other settings:\n  " + "\n  ".join(diff)
            )

    cap = open_camera(args.device, size, args.fourcc)
    try:
        # Set the controls once the stream runs: some UVC cameras (Logitech C920) do not
        # reliably keep exposure and gain set before the first frame. Then drain every frame
        # the driver may have queued before the change, so no saved view predates the
        # controls recorded in capture.json. Real frames only, within STARTUP_TIMEOUT_S.
        startup_deadline = time.monotonic() + STARTUP_TIMEOUT_S

        def next_real_frame() -> None:
            while time.monotonic() < startup_deadline:
                if read_frame(cap) is not None:
                    return
            raise SystemExit(f"{args.device}: no frame within {STARTUP_TIMEOUT_S:.0f} s")

        next_real_frame()
        readback = apply_controls(args.device, parse_controls(args.ctrl), deadline=startup_deadline)
        for _ in range(queued_buffers(cap)):
            next_real_frame()
    except BaseException:
        cap.release()
        raise
    now = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    if previous_meta is not None:
        diff = settings_mismatch(previous_meta, {"controls": readback}, ("controls",))
        if diff:
            cap.release()
            raise SystemExit(
                "refusing to append views taken with other settings:\n  " + "\n  ".join(diff)
            )
        meta = dict(previous_meta)  # keep the original session's record as it was
    else:
        meta = requested | {
            "device": os.path.realpath(args.device)
            if args.device.startswith("/dev/v4l")
            else args.device,
            "controls": readback,
            "started": now,
        }
    meta["sessions"] = [*meta.get("sessions", []), {"started": now, "views_before": len(existing)}]
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    print(f"capturing from {args.device} at {size[0]}x{size[1]}, controls {readback}", flush=True)

    for _ in range(args.warmup):  # let exposure and white balance settle
        read_frame(cap)

    saved_sigs: list[np.ndarray] = []
    saved_corners: list[np.ndarray] = []
    for path in existing:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        corners = detect_corners(gray, pattern)
        if corners is not None:
            saved_sigs.append(pose_signature(corners, pattern, size))
            saved_corners.append(corners)
    index = next_view_index(existing)

    show = args.preview and bool(os.environ.get("DISPLAY"))
    previous = None
    last_reason = ""
    bad_frames = 0
    deadline = time.monotonic() + args.timeout
    try:
        while len(saved_sigs) < args.views and time.monotonic() < deadline:
            frame = read_frame(cap)
            if frame is None:
                bad_frames += 1
                if bad_frames >= MAX_BAD_FRAMES:
                    raise SystemExit(f"{args.device}: {bad_frames} bad frames in a row")
                continue
            bad_frames = 0
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners = detect_corners(gray, pattern)
            reason = ""
            if corners is None:
                reason = "no board"
                previous = None
            else:
                moved = np.inf if previous is None else float(np.abs(corners - previous).max())
                previous = corners
                q = board_quality(gray, pattern, corners)
                sig = pose_signature(corners, pattern, size)
                if moved > args.max_motion:
                    reason = "hold still"
                elif q["sharpness_px"] > args.max_sharpness:
                    reason = f"blurry ({q['sharpness_px']:.1f} px)"
                elif q["clipped_fraction"] > args.max_clipped:
                    reason = f"clipped ({100 * q['clipped_fraction']:.1f} %)"
                elif not is_novel(sig, saved_sigs, args.min_novelty):
                    reason = "too similar to a saved view: move or tilt the board"
                else:
                    name = f"{VIEW_PREFIX}{index:03d}.png"
                    save_view(out / name, frame)  # raises before anything is counted
                    index += 1
                    saved_sigs.append(sig)
                    saved_corners.append(corners)
                    cov = coverage(saved_corners, size)
                    print(
                        f"saved {name}  [{len(saved_sigs)}/{args.views}]  "
                        f"sharpness {q['sharpness_px']:.1f} px, "
                        f"clipped {100 * q['clipped_fraction']:.1f} %, "
                        f"coverage {100 * cov:.0f} %",
                        flush=True,
                    )
                    previous = None
            if reason and reason != last_reason:
                print(f"  {reason}", flush=True)
            last_reason = reason
            if show:
                view = frame.copy()
                if corners is not None:
                    cv2.drawChessboardCorners(view, pattern, corners.reshape(-1, 1, 2), True)
                for c in saved_corners:
                    for x, y in c[[0, pattern[0] - 1, -pattern[0], -1]]:
                        cv2.circle(view, (int(x), int(y)), 3, (0, 200, 0), -1)
                cv2.putText(
                    view,
                    f"{len(saved_sigs)}/{args.views} {reason}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
                cv2.imshow("intrinsics capture", view)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()

    cov = coverage(saved_corners, size)
    print(
        f"done: {len(saved_sigs)} views in {out}, corner coverage {100 * cov:.0f} % "
        f"of {COVERAGE_GRID}x{COVERAGE_GRID} cells"
    )
    return 0 if len(saved_sigs) >= args.views else 1


def cmd_calibrate(args: argparse.Namespace) -> int:
    pattern = tuple(args.pattern)
    images = sorted(Path(args.images).glob("view_*.png"))
    if not images:
        raise SystemExit(f"no view_*.png in {args.images}")
    capture_meta_path = Path(args.images) / "capture.json"
    capture_meta = json.loads(capture_meta_path.read_text()) if capture_meta_path.exists() else {}

    obj = board_points(pattern, args.square_mm)
    names, obj_pts, img_pts, failed = [], [], [], []
    size = None
    for path in images:
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        this_size = (gray.shape[1], gray.shape[0])
        if size is None:
            size = this_size
        elif this_size != size:
            raise SystemExit(f"{path.name} is {this_size}, expected {size}")
        corners = detect_corners(gray, pattern)
        if corners is None:
            failed.append(path.name)
            continue
        names.append(path.name)
        obj_pts.append(obj)
        img_pts.append(corners)
    print(
        f"{len(names)} of {len(images)} views usable"
        + (f"; no board in {failed}" if failed else "")
    )
    if len(names) < args.min_views:
        raise SystemExit(f"need at least {args.min_views} usable views")

    models = MODELS if args.model == "all" else (args.model,)
    folds = make_folds(len(names), args.folds)  # the same held-out views for every model
    results = {}
    holdout: dict[str, float] = {}
    for model in models:
        try:
            result, rejected = fit_with_rejection(
                model, obj_pts, img_pts, size, args.reject, args.min_views
            )
            ho = (
                None
                if folds is None
                else holdout_rms(model, obj_pts, img_pts, size, folds, args.reject, args.min_views)
            )
        except cv2.error as exc:
            print(f"{model:9s} failed: {exc.err}")
            continue
        results[model] = (result, rejected)
        if ho is not None:
            holdout[model] = ho
        flag = "PASS" if result.rms_px < TARGET_RMS_PX else "fail"
        held = f"  held-out {ho:.3f} px" if ho is not None else ""
        dropped = f", rejected {[names[k] for k in rejected]}" if rejected else ""
        print(f"{model:9s} rms {result.rms_px:.3f} px{held}  {flag}{dropped}")
    if not results:
        raise SystemExit("no model could be fitted")

    if args.choose:
        chosen, rule = args.choose, "--choose"
    elif holdout:
        chosen = choose_model(holdout, args.tie)
        rule = f"simplest model within {100 * args.tie:g} % of the best held-out error"
    else:
        chosen = min(results, key=lambda m: results[m][0].rms_px)
        rule = "lowest fit error (too few views for held-out)"
    if chosen not in results:
        raise SystemExit(f"model {chosen!r} was not fitted")
    result, rejected = results[chosen]
    kept = [n for k, n in enumerate(names) if k not in rejected]
    kept_corners = [c for k, c in enumerate(img_pts) if k not in rejected]
    cov = coverage(kept_corners, size)
    K = result.camera_matrix
    trusted = float(np.linalg.norm(np.concatenate(kept_corners) - K[:2, 2], axis=1).max())
    corner_r = corner_radius_px(K, size)
    fold = fold_radius_px(chosen, K, result.dist_coeffs, corner_r)

    record = {
        "camera": args.name,
        "device": capture_meta.get("device_path") or capture_meta.get("device"),
        "image_size": [int(size[0]), int(size[1])],
        "model": chosen,
        "model_selection": rule,
        "camera_matrix": K.tolist(),
        "dist_coeffs": result.dist_coeffs.tolist(),
        "fx": float(K[0, 0]),
        "fy": float(K[1, 1]),
        "cx": float(K[0, 2]),
        "cy": float(K[1, 2]),
        "rms_reprojection_error_px": round(result.rms_px, 4),
        "holdout_rms_px": round(holdout[chosen], 4) if chosen in holdout else None,
        "target_rms_px": TARGET_RMS_PX,
        "passed": result.rms_px < TARGET_RMS_PX,
        "all_models_rms_px": {m: round(r.rms_px, 4) for m, (r, _) in results.items()},
        "all_models_holdout_rms_px": {m: round(v, 4) for m, v in holdout.items()},
        "trusted_radius_px": round(trusted, 1),
        "image_corner_radius_px": round(corner_r, 1),
        "fold_radius_px": None if fold is None else round(fold, 1),
        "views_used": len(kept),
        "views_rejected": [names[k] for k in rejected],
        "views_without_board": failed,
        "per_view_rms_px": {n: round(e, 4) for n, e in zip(kept, result.per_view_rms_px)},
        "corner_coverage": round(cov, 3),
        "pattern": {"inner_corners": list(pattern), "square_mm": args.square_mm},
        "capture": capture_meta,
        "opencv_version": cv2.__version__,
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }
    out = Path(args.out) if args.out else Path(f"camera_{args.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"chose {chosen} ({rule}): rms {result.rms_px:.3f} px over {len(kept)} views, "
        f"fx {K[0, 0]:.1f} fy {K[1, 1]:.1f} cx {K[0, 2]:.1f} cy {K[1, 2]:.1f} -> {out}"
    )
    print(
        f"corners reach {trusted:.0f} px from the principal point "
        f"(image corners {corner_r:.0f} px); grid coverage {100 * cov:.0f} %"
    )
    if cov < args.min_coverage:
        print(
            f"warning: corners cover only {100 * cov:.0f} % of the image grid; "
            "add views near the edges and corners"
        )
    if trusted < args.min_radius * corner_r:
        print(
            f"warning: no corners beyond {trusted:.0f} px from the centre; the model is "
            "extrapolated towards the image edges. Add views with the board at the edges"
        )
    if fold is not None:
        print(
            f"warning: the {chosen} model folds at {fold:.0f} px from the centre; "
            "points beyond that cannot be undistorted"
        )
    return 0 if record["passed"] else 1


def load_camera(path: str) -> tuple[str, np.ndarray, np.ndarray, tuple[int, int]]:
    data = json.loads(Path(path).read_text())
    return (
        data["model"],
        np.array(data["camera_matrix"], np.float64),
        np.array(data["dist_coeffs"], np.float64),
        tuple(data["image_size"]),
    )


def undistort_image(
    image: np.ndarray, model: str, K: np.ndarray, D: np.ndarray, balance: float
) -> np.ndarray:
    """balance 0 crops to valid pixels only, 1 keeps the whole original field of view."""
    h, w = image.shape[:2]
    if model == "fisheye":
        newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, (w, h), np.eye(3), balance=balance
        )
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), newK, (w, h), cv2.CV_16SC2)
    else:
        newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), balance, (w, h))
        m1, m2 = cv2.initUndistortRectifyMap(K, D, np.eye(3), newK, (w, h), cv2.CV_16SC2)
    return cv2.remap(image, m1, m2, cv2.INTER_LINEAR)


def cmd_undistort(args: argparse.Namespace) -> int:
    model, K, D, size = load_camera(args.camera)
    image = cv2.imread(args.image)
    if image is None:
        raise SystemExit(f"cannot read {args.image}")
    if (image.shape[1], image.shape[0]) != size:
        raise SystemExit(
            f"image is {image.shape[1]}x{image.shape[0]}, calibration is {size[0]}x{size[1]}"
        )
    write_image(Path(args.out), undistort_image(image, model, K, D, args.balance))
    print(f"wrote {args.out} ({model}, balance {args.balance})")  # only after a checked write
    return 0


# ---------------------------------------------------------------- CLI


def non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def pattern_args(sp):
        sp.add_argument(
            "--pattern",
            type=int,
            nargs=2,
            default=DEFAULT_PATTERN,
            metavar=("COLS", "ROWS"),
            help="inner corners of the board (default 9 6 = 10 x 7 squares)",
        )

    c = sub.add_parser("capture", help="auto-save checkerboard views from a camera")
    c.add_argument("--device", required=True, help="prefer a stable /dev/v4l/by-id/... path")
    c.add_argument("--out", required=True, help="directory for view_###.png and capture.json")
    c.add_argument("--size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    c.add_argument("--fourcc", default="MJPG")
    c.add_argument(
        "--ctrl",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="V4L2 control set before capture, repeatable, applied in order "
        "(e.g. --ctrl auto_exposure=1 --ctrl exposure_time_absolute=20)",
    )
    c.add_argument("--views", type=int, default=30, help="stop after this many saved views")
    c.add_argument("--timeout", type=float, default=600, help="seconds")
    c.add_argument(
        "--warmup", type=non_negative_int, default=30, help="frames to drop after the controls"
    )
    c.add_argument("--max-sharpness", type=float, default=4.0, help="max board edge width in px")
    c.add_argument(
        "--max-clipped", type=float, default=0.02, help="max fraction of board pixels at 254+"
    )
    c.add_argument(
        "--max-motion", type=float, default=0.7, help="max corner motion between frames, px"
    )
    c.add_argument(
        "--min-novelty", type=float, default=0.08, help="min pose distance to saved views"
    )
    c.add_argument("--append", action="store_true", help="add to views already in --out")
    c.add_argument(
        "--no-preview",
        dest="preview",
        action="store_false",
        help="no window even if DISPLAY is set",
    )
    pattern_args(c)
    c.set_defaults(func=cmd_capture)

    k = sub.add_parser("calibrate", help="fit intrinsics and write camera_<name>.json")
    k.add_argument("--images", required=True, help="directory written by capture")
    k.add_argument("--name", required=True, help="camera name, e.g. overhead or wrist")
    k.add_argument("--out", help="output JSON (default ./camera_<name>.json)")
    k.add_argument(
        "--square-mm", type=float, default=DEFAULT_SQUARE_MM, help="measured square size"
    )
    k.add_argument("--model", choices=(*MODELS, "all"), default="all", help="model(s) to fit")
    k.add_argument(
        "--choose", choices=MODELS, help="model to write (default: chosen by held-out error)"
    )
    k.add_argument("--folds", type=int, default=5, help="held-out folds (0 disables)")
    k.add_argument(
        "--tie",
        type=float,
        default=0.05,
        help="prefer a simpler model within this relative held-out error of the best",
    )
    k.add_argument(
        "--reject",
        type=float,
        default=3.0,
        help="drop views with error above this x median and refit once (0 disables)",
    )
    k.add_argument("--min-views", type=int, default=10)
    k.add_argument("--min-coverage", type=float, default=0.75, help="warn below this grid coverage")
    k.add_argument(
        "--min-radius",
        type=float,
        default=0.75,
        help="warn if corners reach less than this fraction of the image-corner radius",
    )
    pattern_args(k)
    k.set_defaults(func=cmd_calibrate)

    u = sub.add_parser("undistort", help="write an undistorted copy of an image")
    u.add_argument("--camera", required=True, help="camera_<name>.json")
    u.add_argument("--image", required=True)
    u.add_argument("--out", required=True)
    u.add_argument(
        "--balance", type=float, default=0.0, help="0 = valid pixels only, 1 = full view"
    )
    u.set_defaults(func=cmd_undistort)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
