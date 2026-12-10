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
# Modified for octos-robot-skills: reformatted; live capture from a V4L2 device
# path; checked writes; exit status reports the result. See ../NOTICE.
"""Two-cue detector (R9) for a unique SO-101 gripper marker (Part A of the skill).

Cue 1: marker colour and shape. Chromatic BGR excess ((B - G) >= min_b_minus_g,
       (G - R) >= min_g_minus_r, B >= min_b) or a custom HSV range (hsv_lower ..
       hsv_upper), a 3x3 dilation, a bounded area and a minimum convex-hull solidity.
Cue 2: mount surround. In the annulus r in [inner_radius_px, outer_radius_px] around
       the candidate, enough matte-white pixels (white_surround_fraction >=
       min_white_fraction) or a strong luminance contrast (min_contrast_delta).

Exactly one candidate must pass both cues. Exit status: 0 when one marker is
found, 1 when none or more than one is. Reads cameras only.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

# OpenCV's V4L2 backend waits this many seconds for each frame (its default is 10). Bounded
# here, before any capture, so a silent camera cannot stall a caller such as the hand-eye
# sweep, whose abort handler must run soon. Read once per process by OpenCV; a value the
# user set is kept.
V4L_SELECT_TIMEOUT_S = 2
os.environ.setdefault("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", str(V4L_SELECT_TIMEOUT_S))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "marker_detect.json"


def detect_gripper_marker(frame_bgr: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    """Find a unique gripper marker that passes both cues (Google's algorithm, unchanged)."""
    cfg = cfg.get("marker_detect", cfg)
    c1 = cfg["cue1_blue_triangle"]
    c2 = cfg["cue2_white_mount_surround"]

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    if "hsv_lower" in c1 and "hsv_upper" in c1:
        lower = np.array(c1["hsv_lower"], dtype=np.uint8)
        upper = np.array(c1["hsv_upper"], dtype=np.uint8)
        color_mask = cv2.inRange(hsv, lower, upper)
    else:
        b_ch = frame_bgr[:, :, 0].astype(np.int16)
        g_ch = frame_bgr[:, :, 1].astype(np.int16)
        r_ch = frame_bgr[:, :, 2].astype(np.int16)
        color_mask = (
            ((b_ch - g_ch) >= int(c1["min_b_minus_g"]))
            & ((g_ch - r_ch) >= int(c1["min_g_minus_r"]))
            & (b_ch >= int(c1["min_b"]))
        ).astype(np.uint8) * 255

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    color_mask = cv2.dilate(color_mask, kernel, iterations=1)
    contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h_img, w_img = frame_bgr.shape[:2]

    white_mask = (hsv[:, :, 2] >= int(c2.get("white_v_min", 130))) & (
        hsv[:, :, 1] <= int(c2.get("white_s_max", 75))
    )
    gray_img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    r_in = int(c2["inner_radius_px"])
    r_out = int(c2["outer_radius_px"])
    min_white_frac = float(c2.get("min_white_fraction", 0.35))
    min_contrast_delta = float(c2.get("min_contrast_delta", 999.0))

    cue1_candidates: list[dict[str, Any]] = []
    accepted: list[dict[str, Any]] = []
    yy, xx = np.ogrid[:h_img, :w_img]
    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < float(c1["min_area_px"]) or area > float(c1["max_area_px"]):
            continue
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = area / max(hull_area, 1e-6)
        if solidity < float(c1["min_solidity"]):
            continue
        moments = cv2.moments(cnt)
        if moments["m00"] <= 1e-6:
            continue
        cx = float(moments["m10"] / moments["m00"])
        cy = float(moments["m01"] / moments["m00"])
        x, y, bw, bh = cv2.boundingRect(cnt)

        dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
        annulus = (dist_sq >= r_in**2) & (dist_sq <= r_out**2)
        inner_disk = dist_sq < r_in**2
        annulus_px = int(np.count_nonzero(annulus))
        white_frac = float(np.count_nonzero(white_mask & annulus)) / max(annulus_px, 1)
        inner_mean = float(np.mean(gray_img[inner_disk])) if np.any(inner_disk) else 0.0
        outer_mean = float(np.mean(gray_img[annulus])) if annulus_px > 0 else 0.0
        contrast_delta = abs(inner_mean - outer_mean)
        cue2_ok = (white_frac >= min_white_frac) or (contrast_delta >= min_contrast_delta)

        cand = {
            "centroid_px": [round(cx, 2), round(cy, 2)],
            "bbox_px": [int(x), int(y), int(bw), int(bh)],
            "area_px": round(area, 1),
            "solidity": round(solidity, 3),
            "white_surround_fraction": round(white_frac, 3),
            "surround_contrast_delta": round(contrast_delta, 2),
            "cue2_passed": cue2_ok,
        }
        cue1_candidates.append(cand)
        if cue2_ok:
            accepted.append(cand)

    if len(accepted) == 1:
        reason = (
            "OK: unique marker confirmed by both Cue 1 (marker colour/solidity) "
            "and Cue 2 (mount surround contrast)"
        )
    elif not accepted:
        reason = (
            "NONE: no candidate passed both Cue 1 (marker colour/solidity) "
            "and Cue 2 (mount surround contrast)"
        )
    else:
        reason = f"AMBIGUOUS: {len(accepted)} markers passed both cues"
    return {
        "detected": len(accepted) == 1,
        "num_cue1_candidates": len(cue1_candidates),
        "num_accepted": len(accepted),
        "accepted": accepted,
        "all_candidates": cue1_candidates,
        "reason": reason,
    }


def annotate_marker_result(
    frame_bgr: np.ndarray, res: dict[str, Any], cfg: dict[str, Any]
) -> np.ndarray:
    """Return a verification image with accepted markers and their annuli drawn."""
    cfg = cfg.get("marker_detect", cfg)
    vis = frame_bgr.copy()
    c2 = cfg["cue2_white_mount_surround"]
    r_in = int(c2["inner_radius_px"])
    r_out = int(c2["outer_radius_px"])
    for cand in res["accepted"]:
        cx, cy = round(cand["centroid_px"][0]), round(cand["centroid_px"][1])
        x, y, bw, bh = cand["bbox_px"]
        color = (80, 255, 140) if res["detected"] else (0, 140, 255)
        cv2.circle(vis, (cx, cy), r_in, (255, 220, 60), 1)
        cv2.circle(vis, (cx, cy), r_out, (255, 220, 60), 1)
        cv2.rectangle(vis, (x - 4, y - 4), (x + bw + 4, y + bh + 4), color, 2)
        cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        label = (
            f"Gripper Marker ({cand['centroid_px'][0]:.1f}, {cand['centroid_px'][1]:.1f}) "
            f"| area={cand['area_px']:.0f}px | white={cand['white_surround_fraction'] * 100:.0f}%"
        )
        cv2.putText(
            vis, label, (cx + 18, cy - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA
        )
    bar = vis.copy()
    cv2.rectangle(bar, (0, 0), (vis.shape[1], 54), (10, 10, 10), -1)
    cv2.addWeighted(bar, 0.72, vis, 0.28, 0.0, vis)
    rejected = res["num_cue1_candidates"] - res["num_accepted"]
    cv2.putText(
        vis,
        f"Two-Cue Gripper Marker Verification (Cue1Rejected={rejected}, "
        f"Accepted={res['num_accepted']})",
        (12, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    status_color = (90, 255, 160) if res["detected"] else (60, 140, 255)
    cv2.putText(
        vis,
        f"Status: {res['reason']}",
        (12, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        status_color,
        1,
        cv2.LINE_AA,
    )
    return vis


def write_checked(path: Path, write) -> None:
    """Create the parent directory, write, and make sure a non-empty file exists."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = write(path)
    if ok is False or not path.is_file() or path.stat().st_size == 0:
        raise SystemExit(f"could not write {path}")


GRAB_TIMEOUT_S = 10.0  # the whole grab: stream start, controls, drain, warm-up, frame
DEFAULT_V4L_BUFFERS = 4  # OpenCV's V4L2 buffer count when the backend does not report one


def _read_ok(cap) -> np.ndarray | None:
    try:
        ok, frame = cap.read()
    except cv2.error:  # empty MJPEG buffers right after the stream starts
        return None
    return frame if ok and frame is not None and frame.size else None


def queued_buffers(cap) -> int:
    """How many frames the driver may already hold when the controls change."""
    n = cap.get(cv2.CAP_PROP_BUFFERSIZE)
    return int(n) if n and n > 0 else DEFAULT_V4L_BUFFERS


def set_control(device: str, ctrl: str, deadline: float) -> None:
    """``v4l2-ctl -c ctrl``, given only the time left before ``deadline`` (monotonic)."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise SystemExit(f"{device}: no time left to set {ctrl} (v4l2-ctl) within the limit")
    try:
        subprocess.run(["v4l2-ctl", "-d", device, "-c", ctrl], check=True, timeout=remaining)
    except subprocess.TimeoutExpired as e:
        raise SystemExit(
            f"{device}: v4l2-ctl -c {ctrl} did not finish within the camera time limit"
        ) from e


def grab_frame(device: str, size: tuple[int, int], controls: list[str], warmup: int) -> np.ndarray:
    """One fresh frame from a V4L2 device (prefer a /dev/v4l/by-id path), controls applied.

    The controls are set once the stream runs (after the first real frame): some UVC
    cameras, e.g. the Logitech C920, do not reliably keep exposure and gain set before
    streaming starts. Then every frame the driver may have queued before the change is
    drained, ``warmup`` more are dropped, and the next one is returned; all of these count
    only real frames, so failed reads never let an older frame through. The whole grab is
    bounded by ``GRAB_TIMEOUT_S`` (each read by ``V4L_SELECT_TIMEOUT_S``).
    """
    if warmup < 0:  # a negative count would cancel the drain of pre-control frames
        raise ValueError(f"warmup must be >= 0 frames, got {warmup}")
    deadline = time.monotonic() + GRAB_TIMEOUT_S

    def next_frame() -> np.ndarray:
        while time.monotonic() < deadline:
            frame = _read_ok(cap)
            if frame is not None:
                return frame
        raise SystemExit(f"{device}: no frame within {GRAB_TIMEOUT_S:.0f} s")

    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {device}")
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        next_frame()  # start the stream
        for ctrl in controls:  # UVC controls reset after a replug; apply them every time
            set_control(device, ctrl, deadline)
        for _ in range(queued_buffers(cap) + warmup):  # frames queued before the controls
            next_frame()
        frame = next_frame()
        h, w = frame.shape[:2]
        if (w, h) != tuple(size):  # pixels must match the size the intrinsics were made for
            raise SystemExit(f"{device}: asked for {size[0]}x{size[1]}, got a {w}x{h} frame")
        return frame
    finally:
        cap.release()


def non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="detect in a saved image")
    source.add_argument("--device", help="grab one frame from this camera (/dev/v4l/by-id/...)")
    p.add_argument("--size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    p.add_argument(
        "--ctrl",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="V4L2 control set before the grab, repeatable",
    )
    p.add_argument(
        "--warmup", type=non_negative_int, default=30, help="frames to drop after the controls"
    )
    p.add_argument("--output-image", type=Path, default=Path("data/stage5/marker_verification.png"))
    p.add_argument("--output-json", type=Path, default=Path("data/stage5/marker_verification.json"))
    p.add_argument("--save-frame", type=Path, help="also save the raw grabbed frame")
    p.add_argument("--dry-run", action="store_true", help="print what would run and exit")
    args = p.parse_args(argv)

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.dry_run:
        src = str(args.image) if args.image else f"one frame from {args.device}"
        print(
            f"[DRY-RUN] would run the two-cue marker detector on {src} and write "
            f"{args.output_image} and {args.output_json}"
        )
        return 0

    if args.image is not None:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise SystemExit(f"cannot read {args.image}")
    else:
        frame = grab_frame(args.device, tuple(args.size), args.ctrl, args.warmup)
        if args.save_frame:
            write_checked(args.save_frame, lambda path: cv2.imwrite(str(path), frame))

    res = detect_gripper_marker(frame, cfg)
    res["image_size"] = [int(frame.shape[1]), int(frame.shape[0])]
    vis = annotate_marker_result(frame, res, cfg)
    write_checked(args.output_image, lambda path: cv2.imwrite(str(path), vis))
    write_checked(args.output_json, lambda path: path.write_text(json.dumps(res, indent=2) + "\n"))
    print(json.dumps(res, indent=2))
    return 0 if res["detected"] else 1


if __name__ == "__main__":
    sys.exit(main())
