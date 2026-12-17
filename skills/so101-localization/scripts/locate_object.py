#!/usr/bin/env python3
"""Phase 2 baseline: find a coloured object in the overhead image, give its table (X, Y).

Colour segmentation (HSV ranges, a preset from ``config/colors.json`` or ``--hsv``) finds
the object's blob; its pixel centroid is turned into robot base-frame (X, Y) with the
so101-calibration hand-eye calibration (``handeye_fit.load_object_calibration``: accepted
calibrations only, lens undistortion, the measured marker height).

The blob of a box seen from above is its top face plus the sides the camera sees, so the
centroid is unprojected at half the object's height (``--object-height``, default 0.03 m
for a 3 cm cube). This is a baseline, to be checked against ground truth.

With ``--ask "<description>"`` (e.g. "the plate") a vision model finds the named object's
pixel instead of the colour (``vision_locate.py``): the same calibration, the same
``--include`` / ``--exclude`` areas (an answer outside them counts as not found) and the
same camera check. The answer is the object's centre as seen, unprojected at half its height.

With ``--clear-at X Y`` it checks a place target instead: the point (metres, at
``--surface-height`` above the table) is drawn as a ``--clear-radius`` circle on the frame,
and the vision model says whether the circle is bare table (or, with ``--onto "the red
plate"``, inside that object clear of its rim) apart from the robot arm and what it holds.
Exit 0 when clear, 1 when not or when there is no usable answer.

Exit status: 0 when exactly one object is found, 1 when none or several (all reported).
Reads the camera only; the arm does not move.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "so101-calibration" / "scripts"))
sys.path.insert(0, str(HERE))  # vision_locate beside it, also when imported as a module

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from detect_marker import grab_frame, write_checked  # noqa: E402
from handeye_fit import load_object_calibration, write_json_atomic  # noqa: E402

COLORS = HERE.parent / "config" / "colors.json"
MAX_OBJECT_HEIGHT_M = 0.2


def colour_mask(frame_bgr: np.ndarray, ranges: list[list[list[int]]]) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lower, upper in ranges:
        mask |= cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def parse_polygon(text: str, option: str = "--exclude") -> np.ndarray:
    try:
        pts = [tuple(float(c) for c in p.split(",")) for p in text.split()]
    except ValueError as e:
        raise SystemExit(f"{option} expects 'x,y x,y x,y ...' pixels, got {text!r}") from e
    if len(pts) < 3 or any(len(p) != 2 for p in pts):
        raise SystemExit(f"{option} needs at least 3 'x,y' points, got {text!r}")
    return np.array(pts, np.int32)


def same_device(a: str, b: str) -> bool:
    import os

    return a == b or os.path.realpath(a) == os.path.realpath(b)


def find_blobs(mask: np.ndarray, min_area: float) -> list[dict[str, Any]]:
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
    blobs = [
        {
            "uv_px": [round(float(centroids[i][0]), 2), round(float(centroids[i][1]), 2)],
            "area_px": int(stats[i, cv2.CC_STAT_AREA]),
            "bbox_px": [int(v) for v in stats[i, :4]],
        }
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_AREA] >= min_area
    ]
    return sorted(blobs, key=lambda b: -b["area_px"])


def locate(
    frame: np.ndarray,
    cal: Any,
    ranges: list[list[list[int]]],
    z_m: float,
    min_area: float = 150.0,
    exclude: list[np.ndarray] | None = None,
    include: list[np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Every blob of the colour, largest first, with its table (X, Y) at height z_m.

    With ``include`` polygons only pixels inside one of them count; ``exclude`` polygons
    are then removed.
    """
    h, w = frame.shape[:2]
    if cal.image_size and (w, h) != tuple(cal.image_size):
        cw, ch = cal.image_size
        raise SystemExit(f"the image is {w}x{h}, the calibration is for {cw}x{ch}")
    mask = colour_mask(frame, ranges)
    if include:
        keep = np.zeros_like(mask)
        for poly in include:  # one at a time: fillPoly on a list leaves overlaps out
            cv2.fillPoly(keep, [poly], 255)
        mask &= keep
    for poly in exclude or []:
        cv2.fillPoly(mask, [poly], 0)
    blobs = find_blobs(mask, min_area)
    for b in blobs:
        x, y = cal.xy(*b["uv_px"], z_m)
        b["xy_m"] = [round(x, 5), round(y, 5)]
    return blobs


def locate_named(
    frame: np.ndarray,
    cal: Any,
    answer: dict[str, Any],
    z_m: float,
    exclude: list[np.ndarray] | None = None,
    include: list[np.ndarray] | None = None,
) -> tuple[list[dict[str, Any]], str | None]:
    """The named object from a vision answer (``{"found", "u", "v"}``) as a one-item list,
    or ([], why) when it is not found, off the image, outside every include area, or inside
    an exclude area (e.g. on the folded arm)."""
    h, w = frame.shape[:2]
    if cal.image_size and (w, h) != tuple(cal.image_size):
        cw, ch = cal.image_size
        raise SystemExit(f"the image is {w}x{h}, the calibration is for {cw}x{ch}")
    if not answer.get("found"):
        return [], "the model did not find it"
    u, v = answer.get("u"), answer.get("v")
    if not all(isinstance(c, (int, float)) and not isinstance(c, bool) and math.isfinite(c)
               for c in (u, v)):  # fmt: skip
        return [], f"the model gave no usable pixel ({u}, {v})"
    if not (0 <= u < w and 0 <= v < h):
        return [], f"pixel ({u:.0f}, {v:.0f}) is off the {w}x{h} image"

    def inside(poly: np.ndarray) -> bool:
        return cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(u), float(v)), False) >= 0

    if include and not any(inside(poly) for poly in include):
        return [], f"pixel ({u:.0f}, {v:.0f}) is outside the search area"
    if any(inside(poly) for poly in exclude or []):
        return [], f"pixel ({u:.0f}, {v:.0f}) is in an excluded area (e.g. the folded arm)"
    try:
        x, y = cal.xy(float(u), float(v), z_m)
    except ValueError as e:  # the pixel's ray does not reach that plane (behind or parallel)
        return [], f"pixel ({u:.0f}, {v:.0f}) could not be unprojected: {e}"
    blob = {"uv_px": [round(float(u), 2), round(float(v), 2)], "xy_m": [round(x, 5), round(y, 5)]}
    return [blob], None


def pixel_of(cal: Any, x: float, y: float, z_m: float) -> tuple[float, float]:
    """The raw image pixel where table point (x, y) at height z_m is seen: ``cal.xy``
    inverted by Newton steps (it is smooth, and close to a homography)."""
    w, h = cal.image_size or (1280, 720)
    u, v = w / 2, h / 2
    try:
        for _ in range(50):
            px, py = cal.xy(u, v, z_m)
            du_xy, dv_xy = cal.xy(u + 1, v, z_m), cal.xy(u, v + 1, z_m)
            jac = np.array([[du_xy[0] - px, dv_xy[0] - px], [du_xy[1] - py, dv_xy[1] - py]])
            du, dv = np.linalg.solve(jac, np.array([x - px, y - py]))
            u = min(max(u + du, 0.0), w - 2.0)
            v = min(max(v + dv, 0.0), h - 2.0)
            if abs(du) < 1e-3 and abs(dv) < 1e-3:
                break
        px, py = cal.xy(u, v, z_m)
    except (np.linalg.LinAlgError, ValueError) as e:  # a singular step, or off the plane
        raise SystemExit(f"({x}, {y}) m could not be found in the calibrated image: {e}") from None
    if math.hypot(px - x, py - y) > 1e-4:
        raise SystemExit(f"({x}, {y}) m is not in the calibrated image")
    return u, v


def annotate(
    frame: np.ndarray,
    blobs: list[dict[str, Any]],
    exclude: list[np.ndarray],
    include: list[np.ndarray] | None = None,
) -> np.ndarray:
    out = frame.copy()
    for poly in include or []:
        cv2.polylines(out, [poly], True, (255, 160, 0), 2)
    for poly in exclude:
        cv2.polylines(out, [poly], True, (128, 128, 128), 2)
    for i, b in enumerate(blobs):
        colour = (0, 200, 0) if len(blobs) == 1 else (0, 0, 255)
        u, v = (round(c) for c in b["uv_px"])
        x0, y0, bw, bh = b.get("bbox_px") or (u - 20, v - 20, 40, 40)  # a named answer: a point
        cv2.rectangle(out, (x0, y0), (x0 + bw, y0 + bh), colour, 2)
        cv2.drawMarker(out, (u, v), colour, cv2.MARKER_CROSS, 16, 2)
        x, y = b["xy_m"]
        cv2.putText(out, f"#{i + 1} ({x * 1000:.0f}, {y * 1000:.0f}) mm", (x0, max(15, y0 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--calibration", type=Path, required=True, help="accepted hand-eye calibration")
    p.add_argument("--mount-z-offset", type=float, help="confirm it for an older calibration")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="find the object in a saved image")
    source.add_argument("--device", help="grab one frame from this camera (/dev/v4l/by-id/...)")
    p.add_argument("--ctrl", action="append", default=[], metavar="NAME=VALUE")
    p.add_argument("--size", type=int, nargs=2, default=(1280, 720), metavar=("W", "H"))
    colour = p.add_mutually_exclusive_group(required=True)
    colour.add_argument("--color", help=f"a preset from {COLORS.name}")
    colour.add_argument(
        "--hsv", type=int, nargs=6, action="append", metavar=("H0", "S0", "V0", "H1", "S1", "V1"),
        help="an HSV range (repeatable)",
    )  # fmt: skip
    colour.add_argument("--clear-at", type=float, nargs=2, metavar=("X", "Y"),
                        help="check that this place target (m) is clear, with a vision model")
    colour.add_argument("--ask", metavar="DESCRIPTION",
                        help='find the object named, e.g. "the plate", with a vision model')
    p.add_argument("--clear-radius", type=float, default=0.04,
                   help="--clear-at: radius (m) that must be clear around the target")
    p.add_argument("--surface-height", type=float, default=0.0,
                   help="--clear-at: height (m) of what the object is set down on")
    p.add_argument("--onto", default=None,
                   help="--clear-at: the object it is set down inside, e.g. 'the red plate'")
    p.add_argument("--vision-model", default=None,
                   help="model for --ask (default: Claude Opus 5.5)")
    p.add_argument("--key-file", default=None,
                   help="file holding the API key for --ask (default: the SDK's own lookup)")
    p.add_argument(
        "--object-height", type=float, default=0.03, help="object height (m); unprojected at half"
    )
    p.add_argument("--min-area", type=float, default=150.0, help="smallest blob (px)")
    p.add_argument(
        "--exclude", action="append", default=[], metavar="'X,Y X,Y X,Y ...'",
        help="pixel polygon to ignore, e.g. the arm (repeatable)",
    )  # fmt: skip
    p.add_argument(
        "--include", action="append", default=[], metavar="'X,Y X,Y X,Y ...'",
        help="search only inside these pixel polygons, e.g. the table (repeatable)",
    )  # fmt: skip
    p.add_argument(
        "--z-table", type=float,
        help="table height (m, base frame), if the calibration does not record it",
    )  # fmt: skip
    p.add_argument("--out-json", type=Path, default=Path("data/localization/object.json"))
    p.add_argument("--out-image", type=Path, help="also write an annotated image")
    args = p.parse_args(argv)

    height = args.object_height
    if not (math.isfinite(height) and 0.0 < height <= MAX_OBJECT_HEIGHT_M):
        raise SystemExit(f"--object-height must be above 0 and at most {MAX_OBJECT_HEIGHT_M} m "
                         f"(as object_position takes it), got {height}")
    ranges: Any = None
    if args.clear_at is not None:
        if not (all(math.isfinite(c) for c in args.clear_at)
                and 0 < args.clear_radius <= 0.1 and 0 <= args.surface_height <= 0.05):  # fmt: skip
            raise SystemExit("--clear-at needs finite X Y, --clear-radius 0..0.1 m and "
                             "--surface-height 0..0.05 m")  # fmt: skip
        if args.onto is not None:
            from vision_locate import description_problem

            problem = description_problem(args.onto)
            if problem:
                raise SystemExit(f"--onto: {problem}")
    elif args.ask is not None:
        from vision_locate import description_problem

        problem = description_problem(args.ask)
        if problem:
            raise SystemExit(f"--ask: {problem}")
    elif args.color:
        presets = json.loads(COLORS.read_text())
        if args.color not in presets or args.color.startswith("_"):
            names = sorted(k for k in presets if not k.startswith("_"))
            raise SystemExit(f"unknown --color {args.color!r}; presets: {names}")
        ranges = presets[args.color]
    else:
        ranges = [[h[:3], h[3:]] for h in args.hsv]
    exclude = [parse_polygon(t) for t in args.exclude]
    include = [parse_polygon(t, "--include") for t in args.include]
    cal = load_object_calibration(args.calibration, args.mount_z_offset)
    z_table = args.z_table if args.z_table is not None else cal.z_table_m
    if z_table is None:
        raise SystemExit(f"{args.calibration} records no table height; give the measured --z-table")
    if not math.isfinite(z_table):
        raise SystemExit(f"--z-table must be a finite number of metres, got {z_table}")
    if args.device:
        if cal.device is None:
            raise SystemExit(
                f"cannot verify the camera: {args.calibration} records no device (refit it, "
                "or use --image with a frame known to come from that camera)"
            )
        if not same_device(args.device, cal.device):
            raise SystemExit(
                f"--device {args.device} is not the camera the calibration was made with "
                f"({cal.device})"
            )
    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise SystemExit(f"cannot read {args.image}")
    else:
        frame = grab_frame(args.device, tuple(args.size), args.ctrl, warmup=5)

    if args.clear_at is not None:
        return _check_clear(args, frame, cal, z_table, exclude, include)
    z_m = z_table + height / 2
    why = None
    if args.ask is not None:
        import vision_locate as vl

        ok, png = cv2.imencode(".png", frame)
        if not ok:
            raise SystemExit("cannot encode the frame as PNG")
        h, w = frame.shape[:2]
        try:
            answer, latency = vl.ask_claude(png.tobytes(), args.ask, w, h,
                                            model=args.vision_model or vl.DEFAULT_MODEL,
                                            key_file=args.key_file)  # fmt: skip
        except vl.VisionError as e:
            answer, latency, why = {"found": False}, None, f"vision model: {e}"
        blobs, reason = locate_named(frame, cal, answer, z_m, exclude, include)
        why = why or reason
    else:
        blobs = locate(frame, cal, ranges, z_m, args.min_area, exclude, include)
    status = (
        "ok" if len(blobs) == 1 else ("none" if not blobs else f"ambiguous: {len(blobs)} objects")
    )
    result = {
        "status": status,
        "count": len(blobs),
        "objects": blobs,
        "z_m": round(z_m, 5),
        "color": None if args.ask is not None else (args.color or ranges),
        "calibration": str(args.calibration),
        "image": str(args.image) if args.image else args.device,
        "camera_verified": bool(args.device),
    }
    if args.ask is not None:
        result |= {"asked": args.ask, "vision_model": args.vision_model or vl.DEFAULT_MODEL,
                   "latency_s": None if latency is None else round(latency, 2),
                   "why": why}  # fmt: skip
    write_json_atomic(args.out_json, result)
    if args.out_image:
        img = annotate(frame, blobs, exclude, include)
        write_checked(args.out_image, lambda path: cv2.imwrite(str(path), img))
    if len(blobs) == 1:
        x, y = blobs[0]["xy_m"]
        print(f"object at ({x:.4f}, {y:.4f}) m  [pixel {blobs[0]['uv_px']}] -> {args.out_json}")
        return 0
    if args.ask is not None:
        print(f"NOT FOUND: {args.ask}: {why} -> {args.out_json}")
        return 1
    print(f"{status.upper()}: {len(blobs)} blobs of that colour -> {args.out_json}")
    return 1


def _circle_unseen(
    middle: tuple[float, float], edge: list[tuple[float, float]], w: int, h: int,
    exclude: list[np.ndarray], include: list[np.ndarray],
) -> str | None:  # fmt: skip
    """Why the circle cannot be judged from this frame (off the image, outside the search
    area, or its middle in an excluded area such as the folded arm), or None."""

    def inside(poly: np.ndarray, p: tuple[float, float]) -> bool:
        return cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(p[0]), float(p[1])), False) >= 0

    points = [middle, *edge]
    if not all(0 <= pu <= w - 1 and 0 <= pv <= h - 1 for pu, pv in points):
        return "part of the circle is outside the camera's view"
    if include and not all(any(inside(poly, p) for poly in include) for p in points):
        return "part of the circle is outside the search area"
    if any(inside(poly, middle) for poly in exclude):
        return "the target is in an excluded area (e.g. the folded arm)"
    return None


def _check_clear(args: argparse.Namespace, frame: np.ndarray, cal: Any, z_table: float,
                 exclude: list[np.ndarray], include: list[np.ndarray]) -> int:  # fmt: skip
    """--clear-at: is the place target free? Writes the answer; exit 0 only when clear."""
    import vision_locate as vl

    x, y = args.clear_at
    z = z_table + args.surface_height
    rad = args.clear_radius
    u, v = pixel_of(cal, x, y, z)
    # the circle's four extreme points: all must be in view (and in the search area), or part
    # of the circle is unseen and nothing can be said about it
    sides = ((rad, 0.0), (-rad, 0.0), (0.0, rad), (0.0, -rad))
    edge = [pixel_of(cal, x + dx, y + dy, z) for dx, dy in sides]
    r = max(math.hypot(eu - u, ev - v) for eu, ev in edge)
    shown = frame.copy()
    cv2.circle(shown, (round(u), round(v)), round(r), (0, 200, 0), 2)
    ok, png = cv2.imencode(".png", shown)
    if not ok:
        raise SystemExit("cannot encode the frame as PNG")
    h, w = frame.shape[:2]
    unseen = _circle_unseen((u, v), edge, w, h, exclude, include)
    latency = None
    if unseen:
        clear, what = False, unseen
    else:
        try:
            answer, latency = vl.ask_clear(png.tobytes(), w, h, u, v, r, onto=args.onto,
                                           model=args.vision_model or vl.DEFAULT_MODEL,
                                           key_file=args.key_file)  # fmt: skip
            clear, what = bool(answer["clear"]), str(answer.get("what") or "")
        except vl.VisionError as e:
            clear, what = False, f"no usable answer from the vision model: {e}"
    result = {
        "status": "clear" if clear else "blocked", "clear": clear, "what": what,
        "target_m": [x, y], "surface_height_m": args.surface_height, "onto": args.onto,
        "pixel": [round(u, 1), round(v, 1)], "radius_px": round(r, 1),
        "vision_model": args.vision_model or vl.DEFAULT_MODEL,
        "latency_s": None if latency is None else round(latency, 2),
        "calibration": str(args.calibration),
        "image": str(args.image) if args.image else args.device,
        "camera_verified": bool(args.device),
    }
    write_json_atomic(args.out_json, result)
    if args.out_image:
        write_checked(args.out_image, lambda path: cv2.imwrite(str(path), shown))
    print(f"{'CLEAR' if clear else 'NOT CLEAR'}: ({x:.3f}, {y:.3f}) m"
          f"{': ' + what if what else ''} -> {args.out_json}")  # fmt: skip
    return 0 if clear else 1


if __name__ == "__main__":
    sys.exit(main())
