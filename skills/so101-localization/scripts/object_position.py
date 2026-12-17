"""Where the object is, from the calibrated overhead camera (shared by robot skills).

`camera_object_position()` runs this skill's `locate_object.py` with the settings in the
JSON config named by SO101_OBJECT_CAMERA; `camera_object_position(name="the plate")` finds a
named object with a vision model instead of the colour (the config's optional ``vision``:
``{"model": ..., "key_file": ...}``). A live reading answers like a simulation
source does: ("x=0.185, y=-0.025", True), metres in the robot base frame. A saved frame
answers ("REPLAY of <image> ...: x=..., y=...", True); a failure ("ERROR: ...", False).
Robot skills' `main` (skills/so101, skills/so-arm101) call it for get_object_position.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

LOCATOR_TIMEOUT_S = 60
MAX_OBJECT_HEIGHT_M = 0.2


def _number(v):
    import math

    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _strings(v):
    return isinstance(v, list) and all(isinstance(x, str) and x for x in v)


def camera_config_problem(cfg):
    """Why the SO101_OBJECT_CAMERA config cannot be used, or None (types and fields)."""
    if not isinstance(cfg, dict):
        return f"must be a JSON object, got {type(cfg).__name__}"
    missing = [] if cfg.get("calibration") else ["calibration"]
    missing += [] if (cfg.get("device") or cfg.get("image")) else ["device"]
    missing += [] if (cfg.get("color") or cfg.get("hsv")) else ["color (or hsv)"]
    if missing:
        return f"needs {', '.join(missing)}"
    for key in ("calibration", "device", "image", "color"):
        if cfg.get(key) is not None and not (isinstance(cfg[key], str) and cfg[key]):
            return f"{key} must be a non-empty string"
    if cfg.get("device") and cfg.get("image"):
        return "give device (the live camera) or image (a saved frame), not both"
    for key in ("ctrl", "include", "exclude"):
        if cfg.get(key) is not None and not _strings(cfg[key]):
            return f"{key} must be a list of strings"
    hsv = cfg.get("hsv")
    if hsv is not None and not (
        isinstance(hsv, list) and hsv
        and all(isinstance(r, list) and len(r) == 6 and all(_number(v) for v in r) for r in hsv)
    ):  # fmt: skip
        return "hsv must be a list of [h0, s0, v0, h1, s1, v1] ranges"
    size = cfg.get("size")
    if size is not None and not (
        isinstance(size, list) and len(size) == 2
        and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in size)
    ):  # fmt: skip
        return "size must be [width, height] in pixels"
    for key in ("object_height", "min_area", "z_table"):
        if cfg.get(key) is not None and not _number(cfg[key]):
            return f"{key} must be a finite number"
    vision = cfg.get("vision")
    if vision is not None and not (
        isinstance(vision, dict) and set(vision) <= {"model", "key_file"}
        and all(isinstance(v, str) and v for v in vision.values())
    ):  # fmt: skip
        return 'vision must be {"model": "...", "key_file": "..."} (both optional strings)'
    return None


def single_object(result):
    """The (x, y) of the one object in a locator result, or None if it is not exactly that."""
    if not isinstance(result, dict) or result.get("status") != "ok" or result.get("count") != 1:
        return None
    objects = result.get("objects")
    if not (isinstance(objects, list) and len(objects) == 1 and isinstance(objects[0], dict)):
        return None
    xy = objects[0].get("xy_m")
    if not (isinstance(xy, list) and len(xy) == 2 and all(_number(v) for v in xy)):
        return None
    return float(xy[0]), float(xy[1])


def _captured(image):
    import datetime as dt

    try:
        t = Path(image).stat().st_mtime
    except OSError:
        return "time unknown"
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).isoformat(timespec="seconds")


def camera_object_position(name=None, object_height=None):
    """(output, success) for get_object_position from the calibrated overhead camera.

    ``name`` (e.g. "the plate") asks a vision model for that object instead of segmenting
    the config's colour; ``object_height`` (m) overrides the config's (the answer is
    unprojected at half of it).

    Runs so101-localization's locate_object.py with the settings in SO101_OBJECT_CAMERA.
    A live lookup (``device``) answers in the simulation source's format ("x=0.185,
    y=-0.025", metres, robot base frame) only when the locator verified the camera
    (``camera_verified``); unverified, it is an error with no coordinates. A saved image
    named in the config (``image``, for tests and replays) answers "REPLAY of <image>
    ...: x=..., y=...": its coordinates are where the object was then, never a target to
    pick at now. Coordinates are returned only when the locator exited
    successfully with exactly one object; none or several is an error, never a guess.
    """
    path = os.environ.get("SO101_OBJECT_CAMERA")
    if not path:
        return (
            "ERROR: OBJECT_SOURCE=camera needs SO101_OBJECT_CAMERA, a JSON camera config "
            "(see the so101 SKILL.md)"
        ), False
    try:
        cfg = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        return f"ERROR: cannot read SO101_OBJECT_CAMERA {path}: {exc}", False
    problem = camera_config_problem(cfg)
    if problem:
        return f"ERROR: {path}: {problem}", False
    if name is not None:
        from vision_locate import description_problem

        problem = description_problem(name)
        if problem:
            return f"ERROR: {problem}", False
    if object_height is not None and not (
        _number(object_height) and 0 < object_height <= MAX_OBJECT_HEIGHT_M
    ):
        return (f"ERROR: object_height must be 0..{MAX_OBJECT_HEIGHT_M} m, got "
                f"{object_height}"), False  # fmt: skip
    locator = str(Path(__file__).resolve().parent / "locate_object.py")
    argv = [sys.executable, locator, "--calibration", cfg["calibration"]]
    argv += ["--device", cfg["device"]] if cfg.get("device") else ["--image", cfg["image"]]
    for ctrl in cfg.get("ctrl") or []:
        argv += ["--ctrl", ctrl]
    if cfg.get("size"):
        argv += ["--size", *map(str, cfg["size"])]
    if name is not None:
        vision = cfg.get("vision") or {}
        argv += [f"--ask={name}"]  # one token, so a name starting with "-" is not an option
        argv += ["--vision-model", vision["model"]] if vision.get("model") else []
        argv += ["--key-file", vision["key_file"]] if vision.get("key_file") else []
    else:
        if cfg.get("color"):
            argv += ["--color", cfg["color"]]
        for rng in cfg.get("hsv") or []:  # each [h0, s0, v0, h1, s1, v1]
            argv += ["--hsv", *(str(int(v)) for v in rng)]
    height = object_height if object_height is not None else cfg.get("object_height")
    for value, option in ((height, "--object-height"), (cfg.get("min_area"), "--min-area"),
                          (cfg.get("z_table"), "--z-table")):  # fmt: skip
        if value is not None:
            argv += [option, str(value)]
    for poly in cfg.get("include") or []:
        argv += ["--include", poly]
    for poly in cfg.get("exclude") or []:
        argv += ["--exclude", poly]
    with tempfile.TemporaryDirectory() as tmp:
        found = Path(tmp) / "found.json"
        try:
            proc = subprocess.run([*argv, "--out-json", str(found)], capture_output=True,
                                  text=True, timeout=LOCATOR_TIMEOUT_S)  # fmt: skip
        except subprocess.TimeoutExpired:
            return f"ERROR: the object locator took longer than {LOCATOR_TIMEOUT_S} s", False
        try:
            result = json.loads(found.read_text()) if found.is_file() else None
        except ValueError:
            result = None
    why = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["no output"]
    count = result.get("count") if isinstance(result, dict) else None
    if name is not None and proc.returncode != 0 and count == 0:
        return f"ERROR: {name} not found: {result.get('why') or 'no answer'}", False
    if proc.returncode != 0 and count == 0 and result.get("status") == "none":
        return "ERROR: no object of that colour in the camera image", False
    if proc.returncode != 0 and isinstance(count, int) and count > 1:
        return (
            f"ERROR: ambiguous: {count} objects of that colour in the camera image; "
            "clear the table or narrow the search area"
        ), False
    xy = single_object(result)
    if proc.returncode != 0 or xy is None:
        return (
            f"ERROR: the object locator failed (exit {proc.returncode}"
            f"{'' if result is None else ', an unusable result'}): {why[0]}"
        ), False
    x, y = xy
    if cfg.get("device"):
        # A live lookup answers only for a camera the locator verified as the calibrated
        # one; otherwise there is no position to give, not even a replayed one.
        if result.get("camera_verified") is not True:
            return (
                f"ERROR: the locator did not verify {cfg['device']} as the calibrated camera; "
                "no position (a replay needs an explicit image in the config)"
            ), False
        return f"x={x:.3f}, y={y:.3f}", True
    image = cfg["image"]  # replays only from an image named in the config
    return (
        f"REPLAY of {image} (a saved frame, captured {_captured(image)}; not a live camera "
        f"reading, do not pick at it): x={x:.3f}, y={y:.3f}"
    ), True


def camera_place_clear(x, y, surface_height=0.0, onto=None, radius=0.04):
    """(output, clear) for a place target: whether the vision model sees the circle of
    ``radius`` around (x, y) (at ``surface_height``) as bare table, or inside ``onto``,
    apart from the robot arm and what it holds. Uses SO101_OBJECT_CAMERA like
    camera_object_position; anything but a clear answer from the live camera is not clear.
    """
    path = os.environ.get("SO101_OBJECT_CAMERA")
    if not path:
        return "no camera configured (SO101_OBJECT_CAMERA)", False
    try:
        cfg = json.loads(Path(path).read_text())
    except (OSError, ValueError) as exc:
        return f"cannot read SO101_OBJECT_CAMERA {path}: {exc}", False
    problem = camera_config_problem(cfg)
    if problem:
        return f"{path}: {problem}", False
    if not cfg.get("device"):
        return "the camera config names a saved image, not the live camera", False
    if onto is not None:
        from vision_locate import description_problem

        problem = description_problem(onto)
        if problem:
            return f"onto: {problem}", False
    locator = str(Path(__file__).resolve().parent / "locate_object.py")
    vision = cfg.get("vision") or {}
    argv = [sys.executable, locator, "--calibration", cfg["calibration"],
            "--device", cfg["device"], "--clear-at", str(x), str(y),
            "--clear-radius", str(radius), "--surface-height", str(surface_height)]  # fmt: skip
    for ctrl in cfg.get("ctrl") or []:
        argv += ["--ctrl", ctrl]
    if cfg.get("size"):
        argv += ["--size", *map(str, cfg["size"])]
    argv += [f"--onto={onto}"] if onto else []  # one token: an "onto" starting with "-"
    # the same search areas as a lookup: the whole circle must be inside them, and its
    # middle not in an excluded one (the folded arm), or it is not clear
    for poly in cfg.get("include") or []:
        argv += ["--include", poly]
    for poly in cfg.get("exclude") or []:
        argv += ["--exclude", poly]
    argv += ["--vision-model", vision["model"]] if vision.get("model") else []
    argv += ["--key-file", vision["key_file"]] if vision.get("key_file") else []
    if cfg.get("z_table") is not None:
        argv += ["--z-table", str(cfg["z_table"])]
    with tempfile.TemporaryDirectory() as tmp:
        found = Path(tmp) / "clear.json"
        try:
            proc = subprocess.run([*argv, "--out-json", str(found)], capture_output=True,
                                  text=True, timeout=LOCATOR_TIMEOUT_S)  # fmt: skip
        except subprocess.TimeoutExpired:
            return f"the clear check took longer than {LOCATOR_TIMEOUT_S} s", False
        try:
            result = json.loads(found.read_text()) if found.is_file() else None
        except ValueError:
            result = None
    if not isinstance(result, dict) or result.get("camera_verified") is not True:
        why = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or ["no output"]
        return f"the clear check failed (exit {proc.returncode}): {why[0]}", False
    clear = proc.returncode == 0 and result.get("clear") is True
    what = str(result.get("what") or "")
    return (("clear" if clear else "not clear") + (f": {what}" if what else "")), clear
