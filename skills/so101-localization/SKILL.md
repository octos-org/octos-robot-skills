---
name: so101-localization
description: >-
  Find a coloured object (e.g. a red cube) in the fixed overhead camera image of an
  SO-101 arm and return its (x, y) in the arm's base frame, using the accepted hand-eye
  calibration from the so101-calibration skill. Camera only; the arm does not move. Use
  after so101-calibration has produced an accepted calibration for this camera position.
  Don't use for the AISLE simulation (it reads ground truth) or without a calibration.
version: 0.1.0
author: dorarobotics
robot_type: so-arm101
required_safety_tier: observe
hardware_requirements: a fixed overhead V4L2 camera calibrated with so101-calibration, OpenCV (python3-opencv or opencv-python), v4l-utils
preflight:
  - label: OpenCV available
    command: python3 -c "import cv2, numpy"
    timeout_secs: 10
    critical: true
init:
  - label: nothing to start; this skill only reads the camera
    command: "true"
    timeout_secs: 2
    critical: false
ready_check:
  - label: the calibration scripts are present
    command: test -f "${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}/skills/so101-calibration/scripts/handeye_fit.py"
    timeout_secs: 2
    critical: true
shutdown:
  - label: nothing to stop
    command: "true"
    timeout_secs: 2
    critical: false
emergency_shutdown:
  - label: nothing moves; nothing to stop
    command: "true"
    timeout_secs: 2
    critical: false
---

# SO-101 object localization (Phase 2 baseline)

Colour segmentation in the overhead image, then the so101-calibration hand-eye
calibration turns the object's pixel into robot base-frame `(x, y)` on the table.
It reads the camera only. It is the baseline the vision models in Phase 2 are
compared against.

## Use

```bash
python3 scripts/locate_object.py \
  --calibration ../so101-calibration/config/handeye_calibration.json \
  --device /dev/v4l/by-id/<overhead>-video-index0 \
  --ctrl <the same --ctrl values as the calibration run> \
  --color black --object-height 0.03 \
  --include 'X,Y X,Y X,Y ...' --exclude 'X,Y X,Y X,Y X,Y' \
  --out-image data/localization/object.png
```

- **Calibration:** only an accepted one, with a measured marker height
  (`handeye_fit.load_object_calibration`, the same rules as `handeye_fit.py
  unproject`). The camera, its position, focus and image size must be the ones it
  was made with.
- **The camera is checked:** with `--device`, it must be the camera whose Part C
  sweep the calibration was fitted from (`sweep_camera`, which the fit checks
  against the intrinsics; for older files, read from the sweep log it names, which
  must have used the same intrinsics). If that is unknown or different, the locator
  refuses. A saved `--image` cannot be checked and is reported with
  `"camera_verified": false`.
- **Table height:** from the calibration, or `--z-table` if it records none; it is
  never assumed.
- **Colour:** a preset from `config/colors.json` (`red`, `orange`, `yellow`,
  `green`, `blue`, `black`) or `--hsv H0 S0 V0 H1 S1 V1` (repeatable). Pick an
  object whose colour is not on the arm (the SO-101 is often orange, with black
  servos) or the marker (blue). `black` is any hue with V <= 70: shadows on a white
  table stay above that, but monitors and cables do not.
- **By name:** `--ask "the plate"` (instead of a colour) asks a vision model
  (`scripts/vision_locate.py`: Claude Opus 5.5 through the official `anthropic` SDK,
  structured JSON output, refusals re-run on a fallback model) for the named object's
  centre pixel; `--vision-model` and `--key-file` (a file holding only the key; else the
  SDK's own lookup) are optional. An answer that is not found, off the image, outside the
  `--include` areas or inside an `--exclude` area is "none" with a `why`, never a guess.
- **Is a place target clear?** `--clear-at X Y` (metres; at `--surface-height`, with
  `--clear-radius`, default 4 cm) draws the target as a circle on the frame and asks the
  vision model whether it is bare table, or with `--onto "the red plate"` inside that
  object clear of its rim, ignoring the arm and what it holds. Exit 0 only when clear;
  the JSON says what is in the way. `object_position.camera_place_clear` runs it for the
  so-arm101 `place_at`.
- **Height:** `--object-height` is the object's height in metres. The blob is the
  top face plus the sides the camera sees, so its centroid is unprojected at half
  that height above the calibration's table height.
- **Search areas:** `--include` limits the search to pixel polygons (for example
  the table, which keeps a monitor or cables out; several areas are a union, also
  where they overlap); `--exclude` then removes polygons (for example the arm at
  rest). Both are repeatable.
- **Result:** `--out-json` (default `data/localization/object.json`) lists every
  blob of the colour, largest first: pixel centroid, area, bounding box and
  `xy_m`. Exit status 0 when exactly one object is found; 1 when none or several
  (`status` says which), so a caller never picks one by accident.

## Limits (baseline)

- Accuracy is not yet measured against ground truth. The next step is to mark
  known table points with the arm's tip (supervised motion) and compare.
- Colour only: shadows, reflections, or objects of the same colour as the arm
  confuse it. Exclude the arm, or use a colour the arm does not have.
- The half-height rule assumes a box-like object roughly below the camera.
