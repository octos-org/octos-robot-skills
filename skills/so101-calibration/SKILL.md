---
name: so101-calibration
description: >-
  Calibrate a physical SO-101 arm to a fixed overhead camera: camera intrinsics,
  two-cue gripper marker check, tabletop height and a 3x4 hand-eye projection, so
  pixels can be turned into table coordinates for picking. Ported from Google
  DeepMind's so101-calibration (Apache-2.0, see NOTICE); hardware access goes only
  through the so-arm101 bridge. Use after the so-arm101 skill works on the real
  arm and a fixed camera is mounted. Don't use for a wrist-only camera setup, for
  the AISLE simulation, or for joint (servo) calibration.
version: 0.1.0
author: dorarobotics
robot_type: so-arm101
required_safety_tier: safe_motion
hardware_requirements: SO-ARM101 arm via the so-arm101 bridge (port 8773), a fixed overhead V4L2 camera, OpenCV (python3-opencv or opencv-python), v4l-utils
preflight:
  - label: OpenCV available
    command: python3 -c "import cv2, numpy"
    timeout_secs: 10
    critical: true
  - label: so-arm101 bridge reachable (started by the so-arm101 skill)
    command: curl -fsS -m 2 http://127.0.0.1:8773/healthz
    timeout_secs: 3
    critical: true
init:
  - label: nothing to start; this skill uses the running so-arm101 bridge
    command: "true"
    timeout_secs: 2
    critical: false
ready_check:
  - label: bridge HTTP responds
    command: curl -fsS -m 2 http://127.0.0.1:8773/healthz
    timeout_secs: 3
    retries: 5
    critical: true
shutdown:
  - label: nothing to stop; the so-arm101 skill owns the bridge
    command: "true"
    timeout_secs: 2
    critical: false
emergency_shutdown:
  - label: estop via bridge (holds the pose)
    command: "curl -fsS -X POST http://127.0.0.1:8773/tools/robot.estop -H \"Content-Type: application/json\" -d '{\"args\":{\"reason\":\"emergency\"}}'"
    timeout_secs: 5
    critical: true
---

# SO-101 calibration: overhead camera, table height and hand-eye

This is Google DeepMind's SO-101 Stage 5 procedure (`so101-calibration`, commit
`3dde338`), with its steps and acceptance criteria kept. One rule is different:
**every hardware access goes through the so-arm101 bridge** (`/tools/<verb>` on
port 8773 or its MCP tools). Never run Google's original scripts: they open the
serial port directly, which bypasses the node's safety checks and fights the
running node for the bus.

Scripts are in `scripts/`; run them from this directory. `references/` is not
used yet; see `README.md` for the tools' details.

## Status of this port

| Step | What it does | Moves the arm | Here |
|---|---|---|---|
| Intrinsics | lens calibration of each camera (`scripts/intrinsics.py`) | no | available |
| Step 0 | check the fixed camera | no | available |
| Part A | two-cue gripper marker check (`scripts/detect_marker.py`) | no | available |
| Part B | no-touch check of the table height (`scripts/verify_table.py`) | **yes** | available |
| Part C sweep | move over a grid, record marker pixels (`scripts/handeye_sweep.py`) | **yes** | available |
| Part C fit | fit the 3x4 projection from recorded samples (`scripts/handeye_fit.py`) | no | available |
| Check | mark known table points with the tip, as ground truth (`scripts/mark_table_points.py`) | **yes** | available |

Parts B and C and the check move the real arm: run them only after their dry run,
with the user's "go", and with a designated person present at the arm.

## Step 0: check the fixed camera

The procedure needs a stationary overhead camera that sees the arm and the
table. If there is only a wrist camera, stop: explain that this calibration needs
a fixed camera and ask whether to add one.

- Use the camera's `/dev/v4l/by-id/...` path; `/dev/videoN` numbers change after
  a replug (for example `/dev/v4l/by-id/usb-<vendor>_<model>-video-index0`).
- The camera needs an intrinsics file `camera_overhead.json` from
  `scripts/intrinsics.py` (see `README.md`). Without it, calibrate the intrinsics
  first. Moving or refocusing the camera afterwards invalidates every calibration
  here.

## Part A: two-cue gripper marker check (no motion)

1. **Prerequisite, checked and never fixed by this skill:** every arm is at
   `rest` with torque **off**, because a person is about to touch the arm.
   - Call `robot.get_capabilities` for `named_poses.rest`.
   - Call `vendor.lerobot.so101.get_joint_state`.
   - Every arm must show `"torque": false`, and every joint must be within 5° of
     `rest`.
   - If that is not the case, **stop Part A** and tell the user that the arm must
     be put at rest with torque off first, by a person, using the so-arm101 skill.
     This calibration step never moves the arm or changes torque itself.
2. Ask the person to stick a unique, high-contrast marker on the gripper **after
   the wrist joint**: for example a royal-blue triangle on the flat matte-white
   wrist-camera mount plate.
3. Run the detector on a live overhead frame:
   ```bash
   python3 scripts/detect_marker.py \
     --device /dev/v4l/by-id/<overhead>-video-index0 \
     --ctrl auto_exposure=1 --ctrl exposure_time_absolute=20 \
     --save-frame data/stage5/reference_overhead.png
   ```
4. Accept only **exactly one** detection and **no** false positives (exit status
   0, `"detected": true`). Check `data/stage5/marker_verification.png`.
   - The capture refuses a frame whose size differs from `--size` (default
     1280x720), the size the camera intrinsics were made for.
   - Cue 1 is colour and shape (BGR excess or an HSV range, area, solidity).
   - Cue 2 is the surround: the annulus 10 to 32 px around the candidate must be
     mostly matte white (or strongly contrasting).
   - `NONE` means move or change the marker; `AMBIGUOUS` means remove other blue
     objects from the view. Tune `config/marker_detect.json` only if needed.

## Parts B and C: table check and hand-eye sweep (moves the arm)

Both scripts go only through the bridge and follow Google's safety pattern on top
of the node's own checks:

- **Start condition, checked and never fixed by the scripts:** the arm at `rest`
  with torque off, as after Part A. The node must have the planning commands; if it
  does not, stop and report that the node needs an upgrade.
- **Dry run first, without asking** (the default, nothing moves):
  ```bash
  python3 scripts/verify_table.py
  python3 scripts/handeye_sweep.py --z-table 0 --no-camera
  ```
  Each prints its whole route. The route has been checked against the node's rules
  (joint margins, and the TCP floor along every leg) with the node's kinematics.
- **One "go" from the user, with a designated person present at the arm,**
  covering both parts. Clear the table patch around (0.20, 0.00) m first.
  ```bash
  python3 scripts/verify_table.py --go
  python3 scripts/handeye_sweep.py --go --z-table 0 --mount-z-offset <h> \
    --device /dev/v4l/by-id/<overhead>-video-index0 \
    --ctrl auto_exposure=1 --ctrl exposure_time_absolute=20 --camera camera_overhead.json
  ```
  `<h>` is the marker's height above the gripper tip in metres, measured on this
  arm with the gripper pointing down (Google's mount: 0.098, the wrist-roll
  origin). Part C refuses to move without it when a camera is used.
- **How every leg runs:** `plan_joint_state` first (a refused plan or any blocker
  ends the run), then `move_to_joint_state`. The return to rest is planned with
  `plan_named` first.
- **On any failure:** everything from the torque request to the end runs in one
  cleanup scope. Any failure there (a refused plan, a failed move, a camera error,
  Ctrl-C, even a lost reply to the torque request) sends `stop`.
  - The hold counts as confirmed only positively: our torque request succeeded,
    the stop reply is ok, and the node then reports the arm powered, not moving,
    with `hold_confirmed`. Only then is the message "stopped, arm holding where
    it is".
  - Otherwise it is **"STOP NOT CONFIRMED … use the hardware e-stop"**: act on
    it at once.
  - The scripts never improvise a recovery move.
- **A clean run** ends at `rest` with torque off.

**Part B, no touch-down (differs from Google).** Google probes down until the
gripper touches the table. Our node refuses any tip below its floor (5 mm above
the arm's mounting surface), and this skill does not change that threshold. Part B
therefore **only checks clearance** over the patch:
- The gripper points down and descends in 3 mm steps at 12 °/s or less, to
  3 mm above the floor.
- The first 4 probes give the free-air baseline.
- Contact is Google's rule: sag (commanded minus measured tip height) +2.8 mm,
  load on the three pitch joints +11 % (Google's 110 raw units), or 2 steps
  without descending.
- **The old result is invalidated first.** A live run (`--go`) writes
  `status: in_progress` to `data/stage5/table_height.json` before anything moves,
  and `status: aborted` if it stops. A failed or killed run therefore never leaves
  an old `clear` behind for Part C.
- **No contact:** exit 0, `status: clear` and `clear_down_to_m` (the last probe's
  height). This is a **bound** (the table is at
  or below it), not a measurement: it does not record a table height.
- **Contact on the way down:** something is higher than expected. The run backs
  up, returns to rest, records `status: contact` and the height, and exits 2.
  Stop and check the setup.

**Part C** needs the **known table height**, `--z-table` (for an arm clamped on
the table top, 0: the node's z = 0 is the mounting surface). Before any motion it
refuses to start unless:
- the Part B result says `clear`, and `--z-table` is at or below
  `clear_down_to_m`, with the lowest sweep pose not below it;
- `--z-table` and the Part B values are finite numbers;
- `--camera` intrinsics are valid: a finite 3x3 camera matrix with the principal
  point inside the image, coefficients that fit the model, and a test
  undistortion through OpenCV. They must be for this `--size`, made for this
  `--device` (when the file records one), and one test frame can be grabbed.
- Those exact intrinsics are frozen next to the run's log
  (`handeye_sweep_<UTC>.intrinsics.json`), and the fit uses that copy, so
  replacing the file during the sweep cannot change the result.

It then visits Google's grid: 9 (x, y) points at 0.035 m and 0.065 m above
`z_table_m`, gripper pointing down, in serpentine order.
- At each pose it records `tip_xyz_m` (forward kinematics of the *measured*
  joints) and the marker pixel from `detect_marker.py`, as `calibration_sample`
  events.
- **Logs:** every run writes its own log, `data/stage5/handeye_sweep_<UTC>.jsonl`
  (rehearsals `handeye_rehearsal_<UTC>.jsonl`). The log records the table
  evidence, the camera, the intrinsics file and its SHA-256. The calibration
  points to its own log.
- **Misses:** three detector misses in a row end the sweep and return to rest.
  An early-ended sweep is **not fitted** and the calibration is left unchanged.
  `--accept-partial` fits it anyway, deliberately.
- **Fit:** after a complete run it calls `handeye_fit.py fit` with the log and the
  intrinsics.
- **Rehearsal:** `--no-camera` rehearses the motion only, for simulation backends.

Our node measures heights from the arm's mounting surface (`base_link`, z = 0).
Google quotes `z_table_m ≈ -0.024 m` in its own frame. The grid's (x, y) are used
as given in `base_link`; the dry run checks that every pose is reachable and above
the floor.

## Part C fit: projection matrix from recorded samples (no motion)

```bash
python3 scripts/handeye_fit.py fit \
  --samples data/stage5/handeye_sweep_<UTC>.jsonl \
  --camera camera_overhead.json --z-table <z_table_m> \
  --out config/handeye_calibration.json
```

- **What it fits:** Google's 3x4 projective matrix `M` (`M[2,3] = 1`, Tikhonov
  rows on `M[2, 0..2]`), mapping the tip to the marker pixel. The weight is
  `--reg-lambda`, default 1 (Google: 500; see below). Part C takes the same
  option.
- **The marker height:** the fit takes it from `--mount-z-offset` or from the
  sweep log (Part C records it), never from a default, and refuses when the
  two differ. It must be 0 < h <= 0.2 m. The calibration records the value and
  where it came from (`mount_z_offset_source`).
- **Why `--camera`:** a 3x4 matrix is a pinhole model. `--camera` first maps the
  marker pixels through the lens intrinsics, which reduces the error away from
  the grid on a wide lens.
- **The intrinsics must be the sweep's:** a Part C log names the camera and the
  hash of the intrinsics it checked before moving (frozen beside the log as
  `handeye_sweep_<UTC>.intrinsics.json`). The fit refuses any other intrinsics
  file, even one of the same image size, and a raw-pixel fit without `--camera`;
  it records the sweep's camera
  (`sweep_camera`); a live camera is later verified against that. Samples that do
  not name their camera can still be fitted, but the result cannot verify a live
  camera (`sweep_camera: null`).
- **Turning a pixel into table coordinates:**
  `python3 scripts/handeye_fit.py unproject --calibration config/handeye_calibration.json --uv U V`
  gives the robot `(X, Y)` of an object point at height `z_table_m`, or at
  `--z` (for example a cube's top). `M` maps the *tip* to the *marker* pixel, and
  the marker is `mount_z_offset_m` above the tip, so `unproject` intersects the
  plane `z - mount_z_offset_m`. On one real setup (marker 75 mm above the tip),
  ignoring it moved table objects by 4-12 mm, and using Google's 0.098 instead
  moved them by 1-4 mm. An older calibration that does not record
  `mount_z_offset_source` (older fits stored 0.098 by default) is refused:
  refit it with `--mount-z-offset`, or confirm the measured value with
  `unproject --mount-z-offset`.
- **Why the default is 1, not Google's 500:** the object plane lies about 8-10 cm
  below the sampled marker heights, so the fit is extrapolated there. On a
  simulated sweep (camera 0.75 m above the grid, marker 75 mm above the tip,
  0.3 px noise) Google's 500 passes its acceptance yet misplaces known table
  points by more than 3 mm (13-18 mm without noise at the grid's far corners);
  the default keeps them within 3 mm. The acceptance check measures error at
  the sample heights only, so it cannot show this; the tests check table points.

The fit refuses, and writes nothing, when the samples cannot determine a 3D
projection. That covers fewer than 8 distinct poses (repeats count once), tips
(almost) on one plane such as a sweep at a single height, and poses that leave
the projection undetermined, such as poses along a few lines. It also refuses
samples from a different image size than the intrinsics, and pixels outside the
image. The geometry check applies to every hold-out fold, and the hold-out error
leaves out all repeats of a pose together. An accepted fit replaces
`config/handeye_calibration.json` atomically. A rejected one is written beside
it as `handeye_calibration.rejected.json` and never replaces the last accepted
calibration. The calibration embeds the intrinsics it used (with the file's
SHA-256), so later changes to `camera_overhead.json` do not change it.
`unproject` refuses a calibration that was not accepted, and pixels outside the
calibrated image.

## Part C fit when the marker is not above the tip: `fit-camera` (no motion)

Google's 3x4 model assumes the marker sits straight above the gripper tip. A marker on the
wrist-camera plate (Google's own suggested spot) sits several centimetres in front of it.
The 3x4 fit absorbs that at the sampled heights, so its own checks pass, but table points
come out wrong by about that much: 61-71 mm on one real arm, found with points marked by the
tip (`scripts/mark_table_points.py`). `fit-camera` fits a real camera instead: the overhead
camera's pose (with the known intrinsics) and the marker's position in the gripper frame,
from the joint angles the sweep logs (`q_meas_deg`).

```bash
python3 scripts/handeye_fit.py fit-camera --samples data/stage5/handeye_sweep_<UTC>.jsonl \
  --camera camera_overhead.json --z-table 0 \
  --marker-offset 0.035 0.0 0.090 --camera-height 0.635 \
  --out config/handeye_calibration.json
```

- **Measurements:** the gripper points straight down at every sweep pose, so raising the
  marker along it and lowering the camera by the same amount give exactly the same
  pixels. No sweep of this kind (any height range) separates them; only a measurement
  does. Give what you measured:
  `--marker-offset FWD LEFT UP` (metres from the tip to the marker's centre, gripper
  pointing straight down, arm facing forward) and `--camera-height`: the lens height
  **above the table**. `--z-table` (the table's height in the base frame) is required;
  the fit adds it to the camera height. Both measurements are soft constraints
  (`--prior-sigma`, default 10 mm; 15 mm for the height). Give the sigma you can
  honestly claim: it carries straight into the table uncertainty below. On the
  synthetic arm, measurements trusted to 10 mm cannot promise 3 mm on the table;
  trusted to 3 mm they can.
- **Checks before publishing:** Google's limits (reprojection, held-out, localization at
  the sampled marker heights), plus:
  - enough pose geometry (the 3x4 fit's check: at least 8 distinct poses spread in 3D,
    so one height is refused before fitting);
  - a held-out error by pose (repeats of a pose leave the fit together);
  - **table uncertainty:** the fit's covariance propagated to table points over Part C's
    grid, 2-sigma, at most 3 mm. It is the covariance of the objective the fit
    minimized, with the same weights: the fit reweights the pixels until their sigma is
    the noise their residuals show (`pixel_sigma_px`), the measurements keep their own
    sigmas, and nothing is truncated:
    a direction the data and measurements do not resolve is reported as `unresolved`
    (`table_uncertainty_mm: null`), never as a small number;
  - physical plausibility: camera above the table, looking down, within 2 m of the arm;
    marker above the tip and within 20 cm of it.
  A fit that fails any of them is written beside as `*.rejected.json`.
- **On the real arm** (camera re-aimed, marker on the plate's inner end): with the
  measurements the fit reached 1.5 px and put the camera at 0.650 m (lens 0.646 m), but
  its table uncertainty is 6.4 mm (5.2 mm with the measurements trusted to 5 mm; pixel
  sigma 1.3 px), so it
  is not accepted. Tip-marked stickers came out 9-11 mm off, more than that, so another
  error source remains as well. A larger sweep height range does not help (see above);
  table points in the fit, or a more precise marker height, would.
- **Table points (`--table-points FILE`):** points marked with the tip
  (`scripts/mark_table_points.py`) and their stickers' raw pixels in an overhead image.
  They tie the camera to the table directly, with no marker involved, so they settle
  the marker/camera height trade-off that no sweep can.
  - **In the fit:** every point's ray must meet the table at the tip's position, within
    `--table-sigma` (default 2 mm: mark placement and the tip's forward kinematics).
  - **Judged held out:** each mark is also left out once, the camera refitted on the
    others (same weights), and its miss measured. The RMS of these held-out misses must
    be at most 3 mm (`table_loo_rmse_mm`).
  - **Physical marks, not rows:** rows with the same `point` label, whose tips are
    within 10 mm, or whose sticker pixels are within 10 px, are one mark observed more
    than once. Its rows must agree: a sticker pixel with two tips (or a tip with two
    stickers) more than 10 mm / 10 px apart is a wrong correspondence and is refused. A mark counts once (at least 6
    distinct marks), weighs one in the fit however many rows it has, is held out with all
    its rows together, and has one held-out miss (the RMS over its rows). Copying rows
    therefore neither adds marks nor moves the verdict.
  - **Coverage:** the area the marks' convex hull shares with the hull of the sweep's
    tip positions on the table, over the sweep hull's area (`table_mark_coverage`, 0 to
    1), must be at least 0.5, or the fit is not accepted. Marks beside the sweep add
    nothing. It is computed in float64 (convex hulls, a polygon clip), not with
    OpenCV's float32 intersection, which can report a 38 % overlap as 100 %, and judged
    unrounded. On the real arm the 18 marks cover all of it (1.0).
  - **Copied rows:** an exact copy of a row (same tip, pixel and joint angles, whatever
    its label) is the same observation and is dropped before weighting
    (`table_repeated_rows_dropped`), so it changes neither the fit nor the verdict.
  - **One camera position:** the sweep saves the frame it checks the camera with, before
    the arm moves (`handeye_sweep_<UTC>.reference.png`, its sha256 in the log). The
    table-points file names the frame its pixels were read from (`"frame"`, relative to
    the file) and records that photo's sha256 as it was when the pixels were read
    (`"frame_sha256"`, e.g. `sha256sum` at annotation time). A photo replaced or edited
    since, even from the same camera position, is refused: its stickers may be elsewhere.
    The file is read once (points, frame and hash together), and each photo is read
    once, hashed and decoded from the same bytes. `fit-camera` compares the two (ORB features, a RANSAC homography) and
    refuses the table points if an image corner moves more than 1 px, if the frames
    share too few features to tell, or if the reference frame is not the one the sweep
    saved. Frames from one camera position differ by about 0.2 px; a 40 mm move of the
    camera along its axis shifts the corners about 40 px. A sweep from before this check
    has no reference frame: sweep again before fitting with table points.

  The held-out check is required because a model that cannot fit everything still
  reports a small uncertainty. The fit's covariance assumes the model is right; held-out
  marks measure it. Holding each point out in turn uses every mark for the fit and for
  the check, so the verdict does not depend on which few points were set aside. Every
  point's miss is recorded (`table_points`: `error_mm` in the fit, `loo_error_mm` held out).

  ```json
  {"z_table_m": 0.0,
   "frame": "stickers_after_sweep.png",
   "frame_sha256": "<sha256 of that photo when the pixels were read>",
   "points": [{"point": 1, "xy_m": [0.1539, 0.0193], "uv_px": [670.1, 561.4]},
              {"point": 2, "xy_m": [0.1837, -0.0236], "uv_px": [742.0, 515.5]}]}
  ```

  `xy_m` is the tip's `tip_xyz_m[:2]` from the marking run, and `uv_px` the sticker's centre
  in `frame`, taken with the calibrated camera after the sweep without touching it.
- **Joint offsets (`--fit-joint-offsets`):** also fits offsets of the three joints that
  pitch the gripper (`shoulder_lift`, `elbow_flex`, `wrist_flex`), soft-bounded by
  `--joint-sigma` (default 10 degrees). The sweep and the table points then go through
  the corrected kinematics, so every table point needs `q_meas_deg` (recorded by
  `mark_table_points.py`). Use it when the sweep and the marks disagree in a way no
  camera pose absorbs. It is a **diagnosis of the arm, never a calibration**: the camera
  it fits matches the corrected joint angles, while the arm still moves by its
  uncorrected readings, so it would locate objects wrongly (by up to 20 mm in one
  reproduction). It writes `<out>.joint-offsets.json` (`diagnostic`, not accepted, exit
  status 1) and leaves `--out` alone, and every loader refuses a file with
  `joint_offsets_deg`. Put the offsets into the arm's calibration, sweep and mark again,
  and fit without the option.
- **History on the real arm** (judged then by a fixed fit/check split):
- **With 5 marked points** (fit 1, 3, 5; check 2, 4): the table
  uncertainty passes at 2.6 mm, but the check points miss by 3.6 mm RMS, so the fit is
  not accepted. The fit points themselves still miss by 2-7 mm, mostly sideways
  (tangential), with an angle error that changes with the pan angle. The sweep and the
  marks disagree in a way no camera pose absorbs.
- **With 17 marked points** (camera moved, new sweep; fit 11, check 6): without joint
  offsets the checks miss by 5.4 mm RMS. With them, 3.4 mm: wrist_flex -4.9, elbow_flex
  -2.4, shoulder_lift +0.3 degrees, consistent across fits. Still not accepted: the
  checks are above 3 mm, and the offsets widen the table uncertainty to 5.6 mm.
- **After correcting the arm** (wrist_flex -4.92, elbow_flex -2.37 degrees in the
  follower calibration; new sweep, 18/18 poses): pixel sigma 0.93 px, and held out over
  all 17 points 2.94 mm RMS, against a mark-placement floor of 2.34 mm (a homography fitted
  to the marks alone, held out).
- **Accepted, with marks made precisely** (camera nudged since, so a new sweep in the same
  session; 18 points, a pen dot made under the tip while sighting it from the front and the
  side, then a sticker centred on each dot with the arm held aside): held out **2.82 mm
  RMS**, table uncertainty 1.26 mm, pixel sigma 0.89 px. The mark-placement floor fell from
  2.34 to 1.96 mm. The largest held-out misses (4-4.7 mm) are in the two rows nearest the
  base.
- **Using it:** `unproject` and the so101-localization locator read either model. For
  this one an object point at height `z` is the camera ray meeting the plane `Z = z`
  directly; it takes no `--mount-z-offset`. `unproject` refuses a height that is not a
  finite number (either model) and, for this model, a plane met behind the lens. A 3x4
  matrix gets no such check: it is no physical camera (any scale or sign, a weakly fixed
  third row), so an older 3x4 calibration locates exactly what it located before.

## Check: mark known table points (moves the arm)

Part C's acceptance measures error at the sampled marker heights. To measure how
well objects *on the table* are located, mark points with the arm's own tip:

```bash
python3 scripts/mark_table_points.py --z-table 0                 # dry run, prints the route
python3 scripts/mark_table_points.py --go --z-table 0 \
  --confirm-file data/localization/mark_next --out data/localization/marked_points.json
```

- **Same rules as Parts B and C:** dry run unless `--go`, start at rest with torque
  off, every leg planned first, stop on any failure. It needs a `clear` Part B result
  at or below the hover height (`--hover`, default 10 mm above the table).
- **Per point** (`--points 'x,y x,y ...'`, default 5 over the grid): above it, down to
  the hover height, hold. The tip position measured from the joint angles read back
  is the ground truth (`tip_xyz_m`), not the commanded point.
- **Nobody is invited in before the hold is safe:** the node must report torque on,
  not moving and the hold confirmed, and the measured tip must be at least 5 mm above
  the table and within 4 mm of the hover height. Otherwise the run stops with the arm
  holding, without the prompt.
- **It waits for a person, per hold:** the prompt shows a fresh token for that hold.
  The arm does not move on until `--confirm-file` contains exactly that token (write it
  after marking the table under the tip and stepping away). Any earlier file is removed
  when the hold starts, so nothing written during travel or for another point counts.
  The confirm file may not be `--out` or `--table`. No confirmation within
  `--confirm-timeout` (finite, up to 3600 s; default 600) stops the run with the arm
  holding; the token counts only if its read, and the hold check after it, finished
  within the limit; once the limit has passed, no further state read or file read
  starts. The file is read without blocking and only a regular file of at most 256
  bytes counts (a pipe, a directory or a longer file never confirms, and never stalls
  the hold watch).
- **The hold is watched while the person marks:** the state is read at every poll and
  once more when the token arrives. If the node stops reporting a confirmed hold, or
  the tip moves more than 2 mm from where it was measured (or comes within 5 mm of the
  table), the mark is not kept and the run stops with the arm holding.
- **Result:** `--out` lists the points confirmed as marked; an abort keeps the point it
  was waiting at under `pending`, not as a mark (with `invalid` saying why, if the hold
  moved). If the result cannot be written, the stop result is still printed. Put the
  object on each mark and
  compare the localization with `tip_xyz_m`.

## Verification

Accept the calibration only if all three hold (the command exits non-zero
otherwise):

- `rmse_reprojection_px <= 8.0`
- hold-out (leave-one-out) reprojection `< 15.0 px`
- `rmse_localization_mm < 3.0` (at the sample heights)

Also check:
- the overlay images;
- that the arm is back within 5° of `rest` with torque off.

Report the result with: what was calibrated, the numbers against the limits, the
files written, what moved, anything unusual, and the next step.

**The 3 mm criterion only certifies the area near the grid.** Google's grid
spans about 6 x 9 cm. On synthetic data with 1 px detection noise, points spread
across the whole table come out about 8 mm off on average and up to 2 cm at the
far edge. Before picking outside the grid, calibrate over the pick area or
measure the error there.
