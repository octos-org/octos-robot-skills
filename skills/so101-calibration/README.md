# so101-calibration

Camera and arm calibration for the SO-101 cell: a port of Google DeepMind's
`so101-calibration` skill (Apache-2.0; see `NOTICE` and `LICENSE-APACHE-2.0`).
The procedure is in `SKILL.md`. This file documents the tools:

| script | step | moves the arm |
|---|---|---|
| `scripts/intrinsics.py` | camera intrinsics (original to this repo) | no |
| `scripts/detect_marker.py` | Part A: two-cue gripper marker check (Google's algorithm) | no |
| `scripts/handeye_fit.py` | Part C fit: 3x4 hand-eye projection from samples (Google's model) | no |
| `scripts/verify_table.py` | Part B: no-touch check of the table height | **yes** |
| `scripts/handeye_sweep.py` | Part C: hand-eye sweep, then the fit | **yes** |
| `scripts/mark_table_points.py` | check: mark known table points with the tip (ground truth) | **yes** |
| `scripts/point_at.py` | hover the tip above an object briefly, then rest (so-arm101's `point_at` tool; `--go` needs a matching dry run and the node's lease, as the tool does) | **yes** |
| `scripts/pick_place.py` | pick an object up and put it down elsewhere (so-arm101's `pick_at` / `place_at` tools; the node's pick planner via `SO101_NODE_SRC`) | **yes** |
| `scripts/so101_route.py` | bridge client and route runner shared by Parts B, C and the check | (via B, C) |
| `scripts/so101_kinematics.py` | the node's forward kinematics, vertical-gripper solver, the node's route rules | no |

The scripts that move the arm talk only to the so-arm101 bridge (`/tools/<verb>`);
nothing here opens the serial port.

## Camera intrinsics: `scripts/intrinsics.py`

Reads cameras only; it never opens the serial port or moves the arm.

Needs OpenCV (`python3-opencv` or `opencv-python`), NumPy and `v4l2-ctl`
(`v4l-utils`).

### Board

A printed checkerboard of 10 × 7 squares (9 × 6 inner corners). Print at 100 %
("Actual size"), measure a square with a ruler and pass the measured size with
`--square-mm`. Glue it flat onto stiff card. Faded toner shows up as grey black
squares and hurts corner accuracy; reprint if so.

### 1. Capture

```bash
python3 scripts/intrinsics.py capture \
  --device /dev/v4l/by-id/<camera>-video-index0 \
  --out views/overhead \
  --ctrl auto_exposure=1 --ctrl exposure_time_absolute=20
```

Move the board slowly through the image: centre, edges and all four corners,
near and far, tilted up to about 45° each way, and hold it still for a moment at
each pose. A view is saved automatically when the board is found, still (corners
move ≤ 0.7 px between frames), sharp
(edge width ≤ 4 px), not clipped (≤ 2 % of board pixels at 254+) and different
enough from the views already saved. It stops at 30 views (`--views`). With a
display, a preview window shows the detection and where saved views are; `q`
quits.

Use a `/dev/v4l/by-id/...` path: `/dev/videoN` numbers can change after a
replug. `--ctrl` values are applied in order on every run, because UVC controls
reset to the camera defaults after a replug or reboot. They are applied once the
stream is running (after the first frame): some cameras, e.g. the Logitech C920,
do not reliably keep exposure and gain that are set before streaming starts. Then
the frames the driver may have queued before the change are drained, so no view or
marker frame predates the controls. The same holds for `detect_marker.py` and the
hand-eye sweep. Each frame read waits at most 2 s (`OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT`,
OpenCV's default is 10 s), and starting the camera is limited to 10 s: the frame
reads and every `v4l2-ctl` call (control writes and the readback) share that limit,
so a silent camera or a hung driver fails quickly instead of delaying the sweep's
stop. `--warmup` must be 0 or more. The controls the driver reports back are stored
in `capture.json` next to the views.

`--append` adds views to an existing set. It keeps the first session's
`capture.json` and adds an entry to its `sessions` list, and it refuses to
start if the device path, image size, pixel format, board or the controls read
back differ from the set's, so one calibration never mixes camera settings.
New views are numbered after the highest existing one, so a deleted view never
leads to an overwrite. Every image write is checked before the view is counted.

### 2. Calibrate

```bash
python3 scripts/intrinsics.py calibrate \
  --images views/overhead --name overhead --square-mm 25.0 \
  --out camera_overhead.json
```

Fits three distortion models:

| model | OpenCV | for |
|---|---|---|
| `standard` | `calibrateCamera`, k1 k2 p1 p2 k3 | normal lenses |
| `rational` | `calibrateCamera` + `CALIB_RATIONAL_MODEL`, k1..k6 p1 p2 | wide-angle lenses |
| `fisheye` | `cv2.fisheye.calibrate`, k1..k4 | fisheye lenses |

Two errors are reported per model, both RMS over all corners in pixels:

- **fit error**: on the views the model was fitted to. This is the number the
  < 0.5 px target applies to; the command exits non-zero above it.
- **held-out error**: 5-fold; each fifth of the views is predicted by a model
  fitted on the other four fifths. A model with more terms always fits better;
  only the held-out error shows whether it also predicts views it has not seen.
  All models are scored on the same folds. Outlier rejection runs only inside
  each training fold; every held-out view is scored.

The written model is the **simplest one within 5 % of the best held-out error**
(order: standard, fisheye, rational; `--tie`, `--folds`, `--choose` override).
Views whose own error is more than 3 × the median are dropped once and the fit
is repeated (`--reject 0` disables this).

Example from the SO-101 cell: on the wide overhead lens the standard model fits
its training views to 0.51 px but is 2.2 px off on held-out views (about 11 px
near the edges), so `rational` (0.48 px held-out) is chosen; on the milder wrist
lens all three are within noise and `standard` is kept.

**Coverage.** A distortion model is only trustworthy where there were corners;
outside that it extrapolates, and polynomial models can fold back on
themselves. The command prints how far the corners reach from the principal
point compared with the image corners, and warns when:

- less than 75 % of a 4 × 4 grid over the image has corners (`--min-coverage`);
- the corners reach less than 75 % of the image-corner radius (`--min-radius`);
- the chosen model folds inside the image.

A low fit error does not mean the edges are right: a first overhead run with
all views in the middle passed at 0.48 px while every model was badly wrong
beyond 460 px from the centre.

`camera_<name>.json` holds `image_size`, `model` and how it was chosen,
`camera_matrix`, `dist_coeffs`, fit and held-out errors for every model, the
error per view, `trusted_radius_px` (how far the corners reached),
`image_corner_radius_px`, `fold_radius_px` (null if the model does not fold in
the image), grid coverage, the board, the capture settings and the OpenCV
version. The calibration is valid only at that `image_size` and with that lens
focus. Downstream code should treat image points beyond `trusted_radius_px` as
less accurate.

### 3. Check

```bash
python3 scripts/intrinsics.py undistort \
  --camera camera_overhead.json --image views/overhead/view_000.png --out und.png
```

Straight edges (the board, the table edge) should come out straight.
`--balance 1` keeps the whole field of view instead of cropping.

### Tests

`tests/test_so101_intrinsics.py` (repo root) checks the fit against synthetic
cameras with known parameters, the held-out error, model choice and fold
detection, and runs detection and the `calibrate` command end to end on
rendered board images. It is skipped where OpenCV is missing.

## Part A: `scripts/detect_marker.py`

```bash
python3 scripts/detect_marker.py --image data/stage5/reference_overhead.png
python3 scripts/detect_marker.py --device /dev/v4l/by-id/<camera>-video-index0 \
  --ctrl auto_exposure=1 --ctrl exposure_time_absolute=20 --save-frame frame.png
```

Google's two-cue detector, unchanged: cue 1 is colour and shape (BGR excess or
an HSV range, 3x3 dilation, area 14-900 px, solidity >= 0.45), cue 2 is a mostly
matte-white (or high-contrast) annulus 10-32 px around the candidate. Defaults
are in `config/marker_detect.json` (Google's). It writes the result JSON and an
annotated image (checked writes) and exits 0 only when exactly one marker passes
both cues.

## Part C fit: `scripts/handeye_fit.py`

```bash
python3 scripts/handeye_fit.py fit --samples handeye_sweep_<UTC>.jsonl \
  --camera camera_overhead.json --z-table 0.0 --mount-z-offset 0.075 \
  --out handeye_calibration.json
python3 scripts/handeye_fit.py unproject --calibration handeye_calibration.json --uv 640 360
python3 scripts/handeye_fit.py unproject --calibration handeye_calibration.json --uv 640 360 --z 0.03
```

`--samples` takes a JSON list or the sweep's `.jsonl` log (`calibration_sample`
events); each sample needs `tip_xyz_m` and `marker_uv_px`, and at least 8 are
needed. The fit is Google's regularised 3x4 projective model, with
`--reg-lambda` 1 by default instead of Google's 500: 500 biases object points on the
table (tested on a simulated sweep with known table points; see SKILL.md). The
marker height comes from `--mount-z-offset` or the sweep log, never a default.
Added here:

- a leave-one-out hold-out reprojection error and the acceptance check (<= 8 px,
  hold-out < 15 px, < 3 mm), with a non-zero exit when it fails;
- `--camera`: undistort the marker pixels with `camera_<name>.json` first (a 3x4
  matrix is a pinhole model); `unproject` applies the same correction;
- `unproject`: pixel to robot (X, Y) of an object point at height `--z` (default:
  the table). `M` maps the tip to the marker pixel and the marker is
  `mount_z_offset_m` (measured, `--mount-z-offset`) above the tip, so it
  intersects the plane `z - mount_z_offset_m`; it refuses a calibration without a
  valid `mount_z_offset_m`, and an older one that does not record where the value
  came from unless `--mount-z-offset` confirms the measured value;
- safeguards:
  - samples that cannot determine the projection are refused, also inside each
    hold-out fold:
    - fewer than 8 *distinct* poses. Repeats of a pose count once: samples that
      share a `pose_idx`, or whose tips are within 1 mm of each other
      (transitively), are one pose;
    - tips without 3D spread (smallest principal spread < 5 mm, e.g. one height);
    - a rank-deficient design (e.g. poses on two lines), checked on the pixels the
      fit predicts so detection noise cannot hide it;
  - the hold-out error leaves out every repeat of a pose together;
  - samples must all come from the calibration's image size (the intrinsics', the
    samples' `image_size`, or `--image-size`), with pixels inside the image;
  - only an accepted fit replaces `--out`, written atomically through a temporary
    file of its own (concurrent fits never publish each other's result); a
    rejected one goes to `<out>.rejected.json`;
  - the intrinsics used are embedded in the calibration (with the file's SHA-256);
  - `unproject` refuses non-accepted calibrations and out-of-image pixels.

Checked against Google's original code: on 40 random noisy marker scenes the
detector returns identical results, and on 10 noisy sample sets the fit returns
an identical matrix, errors and unprojection.

Two measurements on synthetic data (camera 0.75 m above the table, Google's
grid, 1 px detection noise) to keep in mind:

- the regularisation costs about 1 px on perfect pinhole data (0 with
  `--reg-lambda 0`), well inside the 8 px limit;
- accuracy is certified only near the grid. Over the whole visible table the
  mean error is about 8 mm with raw pixels and 7.5 mm with `--camera`, up to
  about 2 cm at the far edge. Calibrate over the area where objects will be
  picked.

Tests: `tests/test_so101_handeye.py` (repo root).

### `fit-camera`: camera pose and marker position

`handeye_fit.py fit-camera --samples <sweep log> --camera camera_<name>.json [--marker-offset
FWD LEFT UP] [--camera-height H]` fits the overhead camera's pose (known intrinsics) and the
marker's position in the gripper frame from the logged joint angles, instead of the 3x4
matrix that assumes the marker is straight above the tip. Use it whenever the marker is not
on the gripper's axis (for example on the wrist-camera plate). Measured marker offset and
camera height are soft constraints; see SKILL.md. The result (`"model": "camera_pose"`) works
with `unproject` and the locator. It is published only if it passes the same acceptance
limits plus: enough pose geometry, a held-out error by pose, a table-point uncertainty
(2-sigma over Part C's grid) of at most 3 mm, and physical plausibility. `--z-table` is
required; `--camera-height` is measured above the table. Numpy only (OpenCV for the pose
start).

## Parts B and C: `scripts/verify_table.py`, `scripts/handeye_sweep.py`

Both are dry runs unless given `--go`. Both need the arm at rest with torque off
to start, and a node with the planning commands.

A route is a list of joint-space legs.
- **Before any motion,** every leg is checked with the node's rules, using the
  node's kinematics (`so101_kinematics.py`, a copy of the node's URDF chain;
  `tests/test_so101_calibration_motion.py` checks it against the node when the
  node is installed):
  - joint margins, with rest always allowed;
  - the TCP floor sampled along each leg.
- **During the run,** each leg is planned by the node (`plan_joint_state`) and
  only then moved (`move_to_joint_state`). The return to rest is planned with
  `plan_named` first.
- **On any problem:** everything from the torque request to the end runs inside
  `Session.guarded()`. Any exception (a refused plan, a blocker, a failed move, a
  camera or `v4l2-ctl` error, Ctrl-C, a lost reply to the torque request) sends
  `stop`. The abort message and log say whether the hold is confirmed. That is
  positive only:
  - our `enable_torque` reply was ok;
  - the stop reply was ok;
  - the state then shows `torque` true, not moving, and `hold_confirmed` true.

  If not, it is "STOP NOT CONFIRMED … use the hardware e-stop". Every torque
  request (enable, and the final torque-off) clears the confirmation first, so
  after a failed or partial request the torque state counts as unknown: the
  servos may be limp while the node still reports torque on.
- **A clean run** ends at rest with torque off.

The poses come from a small damped least-squares solver (Levenberg-Marquardt over
pan, lift, elbow and wrist flex, wrist roll fixed) that puts the tip at (x, y, z)
pointing straight down, accepted within 2.5 mm and 0.94 of vertical (Google's
limits). Phase 3 will bring the general IK.

**Part B (no-touch)** checks clearance only, because the node's 5 mm floor forbids
touching the table.
- A descent in 3 mm steps, from 30 mm to 3 mm above the floor, watches Google's
  contact rules (sag +2.8 mm, load +11 % on the pitch joints, or a stall).
- It writes `data/stage5/table_height.json`, atomically:
  - `in_progress` before anything moves;
  - `aborted` if the run stops;
  - `clear` (plus `clear_down_to_m`, a bound on the table height, not a
    measurement) or `contact` (plus `contact_z_m`) at the end.
- Exit 0 = clear, 2 = contact, 1 = stopped.

**Part C** needs the known table height `--z-table`, and before any motion it
checks:
- the Part B result (`clear`, finite, and consistent with a finite `--z-table`);
- with a camera, `--mount-z-offset`: the marker's height above the gripper tip in
  metres, measured on this arm (0 < h <= 0.2), and `--reg-lambda` (default 1,
  finite and >= 0). Both are recorded in the log and the calibration, and
  `unproject` uses the marker height;
- the camera: `--camera` intrinsics that are valid, for this image size and this
  device, and one test frame. A finite 3x3 matrix with the principal point
  inside the image, coefficients that fit the model, and an OpenCV test
  undistortion count as valid. Those exact bytes are frozen as
  `handeye_sweep_<UTC>.intrinsics.json` and used by the fit.

It then runs Google's 9 x 2 grid of vertical poses.
- **Logs:** each run gets its own log, `data/stage5/handeye_sweep_<UTC>.jsonl`.
  It records the table evidence, the camera, the intrinsics path and SHA-256,
  and `image_size` plus the measured joints per sample.
- **Fit:** after a complete run, `handeye_fit.py fit`. An early-ended sweep is
  not fitted unless `--accept-partial` is given.
- **Rehearsal:** `--no-camera` rehearses the motion (logs `handeye_rehearsal_<UTC>.jsonl`).

Checked against the real so-arm101 node through the real bridge, on simulated
servos:
- **Part B:** clear down to 9.1 mm, back at rest with torque off.
- **Part C rehearsal:** all 18 poses.
- **Full Part C with a synthetic overhead camera** projecting the measured tip
  (0.5 px noise): the fit was accepted at 0.88 px, hold-out 1.19 px, 0.9 mm.
- **Ctrl-C mid-route:** "stopped, arm holding where it is", which the node
  confirmed (`hold_confirmed`, not moving). No result was written.
