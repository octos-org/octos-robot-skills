---
name: so101
description: SO-101 (LeRobot) 5-DOF arm + gripper via SPEC-VENDOR-NODE-V1 over local bridge
version: 0.1.0
author: dorarobotics
robot_type: so101
required_safety_tier: safe_motion
hardware_requirements: so-arm101, feetech-sts3215, lerobot, dora-moveit2 (runtime extra), mujoco (headless EGL)
preflight:
  - label: check serial port for the SO-101 bus
    command: bash -c 'test -e "${SO101_PORT:-/dev/ttyACM0}" || echo "no SO-101 bus at ${SO101_PORT:-/dev/ttyACM0}; sim/loopback only"'
    timeout_secs: 5
    critical: false
init:
  - label: start dora bridge dataflow
    command: cd ${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills} && MUJOCO_GL=egl dora up && dora start dataflows/so101-mujoco-bridge.yaml
    timeout_secs: 30
    critical: true
ready_check:
  - label: bridge HTTP responds
    command: curl -fsS -m 2 http://127.0.0.1:8768/healthz
    timeout_secs: 3
    retries: 10
    critical: true
shutdown:
  - label: stop dora dataflow
    command: dora stop --grace 5
    timeout_secs: 10
    critical: false
emergency_shutdown:
  - label: estop via bridge
    command: "curl -fsS -X POST http://127.0.0.1:8768/tools/robot.estop -H \"Content-Type: application/json\" -d '{\"args\":{\"reason\":\"emergency\"}}'"
    timeout_secs: 5
    critical: true
---

# SO-101 (LeRobot 5-DOF arm + gripper)

You control an SO-101 arm with a gripper through a local HTTP bridge at
`http://127.0.0.1:8768`. All tools are auto-discovered from the robot's
capabilities advert; the bridge speaks SPEC-VENDOR-NODE-V1.

Same vendor node (`moveit_arm_node`) and verb surface as UR5e/reBot — only the
kinematics differ. **The SO-101 is 5-DOF**: it controls position and the approach
(down) axis, but not full end-effector orientation (yaw about the approach axis is
free). The pick-and-place skill handles this automatically (down-only grasp IK).

## Motion verbs

- `vendor.moveit.arm.move_to_joint_state` — Args: `{"joints": [j1..j5]}` (radians). Joints: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll.
- `vendor.moveit.arm.move_to_named` — `{"name": "home"}`. Names: `home`, `safe`, `zero`, `up`.
- `vendor.moveit.arm.move_to_pose` — Cartesian goal. NOTE: as a 5-DOF arm, full orientation is not independently reachable; prefer joint-space / the pick-and-place skill.

## Gripper

- `vendor.moveit.arm.gripper.set` — Args: `{"width": 0.03}` (meters; SPEC contract, 0 = closed). The hardware backend maps width to the SO-101 gripper's 0–100 % command internally.
- `vendor.moveit.arm.gripper.open` / `vendor.moveit.arm.gripper.close`.

## Common operations

- **Home:** `POST /tools/vendor.moveit.arm.move_to_named` `{"args":{"name":"home"}}`.
- **Emergency stop:** `POST /tools/robot.estop` — disables servo torque on the bus.
- **Check state:** `POST /tools/get_state` — joint positions (5) + gripper.

## Sim vs hardware

- **Sim:** MuJoCo (`mujoco_sim`), TheRobotStudio SO101 model adapted object-first.
- **Hardware:** the `rebot-hw-dora-node` `LeRobotBackend` (`ROBOT_BACKEND=lerobot`,
  `lerobot_class=...SO101Follower`) — LeRobot's unified Robot API drives the Feetech
  bus. Config + manifest only; no new SPEC node and no bridge/octos change.

## Object position: simulation or camera

`get_object_position` answers `x=0.185, y=-0.025` (metres, robot base frame) from one of
two sources, chosen by `OBJECT_SOURCE`:

- `sim` (default): simulation ground truth through the skill pack (`BALL_URL`). AISLE and
  MuJoCo runs are unchanged; on a real robot, keep it for the verifier only.
- `camera`: a frame from the calibrated overhead camera, through the so101-localization
  locator (`locate_object.py`) and an accepted so101-calibration hand-eye calibration. It
  needs no skill pack, so it also runs on the real-robot setup. Exactly one object must
  be found: none, or several, is an `ERROR:` answer, never a guess.
  - **Live:** with `device`, the answer is `x=..., y=...` only if the locator verified
    the camera as the calibrated one (its `camera_verified`); otherwise it is an `ERROR:`
    with no coordinates.
  - **Replay:** with `image` (a saved frame named in the config), the answer is `REPLAY
    of <image> (a saved frame, captured <UTC>; not a live camera reading, do not pick at
    it): x=..., y=...`, so its coordinates are never mistaken for where the object is now.
  - **Locator failures:** coordinates come only from a locator that exited successfully
    with exactly one object, `xy_m` two finite numbers; anything else is an `ERROR:`
    answer, including a result written by a locator that then failed.

`SO101_OBJECT_CAMERA` points to a JSON config for the camera source:

```json
{"calibration": "config/handeye_calibration.json",
 "device": "/dev/v4l/by-id/usb-046d_HD_Pro_Webcam_C920_...-video-index0",
 "ctrl": ["focus_automatic_continuous=0", "focus_absolute=40", "auto_exposure=1",
          "exposure_time_absolute=250", "gain=32"],
 "color": "red",
 "object_height": 0.03,
 "include": ["X,Y X,Y X,Y ..."],
 "exclude": ["X,Y X,Y X,Y X,Y"]}
```

- `calibration`, `device` (or `image`, a saved frame for tests and replays), and `color` (a
  preset in so101-localization's `config/colors.json`) or `hsv` (a list of `[h0, s0, v0,
  h1, s1, v1]` ranges) are required.
- `ctrl` holds the camera controls the calibration was made with; `object_height`
  defaults to 0.03 m (a 3 cm cube).
- `include` / `exclude` are pixel polygons: the table work area, and the arm where it
  rests. `min_area`, `z_table` and `size` are passed on as well.
- The config is checked before the locator runs: a JSON object; `calibration`, `device`,
  `image`, `color` non-empty strings (`device` or `image`, not both); `ctrl`, `include`,
  `exclude` lists of strings; `hsv` a list of six-number ranges; `size` two positive
  integers; `object_height`, `min_area`, `z_table` finite numbers. `null` counts as
  absent. Any problem is an `ERROR:` answer naming the field; the tool always answers
  with one JSON object.
- The camera must be the calibrated one (the locator checks the device against the
  calibration), at the calibrated position.
- The locator is so101-localization's (`object_position.py`, `locate_object.py`):
  `SO101_LOCALIZATION_DIR` names its scripts directory, by default the sibling skill's.
  A copy of this skill on its own needs it set; without, the answer is an `ERROR:`
  naming the variable.
- On one real arm (black 3 cm cube, 20 placements), the locator was within 10 mm every
  time: 4.3 mm mean, 7.0 mm worst.

## Error codes

| Code | Meaning | What to do |
|---|---|---|
| `VENDOR_ERROR` | planning/execution failure (IK no-solution, etc.) | Surface `msg`; try another pose |
| `CONTROLLER_BUSY` | another caller holds the motion slot | `robot.release_control` then retry |
| `INVALID_PARAMS` | bad args (wrong joint count — SO-101 wants 5, not 6) | Fix args and retry |
| `BRIDGE_TIMEOUT` | no `cmd_response` within timeout | raise `CMD_TIMEOUT_S` |
| `BRIDGE_DOWN` | bridge lost its dora session | operator-side recovery |
