---
name: so-arm101
description: SO-ARM101 arm(s) with gripper (Feetech STS3215, e.g. the two arms of a Nano) via SPEC-VENDOR-NODE-V1 over the local bridge
version: 0.1.0
author: dorarobotics
robot_type: so-arm101
required_safety_tier: safe_motion
hardware_requirements: SO-ARM101 arm(s) on one Feetech serial bus (SO101_PORT, default /dev/ttyACM0), LeRobot calibration per arm; none with SO101_BACKEND=sim
preflight:
  - label: serial bus present (skipped for the sim backend)
    command: bash -c 'test "${SO101_BACKEND:-serial}" = sim || test -e "${SO101_PORT:-/dev/ttyACM0}"'
    timeout_secs: 5
    critical: true
  - label: so-arm101-dora-node installed in the bridge venv
    command: bash -c '"${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}/dataflows/venv-python" -c "import so_arm101_node"'
    timeout_secs: 10
    critical: true
init:
  - label: start dora bridge dataflow
    command: cd ${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills} && dora up && dora start dataflows/so-arm101-bridge.yaml
    timeout_secs: 30
    critical: true
ready_check:
  - label: bridge HTTP responds
    command: curl -fsS -m 2 http://127.0.0.1:8773/healthz
    timeout_secs: 3
    retries: 10
    critical: true
shutdown:
  - label: stop dora dataflow
    command: dora stop --grace 5
    timeout_secs: 10
    critical: false
emergency_shutdown:
  - label: estop via bridge (holds the pose)
    command: "curl -fsS -X POST http://127.0.0.1:8773/tools/robot.estop -H \"Content-Type: application/json\" -d '{\"args\":{\"reason\":\"emergency\"}}'"
    timeout_secs: 5
    critical: true
---

# SO-ARM101 arm(s)

You control one or more SO-ARM101 arms through a local HTTP bridge at
`http://127.0.0.1:8773` (MCP at `/mcp`). Each arm has five joints and a gripper.
On a Nano there are two arms, `left` and `right`; a bench setup has one arm, `arm`.
`get_joint_state` and the capabilities advert list the arm names, joint limits and
named poses.

## Units

- Body joints in **degrees**, 0 at the calibrated middle of each joint:
  `shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`.
- `gripper` in **percent open**: 0 closed, 100 open.
- Targets must stay 5° inside each joint's calibrated range (the advert's `bounds`).
  The `rest` pose is always allowed.

## Call order

1. `vendor.lerobot.so101.get_joint_state` — see where the arms are. Read-only.
2. Plan the move first (see "Planning a move"): `plan_joint_state` or `plan_named`
   with the same parameters as the move. Works before torque is on; moves nothing.
3. `vendor.lerobot.so101.enable_torque` — energise; the arm holds its current pose.
4. Move with `move_to_named`, `move_to_joint_state` and the gripper verbs. Each call
   returns when the move has finished and settled, so issue moves one after another.
5. `move_to_named` `rest`, then `disable_torque` — only at rest; a limp arm falls.

With two arms, motion verbs need `"arm"`. Each arm moves independently; a second
move on the same arm while it is moving is refused with `CONTROLLER_BUSY`.

## Owning the arm for a sequence (motion lease)

Nodes from so-arm101-dora-node #15 on list `robot.acquire_control` in the advert.
For a sequence of moves that nobody else may interleave with:

1. `robot.acquire_control` `{"arm": "arm", "holder": "<your name>", "ttl_s": 30}`
   answers a `lease_id`. If another caller holds the arm, it answers
   `CONTROLLER_BUSY` with the holder and the time left: wait, do not retry at once.
2. Pass `"lease_id"` in every `enable_torque`, `disable_torque`, move, gripper and
   plan call of the sequence. Each accepted command renews the lease to `ttl_s`.
   Meanwhile the node refuses those commands on that arm from anyone else.
3. `robot.release_control` `{"lease_id": ...}` when done, also after a failure.

Never share the `lease_id`. `stop`, `robot.estop` and state reads work for everyone,
lease or not. An estop revokes the lease; a lease you stop renewing lapses after
`ttl_s`, and a move still running then is stopped and held (`LEASE_EXPIRED`).

## Planning a move

Planning needs a node that has the planning commands. Check once per session:
call `robot.get_capabilities` and look for `vendor.lerobot.so101.plan_joint_state`
and `vendor.lerobot.so101.plan_named` in its `commands` list.

- **Present:** plan every move before making it, and look at the answer:
  `duration_s`, the gripper heights in `tcp_z_m` (how low it goes on the way) and
  `blockers`. If the plan fails, the move would fail with the same error, so fix
  the target instead of trying the move.
- **Absent:** the connected node is too old to plan. Tell the user that planning
  needs an upgraded so-arm101 node. Do not stand in for a plan with a real move,
  and do not add a `dry_run` field to a move verb: an older node ignores unknown
  fields and would make the move.

## Verbs

### vendor.lerobot.so101.get_joint_state
Joint positions, torque and motion state. Optional `{"arm": "left"}`; default all arms.
A node with effort telemetry also reports, per arm and joint:
- `load`: the **signed motor-drive duty cycle** in percent. It is an effort proxy,
  not a measured torque.
- `current_ma`: the **signed** motor current in mA.

The sign is the drive direction, so judge effort by the magnitude. A closed
gripper with a large `load` is holding something; a still body joint with a large
`load` is pushing against something. A value is `null` when its read failed (the
positions are still valid) and always `null` in the AISLE simulation. An older
node has no `load` / `current_ma` fields at all.

### vendor.lerobot.so101.enable_torque
Energise an arm (or all arms) and hold the current pose; it never jumps.
`{"arm": "left"}` or `{}` for all.

### vendor.lerobot.so101.move_to_joint_state
Move to joint targets at up to 30 °/s, cosine-eased. Give only the joints you want
to change: `{"arm": "left", "joints": {"shoulder_pan": 20, "wrist_flex": 30}}`.
A list of five or six values in joint order also works. Optional `speed_deg_s`
(slower only). Returns the reached joints. To check a move first, use
`plan_joint_state`; move verbs have no dry-run option.

### vendor.lerobot.so101.move_to_named
Move to a named pose: `{"arm": "left", "name": "rest"}`. Poses: `rest` (folded,
safe to go limp) and `home` (all body joints 0, gripper half open).

### vendor.lerobot.so101.plan_joint_state
The plan `move_to_joint_state` would execute, with the same parameters. Never moves
and never queues a move. Answers at once with `start`, the full `goal`,
`duration_s`, `tcp_z_m` (`start`, `goal`, `lowest` on the path and `lowest_at`
from 0 to 1), `tcp_floor_m` and `blockers`. `blockers` lists `NOT_ENABLED` or
`ESTOPPED` when the plan is fine but the move would be refused for that reason.
A plan that breaks a joint limit or takes the gripper below the floor fails with
the same error as the move. Refused while that arm is moving.

### vendor.lerobot.so101.plan_named
The plan `move_to_named` would execute: `{"arm": "left", "name": "home"}`. Same
answer as `plan_joint_state`.

### vendor.lerobot.so101.gripper.set
`{"arm": "left", "percent": 40}`. A gripper that closes on an object returns `ok`
with `gripper_blocked: true` — that means it is holding something.

### vendor.lerobot.so101.gripper.open
Open fully: `{"arm": "left"}`.

### vendor.lerobot.so101.gripper.close
Close fully: `{"arm": "left"}`. Check `gripper_blocked` to know whether it grasped.

### vendor.lerobot.so101.stop
Cancel the current move and hold the pose. Does not latch. `{}` stops every arm.

### robot.estop
Cancel all motion and hold every arm in place. Latches: motion is refused with
`ESTOPPED` until `vendor.lerobot.so101.clear_estop`.

### vendor.lerobot.so101.clear_estop
Allow motion again after an estop or a watchdog stop. Check the scene first.

### vendor.lerobot.so101.disable_torque
Make an arm limp. Refused with `NOT_AT_REST` unless the arm is near `rest`;
`{"force": true}` overrides only when a person is supporting the arm.

## High-level tools (manifest.json + main)

Served by octos, and over the bridge's `/mcp` when `OCTOS_SKILL_DIR` points here:

- **`get_object_position`** (tier `observe`): the object's `x=..., y=...` (metres, base
  frame) from the calibrated overhead camera, through so101-localization's
  `object_position` and the camera config in `SO101_OBJECT_CAMERA` (format in
  `skills/so101/SKILL.md`). None or several objects is an `ERROR:` answer, and a saved
  frame (`image`) answers `REPLAY of ...`, never a live position.
  - **By name:** with `name` (e.g. `"the black cube"`, `"the plate"`) a vision model
    (Claude Opus 5.5 by default, the config's `vision: {"model", "key_file"}`) gives
    the object's pixel instead of the colour segmentation; the same calibration,
    search areas and camera check apply, and "not found" (or an answer outside the
    search area or on the arm) is an `ERROR:`, never a guess. Phase 2 measured it as
    accurate as the colour baseline on the cube (20/20 within 10 mm), about 1.6 s a
    call. `object_height` sets the plane the pixel is taken at (half of it); for a flat
    plate give about twice its floor's height. The skill's interpreter
    (`SO101_SKILL_PYTHON`) needs the `anthropic` package.
- **`point_at`** (tier `safe_motion`): from rest, above `(x, y)`, down until the tip is 2
  cm above the object's top (`object_height`, default 3 cm, at most 3 cm), hold
  `dwell_s` (default 2 s, at most 10 s), then back to rest with torque off. It uses
  so101-calibration's `point_at.py`: mark_table_points' supervised route (at rest with
  torque off to start, every leg planned by the node, a verified hold watched for drift,
  stop-and-hold on any failure) plus a reach margin, 3 degrees beyond the node's joint
  margin.
  - **Dry run first:** it is a dry run unless `go` is true, and **a `go` is refused
    unless a dry run of exactly this motion passed in the last 10 minutes**:
    - the same robot: the `robot_id` the node advertises (a node that advertises none
      is refused), bridge URL, arm, rest pose, joint ranges, and the node's limits
      (speed cap, joint margin, tracking limit, TCP floor);
    - the same motion: target within 1 mm, object height, dwell, `SO101_Z_TABLE`, and
      the same `SO101_TABLE` file with the same content;
    - and the same plan, re-made just before moving: every leg's joint goals (gripper
      included) and speed, the holds, the return leg (target and speed), hover and dwell
      exactly, and the start within 1 degree per joint (readings jitter at rest). The go
      then runs that very plan: the node's reply to enabling the torque reports the pose
      it holds, which must still be the plan's start (within 1 degree) before the first
      leg is sent, or the guard stops and holds; the return is a joint move at its bound
      speed, planned by the node from the actual pose before it moves; then, with no
      further move, the arm is confirmed at rest and the torque goes off.
  - **Checked before power:** a dry run and a go both check every leg and the return to
    rest (from where it starts, the last leg's goal) against the joint margins and the
    TCP floor, and have the node plan the first leg and the return to rest while the
    torque is still off. The node's plan of the first leg reports the joints it reads:
    they must be the plan's start (within 1 degree). Any refusal, a different start, or
    a blocker other than the torque being off stops it before the arm is powered.
  - **One dry run, one `go`:** a `go` takes the record first, by an atomic rename, so of
    two concurrent `go`s one finds nothing. A refused `go` also uses it up.
  - **The arm is leased for the whole `go`:** before its plan is re-made, a `go`
    leases the arm from the node (`robot.acquire_control`, holder `point_at`, 30 s
    TTL renewed by every command) and releases it when it ends, however it ends.
    Every plan, torque and move command of the `go` carries the lease, so the node
    refuses any other caller's motion commands on that arm until then, and a second
    `go` (even one with its own valid dry run) is refused before it touches the arm.
    Stop and estop still work for everyone; an estop revokes the lease. A `go` on a
    node that grants no lease is refused (upgrade so-arm101-dora-node). A dry run
    takes no lease: it powers nothing, and a node plan blocked by another caller's
    lease refuses it.
  - **One set of checks:** the tool and so101-calibration's `point_at.py` command line
    both go through `point_at.run_tool`, so `point_at.py --go` also needs a matching dry
    run and the node's lease. The library's `point_at` is the dry run only, and the
    motion itself refuses to power the arm outside a lease.
  - **The go keeps its lease and its deadlines:** state reads do not renew the node's
    lease, so from power to torque off it is renewed before any state read once 10 s
    have passed since its last renewal (or an accepted move), and no read or renewal
    waits longer than 10 s: it is never 20 s unrenewed (the ttl is 30 s). Confirming the
    hold has 10 s, and the hold ends `dwell_s` after it starts on the monotonic clock: no
    read starts after either deadline or runs past it. A read the hold's deadline cuts
    short ends the hold there (after at least one check); confirming that runs out stops
    and holds.
  - **The table file is read once:** the content checked and the hash recorded are the
    same bytes.

- **`pick_at`** and **`place_at`** (tier `safe_motion`): pick the object up and put it
  down elsewhere, through so101-calibration's `pick_place.py`. The waypoints come from the
  node package's own pick planner (`so_arm101_node.pick`), so `SO101_NODE_SRC` must point
  at a so-arm101-dora-node checkout unless the package is installed.
  - **`pick_at(x, y)`:** from rest with torque off, the gripper opens wide, the tip comes
    down low in the object (`object_height`, default 3 cm, at most 5 cm: gripped 8 mm
    up, at most at half its height, and never below the node's TCP floor; a short object is
    gripped on the floor, where the arm may settle a few mm lower and the node reports
    below_floor, and one whose top would be under 3 mm above that grip is refused) along an
    approach tilted 60 degrees below the horizontal (straight down is mostly out of reach
    on the table), the gripper closes until the object blocks it, and the arm lifts and
    backs out. It ends **holding the object, powered**. `object_width` (default 3 cm,
    2 to 4.5 cm) is the object across the jaws, which close across the line from the base
    to the object: the close goal moves with it (about 0.81 % per mm, measured on 30, 35
    and 42 mm objects) so the gripper presses only a few percent past the object instead
    of at its overload limit, and the fixed jaw comes down the object's half-diagonal plus
    5 mm from its middle. `place_at` keeps that close goal while carrying, and widens its
    clear check by as much as the object's half-diagonal exceeds the cube's.
  - **`place_at(x, y[, surface_height])`:** from exactly the pose `pick_at` left the arm in
    (checked within 1 degree), on the same robot, within 10 minutes and still holding,
    it carries the object 6 cm up (3 cm above the release for a raised surface), lowers
    it until it rests on the table or on a surface `surface_height` above it (at most
    3 cm, e.g. a plate's floor), opens to 40 % (a fully open moving jaw swings wide
    enough to catch a plate's rim), rises straight up, and goes back to rest with torque
    off. "Put the cube into the plate": `get_object_position(name="the plate")`, then
    `place_at` at that (x, y) with the plate's floor height and `onto="the plate"`.
  - **The place target is checked clear first:** with a camera (`SO101_OBJECT_CAMERA`),
    before the dry run and again before the go, the vision model is shown the frame with a
    circle around the target and asked whether it is table (flat marks such as stickers do
    not count), 4 cm round for room for the jaws, or, with `onto`, inside that object clear
    of its rim, 2.7 cm round (the cube's footprint; an 11 cm plate's floor is about as wide
    as the table circle), apart from the arm and what it holds. Anything
    else (blocked, no usable answer, an unverified camera) refuses before moving and says
    what is in the way. On the real arm a target on the rim of a plate left on the table
    had the cube set down on the rim. `check_clear: false` skips the check; without a
    camera there is nothing to check; either way the answer says so. The circle must be
    wholly in the camera's view and in the search area, with its middle not in an excluded
    area, or it is not clear. A go must repeat its dry run's `check_clear` and `onto`
    (they are bound with the rest). Arguments and the held object are checked before the
    camera frame is taken. The check lives in `pick_place.run_place_tool`, so
    `pick_place.py place_at` on the command line runs it too (`--onto`,
    `--no-check-clear`).
  - **The same guards as `point_at`:**
    - each tool is a dry run unless `go`;
    - a `go` needs a dry run of exactly that motion on the same robot (`robot_id`) from
      the last 10 minutes, and each dry run allows one `go`; the `go` solves the route from
      the dry run's start, so joint readings a tick off do not change its legs, and it is
      refused if the arm has moved more than 1 degree since;
    - each `go` holds the node's lease from its first plan to its last command;
    - every leg is planned by the node before it moves, and the whole route is checked
      against the joint margins and the TCP floor before anything is powered.
  - **The grasp aims low, and is checked before the close:** the node settles each joint
    within 2 degrees, and under gravity that left the tip 8 mm above a mid-height grasp on
    the real arm (the jaws closed above the object). So the tip aims 8 mm above the table
    (at least 3 mm above the node's TCP floor, never above the object's mid-height), and
    before the close the tip measured from the joints the node reports must be around the
    object: within 4 mm across the jaws, 15 mm along the approach, and below 70 % of the
    object's height. Otherwise it stops and holds without closing. Nothing commands past a
    goal to cancel the sag: the node's settle check would call that goal not reached.
  - **The fixed jaw comes down beside the object:** only one jaw moves, and the tip (TCP)
    is at the fixed one. With the tip over the object's middle the fixed jaw came down on
    top of it on the real arm. So the tip goes 26 mm from the middle (the 3 cm object's
    half-diagonal, 21 mm, plus 5 mm), on the side away from where the moving jaw opens, so
    the fixed jaw clears the object however it is turned; the check before the close
    allows 4 mm across the jaws (less than that 5 mm). Fully open, the moving jaw is swung
    about 90 degrees out of the way. Closing, it pushes the object flat against the fixed
    jaw; `place_at` puts the tip back by half the object's width, so the object's middle
    lands on the place asked for.
  - **The jaws open across the object:** the moving jaw opens along the TCP's -y axis (seen
    on the real arm at the pregrasp; the node's planner sets the TCP x axis, so the grasp
    gives it the x that makes -y the opening). The grasp makes that direction level and
    square to the approach, so the jaws straddle the object; at the rest roll they already
    nearly do, so the wrist turns only a few degrees. Both ways round are planned; the one
    with the smaller wrist turn is used.
  - **The gripper is watched, and closes gently:** from the close on (and in `place_at`
    until the release) the node must report `gripper_blocked`. A close on nothing, or an
    object that slips, stops and holds where it is. The close goal is 14 % open, a little
    past where the jaws meet the 3 cm object (18.9 %, pinched by hand): closing toward 0 %
    pushed at the gripper's torque cap and tripped the servo's overload on the real arm.
  - **Between the two:** the arm holds the object, powered, with no lease. Call
    `place_at` next; if it cannot go, stop and put the object down by hand only after
    `disable_torque` with the arm supported.

Environment for `main`:

- `SO101_SKILL_PYTHON`: an interpreter with numpy and OpenCV (the bridge's venv may have
  neither); `main` re-executes itself with it, once. Paths are compared as given, not
  resolved: two virtual environments on one base Python are different interpreters.
- `SO101_NODE_SRC`: a so-arm101-dora-node checkout, for its pick planner (`pick_at`,
  `place_at`), unless `so_arm101_node` is installed.
- `SO101_LOCALIZATION_DIR`, `SO101_CALIBRATION_DIR`: the scripts directories of the
  so101-localization and so101-calibration skills this one uses (default: the sibling
  skills'). A copy of this skill on its own needs them set; without, the tools answer
  `ERROR:` naming the variable.
- `ARM_BRIDGE_URL` (default `http://127.0.0.1:8773`).
- `SO101_OBJECT_CAMERA`: the camera config.
- `SO101_Z_TABLE`: the table height in the base frame, required.
- `SO101_TABLE`: the Part B result, `table_height.json`.

## Error codes

| Code | Meaning | What to do |
| --- | --- | --- |
| `NOT_ENABLED` | Torque is off | Call `enable_torque` first |
| `LIMIT_VIOLATION` | Target outside the calibrated range or inside the 5° margin | Pick a target within `bounds` |
| `TRACKING_ERROR` | A joint lagged its command by > 20° (collision or stall); the arm holds | Look at the scene, clear the obstacle, then retry or go to `rest` |
| `NOT_REACHED` | Joints did not settle on the goal | Read the state, retry or choose another target |
| `CONTROLLER_BUSY` | The arm is still moving, or another caller leases it (the message names the holder and the time left) | Wait for the previous call or the lease, or `stop` |
| `LEASE_EXPIRED` | Your lease lapsed, was released, or was revoked by an estop | Re-check the arm, then `robot.acquire_control` again |
| `LEASE_TOO_SHORT` | The move could outlast your lease's `ttl_s` | Renew with a longer `ttl_s`, or move in shorter steps |
| `ESTOPPED` | An estop or the heartbeat watchdog stopped motion | `clear_estop` once it is safe |
| `NOT_AT_REST` | `disable_torque` away from rest | `move_to_named rest` first |
| `HARDWARE_ERROR` | A servo did not answer or reported a fault | Check power and cabling; do not keep retrying |
| `INVALID_PARAMS` | Bad or missing arguments, or an unknown arm | Fix the arguments |

## Safety

- The bridge sends heartbeats automatically. If it stops while an arm is moving,
  the node estops after 1 s and holds the pose.
- Estop holds the pose rather than dropping the arms (set `ESTOP_ACTION=torque_off`
  in the dataflow to drop torque instead).
- Only one process may own the serial bus. On a Nano the base wheels (ids 13-15)
  share it, so the `feetech-omni-car` plugin must not run at the same time.
- Bring a new arm up with the `so-arm101` CLI first (scan, calibrate, hello);
  see so-arm101-dora-node `docs/bring-up.md`.
