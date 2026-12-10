---
name: ros2-tb3-nav
description: TurtleBot3 Nav2 navigation via SPEC-VENDOR-NODE-V1 over local bridge
version: 0.1.0
author: dorarobotics
robot_type: ros2-tb3-nav
required_safety_tier: safe_motion
hardware_requirements: tb3-nav-bridge, nav2_bringup running on the configured ROS_DOMAIN_ID
preflight:
  - label: Nav2 action servers are up
    command: bash -lc 'source /opt/ros/humble/setup.bash && ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-30} timeout 20 ros2 action list | grep -q navigate_to_pose'
    timeout_secs: 25
    critical: true
init:
  - label: start dora bridge dataflow
    command: cd ${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills} && dora up && dora start dataflows/tb3-nav-bridge.yaml
    timeout_secs: 60
    critical: true
ready_check:
  - label: planner returns a path (proves Nav2 is live, moves nothing)
    command: "bash -lc 'curl -fsS -m 20 -X POST http://127.0.0.1:8772/tools/vendor.robotis.turtlebot3.nav.compute_path -H \"Content-Type: application/json\" -d \"{\\\"args\\\":{\\\"x\\\":0.5,\\\"y\\\":0.0,\\\"yaw\\\":0.0}}\" | python3 -c \"import json,sys; d=json.load(sys.stdin); assert d[\\\"ok\\\"] and d[\\\"data\\\"][\\\"length\\\"]>0, d\"'"
    timeout_secs: 25
    retries: 10
    critical: true
shutdown:
  - label: stop dora dataflow
    command: dora stop --grace 5
    timeout_secs: 10
    critical: false
emergency_shutdown:
  - label: estop via bridge
    command: "curl -fsS -X POST http://127.0.0.1:8772/tools/robot.estop -H \"Content-Type: application/json\" -d '{\"args\":{\"reason\":\"emergency\"}}'"
    timeout_secs: 5
    critical: true
---

# TurtleBot3 — Nav2 navigation

You navigate a TurtleBot3 through a local HTTP bridge at
`http://127.0.0.1:8772`. All tools are auto-discovered from the robot's
capabilities advert; consult `GET /tools` for exact verb names. The bridge
speaks SPEC-VENDOR-NODE-V1.

## Do not run alongside the control skill

`ros2-tb3` (port 8771) drives the **same robot** directly over `/cmd_vel`.
Running both means two controllers fighting over one robot. One skill per
session.

## Navigation goals are tasks, not immediate results

`goto_pose`, `goto_named`, `follow_waypoints` and `through_poses` return
immediately with `{"task_id": "<ros goal id>", "state": "running"}`. Poll
`vendor.robotis.turtlebot3.task.get` for `progress`, `distance_remaining` and
the terminal `state`. A nav across the map takes 15–90 s.

**Only one goal at a time.** A second nav verb while one is active returns
`NOT_READY` naming the active task — cancel it first.

If Nav2 *rejects* a goal (unreachable, outside the costmap) the verb returns
`VENDOR_ERROR` immediately and **no task is created**.

## Plan before you commit

`vendor.robotis.turtlebot3.nav.compute_path` is `observe`-tier: it asks the
planner for a path and the robot does **not** move. Use it to check whether a
goal is reachable, and how far, before issuing a real nav. It works while the
estop latch is engaged.

## Cancellation is precise

`nav.cancel` and `task.cancel` cancel the specific Nav2 goal — the robot stops
where it is. There is no approximation and no overshoot beyond Nav2's own
controller ramp-down.

## Partial success on waypoints

`follow_waypoints` reports `missed_waypoints` in its result. A non-empty list
with `state: succeeded` means the run completed but skipped those points — the
action succeeded, so this is not a failure.

## Emergency stop, and its limit

`POST /tools/robot.estop` cancels every Nav2 goal and **latches**: nav verbs
then return `NOT_READY` until `robot.release_control`.

It cancels goals; it cannot force the wheels to stop — Nav2's controller ramps
down. For an immediate hard stop, the `ros2-tb3` control skill writes a zero
velocity directly.

## Safety

`required_safety_tier: safe_motion`. `compute_path`, `get_pose`, `get_costmap`,
`list_named`, `get_status` and `task.get` are `observe`. `nav.cancel`,
`task.cancel`, `robot.estop` and `robot.release_control` are
`emergency_override` and always permitted. Note `localization.set_pose` is
`safe_motion`, not `observe` — relocalising changes where the robot thinks it
is, and therefore where it drives.
