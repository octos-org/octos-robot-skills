---
name: ros2-tb3
description: TurtleBot3 direct motion control and sensors via SPEC-VENDOR-NODE-V1 over local bridge
version: 0.1.0
author: dorarobotics
robot_type: ros2-tb3
required_safety_tier: safe_motion
hardware_requirements: tb3-bridge, turtlebot3-sim-or-robot on the configured ROS_DOMAIN_ID
preflight:
  - label: ROS 2 graph reachable on the configured domain
    command: bash -lc 'source /opt/ros/humble/setup.bash && ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-42} timeout 15 ros2 topic list | grep -q /odom'
    timeout_secs: 20
    critical: true
init:
  - label: start dora bridge dataflow
    command: cd ${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills} && dora up && dora start dataflows/tb3-bridge.yaml
    timeout_secs: 60
    critical: true
ready_check:
  - label: bridge returns FRESH odom (not just healthy)
    command: "bash -lc 'curl -fsS -m 5 -X POST http://127.0.0.1:8771/tools/vendor.robotis.turtlebot3.sensor.get_odom -H \"Content-Type: application/json\" -d \"{\\\"args\\\":{}}\" | python3 -c \"import json,sys; d=json.load(sys.stdin); assert d[\\\"ok\\\"] and d[\\\"data\\\"][\\\"age_ms\\\"] < 1000, d\"'"
    timeout_secs: 10
    retries: 10
    critical: true
shutdown:
  - label: stop dora dataflow
    command: dora stop --grace 5
    timeout_secs: 10
    critical: false
emergency_shutdown:
  - label: estop via bridge
    command: "curl -fsS -X POST http://127.0.0.1:8771/tools/robot.estop -H \"Content-Type: application/json\" -d '{\"args\":{\"reason\":\"emergency\"}}'"
    timeout_secs: 5
    critical: true
---

# TurtleBot3 — direct control

You control a TurtleBot3 through a local HTTP bridge at `http://127.0.0.1:8771`.
All tools are auto-discovered from the robot's capabilities advert; consult
`GET /tools` for the exact verb names. The bridge speaks SPEC-VENDOR-NODE-V1.

## Do not run alongside the nav skill

`ros2-tb3-nav` (port 8772) drives the **same robot** through Nav2. Running both
means two controllers fighting over one robot. Use one skill per session.

## Motion is blind

This node performs **no obstacle checking** — it will drive into a wall if told
to. Read `vendor.robotis.turtlebot3.sensor.get_scan` first if clearance matters.
For obstacle-aware navigation use the `ros2-tb3-nav` skill instead.

## Long-running motions return a task, not a result

`drive_distance`, `rotate_angle`, `back_up`, `spin` and `square_patrol` return
immediately with `{"task_id": "t-N", "state": "running"}`. Poll
`vendor.robotis.turtlebot3.task.get` with that `task_id` for `progress` and the
terminal `state` (`succeeded` / `failed` / `cancelled`).

**Only one task runs at a time.** A second motion verb while one is active
returns `NOT_READY` naming the active task — cancel it first with
`vendor.robotis.turtlebot3.task.cancel`.

`base.stop`, `task.cancel` and `robot.estop` are always accepted and terminate
the active task.

A task that stalls (blocked wheels, paused sim) fails on a timeout rather than
hanging forever.

## Relative motion, not absolute

`drive_distance` and `rotate_angle` are **relative** commands and their sign is
a direction, not a shortest arc: `rotate_angle {"radians": -4.712}` turns
clockwise 270°, it does not turn counter-clockwise 90°. `spin` accumulates past
a full turn, so `{"revolutions": 2}` really is two turns.

## Heartbeat

`HEARTBEAT_TIMEOUT_MS=0` in the sim dataflow disables the deadman, so a long
turn will not abort a demo. On real hardware it is non-zero and the bridge
pulses heartbeats; do not call `robot.heartbeat` yourself.

## Emergency stop

`POST /tools/robot.estop` stops the robot and **latches**: every motion verb
then returns `NOT_READY` until you call `robot.release_control`. Sensor reads
still work while latched. Use it immediately for any safety concern.

## Safety

`required_safety_tier: safe_motion`. Sensor reads are `observe`; `robot.estop`
and `robot.release_control` are `emergency_override` and always permitted.
