---
name: rebot-b601-rs
description: reBot B601-RS 6-DOF RobStride arm via dorobot-org/arp-sdk (robot-exec/2 MCP over dora-moveit + rebot-b601-dora-node)
version: 0.1.0
author: dorarobotics
robot_type: rebot-b601-rs
required_safety_tier: safe_motion
hardware_requirements: reBot B601-RS arm (RobStride CAN), dora-rs/dora-moveit (arm-exec/2), dorobot-org/rebot-b601-dora-node, dorobot-org/arp-sdk mcp-adapter host
preflight:
  - label: bearer token env var is set
    command: bash -c 'test -n "${ARP_MCP_TOKEN:-}"'
    timeout_secs: 3
    critical: true
  - label: rebot-b601-rs robot_id discovered on arp-sdk MCP host
    command: bash -c 'python3 "${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}/scripts/arp-mcp-ctl.py" --url "${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}" --token-env "${ARP_MCP_TOKEN_ENV:-ARP_MCP_TOKEN}" discover --robot "${ARP_B601_ROBOT_ID:-rebot-b601-rs}"'
    timeout_secs: 5
    critical: true
init:
  - label: verify arp-sdk MCP host is running (operator-managed host)
    command: bash -c 'python3 "${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}/scripts/arp-mcp-ctl.py" --url "${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}" --token-env "${ARP_MCP_TOKEN_ENV:-ARP_MCP_TOKEN}" health'
    timeout_secs: 10
    critical: true
ready_check:
  - label: arp-sdk MCP host serves robot_v2_* tools
    command: bash -c 'python3 "${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}/scripts/arp-mcp-ctl.py" --url "${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}" --token-env "${ARP_MCP_TOKEN_ENV:-ARP_MCP_TOKEN}" health'
    timeout_secs: 5
    retries: 5
    critical: true
shutdown:
  - label: issue robot-wide stop on rebot-b601-rs
    command: bash -c 'python3 "${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}/scripts/arp-mcp-ctl.py" --url "${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}" --token-env "${ARP_MCP_TOKEN_ENV:-ARP_MCP_TOKEN}" stop --robot "${ARP_B601_ROBOT_ID:-rebot-b601-rs}"'
    timeout_secs: 5
    critical: false
emergency_shutdown:
  - label: emergency robot-wide stop via arp-sdk gateway
    command: bash -c 'python3 "${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}/scripts/arp-mcp-ctl.py" --url "${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}" --token-env "${ARP_MCP_TOKEN_ENV:-ARP_MCP_TOKEN}" stop --robot "${ARP_B601_ROBOT_ID:-rebot-b601-rs}"'
    timeout_secs: 5
    critical: true
---

# reBot B601-RS (`robot-exec/2` + `arm-exec/2` via `dorobot-org/arp-sdk`)

You control a physical reBot B601-RS 6-DOF RobStride CAN manipulator through the
`dorobot-org/arp-sdk` MCP adapter (`mcp-adapter serve --config host.json`), which
exposes the frozen **`robot-exec/2`** tool surface (`robot_v2_*`) backed by
`dora-rs/dora-moveit` (`arm-exec/2.0`) and `dorobot-org/rebot-b601-dora-node`.

Default endpoint: `${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}` with
`Authorization: Bearer ${ARP_MCP_TOKEN}`.

## Call order (`robot-exec/2` arm workflow)

1. `robot_v2_discover` (`{"params": {}}`) — confirm `robot_id` (default `rebot-b601-rs`) and `robot-exec/2`.
2. `robot_v2_describe` (`{"robot_id": "rebot-b601-rs", "params": {}}`) — read `definition_version`, joint names/limits, and named poses.
3. `robot_v2_binding` (`{"robot_id": "rebot-b601-rs", "params": {"resource": "arm"}}`) — inspect `backend_instance`, `boot_id`, `latched`, `control_epoch`, and `latch_reason`.
4. `robot_v2_read_state` (`{"robot_id": "rebot-b601-rs", "params": {}}`) — verify fresh stamped joint feedback (`null` until stamped samples arrive).
5. `robot_v2_open_session` → `robot_v2_claim` (`resources: ["arm"]`, or `["arm", "gripper"]` in canonical order `base < arm < gripper`).
6. **Plan before moving:** call `robot_v2_submit_motion` with `plan_only: true` first to verify IK, limits, and trajectory without energizing motion.
7. Execute bounded motion via `robot_v2_submit_motion` (`arm_named`, `arm_joints`, `arm_pose`, `arm_relative`, or `gripper`), then poll `robot_v2_get_task` until terminal and settled.
8. `robot_v2_release_session` when finished.

## Safety rules

- **Rearm policy:** stop domains start latched (`latched: true`). Only call `robot_v2_rearm` (when explicitly exposed by the operator host) using `expected_epoch` from `robot_v2_binding` after verifying the workspace is clear.
- **Stop immediately on any concern:** `robot_v2_stop` with `{"robot_id": "rebot-b601-rs", "params": {"scope": {"robot": true}, "stop_request_id": "<namespace_id>:<opaque_id>"}}`.
- **Never ignore `BACKEND_ABORTED` or `STOP_PENDING`:** inspect `robot_v2_get_task` and `robot_v2_binding` (`latch_reason`) before retrying.
- **Software stop is not a hardware E-stop** and never releases a physical E-stop.
