---
name: hunter-se
description: AgileX Hunter SE Ackermann mobile base via dorobot-org/arp-sdk (robot-exec/2 MCP over dora-nav + hunter-se-dora-node)
version: 0.1.0
author: dorarobotics
robot_type: hunter-se
required_safety_tier: safe_motion
hardware_requirements: AgileX Hunter SE (CAN V2), RoboSense Helios-16P, WitMotion IMU, dora-rs/dora-nav, dorobot-org/hunter-se-dora-node, dorobot-org/arp-sdk mcp-adapter host
preflight:
  - label: bearer token env var is set
    command: bash -c 'test -n "${ARP_MCP_TOKEN:-}"'
    timeout_secs: 3
    critical: true
  - label: hunter-se robot_id discovered on arp-sdk MCP host
    command: bash -c 'python3 "${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}/scripts/arp-mcp-ctl.py" --url "${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}" --token-env "${ARP_MCP_TOKEN_ENV:-ARP_MCP_TOKEN}" discover --robot "${ARP_HUNTER_ROBOT_ID:-hunter-se}"'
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
  - label: issue robot-wide stop on hunter-se
    command: bash -c 'python3 "${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}/scripts/arp-mcp-ctl.py" --url "${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}" --token-env "${ARP_MCP_TOKEN_ENV:-ARP_MCP_TOKEN}" stop --robot "${ARP_HUNTER_ROBOT_ID:-hunter-se}"'
    timeout_secs: 5
    critical: false
emergency_shutdown:
  - label: emergency robot-wide stop via arp-sdk gateway
    command: bash -c 'python3 "${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}/scripts/arp-mcp-ctl.py" --url "${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}" --token-env "${ARP_MCP_TOKEN_ENV:-ARP_MCP_TOKEN}" stop --robot "${ARP_HUNTER_ROBOT_ID:-hunter-se}"'
    timeout_secs: 5
    critical: true
---

# AgileX Hunter SE (`robot-exec/2` via `dorobot-org/arp-sdk`)

You control an AgileX Hunter SE front-wheel Ackermann mobile base through the
`dorobot-org/arp-sdk` MCP adapter (`mcp-adapter serve --config host.json`), which
exposes the frozen **`robot-exec/2`** tool surface (`robot_v2_*`) backed by
`dora-rs/dora-nav` and `dorobot-org/hunter-se-dora-node` (`nav-exec/2`).

Default endpoint: `${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}` with
`Authorization: Bearer ${ARP_MCP_TOKEN}`.

## Call order (`robot-exec/2`)

1. `robot_v2_discover` (`{"params": {}}`) — confirm `robot_id` (default `hunter-se`) and `robot-exec/2`.
2. `robot_v2_describe` (`{"robot_id": "hunter-se", "params": {}}`) — read `definition_version`, component `base`, and speed/frame limits.
3. `robot_v2_read_state` (`{"robot_id": "hunter-se", "params": {}}`) — check current pose and base readiness before moving.
4. `robot_v2_open_session` (`{"robot_id": "hunter-se", "params": {}}`) — returns `session_id`, `control_epoch`, `namespace_id`, `heartbeat_interval_ns`.
5. `robot_v2_claim` (`{"robot_id": "hunter-se", "params": {"session_id": "<sid>", "resources": ["base"]}}`) — acquire exclusive motion authority on `base`.
6. Renew `robot_v2_heartbeat` before `heartbeat_interval_ns` if the host has `keepalive_idle_s: null` (when the keeper is enabled, `robot_v2_heartbeat` is omitted because the adapter owns it).
7. `robot_v2_submit_motion` (`resource: "base"`, `motion: {"kind": "move_to", ...}`) — submit a navigation goal; poll `robot_v2_get_task` until terminal (`succeeded`, `cancelled`, `failed`, `aborted`).
8. `robot_v2_release_session` when finished.

## Kinematics & safety rules

- **Ackermann minimum turning radius is ~2.04 m** (wheelbase 0.55 m, track 0.52 m). The Hunter SE **cannot spin in place**; tight headings require room for cusp/U-turn replans.
- **Stop is software-gated, not a hardware E-stop.** Call `robot_v2_stop` with `{"robot_id": "hunter-se", "params": {"scope": {"robot": true}, "stop_request_id": "<namespace_id>:<opaque_id>"}}` immediately on any concern.
- **Never bypass stop latching.** Stop domains start latched after startup or stop; rearming (`robot_v2_rearm`, only when the operator host sets `allow_rearm: true`) requires gateway stop proof and never clears a physical E-stop or RC takeover.
- **Dry-run checks:** `open_session`, `claim`, and `submit_motion` accept `dry_run: true` to validate request schemas without sending motion. `stop`, `release_session`, `request_cancel`, and `heartbeat` reject `dry_run`.
