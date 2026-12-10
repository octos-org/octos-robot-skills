---
name: tracer-mini
description: AgileX Tracer Mini differential mobile base via dorobot-org/arp-sdk (robot-exec/2 MCP over dora-nav + tracer-mini-dora-node)
version: 0.1.0
author: dorarobotics
robot_type: tracer-mini
required_safety_tier: safe_motion
hardware_requirements: AgileX Tracer Mini (USB-CAN V2), Livox Mid-360 (or RPLIDAR A2M8 2D), dora-rs/dora-nav, dorobot-org/tracer-mini-dora-node, dorobot-org/arp-sdk mcp-adapter host
preflight:
  - label: bearer token env var is set
    command: bash -c 'test -n "${ARP_MCP_TOKEN:-}"'
    timeout_secs: 3
    critical: true
  - label: tracer-mini robot_id discovered on arp-sdk MCP host
    command: bash -c 'python3 "${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}/scripts/arp-mcp-ctl.py" --url "${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}" --token-env "${ARP_MCP_TOKEN_ENV:-ARP_MCP_TOKEN}" discover --robot "${ARP_TRACER_ROBOT_ID:-tracer-mini}"'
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
  - label: issue robot-wide stop on tracer-mini
    command: bash -c 'python3 "${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}/scripts/arp-mcp-ctl.py" --url "${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}" --token-env "${ARP_MCP_TOKEN_ENV:-ARP_MCP_TOKEN}" stop --robot "${ARP_TRACER_ROBOT_ID:-tracer-mini}"'
    timeout_secs: 5
    critical: false
emergency_shutdown:
  - label: emergency robot-wide stop via arp-sdk gateway
    command: bash -c 'python3 "${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}/scripts/arp-mcp-ctl.py" --url "${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}" --token-env "${ARP_MCP_TOKEN_ENV:-ARP_MCP_TOKEN}" stop --robot "${ARP_TRACER_ROBOT_ID:-tracer-mini}"'
    timeout_secs: 5
    critical: true
---

# AgileX Tracer Mini (`robot-exec/2` via `dorobot-org/arp-sdk`)

You control an AgileX Tracer Mini differential-drive mobile base through the
`dorobot-org/arp-sdk` MCP adapter (`mcp-adapter serve --config host.json`), which
exposes the frozen **`robot-exec/2`** tool surface (`robot_v2_*`) backed by
`dora-rs/dora-nav` and `dorobot-org/tracer-mini-dora-node` (`nav-exec/2`).

Default endpoint: `${ARP_MCP_URL:-http://127.0.0.1:8765/mcp/}` with
`Authorization: Bearer ${ARP_MCP_TOKEN}`.

## Call order (`robot-exec/2`)

1. `robot_v2_discover` (`{"params": {}}`) — confirm `robot_id` (default `tracer-mini`) and `robot-exec/2`.
2. `robot_v2_describe` (`{"robot_id": "tracer-mini", "params": {}}`) — read `definition_version`, component `base`, and speed/frame limits.
3. `robot_v2_read_state` (`{"robot_id": "tracer-mini", "params": {}}`) — confirm localization and current pose before moving.
4. `robot_v2_open_session` (`{"robot_id": "tracer-mini", "params": {}}`) — obtain `session_id`, `control_epoch`, `namespace_id`.
5. `robot_v2_claim` (`{"robot_id": "tracer-mini", "params": {"session_id": "<sid>", "resources": ["base"]}}`) — acquire motion authority on `base`.
6. Renew `robot_v2_heartbeat` on schedule if the host has `keepalive_idle_s: null`.
7. `robot_v2_submit_motion` (`resource: "base"`, `motion: {"kind": "move_to", ...}`) — dispatch navigation goal and poll `robot_v2_get_task`.
8. `robot_v2_release_session` when done.

## Kinematics & safety rules

- **Differential drive, forward-only linear cap:** Tracer Mini can rotate in place (`|w| <= max_w`), and linear velocity is capped to forward motion (`v in [0, max_v]`).
- **Stop immediately on any concern:** `robot_v2_stop` with `{"robot_id": "tracer-mini", "params": {"scope": {"robot": true}, "stop_request_id": "<namespace_id>:<opaque_id>"}}`.
- **Software stop vs hardware E-stop:** `robot_v2_stop` commands a fenced gateway stop; it never substitutes for or clears a hardware E-stop or RC takeover (`control_mode == 3`).
- **Dry-run checks:** `open_session`, `claim`, and `submit_motion` support `dry_run: true` for schema validation before motion.
