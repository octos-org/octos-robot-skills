# Connecting external MCP clients to octos-spec-bridge

Once a bridge is up (installed via `octos skills install <name>` — see
`skills/<name>/SKILL.md`), any MCP-aware host can drive the same robot octos
does. Bridge exposes an MCP streamable-HTTP endpoint at `/mcp`.

## Bridge HTTP port per skill

| Skill          | Port | Dataflow                         |
|----------------|------|----------------------------------|
| `unitree-g1`   | 8766 | `dataflows/g1-bridge.yaml`       |
| `so101` / `ur5e` / `rebot` | 8768 | `dataflows/<robot>-mujoco-bridge.yaml` |
| `nav-base`     | 8769 | `dataflows/nav-base-bridge.yaml` |
| `ros2-tb3`     | 8771 | `dataflows/tb3-bridge.yaml`      |
| `ros2-tb3-nav` | 8772 | `dataflows/tb3-nav-bridge.yaml`  |
| `so-arm101`    | 8773 | `dataflows/so-arm101-bridge.yaml`|

The MuJoCo arm demos (`so101`, `ur5e`, `rebot`) share port 8768 by design — they
aren't meant to run side-by-side on the same host. If you need to co-locate, edit
`HTTP_PORT` in one of the dataflow YAMLs and change the client URL below to match.

## Claude Desktop

Edit `~/Library/Application Support/Claude/claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "so-arm101": { "url": "http://127.0.0.1:8773/mcp" }
  }
}
```

Restart Claude Desktop. The robot's verbs appear in Claude's tool list; the
skill's operator guide is discoverable as `/so-arm101-controls` (an MCP prompt
served by the bridge).

## Cursor

Edit `~/.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "so-arm101": { "url": "http://127.0.0.1:8773/mcp" }
  }
}
```

## VS Code + Copilot

Edit `.vscode/mcp.json` in your workspace:

```json
{
  "servers": {
    "so-arm101": { "type": "http", "url": "http://127.0.0.1:8773/mcp" }
  }
}
```

## kaiwu_agent (x-humanoid)

In your kaiwu agent YAML:

```yaml
mcp_cfg:
  so_arm101:
    url: http://127.0.0.1:8773/mcp
    transport: streamable_http
    sse_read_timeout: 1800
```

## Safety-tier ceiling

The bridge's `MAX_ALLOWED_TIER` env var (set in the dataflow YAML per skill;
defaults to `safe_motion`) caps which verbs any client can call. Above-ceiling
verbs are omitted from `tools/list` entirely — the LLM never sees them.

- `observe` — read-only telemetry
- `safe_motion` — locomotion, posture (**default**)
- `full_actuation` — tricks, backflips, wear-flagged actions
- `emergency_override` — bypasses the ceiling regardless (used for `robot.estop`)

Change it in the dataflow YAML `env:` block (`MAX_ALLOWED_TIER: full_actuation`)
and restart the bridge.

## Skill tools (manifest.json + main)

If the bridge's skill directory (`OCTOS_SKILL_DIR`) also has a `manifest.json` and
an executable `main`, its high-level tools (e.g. `get_object_position`, later
`pick_at`) are served over `/mcp` too, next to the robot's verbs. Each call runs
`main <tool>` with the arguments as JSON on stdin, exactly as octos runs app-skill
tools, and expects one JSON object `{"output": ..., "success": ...}` on stdout:
`success: false` becomes a `ToolError` carrying `output`.

- **Result:** a call succeeds only if `main` exits with status 0 and its last stdout
  line is a JSON object with `output` and a JSON boolean `success` (`"false"`, a
  string, is no result). A result followed by a non-zero exit is a `ToolError`.
- **Manifest:** checked whole before any tool is registered: a JSON object, `tools`
  a list of objects with distinct non-empty `name`s, string `description`, object
  `input_schema`, a known `safety_tier` (a string), and `timeout_secs` in (0, 3600].
  The skill's default tier (`required_safety_tier` in SKILL.md) must be a known tier
  too. A bad manifest or tier is logged and serves no skill tools; any other failure
  while registering them rolls back the ones registered so far. Either way the bridge
  and its robot verbs start as usual.
- **Paths:** `OCTOS_SKILL_DIR` may be relative and may pass through symlinks and `..`;
  it is resolved once, before any file in it is read, so SKILL.md (with its default
  tier), manifest.json and `main` always come from the same directory. A path that
  cannot be resolved (e.g. a symlink loop) is logged, and the bridge serves the
  robot's verbs only.

- **Tiers:** a tool's `safety_tier` in the manifest, else the skill's
  `required_safety_tier` (SKILL.md frontmatter), else `full_actuation` (fail
  closed). The same `MAX_ALLOWED_TIER` ceiling applies, so a tool above it is not
  listed. Motion inside `main` goes through this bridge's own verbs and their
  checks.
- **Name clashes:** a robot verb wins a name clash with a skill tool (logged).
- **Timeout and cancellation:** `main` runs in its own process group, so a stop reaches
  everything it started. It gets `timeout_secs` from the manifest (default 120 s).
  After that, or as soon as the client cancels the call, the whole group receives
  SIGINT once, so a guarded motion can stop and hold, and whatever is left of it,
  `main` or a process it started, SIGKILL 5 s later. Meanwhile the skill's output is
  read and dropped, so a skill writing a lot as it stops cannot block, and every wait
  is bounded: a process that left the group and still holds the pipes cannot hang the
  stop. The pipes are closed when the stop ends, whichever way. A call cancelled while
  `main` is still being started stops it as soon as it has started. A timeout fails with "no answer within ... s". The stop runs as its own
  task: an MCP `notifications/cancelled` ends the request at once (anyio cancels every
  later wait in it), and the stop still runs to SIGKILL in the background. When the
  bridge shuts down it waits for every such stop; if the event loop cancels a stop
  before its grace period is over, it kills the skill at once.
- **Concurrency:** `main` runs as an awaited subprocess, so it can call back into
  the same bridge over HTTP without blocking it.
- **Environment:** `main` inherits the bridge's environment (e.g. a skill's
  `OBJECT_SOURCE` / `SO101_OBJECT_CAMERA`). Set those where the bridge starts.

## Structured errors

MCP tool calls that fail surface via FastMCP's `ToolError`; the error message
carries the SPEC v1.1 error code (e.g. `MODE_TRANSITION_INVALID`,
`TIER_NOT_ALLOWED`, `BRIDGE_TIMEOUT`, `VERB_UNKNOWN`). Programmatic clients can
key off the leading code before the colon (e.g. `TIER_NOT_ALLOWED: tool tier
full_actuation exceeds MAX_ALLOWED_TIER=safe_motion`) instead of parsing the
whole message.

## Disabling the MCP facade

Set `OCTOS_MCP_ENABLED=0` in the dataflow YAML's bridge env block. The bridge
still serves `POST /tools/<name>` for octos — only `/mcp` disappears. Use this
if you want to lock the robot down to octos-only access on a shared host.

## Connecting to `dorobot-org/arp-sdk` (`robot-exec/2`) MCP hosts

The newer `hunter-se`, `tracer-mini`, and `rebot-b601-rs` skills target the
unified **`dorobot-org/arp-sdk`** MCP host (`mcp-adapter serve --config host.json`)
rather than the legacy SPEC v1 `octos-spec-bridge`. It serves the frozen
**`robot-exec/2`** tool surface (`robot_v2_discover`, `robot_v2_describe`,
`robot_v2_read_state`, `robot_v2_open_session`, `robot_v2_claim`,
`robot_v2_submit_motion`, `robot_v2_get_task`, `robot_v2_stop`, `robot_v2_binding`)
over loopback Streamable HTTP with Bearer authentication:

```json
{
  "mcpServers": {
    "arp-robot-gateway": {
      "url": "http://127.0.0.1:8765/mcp/",
      "headers": {
        "Authorization": "Bearer ${ARP_MCP_TOKEN}"
      }
    }
  }
}
```

Use `scripts/arp-mcp-ctl.py` for preflight, health checks, and emergency stop:

```bash
export ARP_MCP_URL=http://127.0.0.1:8765/mcp/
export ARP_MCP_TOKEN=<operator-token>
python3 scripts/arp-mcp-ctl.py health
python3 scripts/arp-mcp-ctl.py discover --robot hunter-se
python3 scripts/arp-mcp-ctl.py stop --robot hunter-se
```
