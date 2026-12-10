# octos-robot-skills

Drop-in robot skills, MCP control CLI (`scripts/arp-mcp-ctl.py`), and SPEC-V1 bridge (`bridge/octos_spec_bridge/`) letting [octos](https://github.com/octos-org/octos) and MCP clients drive robots over [dora-rs](https://github.com/dora-rs/dora) and [ARP SDK](https://github.com/dorobot-org/arp-sdk).

## What's in here

- **`skills/<robot>/SKILL.md`** — per-robot skills (lifecycle, safety tier, workspace, and MCP/HTTP tool usage).
- **`scripts/arp-mcp-ctl.py`** — zero-dependency Python stdlib CLI for `robot-exec/2` MCP hosts served by `dorobot-org/arp-sdk` (`mcp-adapter serve`).
- **`bridge/octos_spec_bridge/`** — SPEC-aware dora node + FastAPI HTTP / MCP bridge for SPEC-V1 vendor adapters.
- **`dataflows/<robot>-bridge.yaml`** — Dora dataflows wiring the bridge to robot adapters.
- **`examples/`, `docs/`** — simulation demos and bring-up guides (`DEPLOYMENT.md`, `RUNNING_SO101.md`, `ADDING_HARDWARE.md`, `DORA_1.0.md`, `manual_skill.md`, `manual_nav_viz.md`, `mcp-clients.md`).

## Supported Robots

| Skill | Robot | Runtime / Adapter | Port | Status |
|---|---|---|---|---|
| `hunter-se` | AgileX Hunter SE Ackermann base | [hunter-se-dora-node](https://github.com/dorobot-org/hunter-se-dora-node) + [dora-nav](https://github.com/dora-rs/dora-nav) via [arp-sdk](https://github.com/dorobot-org/arp-sdk) (`robot-exec/2`) | 8765 (MCP) | Verified |
| `tracer-mini` | AgileX Tracer Mini differential base | [tracer-mini-dora-node](https://github.com/dorobot-org/tracer-mini-dora-node) + [dora-nav](https://github.com/dora-rs/dora-nav) via [arp-sdk](https://github.com/dorobot-org/arp-sdk) (`robot-exec/2`) | 8765 (MCP) | Verified |
| `rebot-b601-rs` | reBot B601-RS 6-DOF arm | [rebot-b601-dora-node](https://github.com/dorobot-org/rebot-b601-dora-node) + [dora-moveit](https://github.com/dora-rs/dora-moveit) via [arp-sdk](https://github.com/dorobot-org/arp-sdk) (`robot-exec/2`) | 8765 (MCP) | Verified |
| `so101` / `so-arm101` | SO-101 / SO-ARM101 arm + gripper | `dora-moveit` / `so-arm101-dora-node` | 8768 / 8773 | Sim & hardware |
| `rebot` | reBot B601-DM arm | `dora-moveit` | 8768 | MuJoCo sim |
| `ur5e` | UR5e arm + Robotiq 2F-85 | `dora-moveit` | 8768 | MuJoCo sim |
| `ros2-tb3` / `ros2-tb3-nav` | TurtleBot3 (velocity / Nav2) | ROS 2 Humble | 8771 / 8772 | ROS 2 Humble |
| `nav-base` | Generic `dora-nav` mobile base | `nav-base-dora-node` | 8769 | Sim |
| `unitree-g1` | Unitree G1 humanoid | `unitree-g1-dora-node` | 8766 | Robot or sim |

### Install Root

Each `SKILL.md` lifecycle step runs from `${OCTOS_ROBOT_SKILLS_ROOT:-/opt/octos-robot-skills}`. Check the repo out at `/opt/octos-robot-skills`, or export `OCTOS_ROBOT_SKILLS_ROOT` to your checkout before starting octos.

## Install

```bash
git clone https://github.com/octos-org/octos-robot-skills.git
cd octos-robot-skills/bridge
python3 -m venv .venv && source .venv/bin/activate   # Python 3.10+

# On Python 3.11+, install matching dora 1.0.1 pair from PyPI:
pip install "dora-rs==1.0.1" "dora-rs-cli==1.0.1"
# On Python 3.10 (e.g. ROS 2 Humble), use arp-sdk's tools/install-dora.sh.

pip install -e ".[runtime,dev]"
```

For `robot-exec/2` MCP robots (`hunter-se`, `tracer-mini`, `rebot-b601-rs`), `scripts/arp-mcp-ctl.py` uses only the Python standard library and talks directly to `arp-sdk`'s `mcp-adapter serve` endpoint (`http://127.0.0.1:8765/mcp/`).

## Testing

```bash
cd bridge && ruff check octos_spec_bridge tests && mypy octos_spec_bridge && pytest -v
cd .. && pytest -v tests
```

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
