# Deployment guide — octos + SO-101/reBot on a fresh Linux box

> **Runtime version note.** This document is the validated record of a run on
> **dora 0.2.1**, and its dora pins are left as-run. The repo now targets
> **dora 1.0.1** — `pip install "dora-rs==1.0.1" "dora-rs-cli==1.0.1"`, Python
> 3.11+, no cargo build. For a fresh setup use 1.0.1 and see [`DORA_1.0.md`](DORA_1.0.md)
> instead of the version pins below; everything else here still applies.


This is the **validated install sequence** for standing up the octos robot demo on a
fresh machine, plus the **environment gotchas** found while validating it on a clean
Ubuntu 22.04 host. The full pipeline (octos build → robot stack → dora dataflow →
pick-and-place) has been **validated end-to-end**, including on a box already running
an unrelated dora daemon (another robot dataflow) via the isolated-daemon runner (§4).

Reference box used for validation: **Ubuntu 22.04.5, glibc 2.35, x86_64**, no GPU
display (headless MuJoCo via EGL), Anthropic API key for octos.

---

## 0. Layout

```
~/octos-deploy/
├── octos                 # octos-org/octos (built from source -> octos binary)
├── dora-moveit2          # dora-rs/dora-moveit     (sim + MoveGroup framework)
├── moveit-arm-dora-node  # dorarobotics/moveit-octos-dora-node (arm SPEC vendor node + skill_pack)
├── octos-robot-skills    # octos-org/octos-robot-skills (bridge + dataflows + skills)
└── venv                  # python venv (mujoco + the repos + dora python)
```
All four repos are **public** — clone without auth.

---

## 1. octos (the Agentic OS)

> **Gotcha — glibc.** The prebuilt octos release (`octos-org/octos` v1.1.0) is linked
> against **glibc 2.38/2.39**. On **Ubuntu 22.04 (glibc 2.35)** it fails with
> `version 'GLIBC_2.38' not found`. Either use **Ubuntu 24.04+**, or **build from
> source** (below). Rust toolchain required (`cargo`); all C build deps were already
> present on the test box (gcc, pkg-config, cmake, libssl-dev, protoc).

```bash
mkdir -p ~/octos-deploy && cd ~/octos-deploy
git clone https://github.com/octos-org/octos-robot-skills.git
```

Build `octos` from source (v2.0.2 tag) on Ubuntu 22.04 / x86_64:

```bash
git clone https://github.com/octos-org/octos.git && cd octos
git checkout v2.0.2
cargo install --path crates/octos-cli --root ~/.octos --force \
    --features "api,telegram,discord,whatsapp,feishu,twilio,wecom,wecom-bot,audio_mp3"
~/.octos/bin/octos --version        # -> octos 2.0.2 ...
```

Provider key (octos chat): export `ANTHROPIC_API_KEY` (the test box has it in
`~/.bashrc`); octos can also use a local Ollama instance.

---

## 2. The robot stack (dora + mujoco + repos)

```bash
cd ~/octos-deploy
git clone https://github.com/dora-rs/dora-moveit.git dora-moveit2
git clone https://github.com/dorarobotics/moveit-octos-dora-node.git moveit-arm-dora-node
git clone https://github.com/octos-org/octos-robot-skills.git
git -C dora-moveit2 checkout master
git -C moveit-arm-dora-node checkout main
git -C octos-robot-skills checkout main

python3 -m venv venv && . venv/bin/activate     # clean venv; do NOT use ~/.local's dora
pip install --upgrade pip
# Pin the dora python runtime + CLI to 1.0.1 FIRST (must match).
# On Python 3.11+, install directly from PyPI:
pip install "dora-rs==1.0.1" "dora-rs-cli==1.0.1"
# On Python 3.10 (e.g. ROS 2 Humble), use arp-sdk's tools/install-dora.sh or point
# DORA_WHEELS at locally built cp310 wheels.
pip install pyarrow mujoco numpy
pip install --no-deps \
    -e dora-moveit2/dora_moveit -e dora-moveit2/dora-mujoco \
    -e dora-moveit2/examples/move_group_demo \
    -e moveit-arm-dora-node -e octos-robot-skills/bridge
python -c "import dora,pyarrow,mujoco,dora_moveit,dora_mujoco; print('venv ok, dora', dora.__version__)"
```

### Dora runtime — the working recipe

The reference dataflow (`dataflows/so101-mujoco-bridge.yaml`) uses dora's **flat node
format** (`path:`/`args:`/`inputs:`) and `dora start --attach`. Both the **CLI** and the
**python `dora-rs`** must be **1.0.1**. Three concrete requirements:

1. **CLI 1.0.1.** Installed by the `dora_rs_cli-1.0.1-*.whl` in §2, which puts `dora`
   on the venv's `PATH`. `dora --version` → `dora-cli 1.0.1`. (`--attach` is standard
   in 1.0.x — the old 0.2.1 "needs a patched CLI" caveat no longer applies.)
2. **python `dora-rs==1.0.1`** in the venv, from the locally built cp310 wheel
   (installed in §2). The CLI and python message formats must match, or nodes die with
   `message format vX is not compatible with expected message format vY`.
3. The launchers handle the **three environment fixes** automatically; if you ever run
   the dataflow by hand, replicate them:
   - **`venv-python` must be a wrapper *script*, not a symlink.** dora resolves symlinks
     before `exec`, so a symlink to `venv/bin/python` lands on the resolved base
     interpreter (`/usr/bin/python3`), Python loses venv detection, and nodes import a
     **system/user dora** (this Orin has a stale 0.2.6 installed system-wide) instead of
     the venv's 1.0.1 → the message-format mismatch above.
     Use `#!/bin/bash\nexec "<venv>/bin/python" "$@"`.
   - **`ZENOH_CONFIG`** disabling zenoh multicast+gossip scouting, pinned to loopback.
     dora uses zenoh only for cross-*machine* routing (node↔daemon is TCP), so a
     single-box dataflow needs no discovery. On a multi-interface box (tailscale/docker)
     zenoh otherwise scouts the whole network and panics
     (`PoisonError` in `trajectory_executor`/`gripper_merge`).
   - **`PYTHONPATH=…/examples/move_group_demo`** so the move_group nodes can
     `import move_group_demo.config.<robot>` (that package isn't pip-installed by name).

Headless MuJoCo on a server: set `MUJOCO_HEADLESS=1` and `MUJOCO_GL=egl` on the
`mujoco_sim` node (EGL libs `libEGL.so.1`/`libGL.so.1` must be present).

---

## 3. The octos skill

The skill package (`octos-robot-skills/skills/so101/` — `SKILL.md` + `manifest.json` +
`main`) is sideloaded into octos:

```bash
cp -r ~/octos-deploy/octos-robot-skills/skills/so101 ~/.octos/skills/so101
octos skills list        # -> so101 with its 4 tools
```

`octos serve` must run with the skill's env so `main` can do IK + reach the bridge
(point the skill interpreter at the venv python, which has mujoco):

```
SKILL_PACK=~/octos-deploy/moveit-arm-dora-node/skill_pack
MODEL_NAME=~/octos-deploy/dora-moveit2/examples/move_group_demo/models/so101_pickplace.xml
ROBOT_MANIFEST=$SKILL_PACK/manifests/so101.json
ARM_BRIDGE_URL=http://127.0.0.1:8768   BALL_URL=http://127.0.0.1:8779/ball
```

> **Note — per-tool process:** octos spawns `main <tool>` per call, so the grasp state
> between `pick_at` and `place_at` is persisted to `/tmp/octos_grasp_<skill>.json`
> (handled in `main`). Verified end-to-end: all 4 tools return valid JSON,
> places 0.5 cm from target.

---

## 4. Run

### 4a. Run the demo directly — pick the launcher for your box

Both launchers apply the three env fixes from §2 automatically. Point `PYTHON` at the
1.0.1 venv; the `dora_rs_cli` wheel already puts the matching 1.0.1 `dora` in that
venv's `bin`, so activating the venv is normally enough:

```bash
export PYTHON=~/octos-deploy/venv/bin/python
export PATH="$(dirname "$PYTHON"):$PATH"   # venv's dora 1.0.1 ahead of any system CLI
cd ~/octos-deploy/octos-robot-skills
```

- **Dedicated box** (nothing else uses dora) — `examples/run-so101-demo.sh`. Runs
  `dora up` and, on teardown, kills any dora daemon to free `:8768`. Use a viewer with
  `HEADLESS=0`.
- **Shared / robot box** (a dora daemon is already running — e.g. another robot on the
  default coordinator `:6013`) — **`examples/run-so101-isolated.sh`**. Brings up its own
  coordinator+daemon on non-default ports (6113/6114), runs the demo there, and tears
  down only its **own** PIDs. It never runs `dora up`/`dora destroy`, never pkills a
  daemon, and never touches the default ports — the co-resident dataflow keeps running.

```bash
bash examples/run-so101-isolated.sh      # headless by default; AUTO=1
# -> pick_at OK (grasped+lifted) ; place_at OK (~0.9 cm from target)
```

### 4b. Run via octos chat

```bash
octos serve            # (with the env above)
octos chat
> pick up the red cube and place it on the green plate
```
octos runs the skill's `init` hook (starts the dataflow → bridge on `:8768`), the LLM
calls `get_object_position → pick_at → get_plate_position → place_at`, and `main`
drives the arm for each. (For a shared/robot box, point the skill's `init` at the
isolated runner so octos doesn't disturb the existing daemon.)

---

## Validation status (on the fresh Ubuntu 22.04 box)

| Component | Status |
|---|---|
| octos (built from source) | ✅ runs (glibc-native) |
| mujoco venv + 4 repos (dora-rs 1.0.1) | ✅ install + import |
| octos skill (`manifest.json`+`main`) | ✅ proven end-to-end (places ~0.9 cm) |
| dora dataflow runtime | ✅ runs — CLI 1.0.1 + venv dora-rs 1.0.1 + the three §2 fixes |
| isolated run on a live-robot box | ✅ demo ran; co-resident dora daemon left untouched |

**Bottom line:** the whole pipeline deploys to a fresh Ubuntu 22.04 box and runs
end-to-end. The dora runtime is **not** a blocker — it just needs the matched **1.0.1**
CLI + python pair plus the three environment fixes (venv-python wrapper, `ZENOH_CONFIG`
scouting-off, `PYTHONPATH` for `move_group_demo`), all baked into the launchers. On a
box already running a dora daemon, use `run-so101-isolated.sh` to coexist safely.
