#!/usr/bin/env bash
# ============================================================================
#  One-shot setup for the SO-101 pick-and-place demo.
#
#  Run from inside an octos-robot-skills checkout:
#      bash setup.sh
#
#  It clones the other two repos AS SIBLINGS, creates a venv, and installs the
#  Python deps so `examples/run-so101-demo.sh` just works. Idempotent — re-running
#  skips anything already present. See RUNNING_SO101.md for the full walkthrough.
#
#  Requires Python >= 3.10. On Python 3.11+, dora-rs==1.0.1 and dora-rs-cli==1.0.1
#  are installed directly from PyPI. On Python 3.10, set DORA_WHEELS=<dir> with
#  locally built cp310 wheels (see arp-sdk tools/install-dora.sh).
#
#  Env overrides:
#      BRANCH=feat/so101   branch to check out in all three repos
#      VENV=<parent>/venv  venv location
#      WITH_AGENT=1        also set up the optional LLM-agent variant (octos_py)
# ============================================================================
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"   # octos-robot-skills
PARENT="$(cd "$HERE/.." && pwd)"
BRANCH="${BRANCH:-feat/so101}"
VENV="${VENV:-$PARENT/venv}"
WITH_AGENT="${WITH_AGENT:-0}"

say() { echo "[setup] $*"; }

clone() {  # clone <url> <dir>
  local url="$1" dir="$2"
  if [ -d "$PARENT/$dir/.git" ]; then
    say "$dir already present — skipping clone"
  else
    say "cloning $dir…"
    git -C "$PARENT" clone "$url" "$dir"
  fi
  git -C "$PARENT/$dir" checkout "$BRANCH" 2>/dev/null \
    || say "  (branch '$BRANCH' not found in $dir — staying on default)"
}

say "parent dir: $PARENT"
clone https://github.com/dora-rs/dora-moveit.git                 dora-moveit2
clone https://github.com/dorarobotics/moveit-octos-dora-node.git moveit-arm-dora-node
# octos-robot-skills is the repo we're already in.

# --- python venv + deps ------------------------------------------------------
# dora-rs 1.0.x publishes cp311-abi3 wheels on PyPI (Python 3.11+). On Python 3.10,
# pass DORA_WHEELS=<dir> containing locally built cp310 wheels.
PY_BOOTSTRAP="${PY_BOOTSTRAP:-python3}"
if ! "$PY_BOOTSTRAP" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
  say "ERROR: the bridge needs Python >= 3.10; '$PY_BOOTSTRAP' is $("$PY_BOOTSTRAP" -V 2>&1)."
  say "       Re-run with e.g.  PY_BOOTSTRAP=python3.12 bash setup.sh"
  exit 1
fi

if [ ! -d "$VENV" ]; then
  say "creating venv at $VENV…"
  "$PY_BOOTSTRAP" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
PY="$VENV/bin/python"

say "installing python deps (dora 1.0.1 runtime + CLI + mujoco + the repos)…"
"$PY" -m pip install -q --upgrade pip
if "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)'; then
  "$PY" -m pip install -q "dora-rs==1.0.1" "dora-rs-cli==1.0.1"
else
  DORA_WHEELS="${DORA_WHEELS:-}"
  dora_node_whl="$(echo "$DORA_WHEELS"/dora_rs-1.0.1-*.whl)"
  dora_cli_whl="$(echo "$DORA_WHEELS"/dora_rs_cli-1.0.1-*.whl)"
  [ -n "$DORA_WHEELS" ] && [ -f "$dora_node_whl" ] && [ -f "$dora_cli_whl" ] || {
    say "ERROR: Python 3.10 needs locally built dora 1.0.1 cp310 wheels (set DORA_WHEELS=<dir>), or re-run with Python 3.11+."
    exit 1
  }
  "$PY" -m pip install -q "$dora_node_whl"
  "$PY" -m pip install -q --no-deps "$dora_cli_whl"
fi
"$PY" -m pip install -q mujoco numpy pyarrow
# Editable installs — layouts vary slightly; install what exists, warn otherwise.
for pkg in "$PARENT/dora-moveit2/dora_moveit" "$PARENT/dora-moveit2/dora-mujoco" \
           "$PARENT/moveit-arm-dora-node" "$HERE/bridge"; do
  if [ -f "$pkg/pyproject.toml" ] || [ -f "$pkg/setup.py" ]; then
    "$PY" -m pip install -q -e "$pkg" || say "  WARN: editable install failed for $pkg"
  else
    say "  note: no pyproject/setup in $pkg — relying on PYTHONPATH at runtime"
  fi
done

# --- optional: LLM-agent variant (octos_py is VENDORED; just needs openai + Ollama) --
if [ "$WITH_AGENT" = "1" ]; then
  say "setting up the optional LLM-agent variant…"
  # octos_py is vendored in moveit-arm-dora-node/skill_pack/octos_py — no clone needed.
  "$PY" -m pip install -q openai
  command -v ollama >/dev/null \
    && say "  ollama found — make sure 'ollama pull qwen3:8b' has been run" \
    || say "  NOTE: install Ollama (https://ollama.com) and run 'ollama pull qwen3:8b'"
fi

# --- dora CLI check ----------------------------------------------------------
# dora-rs-cli was installed into the venv above, so $VENV/bin/dora is the matched
# 1.0.1 pair for the venv's dora-rs. Warn if a DIFFERENT dora shadows it on PATH.
DORA_BIN="$(command -v dora || true)"
if [ -z "$DORA_BIN" ]; then
  say "WARNING: no 'dora' on PATH — activate the venv ($VENV/bin/activate) or run $VENV/bin/dora"
elif [ "$DORA_BIN" != "$VENV/bin/dora" ]; then
  say "WARNING: 'dora' on PATH is $DORA_BIN, not the venv's $VENV/bin/dora."
  say "         CLI and python dora-rs must BOTH be 1.0.1 — prefer the venv one:"
  say "             export PATH=\"$VENV/bin:\$PATH\""
  say "         (found: $("$DORA_BIN" --version 2>/dev/null || echo unknown))"
fi

cat <<DONE

[setup] done. To run the demo:

    cd $HERE
    export PYTHON=$PY
    bash examples/run-so101-demo.sh
$( [ "$WITH_AGENT" = "1" ] && echo "
  LLM-agent variant (octos_py is vendored; needs Ollama + qwen3:8b running):
    see RUNNING_SO101.md > 'drive it from a sentence'" )
DONE
