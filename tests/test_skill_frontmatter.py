"""Every shipped SKILL.md must have frontmatter that a real YAML parser accepts.

The bridge's MCP facade (``skill_doc.load_skill_doc``) parses frontmatter with
``yaml.safe_load``; invalid YAML silently degrades the skill to its directory
name. Unquoted ``Content-Type: application/json`` inside a ``command:`` value is
the usual culprit, so quote such values.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

SKILLS = Path(__file__).resolve().parents[1] / "skills"
SKILL_DIRS = sorted(p.parent for p in SKILLS.glob("*/SKILL.md"))
LIFECYCLE_PHASES = ("preflight", "init", "ready_check", "shutdown", "emergency_shutdown")


def _frontmatter(path: Path) -> dict:
    match = re.match(r"^---\n(.*?)\n---", path.read_text(), re.DOTALL)
    assert match, f"{path} has no frontmatter fence"
    data = yaml.safe_load(match.group(1))
    assert isinstance(data, dict), f"{path} frontmatter is not a mapping"
    return data


@pytest.mark.parametrize("skill_dir", SKILL_DIRS, ids=lambda p: p.name)
def test_frontmatter_is_valid_yaml(skill_dir: Path) -> None:
    data = _frontmatter(skill_dir / "SKILL.md")
    assert data["name"] == skill_dir.name
    for phase in LIFECYCLE_PHASES:
        steps = data.get(phase)
        assert isinstance(steps, list) and steps, f"{skill_dir.name}: {phase} has no steps"
        for step in steps:
            assert isinstance(step.get("command"), str), f"{skill_dir.name}: {phase} step"


@pytest.mark.parametrize("skill_dir", SKILL_DIRS, ids=lambda p: p.name)
def test_lifecycle_uses_configurable_install_root(skill_dir: Path) -> None:
    text = (skill_dir / "SKILL.md").read_text()
    assert "/opt/octos-dora-bridge" not in text, f"{skill_dir.name} still points at the old repo"
    for line in text.splitlines():
        if "command:" in line and "cd /opt/" in line:
            pytest.fail(f"{skill_dir.name}: use ${{OCTOS_ROBOT_SKILLS_ROOT:-...}}, got: {line}")
