from __future__ import annotations

from pathlib import Path

from octos_spec_bridge.skill_doc import load_skill_doc

VALID_SKILL = """---
name: acme-biped
description: Example humanoid via SPEC-VENDOR-NODE-V1
required_safety_tier: safe_motion
---

# Acme Biped (humanoid biped)

Body text about the robot.

## Locomotion modes

- LOCOMOTION_DEFAULT — walking.
- STAND_DEFAULT — standing.
"""


def test_load_skill_doc_valid(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_text(VALID_SKILL)
    doc = load_skill_doc(tmp_path)
    assert doc is not None
    assert doc.skill_name == "acme-biped"
    assert doc.guide_markdown.startswith("# Acme Biped")
    assert "---" not in doc.guide_markdown.splitlines()[0]
    assert doc.verb_snippets == {}   # no ### <verb> sections yet


def test_load_skill_doc_missing_file(tmp_path: Path) -> None:
    assert load_skill_doc(tmp_path) is None


def test_load_skill_doc_malformed_frontmatter(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_text("---\nname: bad\nno_closing_delim\n\nbody")
    doc = load_skill_doc(tmp_path)
    assert doc is not None
    assert doc.skill_name == tmp_path.name   # falls back to dir name
    assert "body" in doc.guide_markdown


def test_load_skill_doc_no_frontmatter(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_text("# Just a title\n\nsome body")
    doc = load_skill_doc(tmp_path)
    assert doc is not None
    assert doc.skill_name == tmp_path.name
    assert doc.guide_markdown == "# Just a title\n\nsome body"


SKILL_WITH_VERB_SECTIONS = """---
name: acme-biped
---

# Acme Biped

Overview text.

### vendor.acme.biped.motion.planning_move

Requires prior set_action(LOCOMOTION_DEFAULT). Velocities in m/s.

### vendor.acme.biped.motion.set_action

Sets the locomotion mode. Prerequisite for planning_move.

### Motion modes

Non-verb sub-heading — must be ignored.

## Common ops

Cross-cutting content.
"""


def test_verb_snippets_extracted(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_text(SKILL_WITH_VERB_SECTIONS)
    doc = load_skill_doc(tmp_path)
    assert doc is not None
    assert set(doc.verb_snippets) == {
        "vendor.acme.biped.motion.planning_move",
        "vendor.acme.biped.motion.set_action",
    }
    assert (
        "Requires prior set_action"
        in doc.verb_snippets["vendor.acme.biped.motion.planning_move"]
    )
    assert "Sets the locomotion mode" in doc.verb_snippets["vendor.acme.biped.motion.set_action"]
    # Non-verb ### heading not in map
    assert "Motion modes" not in doc.verb_snippets


def test_verb_snippets_duplicate_headings_first_wins(tmp_path: Path) -> None:
    content = """---
name: dup
---

### robot.heartbeat

First body.

### robot.heartbeat

Second body — should be ignored.
"""
    (tmp_path / "SKILL.md").write_text(content)
    doc = load_skill_doc(tmp_path)
    assert doc is not None
    assert "First body" in doc.verb_snippets["robot.heartbeat"]
    assert "Second body" not in doc.verb_snippets["robot.heartbeat"]


def test_guide_markdown_still_contains_verb_sections(tmp_path: Path) -> None:
    (tmp_path / "SKILL.md").write_text(SKILL_WITH_VERB_SECTIONS)
    doc = load_skill_doc(tmp_path)
    assert doc is not None
    # Verb sub-sections stay in the guide so resource/prompt readers see them
    assert "### vendor.acme.biped.motion.planning_move" in doc.guide_markdown
