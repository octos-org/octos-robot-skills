"""Parses SKILL.md into an in-memory SkillDoc for MCP fanout.

The parser is intentionally forgiving — a malformed or absent file
degrades gracefully to a no-op SkillDoc instead of raising. Tools
keep working; only the resource/prompt/description-enrichment paths
lose fidelity.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)
_VERB_HEADING_RE = re.compile(r"^### (\S+)\s*$")
_ANY_HEADING_RE = re.compile(r"^#+\s")
# valid MCP tool names: dotted identifiers, alphanumerics, underscores, dashes
_VALID_VERB_RE = re.compile(r"^[a-zA-Z0-9_.\-]+$")


def _extract_verb_snippets(body: str) -> dict[str, str]:
    """Walk the body and return {verb → its ### block body} for verb-shaped headings.

    Non-verb ### headings (e.g. '### Motion modes') are ignored. Duplicates:
    first wins, subsequent occurrences logged and dropped.
    """
    lines = body.splitlines()
    snippets: dict[str, str] = {}
    i = 0
    n = len(lines)
    while i < n:
        heading_match = _VERB_HEADING_RE.match(lines[i])
        if not heading_match:
            i += 1
            continue
        candidate = heading_match.group(1).strip()
        if not _VALID_VERB_RE.match(candidate) or (
            "." not in candidate and not candidate.startswith("robot")
        ):
            # Heuristic: must be a dotted verb OR start with `robot.`
            # Kills `### Motion modes` while keeping `### robot.heartbeat` and `### vendor.a.b.c`.
            i += 1
            continue
        # Collect body until next heading of any level or EOF
        j = i + 1
        while j < n and not _ANY_HEADING_RE.match(lines[j]):
            j += 1
        snippet_body = "\n".join(lines[i + 1 : j]).strip()
        if candidate in snippets:
            logger.warning("SKILL.md: duplicate ### %s — first heading wins", candidate)
        else:
            snippets[candidate] = snippet_body
        i = j
    return snippets


@dataclass(frozen=True)
class SkillDoc:
    skill_name: str
    guide_markdown: str
    verb_snippets: dict[str, str] = field(default_factory=dict)
    required_safety_tier: str | None = None  # frontmatter; the default for manifest tools

    @classmethod
    def empty(cls) -> "SkillDoc":
        return cls(skill_name="unknown", guide_markdown="", verb_snippets={})


def load_skill_doc(skill_dir: Path) -> SkillDoc | None:
    """Load and parse skill_dir/SKILL.md; return None if the file is absent."""
    path = skill_dir / "SKILL.md"
    if not path.is_file():
        return None
    text = path.read_text()

    match = _FRONTMATTER_RE.match(text)
    if match:
        raw_fm, body = match.group(1), match.group(2)
        try:
            fm = yaml.safe_load(raw_fm) or {}
            if not isinstance(fm, dict):
                raise yaml.YAMLError(f"frontmatter is a {type(fm).__name__}, not a mapping")
            skill_name = str(fm.get("name") or skill_dir.name)
            tier = fm.get("required_safety_tier")
            required_tier = str(tier) if tier else None
        except yaml.YAMLError as exc:
            logger.warning("SKILL.md at %s: bad YAML frontmatter (%s); using dir name", path, exc)
            skill_name = skill_dir.name
            required_tier = None
            body = text  # treat entire file as body
    else:
        logger.debug("SKILL.md at %s: no frontmatter; treating file as body", path)
        skill_name = skill_dir.name
        required_tier = None
        body = text

    return SkillDoc(
        skill_name=skill_name,
        guide_markdown=body.strip(),
        verb_snippets=_extract_verb_snippets(body),
        required_safety_tier=required_tier,
    )
