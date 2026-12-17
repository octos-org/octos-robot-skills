"""Find a named object's pixel in a camera frame with Claude (official Anthropic SDK).

``ask_claude(png, description, width, height)`` sends one frame and a description such as
"the black cube" or "the plate", and returns ``{"found": bool, "u": px, "v": px}`` (the
object's centre as seen in the image) plus the round-trip time. Phase 2 measured Claude
Opus 5.5 on 20 frames of the overhead camera: 20/20 within 10 mm, as accurate as the colour
baseline, about 1.6 s per frame.

The answer is constrained by a JSON schema (structured output). A request the model
declines is re-run on a fallback model by the API (``fallbacks: "default"``); a decline of
the whole chain is an error, never a position.

Credentials: ``key_file`` (a file holding only the API key, read at call time) or the
SDK's own resolution (ANTHROPIC_API_KEY, ``ant auth login`` profile, ...). The key is never
printed or stored.
"""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any

DEFAULT_MODEL = "claude-opus-5-5"
MAX_DESCRIPTION_CHARS = 200

PROMPT = (
    "This is a {w}x{h} pixel photo from a camera looking down at a robot work table. "
    "Find {request} on the table. Give the pixel coordinates of the centre of that object as "
    "seen in the image: u = column counted from the left edge, v = row counted from the top "
    "edge, both in pixels of this {w}x{h} image. If it is not there, or you cannot tell "
    "which object is meant, set found to false."
)
SCHEMA = {
    "type": "object",
    "properties": {"found": {"type": "boolean"}, "u": {"type": "number"}, "v": {"type": "number"}},
    "required": ["found", "u", "v"],
    "additionalProperties": False,
}


# The answer is a few dozen tokens of JSON; the call must end well inside the locator's own
# 60 s limit (object_position.LOCATOR_TIMEOUT_S), so a slow call fails here with a reason.
MAX_TOKENS = 1024
API_TIMEOUT_S = 30.0


class VisionError(RuntimeError):
    """No usable answer (declined, malformed, or the API failed)."""


def description_problem(description: Any) -> str | None:
    if not isinstance(description, str) or not description.strip():
        return "the object's name must be a non-empty string"
    if len(description) > MAX_DESCRIPTION_CHARS:
        return f"the object's name must be at most {MAX_DESCRIPTION_CHARS} characters"
    return None


def _client(key_file: str | None) -> Any:
    import anthropic

    if key_file:
        try:
            key = Path(key_file).expanduser().read_text().strip()
        except OSError as e:
            raise VisionError(f"cannot read the API key file: {e.strerror}") from None
        if not key:
            raise VisionError("the API key file is empty")
        return anthropic.Anthropic(api_key=key, timeout=API_TIMEOUT_S)
    return anthropic.Anthropic(timeout=API_TIMEOUT_S)


def ask_claude(
    png: bytes, description: str, width: int, height: int, *,
    model: str = DEFAULT_MODEL, key_file: str | None = None, client: Any = None,
) -> tuple[dict[str, Any], float]:  # fmt: skip
    """(answer, seconds) for where ``description`` is in the PNG frame; VisionError if none."""
    problem = description_problem(description)
    if problem:
        raise VisionError(problem)
    try:
        import anthropic

        api_errors: tuple[type[Exception], ...] = (anthropic.APIError,)
    except ImportError:
        if client is None:
            raise VisionError(
                "the anthropic package is not installed in this interpreter (SO101_SKILL_PYTHON)"
            ) from None
        api_errors = ()  # an injected client (tests)
    client = client or _client(key_file)
    image = base64.standard_b64encode(png).decode()
    t0 = time.monotonic()
    try:
        response = client.beta.messages.create(
            model=model,
            max_tokens=MAX_TOKENS,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
            messages=[{"role": "user", "content": [
                {"type": "image",
                 "source": {"type": "base64", "media_type": "image/png", "data": image}},
                {"type": "text",
                 "text": PROMPT.format(w=width, h=height, request=description.strip())},
            ]}],
        )  # fmt: skip
    except api_errors as e:
        status = getattr(e, "status_code", None)
        raise VisionError(f"the API call failed ({type(e).__name__}"
                          f"{f', {status}' if status else ''}): {e}") from None  # fmt: skip
    dt = time.monotonic() - t0
    if response.stop_reason == "refusal":
        raise VisionError(f"the model declined ({getattr(response, 'stop_details', None)})")
    text = next((b.text for b in response.content if b.type == "text"), None)
    try:
        answer = json.loads(text) if text is not None else None
    except ValueError:
        answer = None
    if not (isinstance(answer, dict) and isinstance(answer.get("found"), bool)):
        raise VisionError(f"no usable answer (stop_reason {response.stop_reason})")
    return answer, dt
