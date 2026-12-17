"""Finding a named object ("the plate") with a vision model, and placing onto a surface.

The vision model is never called here: ``vision_locate.ask_claude`` gets a fake client, and
the locator and the so-arm101 skill run with a stand-in ``vision_locate`` that answers a
fixed pixel. Everything else (calibration, search areas, camera check, the tool's JSON) is
the real code.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_so101_localization import (  # noqa: E402
    RED,
    _box,
    _fit,
    _intrinsics_file,
    _locate,
    _project,
    _scene,
    _sweep_log,
    calibration,  # noqa: F401  (the module fixture)
    loc,
)
from test_so_arm101_skill import _run  # noqa: E402

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "so101-localization" / "scripts"
vl = sys.modules.get("vision_locate") or __import__("vision_locate")

CUBE = (0.20, -0.03)
FAR = (0.27, 0.06)  # far from below the camera: a wrong height moves it by millimetres


def _pixel(x, y, z=0.015):
    u, v = _project([(x, y, z)])[0]
    return float(u), float(v)


# ---------------------------------------------------------------- vision_locate.ask_claude


class FakeMessages:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _client(text=None, stop_reason="end_turn"):
    content = [] if text is None else [SimpleNamespace(type="text", text=text)]
    reply = SimpleNamespace(stop_reason=stop_reason, content=content, stop_details=None)
    messages = FakeMessages(reply)
    return SimpleNamespace(beta=SimpleNamespace(messages=messages)), messages


def test_ask_claude_sends_the_frame_and_returns_the_pixel():
    client, messages = _client('{"found": true, "u": 640.5, "v": 360}')
    answer, dt = vl.ask_claude(b"png", "the plate", 1280, 720, client=client)
    assert answer == {"found": True, "u": 640.5, "v": 360} and dt >= 0
    (call,) = messages.calls
    assert call["model"] == "claude-opus-5-5"
    assert call["fallbacks"] == "default" and "server-side-fallback-2026-07-01" in call["betas"]
    assert call["output_config"]["format"]["schema"] == vl.SCHEMA
    image, text = call["messages"][0]["content"]
    assert image["type"] == "image" and image["source"]["media_type"] == "image/png"
    assert "the plate" in text["text"] and "1280x720" in text["text"]


@pytest.mark.parametrize(
    ("text", "stop", "why"),
    [
        (None, "refusal", "declined"),
        ("not json", "end_turn", "no usable answer"),
        ('{"u": 1, "v": 2}', "end_turn", "no usable answer"),
        (None, "max_tokens", "no usable answer"),
    ],
)
def test_ask_claude_never_returns_a_guess(text, stop, why):
    client, _ = _client(text, stop)
    with pytest.raises(vl.VisionError, match=why):
        vl.ask_claude(b"png", "the plate", 1280, 720, client=client)


@pytest.mark.parametrize("name", ["", "   ", None, 3, "x" * 201])
def test_a_bad_name_is_refused_before_any_call(name):
    client, messages = _client('{"found": true, "u": 1, "v": 1}')
    with pytest.raises(vl.VisionError):
        vl.ask_claude(b"png", name, 1280, 720, client=client)
    assert not messages.calls


def test_the_key_file_is_read_and_a_missing_one_is_an_error(tmp_path):
    pytest.importorskip("anthropic")
    key = tmp_path / "key.txt"
    key.write_text("sk-test-not-a-key\n")
    assert vl._client(str(key)).api_key == "sk-test-not-a-key"
    with pytest.raises(vl.VisionError, match="key file"):
        vl._client(str(tmp_path / "missing.txt"))


# ---------------------------------------------------------------- locate_object --ask


@pytest.fixture
def answer(monkeypatch):
    """What the stand-in vision model answers; set ``answer.reply``."""
    state = SimpleNamespace(reply={"found": False, "u": 0, "v": 0}, asked=[])

    def ask(png, description, w, h, **kw):
        state.asked.append((description, w, h, kw))
        if isinstance(state.reply, Exception):
            raise state.reply
        return state.reply, 0.01

    monkeypatch.setattr(vl, "ask_claude", ask)
    return state


def test_a_named_object_is_found_where_the_model_points(calibration, tmp_path, answer):  # noqa: F811
    image = _scene(tmp_path, [(*CUBE, RED)])
    u, v = _pixel(*CUBE)
    answer.reply = {"found": True, "u": u, "v": v}
    code, r = _locate(calibration, image, tmp_path, "--ask", "the red cube")
    assert code == 0 and r["status"] == "ok" and r["count"] == 1
    assert r["objects"][0]["xy_m"] == pytest.approx(CUBE, abs=0.001)
    assert r["asked"] == "the red cube" and r["color"] is None
    assert answer.asked[0][:3] == ("the red cube", 1280, 720)


def test_the_object_height_sets_the_plane(calibration, tmp_path, answer):  # noqa: F811
    image = _scene(tmp_path, [(*CUBE, RED)])
    answer.reply = {"found": True, **dict(zip("uv", _pixel(*CUBE, z=0.05)))}
    code, r = _locate(calibration, image, tmp_path, "--ask", "the box", "--object-height", "0.1")
    assert code == 0 and r["objects"][0]["xy_m"] == pytest.approx(CUBE, abs=0.001)
    assert r["z_m"] == pytest.approx(0.05)


@pytest.mark.parametrize(
    ("reply", "why"),
    [
        ({"found": False, "u": 0, "v": 0}, "did not find"),
        ({"found": True, "u": -5, "v": 10}, "off the"),
        ({"found": True, "u": 1500, "v": 10}, "off the"),
        ({"found": True, "u": float("nan"), "v": 10}, "no usable pixel"),
        (vl.VisionError("the model declined"), "vision model: the model declined"),
    ],
)
def test_no_answer_is_not_found_never_a_guess(calibration, tmp_path, answer, reply, why):  # noqa: F811
    image = _scene(tmp_path, [(*CUBE, RED)])
    answer.reply = reply
    code, r = _locate(calibration, image, tmp_path, "--ask", "the plate")
    assert code == 1 and r["status"] == "none" and r["count"] == 0 and why in r["why"]


def test_the_search_areas_apply_to_a_named_answer(calibration, tmp_path, answer):  # noqa: F811
    image = _scene(tmp_path, [(*CUBE, RED)])
    u, v = _pixel(*CUBE)
    answer.reply = {"found": True, "u": u, "v": v}
    elsewhere = _box(100, 100, 50)
    code, r = _locate(calibration, image, tmp_path, "--ask", "x", "--include", elsewhere)
    assert code == 1 and "outside the search area" in r["why"]
    around = _box(round(u), round(v), 40)
    code, r = _locate(calibration, image, tmp_path, "--ask", "x", "--exclude", around)
    assert code == 1 and "excluded area" in r["why"]
    code, r = _locate(calibration, image, tmp_path, "--ask", "x", "--include", around)
    assert code == 0


def test_ask_is_instead_of_a_colour(calibration, tmp_path):  # noqa: F811
    image = _scene(tmp_path, [(*CUBE, RED)])
    with pytest.raises(SystemExit):
        loc.main(["--calibration", str(calibration), "--image", str(image), "--ask", "x",
                  "--color", "red", "--out-json", str(tmp_path / "o.json")])  # fmt: skip
    with pytest.raises(SystemExit, match="--ask"):
        loc.main(["--calibration", str(calibration), "--image", str(image), "--ask", " ",
                  "--out-json", str(tmp_path / "o.json")])  # fmt: skip


# ---------------------------------------------------------------- the so-arm101 tool


def _named_setup(tmp_path, reply):
    """A calibration, a saved scene, a localization folder whose vision_locate answers
    ``reply`` (and records what it was asked), and the camera config."""
    camera = _intrinsics_file(tmp_path / "camera_overhead.json")
    cal = tmp_path / "cal.json"
    assert _fit(_sweep_log(tmp_path, camera), camera, cal) == 0
    image = _scene(tmp_path, [(*CUBE, RED)])
    d = tmp_path / "skills" / "so101-localization" / "scripts"  # the layout the locator expects
    d.mkdir(parents=True)
    (tmp_path / "skills" / "so101-calibration").symlink_to(SCRIPTS.parents[1] / "so101-calibration")
    for f in ("object_position.py", "locate_object.py", "vision_locate.py"):
        shutil.copy(SCRIPTS / f, d / f)
    with (d / "vision_locate.py").open("a") as f:
        f.write(
            "\n\ndef ask_claude(png, description, w, h, **kw):  # stand-in\n"
            "    import json, pathlib\n"
            f"    pathlib.Path({str(tmp_path / 'asked.json')!r}).write_text(\n"
            "        json.dumps({'description': description, **kw}))\n"
            f"    return {reply!r}, 0.01\n"
        )
    cfg = tmp_path / "object_camera.json"
    cfg.write_text(json.dumps({
        "calibration": str(cal), "image": str(image), "hsv": [[0, 0, 0, 179, 255, 50]],
        "vision": {"model": "a-configured-model", "key_file": "/nonexistent/key.txt"},
    }))  # fmt: skip
    return {"SO101_OBJECT_CAMERA": str(cfg), "SO101_LOCALIZATION_DIR": str(d)}


def test_the_tool_finds_a_named_object(tmp_path):
    u, v = _pixel(*FAR, z=0.05)  # a tall object: the plane is taken from object_height
    env = _named_setup(tmp_path, {"found": True, "u": u, "v": v})
    r = _run("get_object_position", {"name": "the plate", "object_height": 0.1}, **env)
    assert r["success"] is True, r
    x, y = (float(p.split("=")[1]) for p in r["output"].rsplit(": ", 1)[1].split(", "))
    assert (x, y) == pytest.approx(FAR, abs=0.002)
    asked = json.loads((tmp_path / "asked.json").read_text())
    assert asked == {"description": "the plate", "model": "a-configured-model",
                     "key_file": "/nonexistent/key.txt"}  # fmt: skip


def test_the_tool_says_a_named_object_was_not_found(tmp_path):
    env = _named_setup(tmp_path, {"found": False, "u": 0, "v": 0})
    r = _run("get_object_position", {"name": "the plate"}, **env)
    assert r == {"output": "ERROR: the plate not found: the model did not find it",
                 "success": False}  # fmt: skip


@pytest.mark.parametrize(
    ("args", "why"),
    [
        ({"name": ""}, "non-empty"),
        ({"name": 5}, "non-empty"),
        ({"object_height": -0.01}, "object_height"),
        ({"object_height": "tall"}, "object_height"),
    ],
)
def test_bad_tool_arguments_are_errors_before_the_camera(tmp_path, args, why):
    env = _named_setup(tmp_path, {"found": True, "u": 1, "v": 1})
    r = _run("get_object_position", args, **env)
    assert r["success"] is False and why in r["output"]
    assert not (tmp_path / "asked.json").exists()


def test_without_a_name_it_is_still_the_colour(tmp_path):
    env = _named_setup(tmp_path, {"found": True, "u": 1, "v": 1})
    r = _run("get_object_position", {}, **env)
    assert not (tmp_path / "asked.json").exists()
    assert "ERROR" in r["output"] or r["success"] is True  # the colour path ran, not the model


@pytest.mark.parametrize(
    "vision", [{"model": ""}, {"key": "x"}, "claude", {"model": 5}],
)
def test_a_bad_vision_config_is_refused(tmp_path, vision):
    env = _named_setup(tmp_path, {"found": True, "u": 1, "v": 1})
    cfg = Path(env["SO101_OBJECT_CAMERA"])
    cfg.write_text(json.dumps(json.loads(cfg.read_text()) | {"vision": vision}))
    r = _run("get_object_position", {"name": "the plate"}, **env)
    assert r["success"] is False and "vision" in r["output"]


# ---------------------------------------------------------------- is the place target clear?


def test_ask_clear_asks_about_the_circle_and_returns_the_answer():
    client, messages = _client('{"clear": false, "what": "the rim of a red plate"}')
    answer, _ = vl.ask_clear(b"png", 1280, 720, 600.4, 420.6, 30.2, client=client)
    assert answer == {"clear": False, "what": "the rim of a red plate"}
    (call,) = messages.calls
    text = call["messages"][0]["content"][1]["text"]
    assert "u=600, v=421" in text and "radius 30" in text and "rest on the table" in text
    assert "Flat marks" in text  # stickers and pen marks on the table are not in the way
    assert call["output_config"]["format"]["schema"] == vl.CLEAR_SCHEMA
    assert call["fallbacks"] == "default"


def test_ask_clear_onto_asks_for_inside_it():
    client, messages = _client('{"clear": true, "what": ""}')
    vl.ask_clear(b"png", 1280, 720, 600, 420, 30, onto="the red plate", client=client)
    text = messages.calls[0]["messages"][0]["content"][1]["text"]
    assert "inside the red plate" in text and "rim" in text and "rest on the table" not in text


@pytest.mark.parametrize(("text", "stop"), [(None, "refusal"), ('{"what": "x"}', "end_turn")])
def test_ask_clear_never_guesses(text, stop):
    client, _ = _client(text, stop)
    with pytest.raises(vl.VisionError):
        vl.ask_clear(b"png", 1280, 720, 600, 420, 30, client=client)


@pytest.mark.parametrize("xy", [CUBE, FAR, (0.16, -0.08)])
def test_pixel_of_inverts_the_calibration(calibration, xy):  # noqa: F811
    cal = loc.load_object_calibration(calibration)
    u, v = loc.pixel_of(cal, *xy, 0.006)
    assert cal.xy(u, v, 0.006) == pytest.approx(xy, abs=1e-4)
    assert (u, v) == pytest.approx(_pixel(*xy, z=0.006), abs=3.0)  # the fit, not the truth


@pytest.fixture
def clear_answer(monkeypatch):
    state = SimpleNamespace(reply={"clear": True, "what": ""}, asked=[])

    def ask_clear(png, w, h, u, v, r, **kw):
        state.asked.append((u, v, r, kw))
        if isinstance(state.reply, Exception):
            raise state.reply
        return state.reply, 0.01

    monkeypatch.setattr(vl, "ask_clear", ask_clear)
    return state


@pytest.mark.parametrize(
    ("reply", "code", "clear", "what"),
    [
        ({"clear": True, "what": ""}, 0, True, ""),
        ({"clear": False, "what": "the rim of a red plate"}, 1, False, "the rim of a red plate"),
        (vl.VisionError("declined"), 1, False, "no usable answer from the vision model"),
    ],
)
def test_the_locator_checks_a_place_target(calibration, tmp_path, clear_answer, reply, code,  # noqa: F811
                                           clear, what):  # fmt: skip
    image = _scene(tmp_path, [(*CUBE, RED)])
    clear_answer.reply = reply
    got, r = _locate(calibration, image, tmp_path, "--clear-at", "0.24", "0.05",
                     "--surface-height", "0.006", "--onto", "the red plate")  # fmt: skip
    assert got == code and r["clear"] is clear and what in r["what"]
    (u, v, radius, kw) = clear_answer.asked[0]
    assert (u, v) == pytest.approx(_pixel(0.24, 0.05, z=0.006), abs=3.0)
    assert 30 < radius < 90 and kw["onto"] == "the red plate"


def _clear_stub(tmp_path, result, code):
    """A localization folder whose locate_object.py answers a clear check with ``result``."""
    d = tmp_path / "clearstub"
    d.mkdir()
    for f in ("object_position.py", "vision_locate.py"):
        shutil.copy(SCRIPTS / f, d / f)
    (d / "locate_object.py").write_text(
        "import json, sys\n"
        "out = sys.argv[sys.argv.index('--out-json') + 1]\n"
        f"open(out, 'w').write(json.dumps({result!r}))\n"
        f"open({str(tmp_path / 'argv.json')!r}, 'w').write(json.dumps(sys.argv))\n"
        f"sys.exit({code})\n"
    )
    cfg = tmp_path / "live.json"
    cfg.write_text(json.dumps({"calibration": "cal.json", "device": "/dev/video-overhead",
                               "color": "black"}))  # fmt: skip
    return {"SO101_LOCALIZATION_DIR": str(d), "SO101_OBJECT_CAMERA": str(cfg)}


def test_the_circle_is_drawn_at_the_surface_height(calibration, tmp_path, clear_answer):  # noqa: F811
    """On a 3 cm surface far from below the camera the target is seen pixels away from where
    the same (x, y) is on the table."""
    image = _scene(tmp_path, [(*CUBE, RED)])
    _locate(calibration, image, tmp_path, "--clear-at", str(FAR[0]), str(FAR[1]),
            "--surface-height", "0.03")  # fmt: skip
    u, v, _, _ = clear_answer.asked[0]
    assert (u, v) == pytest.approx(_pixel(*FAR, z=0.03), abs=3.0)
    table = _pixel(*FAR, z=0.0)
    assert abs(u - table[0]) + abs(v - table[1]) > 8


# ---------------------------------------------------------------- review fixes (#28)


def test_the_call_is_bounded_in_tokens():
    client, messages = _client('{"found": true, "u": 1, "v": 1}')
    vl.ask_claude(b"png", "the plate", 1280, 720, client=client)
    (call,) = messages.calls
    assert call["max_tokens"] == vl.MAX_TOKENS <= 1024


def test_the_client_times_out_before_the_locator_and_an_empty_key_is_an_error(
    tmp_path, monkeypatch
):
    """With a stand-in SDK module, so this runs without the anthropic package too."""
    made = []
    fake = SimpleNamespace(Anthropic=lambda **kw: made.append(kw) or SimpleNamespace(**kw))
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    op = sys.modules.get("object_position") or __import__("object_position")
    key = tmp_path / "key.txt"
    key.write_text("sk-test-not-a-key\n")
    vl._client(str(key))
    vl._client(None)
    assert [kw.get("timeout") for kw in made] == [vl.API_TIMEOUT_S] * 2
    assert vl.API_TIMEOUT_S < op.LOCATOR_TIMEOUT_S and made[0]["api_key"] == "sk-test-not-a-key"
    empty = tmp_path / "empty.txt"
    empty.write_text("  \n")
    with pytest.raises(vl.VisionError, match="empty"):
        vl._client(str(empty))


def test_a_pixel_that_cannot_be_unprojected_is_not_found():
    import numpy as np

    lo = sys.modules.get("locate_object") or __import__("locate_object")

    class ParallelRay:
        image_size = (1280, 720)

        def xy(self, u, v, z):
            raise ValueError("the ray is parallel to the plane")

    frame = np.zeros((720, 1280, 3), np.uint8)
    blobs, why = lo.locate_named(frame, ParallelRay(), {"found": True, "u": 600, "v": 300}, 0.015)
    assert blobs == [] and "could not be unprojected" in why


def test_a_zero_object_height_is_refused_by_the_locator_too(calibration, tmp_path, answer):  # noqa: F811
    """As object_position refuses it: the height must be above 0."""
    image = _scene(tmp_path, [(*CUBE, RED)])
    answer.reply = {"found": True, **dict(zip("uv", _pixel(*CUBE)))}
    with pytest.raises(SystemExit, match="above 0"):
        _locate(calibration, image, tmp_path, "--ask", "the box", "--object-height", "0")
    assert not answer.asked  # refused before the model was asked


def test_a_name_starting_with_a_dash_reaches_the_model(tmp_path):
    u, v = _pixel(*CUBE)
    env = _named_setup(tmp_path, {"found": True, "u": u, "v": v})
    r = _run("get_object_position", {"name": "-plate"}, **env)  # no space: argparse's option test
    assert r["success"] is True, r
    assert json.loads((tmp_path / "asked.json").read_text())["description"] == "-plate"
