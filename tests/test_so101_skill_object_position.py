"""skills/so101 `main get_object_position`: the object from the calibrated overhead camera.

OBJECT_SOURCE=camera runs the so101-localization colour locator on a frame from the
calibrated camera (a saved image here) and answers like the simulation source does
("x=0.185, y=-0.025"); OBJECT_SOURCE unset keeps the simulation ground truth (BALL_URL
through the skill pack), so existing sim and AISLE runs are unchanged.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("cv2")
pytest.importorskip("numpy")

from test_so101_localization import RED, _fit, _intrinsics_file, _scene, _sweep_log

MAIN = Path(__file__).resolve().parents[1] / "skills" / "so101" / "main"
SHARED = MAIN.parents[1] / "so101-localization" / "scripts" / "object_position.py"


@pytest.fixture(scope="module")
def calibration(tmp_path_factory):
    d = tmp_path_factory.mktemp("cal")
    camera = _intrinsics_file(d / "camera_overhead.json")
    out = d / "cal.json"
    assert _fit(_sweep_log(d, camera), camera, out) == 0
    return out


def _config(tmp_path, calibration, image, **extra):
    cfg = {"calibration": str(calibration), "image": str(image), "color": "red",
           "object_height": 0.03} | extra  # fmt: skip
    path = tmp_path / "object_camera.json"
    path.write_text(json.dumps(cfg))
    return path


def _run(tool, env_extra, args=None):
    drop = ("OBJECT_SOURCE", "SO101_OBJECT_CAMERA")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env |= {"SKILL_PACK": "/nonexistent/skill_pack"} | env_extra
    p = subprocess.run([sys.executable, str(MAIN), tool], input=json.dumps(args or {}),
                       capture_output=True, text=True, env=env, timeout=120)  # fmt: skip
    return json.loads(p.stdout)


def _camera_env(config):
    return {"OBJECT_SOURCE": "camera", "SO101_OBJECT_CAMERA": str(config)}


LIVE = r"x=(-?\d+\.\d{3}), y=(-?\d+\.\d{3})"


def _xy(output):
    """The coordinates in a saved-frame answer (a REPLAY) or a live one."""
    m = re.fullmatch(r"REPLAY of .*: " + LIVE, output) or re.fullmatch(LIVE, output)
    assert m, output
    return float(m[1]), float(m[2])


def test_the_camera_source_finds_the_object_where_it_is(tmp_path, calibration):
    image = _scene(tmp_path, [(0.185, -0.025, RED)])
    r = _run("get_object_position", _camera_env(_config(tmp_path, calibration, image)))
    assert r["success"] is True
    assert _xy(r["output"]) == pytest.approx((0.185, -0.025), abs=0.003)  # same format as sim


def test_no_object_is_an_error_not_a_guess(tmp_path, calibration):
    image = _scene(tmp_path, [])
    r = _run("get_object_position", _camera_env(_config(tmp_path, calibration, image)))
    assert r["success"] is False and r["output"].startswith("ERROR") and "no object" in r["output"]


def test_two_objects_are_reported_as_ambiguous(tmp_path, calibration):
    image = _scene(tmp_path, [(0.16, 0.0, RED), (0.22, -0.06, RED)])
    r = _run("get_object_position", _camera_env(_config(tmp_path, calibration, image)))
    assert r["success"] is False and "2 objects" in r["output"]


def test_the_search_areas_are_applied(tmp_path, calibration):
    from test_so101_localization import _project

    image = _scene(tmp_path, [(0.16, 0.0, RED), (0.22, -0.06, RED)])
    u, v = _project([(0.22, -0.06, 0.0)])[0]
    corners = [(u - 40, v - 40), (u + 40, v - 40), (u + 40, v + 40), (u - 40, v + 40)]
    box = " ".join(f"{a:.0f},{b:.0f}" for a, b in corners)
    cfg = _config(tmp_path, calibration, image, exclude=[box])
    r = _run("get_object_position", {"OBJECT_SOURCE": "camera", "SO101_OBJECT_CAMERA": str(cfg)})
    assert r["success"] is True and _xy(r["output"]) == pytest.approx((0.16, 0.0), abs=0.003)


@pytest.mark.parametrize(
    "env, why",
    [
        ({"OBJECT_SOURCE": "camera"}, "SO101_OBJECT_CAMERA"),
        ({"OBJECT_SOURCE": "camera", "SO101_OBJECT_CAMERA": "/nonexistent.json"}, "cannot read"),
        ({"OBJECT_SOURCE": "lidar"}, "OBJECT_SOURCE"),
    ],
)
def test_a_bad_setup_is_an_error_that_says_why(tmp_path, env, why):
    r = _run("get_object_position", env)
    assert r["success"] is False and why in r["output"]


@pytest.mark.parametrize("missing", ["calibration", "color"])
def test_an_incomplete_camera_config_is_refused(tmp_path, calibration, missing):
    image = _scene(tmp_path, [(0.185, -0.025, RED)])
    cfg = json.loads(_config(tmp_path, calibration, image).read_text())
    cfg.pop(missing)
    path = tmp_path / "partial.json"
    path.write_text(json.dumps(cfg))
    r = _run("get_object_position", {"OBJECT_SOURCE": "camera", "SO101_OBJECT_CAMERA": str(path)})
    assert r["success"] is False and missing in r["output"]


def test_the_simulation_source_stays_the_default(tmp_path):
    # a stand-in skill pack: the sim path still goes through arm_skills.get_ball_position
    pack = tmp_path / "skill_pack"
    pack.mkdir()
    (pack / "arm_skills.py").write_text("def get_ball_position():\n    return 'x=0.111, y=0.222'\n")
    r = _run("get_object_position", {"SKILL_PACK": str(pack)})
    assert r == {"output": "x=0.111, y=0.222", "success": True}


def test_the_camera_source_needs_no_simulation_skill_pack(tmp_path, calibration):
    # the real robot has no MuJoCo skill pack: the camera path must not import it
    image = _scene(tmp_path, [(0.185, -0.025, RED)])
    env = _camera_env(_config(tmp_path, calibration, image)) | {"SKILL_PACK": "/nonexistent"}
    r = _run("get_object_position", env)
    assert r["success"] is True


def test_the_object_height_is_used(tmp_path, calibration):
    # an 8 cm box away from the camera's nadir: unprojected at 4 cm, not the 3 cm cube
    # default's 1.5 cm, which would put it ~5 mm off
    image = _scene(tmp_path, [(0.27, 0.08, RED)], size=0.08)
    cfg = _config(tmp_path, calibration, image, object_height=0.08)
    r = _run("get_object_position", _camera_env(cfg))
    assert r["success"] is True and _xy(r["output"]) == pytest.approx((0.27, 0.08), abs=0.002)


# ---------------------------------------------------------------- saved frames are replays


def test_a_saved_frame_is_reported_as_a_replay_not_a_live_position(tmp_path, calibration):
    image = _scene(tmp_path, [(0.185, -0.025, RED)])
    os.utime(image, (1_700_000_000, 1_700_000_000))  # taken long ago
    r = _run("get_object_position", _camera_env(_config(tmp_path, calibration, image)))
    assert r["output"].startswith(f"REPLAY of {image} ")
    assert "2023-11-14T22:13:20+00:00" in r["output"] and "not a live camera reading" in r["output"]
    assert not re.fullmatch(LIVE, r["output"])  # never mistaken for a live pick target
    assert _xy(r["output"]) == pytest.approx((0.185, -0.025), abs=0.003)


# ---------------------------------------------------------------- the locator's own answer


def _stub_locator(tmp_path, result, exit_code=0):
    """A stand-in for locate_object.py: writes ``result`` (a str is written as is, None
    writes nothing) to --out-json and exits with ``exit_code``."""
    d = tmp_path / "stub"
    d.mkdir(exist_ok=True)
    shutil.copy(SHARED, d / "object_position.py")  # the real tool code, beside the stub
    text = result if isinstance(result, str) or result is None else json.dumps(result)
    (d / "locate_object.py").write_text(
        "import sys\n"
        "out = sys.argv[sys.argv.index('--out-json') + 1]\n"
        f"text = {text!r}\n"
        "if text is not None:\n"
        "    open(out, 'w').write(text)\n"
        "print('stub locator ran', file=sys.stderr)\n"
        f"sys.exit({exit_code})\n"
    )
    return d


def _live_config(tmp_path, **extra):
    cfg = {"calibration": "cal.json", "device": "/dev/video-overhead", "color": "red"} | extra
    path = tmp_path / "live.json"
    path.write_text(json.dumps(cfg))
    return path


ONE = {"status": "ok", "count": 1, "objects": [{"xy_m": [0.2, -0.03]}], "camera_verified": True}


def test_a_live_reading_answers_in_the_simulation_format(tmp_path):
    stub = _stub_locator(tmp_path, ONE)
    env = _camera_env(_live_config(tmp_path)) | {"SO101_LOCALIZATION_DIR": str(stub)}
    assert _run("get_object_position", env) == {"output": "x=0.200, y=-0.030", "success": True}


@pytest.mark.parametrize(
    "verified", [{"camera_verified": False, "image": "old.png"}, {"camera_verified": None},
                 {"camera_verified": "true"}],
)  # fmt: skip
def test_an_unverified_live_lookup_fails_with_no_coordinates(tmp_path, verified):
    """A live config whose locator did not verify the camera gives no position at all, not
    a replay of the device: a replay needs an image named in the config."""
    result = {k: v for k, v in ONE.items() if k != "camera_verified"} | verified
    stub = _stub_locator(tmp_path, result)
    env = _camera_env(_live_config(tmp_path)) | {"SO101_LOCALIZATION_DIR": str(stub)}
    r = _run("get_object_position", env)
    assert r["success"] is False and r["output"].startswith("ERROR: the locator did not verify")
    assert "x=" not in r["output"] and "REPLAY" not in r["output"]


def test_a_replay_names_the_configured_image_not_what_the_locator_claims(tmp_path):
    stub = _stub_locator(tmp_path, ONE | {"camera_verified": False, "image": "elsewhere.png"})
    cfg = _live_config(tmp_path, device=None, image=str(tmp_path / "frame.png"))
    env = _camera_env(cfg) | {"SO101_LOCALIZATION_DIR": str(stub)}
    r = _run("get_object_position", env)
    assert r["success"] is True and r["output"].startswith(f"REPLAY of {tmp_path / 'frame.png'} (")


@pytest.mark.parametrize(
    "result, exit_code, why",
    [
        (ONE, 1, "exit 1"),  # wrote a result, then failed: not a success
        (None, 0, "exit 0"),  # succeeded without a result
        ("{not json", 0, "exit 0"),
        (ONE | {"status": "none"}, 0, "unusable"),
        (ONE | {"objects": [{"xy_m": [0.2]}]}, 0, "unusable"),
        (ONE | {"objects": [{"xy_m": [0.2, float("nan")]}]}, 0, "unusable"),
        (ONE | {"objects": []}, 0, "unusable"),
        (ONE | {"objects": [{"xy_m": [0.2, -0.03]}, {"xy_m": [0.1, 0.0]}]}, 0, "unusable"),
        ([ONE], 0, "unusable"),
    ],
)
def test_coordinates_need_a_successful_locator_and_one_valid_object(tmp_path, result, exit_code,
                                                                    why):  # fmt: skip
    stub = _stub_locator(tmp_path, result, exit_code)
    env = _camera_env(_live_config(tmp_path)) | {"SO101_LOCALIZATION_DIR": str(stub)}
    r = _run("get_object_position", env)
    assert r["success"] is False and r["output"].startswith("ERROR: the object locator failed")
    assert why in r["output"] and "x=" not in r["output"]


# ---------------------------------------------------------------- malformed configs


@pytest.mark.parametrize(
    "cfg, why",
    [
        (None, "JSON object, got NoneType"),
        ([1, 2], "JSON object, got list"),
        ("camera", "JSON object, got str"),
        ({"device": "/dev/video0", "color": "red"}, "calibration"),
        ({"calibration": 3, "device": "/dev/video0", "color": "red"}, "calibration must be"),
        ({"calibration": "c.json", "device": "/dev/video0", "color": "red", "ctrl": "gain=1"},
         "ctrl must be a list"),
        ({"calibration": "c.json", "device": "/dev/video0", "color": "red", "ctrl": [None]},
         "ctrl must be a list"),
        ({"calibration": "c.json", "device": "/dev/video0", "hsv": [[0, 0, 0]]}, "hsv must be"),
        ({"calibration": "c.json", "device": "/dev/video0", "color": "red", "size": "1280x720"},
         "size must be"),
        ({"calibration": "c.json", "device": "/dev/video0", "color": "red",
          "object_height": "0.03"}, "object_height must be"),
        ({"calibration": "c.json", "device": "/dev/video0", "image": "a.png", "color": "red"},
         "not both"),
    ],
)  # fmt: skip
def test_a_malformed_config_is_a_structured_failure(tmp_path, cfg, why):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(cfg))
    stub = _stub_locator(tmp_path, ONE)  # would succeed: the config must stop it first
    env = _camera_env(path) | {"SO101_LOCALIZATION_DIR": str(stub)}
    r = _run("get_object_position", env)
    assert r["success"] is False and why in r["output"]


def test_null_optional_fields_count_as_absent(tmp_path):
    stub = _stub_locator(tmp_path, ONE)
    cfg = _live_config(tmp_path, ctrl=None, include=None, exclude=None, size=None, hsv=None,
                       object_height=None)  # fmt: skip
    env = _camera_env(cfg) | {"SO101_LOCALIZATION_DIR": str(stub)}
    assert _run("get_object_position", env) == {"output": "x=0.200, y=-0.030", "success": True}


def test_an_unexpected_error_still_answers_in_json(tmp_path):
    stub = tmp_path / "missing_dir"  # the locator script does not exist: python exits 2
    env = _camera_env(_live_config(tmp_path)) | {"SO101_LOCALIZATION_DIR": str(stub)}
    r = _run("get_object_position", env)
    assert r["success"] is False and r["output"].startswith("ERROR")


def test_a_crash_inside_the_tool_still_answers_in_json(tmp_path):
    # a config nested too deep to parse raises RecursionError, which no check expects
    deep = tmp_path / "deep.json"
    deep.write_text("[" * 100_000 + "]" * 100_000)
    stub = _stub_locator(tmp_path, ONE)
    env = _camera_env(deep) | {"SO101_LOCALIZATION_DIR": str(stub)}
    r = _run("get_object_position", env)
    assert r["success"] is False and r["output"].startswith("ERROR: get_object_position failed")
