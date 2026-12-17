"""place_at checks with the camera that the place target is clear before it moves.

On the real arm (2026-12-05) a target fell on the rim of a plate left on the table, and
the cube was set down on the rim, 35 mm off. The so-arm101 tool now asks the vision model
(through so101-localization's clear check) whether the circle around the target is bare
table, or inside ``onto``, before the dry run and again before the go; a blocked or
unanswered check refuses before anything moves. A stand-in locator answers here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_so101_named_objects import _clear_stub  # noqa: E402
from test_so101_pick_place import (  # noqa: E402
    NS,
    OBJECT,
    PLACE,
    ObjectBridge,
    _main,
    env,  # noqa: F401  (the fixture)
)

CLEAR = {"status": "clear", "clear": True, "what": "", "camera_verified": True}
RIM = {"status": "blocked", "clear": False, "what": "the rim of a red plate",
       "camera_verified": True}  # fmt: skip
SPOT = {"x": PLACE[0], "y": PLACE[1]}


def _use_stub(monkeypatch, tmp_path, result, code):
    """Point the skill at a stand-in locator. Each tool call is its own process in use; here
    the modules imported from an earlier stand-in are dropped so the new one is used."""
    for k, v in _clear_stub(tmp_path, result, code).items():
        monkeypatch.setenv(k, v)
    for mod in ("object_position", "vision_locate"):
        monkeypatch.delitem(sys.modules, mod, raising=False)


def _setup(env, monkeypatch, tmp_path, result, code):  # noqa: F811
    main = _main(env, monkeypatch)
    _use_stub(monkeypatch, tmp_path, result, code)
    return main


def _picked(main):
    """A node holding the object, picked through the skill's main (its bridge id)."""
    target = {"x": OBJECT[0], "y": OBJECT[1]}
    assert main.run("pick_at", target, bridge=ObjectBridge())[1]
    node = ObjectBridge()
    out, ok = main.run("pick_at", target | {"go": True}, bridge=node)
    assert ok, out
    return node


def _moves(node, start=0):
    return [v for v, _ in node.calls[start:] if v == f"{NS}.move_to_joint_state"]


def test_a_blocked_place_is_refused_before_moving(env, monkeypatch, tmp_path):  # noqa: F811
    main = _setup(env, monkeypatch, tmp_path, RIM, 1)
    node = _picked(main)
    n = len(node.calls)
    out, ok = main.run("place_at", SPOT, bridge=node)
    assert not ok and "not clear" in out and "the rim of a red plate" in out
    assert len(node.calls) == n  # not even the dry run's reads
    argv = json.loads((tmp_path / "argv.json").read_text())
    assert float(argv[argv.index("--clear-radius") + 1]) == 0.04  # room for the jaws too
    i = argv.index("--clear-at")
    assert [float(a) for a in argv[i + 1:i + 3]] == list(PLACE)


def test_a_clear_place_goes_on_and_says_it_was_checked(env, monkeypatch, tmp_path):  # noqa: F811
    main = _setup(env, monkeypatch, tmp_path, CLEAR, 0)
    node = _picked(main)
    out, ok = main.run("place_at", SPOT | {"surface_height": 0.006, "onto": "the red plate"},
                       bridge=node)  # fmt: skip
    assert ok and "DRY RUN" in out and "place target checked: clear" in out, out
    argv = json.loads((tmp_path / "argv.json").read_text())
    assert argv[argv.index("--surface-height") + 1] == "0.006"
    assert "--onto=the red plate" in argv  # one token, so a name starting with "-" is safe
    assert float(argv[argv.index("--clear-radius") + 1]) == 0.027  # the cube's footprint
    n = len(node.calls)
    out, ok = main.run("place_at", SPOT | {"surface_height": 0.006, "onto": "the red plate",
                                           "go": True}, bridge=node)  # fmt: skip
    assert ok and _moves(node, n) and not node.torque


def test_the_go_is_checked_again(env, monkeypatch, tmp_path):  # noqa: F811
    """Clear at the dry run, blocked by the go (something put there in between)."""
    main = _setup(env, monkeypatch, tmp_path, CLEAR, 0)
    node = _picked(main)
    assert main.run("place_at", SPOT, bridge=node)[1]
    (tmp_path / "later").mkdir()
    _use_stub(monkeypatch, tmp_path / "later", RIM, 1)
    n = len(node.calls)
    out, ok = main.run("place_at", SPOT | {"go": True}, bridge=node)
    assert not ok and "not clear" in out and not _moves(node, n) and node.torque


def test_an_unusable_check_is_not_clear(env, monkeypatch, tmp_path):  # noqa: F811
    main = _setup(env, monkeypatch, tmp_path, "not json", 1)
    node = _picked(main)
    out, ok = main.run("place_at", SPOT, bridge=node)
    assert not ok and "not clear" in out and "clear check failed" in out


def test_check_clear_false_skips_it_and_says_so(env, monkeypatch, tmp_path):  # noqa: F811
    main = _setup(env, monkeypatch, tmp_path, RIM, 1)
    node = _picked(main)
    out, ok = main.run("place_at", SPOT | {"check_clear": False}, bridge=node)
    assert ok and "not checked: check_clear false" in out
    assert not (tmp_path / "argv.json").exists()


def test_without_a_camera_there_is_nothing_to_check(env, monkeypatch):  # noqa: F811
    main = _main(env, monkeypatch)
    monkeypatch.delenv("SO101_OBJECT_CAMERA", raising=False)
    node = _picked(main)
    out, ok = main.run("place_at", SPOT, bridge=node)
    assert ok and "not checked: no camera configured" in out


def test_a_bad_check_clear_is_an_error(env, monkeypatch, tmp_path):  # noqa: F811
    main = _setup(env, monkeypatch, tmp_path, CLEAR, 0)
    out, ok = main.run("place_at", SPOT | {"check_clear": "yes"}, bridge=ObjectBridge())
    assert not ok and "check_clear must be true or false" in out


@pytest.mark.parametrize(
    ("result", "code", "why"),
    [
        (CLEAR, 1, "not clear"),  # the locator failed, whatever its file says
        (RIM | {"clear": False, "what": ""}, 0, "not clear"),  # exit 0 but not clear
        ({k: v for k, v in CLEAR.items() if k != "camera_verified"}, 0, "clear check failed"),
    ],
)
def test_only_a_verified_clear_answer_is_clear(env, monkeypatch, tmp_path, result, code, why):  # noqa: F811
    main = _setup(env, monkeypatch, tmp_path, result, code)
    node = _picked(main)
    out, ok = main.run("place_at", SPOT, bridge=node)
    assert not ok and why in out, out


# ---------------------------------------------------------------- review fixes (#29)


def test_a_go_cannot_drop_the_check_its_dry_run_made(env, monkeypatch, tmp_path):  # noqa: F811
    main = _setup(env, monkeypatch, tmp_path, CLEAR, 0)
    node = _picked(main)
    assert main.run("place_at", SPOT, bridge=node)[1]  # dry run, checked
    n = len(node.calls)
    out, ok = main.run("place_at", SPOT | {"go": True, "check_clear": False}, bridge=node)
    assert not ok and "dry run" in out and not _moves(node, n), out


def test_a_go_cannot_change_what_it_places_onto(env, monkeypatch, tmp_path):  # noqa: F811
    main = _setup(env, monkeypatch, tmp_path, CLEAR, 0)
    node = _picked(main)
    plate = SPOT | {"surface_height": 0.006, "onto": "the red plate"}
    assert main.run("place_at", plate, bridge=node)[1]
    n = len(node.calls)
    out, ok = main.run("place_at", plate | {"go": True, "onto": "the blue bowl"}, bridge=node)
    assert not ok and "dry run" in out and not _moves(node, n), out


def test_the_command_line_runs_the_same_clear_check(env, monkeypatch, tmp_path):  # noqa: F811
    import pick_place as pp

    main = _setup(env, monkeypatch, tmp_path, RIM, 1)
    node = _picked(main)
    argv = ["place_at", "--x", str(PLACE[0]), "--y", str(PLACE[1])]
    assert pp.main(argv, bridge=node) == 1  # refused: the camera says the rim is there
    assert (tmp_path / "argv.json").exists()
    assert pp.main([*argv, "--no-check-clear"], bridge=node) == 0  # skipped, and said so


@pytest.mark.parametrize(
    ("args", "why"),
    [
        ({"x": float("nan")}, "numeric x and y"),
        ({"y": float("inf")}, "numeric x and y"),
        ({"surface_height": 0.05}, "surface_height"),
        ({"surface_height": "high"}, "surface_height"),
        ({"onto": ""}, "onto"),
        ({"onto": 3}, "onto"),
        ({"check_clear": "yes"}, "check_clear"),
    ],
)
def test_bad_place_arguments_cost_no_camera_frame(env, monkeypatch, tmp_path, args, why):  # noqa: F811
    main = _setup(env, monkeypatch, tmp_path, CLEAR, 0)
    node = _picked(main)
    out, ok = main.run("place_at", SPOT | args, bridge=node)
    assert not ok and why in out, out
    assert not (tmp_path / "argv.json").exists()


def test_nothing_held_costs_no_camera_frame(env, monkeypatch, tmp_path):  # noqa: F811
    main = _setup(env, monkeypatch, tmp_path, CLEAR, 0)
    out, ok = main.run("place_at", SPOT, bridge=ObjectBridge())
    assert not ok and "nothing is held" in out
    assert not (tmp_path / "argv.json").exists()


def _loc():
    """The real locate_object (not a stand-in from _clear_stub), loaded from its file."""
    import importlib.util

    path = (Path(__file__).resolve().parents[1] / "skills" / "so101-localization" / "scripts"
            / "locate_object.py")  # fmt: skip
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("locate_object_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_circle_not_wholly_in_view_or_in_the_search_area_is_not_clear():
    import numpy as np

    lo = _loc()
    edge = [(700.0, 400.0), (600.0, 400.0), (650.0, 350.0), (650.0, 450.0)]
    assert lo._circle_unseen((650.0, 400.0), edge, 1280, 720, [], []) is None
    off = [(1300.0, 400.0), *edge[1:]]
    assert "outside the camera's view" in lo._circle_unseen((650.0, 400.0), off, 1280, 720, [], [])
    area = [np.array([[550, 300], [690, 300], [690, 500], [550, 500]], np.int32)]
    assert "outside the search area" in lo._circle_unseen((650.0, 400.0), edge, 1280, 720, [], area)
    arm = [np.array([[600, 350], [700, 350], [700, 450], [600, 450]], np.int32)]
    assert "excluded area" in lo._circle_unseen((650.0, 400.0), edge, 1280, 720, arm, [])


@pytest.mark.parametrize("fails", ["off the plane", "singular"])
def test_pixel_of_says_so_when_it_cannot_invert(fails):
    lo = _loc()

    class Cal:
        image_size = (1280, 720)

        def xy(self, u, v, z):
            if fails == "off the plane":
                raise ValueError("the ray does not reach the plane")
            return (0.2, 0.0)  # every pixel the same point: a singular Jacobian

    with pytest.raises(SystemExit, match="could not be found in the calibrated image"):
        lo.pixel_of(Cal(), 0.21, 0.01, 0.0)


def test_a_bad_onto_is_refused_before_the_camera(tmp_path):
    lo = _loc()
    with pytest.raises(SystemExit, match="--onto"):
        lo.main(["--calibration", str(tmp_path / "none.json"), "--device", "/dev/nonexistent",
                 "--clear-at", "0.2", "0.0", "--onto", "   "])  # fmt: skip


def test_the_clear_check_gets_the_cameras_search_areas(env, monkeypatch, tmp_path):  # noqa: F811
    """camera_place_clear forwards the config's include and exclude polygons, as a lookup
    does, so the circle is judged against the same search area."""
    import os

    main = _setup(env, monkeypatch, tmp_path, CLEAR, 0)
    cfg_path = Path(os.environ["SO101_OBJECT_CAMERA"])
    cfg = json.loads(cfg_path.read_text())
    area, arm = "500,300 900,300 900,650 500,650", "620,600 760,600 760,720 620,720"
    cfg |= {"include": [area], "exclude": [arm]}
    cfg_path.write_text(json.dumps(cfg))
    node = _picked(main)
    assert main.run("place_at", SPOT, bridge=node)[1]
    argv = json.loads((tmp_path / "argv.json").read_text())
    assert argv[argv.index("--include") + 1] == area
    assert argv[argv.index("--exclude") + 1] == arm
