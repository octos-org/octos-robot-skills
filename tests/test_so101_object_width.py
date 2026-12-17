"""pick_at's object_width: the close goal and the fixed jaw's place follow the object's width.

On the real arm (2026-12-16) the jaws pinched by hand read 17.5 % on a 30 mm box, 21.9 % on
its 35 mm side and 27.9 % on a 42 mm round box: about 0.81 % per mm. Holding the 30 mm box at
20 % with the cube's close goal of 14 % tripped the gripper's overload three times in one
carry, and the 42 mm box would be held 14 % short of that goal. ``object_width`` moves the
close goal by that slope, place_at keeps it while carrying and judges an empty gripper by it,
the fixed jaw clears the object's own half-diagonal, and the place's clear check widens with
it. Without object_width everything is as before.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_so101_pick_place import (  # noqa: E402
    NS,
    OBJECT,
    PLACE,
    ObjectBridge,
    _main,
    _moved,
    _place_legs,
    env,  # noqa: F401  (the fixture)
    pick,
    place,
    pp,
)

ROUND = 0.042  # the round box measured on the real arm


def _gripper_goals(node, start=0):
    return [a["joints"]["gripper"] for v, a in node.calls[start:]
            if v == f"{NS}.move_to_joint_state" and "gripper" in a["joints"]]  # fmt: skip


def _picked(env, width=ROUND):  # noqa: F811
    assert pick(ObjectBridge(width=width), env, object_width=width)[1]
    node = ObjectBridge(width=width)
    out, ok = pick(node, env, go=True, object_width=width)
    assert ok, out
    return node


def test_the_close_goal_and_the_jaw_offset_follow_the_width():
    assert pp.close_pct(pp.OBJECT_WIDTH_M) == pp.CLOSE_PCT
    assert pp.jaw_offset(pp.OBJECT_WIDTH_M) == pp.FIXED_JAW_OFFSET_M
    for width, pinched in ((0.030, 17.5), (0.035, 21.9), (0.042, 27.9)):  # by hand, real arm
        assert 3.0 <= pinched - pp.close_pct(width) <= 5.0, width
    assert pp.jaw_offset(ROUND) == pytest.approx(ROUND / 2 * math.sqrt(2) + pp.FIXED_JAW_CLEAR_M)


def test_a_wide_object_at_the_cubes_close_goal_overloads_the_gripper(env):  # noqa: F811
    """The reason for object_width: without it a 42 mm object is squeezed toward 14 %."""
    assert pick(ObjectBridge(width=ROUND), env)[1]
    out, ok = pick(ObjectBridge(width=ROUND), env, go=True)
    assert not ok and "overload" in out, out


def test_object_width_closes_only_a_little_past_the_object(env):  # noqa: F811
    node = _picked(env)
    goal = pp.close_pct(ROUND)
    goals = _gripper_goals(node)
    assert goal in goals and pp.CLOSE_PCT not in goals
    assert node.held and node.joints["gripper"] == pytest.approx(node.held_pct)
    assert 0 < node.held_pct - goal < 5
    holding = json.loads(pp.holding_file().read_text())
    assert holding["object_width"] == ROUND
    assert holding["close_pct"] == pytest.approx(goal)


def test_the_fixed_jaw_comes_down_the_objects_half_diagonal_from_its_middle(env):  # noqa: F811
    out, ok = pick(ObjectBridge(width=ROUND), env, object_width=ROUND)
    assert ok, out
    m = re.search(r"comes down beside it at \(([\d.]+), ([+-][\d.]+)\)", out)
    tcp = (float(m.group(1)), float(m.group(2)))
    assert math.dist(tcp, OBJECT) == pytest.approx(pp.jaw_offset(ROUND), abs=0.0015)
    assert f"closing the gripper to {pp.close_pct(ROUND):.1f} % for 42 mm across" in out


def test_a_go_needs_a_dry_run_of_the_same_width(env):  # noqa: F811
    assert pick(ObjectBridge(width=ROUND), env, object_width=ROUND)[1]
    node = ObjectBridge(width=ROUND)
    out, ok = pick(node, env, go=True, object_width=0.035)
    assert not ok and not _moved(node), out


@pytest.mark.parametrize("width", [0.01, 0.05, float("nan"), "wide", True])
def test_a_width_outside_what_was_measured_is_refused(env, width):  # noqa: F811
    node = ObjectBridge()
    out, ok = pick(node, env, object_width=width)
    assert not ok and "object_width" in out and not _moved(node), out


def test_place_keeps_the_close_goal_while_carrying(env):  # noqa: F811
    node = _picked(env)
    n = len(node.calls)
    assert place(node)[1]
    out, ok = place(node, go=True)
    assert ok, out
    legs = _place_legs(node, n)
    release = next(i for i, j in enumerate(legs) if j["gripper"] > pp.close_pct(ROUND))
    assert release > 0
    assert all(j["gripper"] == pytest.approx(pp.close_pct(ROUND)) for j in legs[:release])


def test_a_wide_object_lands_with_its_middle_on_the_target(env):  # noqa: F811
    """Held against the fixed jaw, its middle is half its own width from the TCP (21 mm
    here, not the cube's 15 mm), and place_at allows for that."""
    node = _picked(env)
    assert place(node)[1]
    out, ok = place(node, go=True)
    assert ok, out
    assert math.dist(node.object, PLACE) < 0.003, node.object  # as for the cube


def test_an_empty_gripper_is_judged_by_the_objects_close_goal(env):  # noqa: F811
    """Closed on nothing the gripper reads its goal: 23.7 % here, above the cube's 15.5 %
    empty threshold, so the cube's threshold would call it holding."""
    node = _picked(env)
    goal = pp.close_pct(ROUND)
    assert goal > pp.EMPTY_GRIPPER_PCT
    node.joints["gripper"] = goal
    holding = json.loads(pp.holding_file().read_text())
    holding["carry"]["gripper"] = goal
    pp.holding_file().write_text(json.dumps(holding))
    out, ok = place(node)
    assert not ok and "closed on nothing" in out


def test_the_place_clear_check_widens_with_the_held_width(env, monkeypatch, tmp_path):  # noqa: F811
    from test_so101_place_clear import CLEAR, _use_stub

    main = _main(env, monkeypatch)
    _use_stub(monkeypatch, tmp_path, CLEAR, 0)
    target = {"x": OBJECT[0], "y": OBJECT[1], "object_width": ROUND}
    assert main.run("pick_at", target, bridge=ObjectBridge(width=ROUND))[1]
    node = ObjectBridge(width=ROUND)
    assert main.run("pick_at", target | {"go": True}, bridge=node)[1]
    out, ok = main.run("place_at", {"x": 0.18, "y": 0.08}, bridge=node)
    assert ok, out
    argv = json.loads((tmp_path / "argv.json").read_text())
    radius = float(argv[argv.index("--clear-radius") + 1])
    assert radius == pytest.approx(0.04 + (ROUND - 0.03) / 2 * math.sqrt(2))


def test_the_manifest_offers_object_width():
    from test_so_arm101_skill import SKILL

    tools = {t["name"]: t for t in json.loads((SKILL / "manifest.json").read_text())["tools"]}
    props = tools["pick_at"]["input_schema"]["properties"]
    assert props["object_width"]["type"] == "number"
    assert "object_width" in tools["pick_at"]["description"]


@pytest.mark.parametrize("width", [0.01, 0.05, float("nan"), "wide", True, None])
def test_a_bad_width_on_a_go_keeps_the_dry_run_and_takes_no_lease(env, width):  # noqa: F811
    """As for object_height: checked before the go claims its dry run or touches the node."""
    import point_at as pa

    assert pick(ObjectBridge(width=ROUND), env, object_width=ROUND)[1]
    node = ObjectBridge(width=ROUND)
    out, ok = pick(node, env, go=True, object_width=width)
    assert not ok and "object_width" in out and node.calls == [], out
    assert pa.dry_run_file("pick_at").exists()
    assert pick(ObjectBridge(width=ROUND), env, go=True, object_width=ROUND)[1]
