"""Short objects are gripped on the node's TCP floor, not refused (decided 2026-12-16).

pick_at grips low in the object (8 mm, at least 3 mm above the node's floor), at most at
half its height. On the real arm a 10 mm box was gripped at 5 mm, the floor itself; the arm
settled at 2.5 mm and the node's floor watch reported below_floor. Short objects are still
gripped there, now on purpose: the grip is never below the floor, the dry run says it is on
the floor, and an object whose top is under 3 mm above that grip is refused.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_so101_pick_place import ObjectBridge, _moved, env, pick, pp  # noqa: E402, F401

ON_FLOOR = "The grip is at the node's TCP floor"


def _grip_height(env, height, floor=0.005):  # noqa: F811
    assert pick(ObjectBridge(floor=floor), env, object_height=height)[1]
    node = ObjectBridge(floor=floor)
    out, ok = pick(node, env, go=True, object_height=height)
    assert ok, out
    return json.loads(pp.holding_file().read_text())["grasp"][2]


def test_a_cube_is_gripped_as_before_with_no_floor_note(env):  # noqa: F811
    out, ok = pick(ObjectBridge(), env)
    assert ok and ON_FLOOR not in out
    assert _grip_height(env, 0.03) == pytest.approx(0.008)


def test_a_10_mm_box_is_gripped_on_the_floor_and_the_dry_run_says_so(env):  # noqa: F811
    out, ok = pick(ObjectBridge(), env, object_height=0.01)
    assert ok and ON_FLOOR in out and "below_floor" in out, out
    assert _grip_height(env, 0.01) == pytest.approx(0.005)


def test_an_8_mm_object_is_gripped_on_the_floor_not_under_it(env):  # noqa: F811
    """Half its height (4 mm) is under the 5 mm floor: the grip goes to the floor."""
    assert _grip_height(env, 0.008) == pytest.approx(0.005)


def test_an_object_too_short_for_the_jaws_is_refused(env):  # noqa: F811
    """7 mm tall: gripped on the 5 mm floor, the jaws would reach only 2 mm of it."""
    node = ObjectBridge()
    out, ok = pick(node, env, object_height=0.007)
    assert not ok and "too short to grip" in out and not _moved(node), out


def test_a_raised_floor_moves_the_grip_up_to_it(env):  # noqa: F811
    """A 3 cm cube under a 20 mm floor: half its height (15 mm) is under it, so the grip is
    on the floor, 10 mm below its top."""
    out, ok = pick(ObjectBridge(floor=0.02), env)
    assert ok and ON_FLOOR in out, out
    assert _grip_height(env, 0.03, floor=0.02) == pytest.approx(0.02)


@pytest.mark.parametrize(("floor", "height"), [(0.005, 0.0079), (0.028, 0.03)])
def test_less_than_the_minimum_overlap_is_refused(env, floor, height):  # noqa: F811
    node = ObjectBridge(floor=floor)
    out, ok = pick(node, env, object_height=height)
    assert not ok and "too short to grip" in out and not _moved(node), out
    assert height - max(floor, height / 2) < pp.MIN_JAW_OVERLAP_M
