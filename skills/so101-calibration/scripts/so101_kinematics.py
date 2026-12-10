"""SO-101 forward kinematics and a vertical-gripper position solver for the calibration skill.

Pure computation, no hardware. The joint chain is the one the so-arm101 node uses for its
TCP floor check (so-arm101-dora-node ``so_arm101_node/kinematics.py``, from the official
SO101 new-calibration URDF, TheRobotStudio/SO-ARM100 commit 7629d2ad, Apache-2.0), so tip
heights computed here agree with the node's. Frame: ``base_link``, metres, z = 0 at the
arm's mounting surface. The gripper frame's z axis points out of the gripper.

Joint angles are in degrees (the node's units). ``solve_vertical`` finds pan, lift, elbow and
wrist flex that put the gripper tip at (x, y, z) pointing straight down, with wrist roll
fixed; it is a small damped least-squares solver for the calibration poses, not the general
IK of Phase 3.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

BODY_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")

# (joint, xyz, rpy) parent -> child, base_link ... gripper_frame_link (same as the node).
CHAIN: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float]], ...] = (
    ("shoulder_pan", (0.0388353, -8.97657e-09, 0.0624), (3.14159, 4.18253e-17, -3.14159)),
    ("shoulder_lift", (-0.0303992, -0.0182778, -0.0542), (-1.5708, -1.5708, 0.0)),
    ("elbow_flex", (-0.11257, -0.028, 1.73763e-16), (-3.63608e-16, 8.74301e-16, 1.5708)),
    ("wrist_flex", (-0.1349, 0.0052, 3.62355e-17), (4.02456e-15, 8.67362e-16, -1.5708)),
    ("wrist_roll", (5.55112e-17, -0.0611, 0.0181), (1.5708, 0.0486795, 3.14159)),
    ("gripper_frame_joint", (-0.0079, -0.000218121, -0.0981274), (0.0, 3.14159, 0.0)),
)

# The node's TCP floor check (motion.check_tcp_floor): tolerance and samples along a move.
TCP_FLOOR_TOLERANCE_M = 0.002
PATH_SAMPLES = 24


def _origin(xyz: tuple[float, float, float], rpy: tuple[float, float, float]) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = (
        math.cos(r),
        math.sin(r),
        math.cos(p),
        math.sin(p),
        math.cos(y),
        math.sin(y),
    )
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr, xyz[0]],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr, xyz[1]],
            [-sp, cp * sr, cp * cr, xyz[2]],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )


def _rot_z(q: float) -> np.ndarray:
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)


_ORIGINS = {name: _origin(xyz, rpy) for name, xyz, rpy in CHAIN}


def fk(joints_deg: dict[str, float]) -> np.ndarray:
    """4x4 pose of the gripper frame in base_link for body joint angles in degrees."""
    t = np.eye(4)
    for name, _, _ in CHAIN:
        t = t @ _ORIGINS[name]
        if name in BODY_JOINTS:
            t = t @ _rot_z(math.radians(joints_deg[name]))
    return t


def tip_xyz(joints_deg: dict[str, float]) -> list[float]:
    return [float(v) for v in fk(joints_deg)[:3, 3]]


def lowest_on_path(start: dict[str, float], goal: dict[str, float]) -> float:
    """Lowest tip z on the joint-space line start -> goal (the node samples the same line)."""
    full = dict(start) | goal
    lowest = tip_xyz(start)[2]
    for i in range(1, PATH_SAMPLES + 1):
        s = i / PATH_SAMPLES
        z = tip_xyz({j: start[j] + (full[j] - start[j]) * s for j in BODY_JOINTS})[2]
        lowest = min(lowest, z)
    return lowest


def floor_problem(
    start: dict[str, float], goal: dict[str, float], floor_m: float | None, rest: dict[str, float]
) -> str | None:
    """The node's floor rule, for checking a whole route before any move."""
    if floor_m is None:
        return None
    full = dict(start) | goal
    start_z = tip_xyz(start)[2]
    limit = min(floor_m, start_z) - TCP_FLOOR_TOLERANCE_M
    if all(abs(full[j] - rest[j]) < 1e-6 for j in BODY_JOINTS):
        limit = min(limit, tip_xyz(rest)[2] - TCP_FLOOR_TOLERANCE_M)
    lowest = lowest_on_path(start, goal)
    if lowest < limit:
        return (
            f"tip would reach z = {lowest * 1000:.1f} mm, below the {floor_m * 1000:.0f} mm floor"
        )
    return None


def bounds_problem(
    pose: dict[str, float],
    bounds: dict[str, list[float]],
    margin_deg: float,
    rest: dict[str, float],
) -> str | None:
    """The node's joint rule: inside the calibrated range minus the margin.

    The rest pose is always allowed, as in the node.
    """
    for j in BODY_JOINTS:
        lo, hi = bounds[j]
        v = pose[j]
        if not lo <= v <= hi:
            return f"{j} = {v:.1f} is outside [{lo:.1f}, {hi:.1f}]"
        if not (lo + margin_deg <= v <= hi - margin_deg) and abs(v - rest[j]) > 1e-6:
            return f"{j} = {v:.1f} is within {margin_deg:.0f} deg of its limit [{lo:.1f}, {hi:.1f}]"
    return None


def solve_vertical(
    target_xyz: tuple[float, float, float],
    seed: dict[str, float],
    *,
    wrist_roll: float | None = None,
    max_iters: int = 200,
    pos_tol_m: float = 0.0025,
    min_down: float = 0.94,
) -> dict[str, float]:
    """Joint angles (deg) that put the tip at target_xyz with the gripper pointing down.

    Damped least squares over pan, lift, elbow and wrist flex; wrist roll stays fixed.
    Raises ValueError when the target is not reached within pos_tol_m (Google's 2.5 mm) or
    the gripper's z axis is not within acos(min_down) of straight down (Google's 0.94).
    """
    free = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
    q = {j: float(seed[j]) for j in BODY_JOINTS}
    if wrist_roll is not None:
        q["wrist_roll"] = float(wrist_roll)
    target = np.asarray(target_xyz, dtype=float)
    down = np.array([0.0, 0.0, -1.0])
    weight = 0.1  # metres per unit of direction error

    def residual(qq: dict[str, float]) -> np.ndarray:
        t = fk(qq)
        return np.concatenate([t[:3, 3] - target, weight * (t[:3, 2] - down)])

    # Levenberg-Marquardt in radians, with an adaptive damping factor.
    lam = 1e-3
    r = residual(q)
    cost = float(r @ r)
    for _ in range(max_iters):
        if cost < 1e-12:
            break
        jac = np.zeros((6, len(free)))
        for k, j in enumerate(free):
            dq = dict(q)
            dq[j] += math.degrees(1e-6)
            jac[:, k] = (residual(dq) - r) / 1e-6
        jtj = jac.T @ jac
        step = np.linalg.solve(jtj + lam * np.diag(np.diag(jtj) + 1e-9), -jac.T @ r)
        trial = dict(q)
        for k, j in enumerate(free):
            trial[j] += math.degrees(float(step[k]))
        r_trial = residual(trial)
        cost_trial = float(r_trial @ r_trial)
        if cost_trial < cost:
            q, r, cost, lam = trial, r_trial, cost_trial, max(lam / 3, 1e-9)
        else:
            lam = min(lam * 10, 1e6)
    t = fk(q)
    pos_err = float(np.linalg.norm(t[:3, 3] - target))
    if pos_err > pos_tol_m:
        raise ValueError(
            f"no vertical pose reaches ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}): "
            f"residual {pos_err * 1000:.1f} mm"
        )
    if -float(t[2, 2]) < min_down:
        raise ValueError(
            f"pose at ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f}) is not vertical"
        )
    return {j: round(q[j], 3) for j in BODY_JOINTS}


def describe(pose: dict[str, Any]) -> str:
    return ", ".join(f"{j} {float(pose[j]):.1f}" for j in BODY_JOINTS)
