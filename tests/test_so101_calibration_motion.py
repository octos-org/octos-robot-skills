"""Tests for the calibration skill's motion parts (Part B no-touch check, Part C sweep).

A fake bridge stands in for the so-arm101 node: it applies the node's rules (joint margins,
TCP floor along the path, planning blockers) with the skill's copy of the kinematics, and can
simulate a table above the mounting surface, failed moves and detector misses. The real node
was exercised through the real bridge separately (simulated servos); see the PR description.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "so101-calibration" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import handeye_sweep  # noqa: E402
import so101_kinematics as kin  # noqa: E402
import verify_table  # noqa: E402
from so101_route import NS, RouteAbort, Session  # noqa: E402

REST = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -88.5,
    "elbow_flex": 92.0,
    "wrist_flex": 64.5,
    "wrist_roll": 0.0,
    "gripper": 12.0,
}
BOUNDS = {j: [-110.0, 110.0] for j in kin.BODY_JOINTS} | {"gripper": [0.0, 100.0]}
ACQUIRE, RELEASE = "robot.acquire_control", "robot.release_control"
# The node's motion lease: the verbs it reserves to the owner, and the plans that report it.
LEASED = {f"{NS}.{v}" for v in ("enable_torque", "disable_torque", "move_to_joint_state",
                                "move_to_named")}  # fmt: skip
PLANS = {f"{NS}.plan_joint_state", f"{NS}.plan_named"}


class FakeBridge:
    """The node's tools over a perfect arm, with optional faults."""

    def __init__(
        self,
        *,
        plan=True,
        table_z=None,
        fail_leg=None,
        floor=0.005,
        stop_mode="ok",
        enable_lost=False,
        refuse_return=False,
        enable_partial=False,
        lease=True,
        robot_id="so101-test",
        clock=None,
    ):
        self.joints = dict(REST)
        self.torque = False
        self.calls: list[tuple[str, dict]] = []
        self.plan_verbs = plan
        self.table_z = table_z  # a surface above the mounting plane: the tip stops on it
        self.fail_leg = fail_leg  # fail the n-th move_to_joint_state
        self.floor = floor
        self.moves = 0
        self.contact = False
        self.stop_mode = stop_mode  # "ok" | "hardware_error" | "transport"
        self.enable_lost = enable_lost  # the node powers the arm, but the reply is lost
        self.refuse_return = refuse_return  # plan_named rest is refused
        self.hold_confirmed = True
        self.enable_partial = enable_partial  # enable fails partway: the node reports torque off
        self.on_enable = None  # test hook, called when enable_torque arrives
        self.lease = lease  # the node grants motion leases (robot.acquire_control)
        self.robot_id = robot_id  # as the node advertises it (None: not advertised)
        self.lease_id = None  # the lease held now
        self.leases = 0
        self.tokens: list[tuple[str, str | None]] = []  # (verb, lease_id it carried)
        # With a clock, the lease lapses as on the node: ttl_s after the last accepted
        # motion command or renewal (state reads and plans do not renew it).
        self.clock = clock
        self.lease_ttl_s = None
        self.lease_expires = None
        self.lapses = 0

    def call(self, verb, **args):
        token = None if verb in (ACQUIRE, RELEASE) else args.pop("lease_id", None)
        self.calls.append((verb, args))
        self.tokens.append((verb, token))
        name = verb.removeprefix(f"{NS}.")
        handler = getattr(self, "do_" + name.replace(".", "_"), None)
        if handler is None or (verb in (ACQUIRE, RELEASE) and not self.lease):
            return {"ok": False, "code": "VERB_UNKNOWN", "msg": f"verb {verb!r} not in advert"}
        if self.lease_id is not None and self.clock and self.clock() > self.lease_expires:
            self.lease_id, self.lapses = None, self.lapses + 1
        held = self.lease_id
        if token is not None and token != held:
            return {"ok": False, "code": "LEASE_EXPIRED", "msg": "not held", "data": {}}
        if verb in LEASED and held is not None and token != held:
            return {"ok": False, "code": "CONTROLLER_BUSY", "msg": "leased to 'other'", "data": {}}
        r = handler(**args)
        if verb in LEASED and held is not None and token == held and r.get("ok"):
            self._renew()
        if verb in PLANS and held is not None and token != held and r.get("ok"):
            r["data"]["blockers"] = [*r["data"].get("blockers", []), "CONTROLLER_BUSY"]
        return r

    def _renew(self, ttl_s=None):
        self.lease_ttl_s = ttl_s or self.lease_ttl_s or 30.0
        if self.clock:
            self.lease_expires = self.clock() + self.lease_ttl_s

    def do_robot_acquire_control(self, arm=None, holder=None, ttl_s=None, lease_id=None):
        if lease_id is not None:  # a renewal
            if lease_id != self.lease_id:
                return {"ok": False, "code": "LEASE_EXPIRED", "msg": "not held", "data": {}}
            self._renew(ttl_s)
            return self.ok({"lease_id": lease_id, "ttl_s": self.lease_ttl_s})
        if self.lease_id is not None:
            msg = f"arm {arm} is leased to 'point_at' for 29.0 s more"
            return {"ok": False, "code": "CONTROLLER_BUSY", "msg": msg, "data": {}}
        self.leases += 1
        self.lease_id = f"lease-{self.leases}"
        self._renew(ttl_s)
        return self.ok({"lease_id": self.lease_id, "arms": ["arm"], "holder": holder,
                        "ttl_s": ttl_s, "expires_in_s": ttl_s})  # fmt: skip

    def do_robot_release_control(self, lease_id=None):
        if lease_id is None or lease_id != self.lease_id:
            return {"ok": False, "code": "LEASE_EXPIRED", "msg": "not held", "data": {}}
        self.lease_id = None
        return self.ok({"released": ["arm"]})

    def ok(self, data=None):
        return {"ok": True, "code": "0", "msg": "", "data": data or {}}

    def do_robot_get_capabilities(self):
        verbs = [
            "robot.get_capabilities",
            f"{NS}.get_joint_state",
            f"{NS}.move_to_joint_state",
            f"{NS}.move_to_named",
            f"{NS}.enable_torque",
            f"{NS}.disable_torque",
            f"{NS}.stop",
        ]
        if self.plan_verbs:
            verbs += [f"{NS}.plan_joint_state", f"{NS}.plan_named"]
        advert = {
            "robot_id": self.robot_id,
            "arms": {"arm": {"bounds": BOUNDS}},
            "named_poses": {"rest": REST},
            "limits": {"joint_margin_deg": 5.0, "tcp_floor_m": self.floor},
            "commands": [{"verb": v} for v in verbs],
        }
        if self.lease:
            advert["commands"] += [{"verb": ACQUIRE}, {"verb": RELEASE}]
            advert["control"] = {"param": "lease_id", "gated": sorted(LEASED)}
        return self.ok(advert)

    def do_get_joint_state(self, arm="arm"):
        load = 6.0 + (25.0 if self.contact else 0.0)
        loads = {j: load / 3 for j in ("shoulder_lift", "elbow_flex", "wrist_flex")}
        return self.ok(
            {
                "arms": {
                    "arm": {
                        "joints": dict(self.joints),
                        "torque": self.torque,
                        "moving": not self.hold_confirmed,
                        "hold_confirmed": self.hold_confirmed,
                        "load": loads | {"shoulder_pan": 0.0},
                    }
                }
            }
        )

    def _rules(self, goal):
        full = self.joints | goal
        return kin.bounds_problem(full, BOUNDS, 5.0, REST) or kin.floor_problem(
            self.joints, full, self.floor, REST
        )

    def do_plan_joint_state(self, arm="arm", joints=None, speed_deg_s=None):
        why = self._rules(joints)
        if why:
            return {"ok": False, "code": "LIMIT_VIOLATION", "msg": why, "data": {}}
        # like the node: the plan starts from the joints it reads now
        return self.ok({"start": dict(self.joints),
                        "blockers": [] if self.torque else ["NOT_ENABLED"]})  # fmt: skip

    def do_move_to_joint_state(self, arm="arm", joints=None, speed_deg_s=None):
        self.moves += 1
        if self.fail_leg == self.moves:
            return {"ok": False, "code": "TRACKING_ERROR", "msg": "lagging", "data": {}}
        if not self.torque:
            return {"ok": False, "code": "NOT_ENABLED", "msg": "", "data": {}}
        why = self._rules(joints)
        if why:
            return {"ok": False, "code": "LIMIT_VIOLATION", "msg": why, "data": {}}
        goal = self.joints | joints
        self.contact = self.table_z is not None and kin.tip_xyz(goal)[2] < self.table_z
        if not self.contact:  # on contact the tip stays on the surface (stall + load)
            self.joints = goal
        return self.ok({"joints": dict(self.joints)})

    def do_plan_named(self, arm="arm", name=None):
        if self.refuse_return:
            return {"ok": False, "code": "LIMIT_VIOLATION", "msg": "return refused", "data": {}}
        return self.ok({"blockers": [] if self.torque else ["NOT_ENABLED"]})

    def do_move_to_named(self, arm="arm", name=None):
        if not self.torque:
            return {"ok": False, "code": "NOT_ENABLED", "msg": "", "data": {}}
        self.joints, self.contact = dict(REST), False
        return self.ok({"joints": dict(self.joints)})

    def do_enable_torque(self, arm="arm"):
        if self.on_enable:
            self.on_enable()
        if self.enable_partial:  # one servo powered, five limp: the node reports torque off
            msg = "torque enable failed on servo 3"
            return {"ok": False, "code": "HARDWARE_ERROR", "msg": msg, "data": {}}
        self.torque = True
        if self.enable_lost:
            raise RouteAbort("bridge at http://fake not reachable: timed out")  # as Bridge.call
        return self.ok({"holding": {"arm": dict(self.joints)}})

    def do_disable_torque(self, arm="arm"):
        self.torque = False
        return self.ok()

    def do_stop(self, arm=None):
        if self.stop_mode == "transport":
            raise RouteAbort("bridge at http://fake not reachable: connection refused")
        if self.stop_mode == "hardware_error":
            self.hold_confirmed = False
            return {
                "ok": False,
                "code": "HARDWARE_ERROR",
                "msg": "the hold write failed",
                "data": {"failed": {"arm": "transport error"}},
            }
        return self.ok({"stopped": [], "failed": {}})

    def verbs(self):
        return [v.removeprefix(f"{NS}.") for v, _ in self.calls]


@pytest.fixture(autouse=True)
def _in_tmp_dir(tmp_path, monkeypatch):
    """The scripts' default outputs (data/stage5/...) are relative: keep them out of the repo."""
    monkeypatch.chdir(tmp_path)


K = np.array([[683.5, 0, 649.3], [0, 681.6, 344.3], [0, 0, 1]])
_R = cv2.Rodrigues(np.array([0.05, -0.03, 0.2]))[0] @ np.array(
    [[0.0, -1, 0], [-1, 0, 0], [0, 0, -1]]
)
RVEC, TVEC = cv2.Rodrigues(_R)[0], -_R @ np.array([0.19, -0.02, 0.75])


DEVICE = "/dev/v4l/by-id/usb-fake-overhead-video-index0"


def _table_file(path, status="clear", clear=0.0091):
    path.write_text(
        json.dumps(
            {
                "status": status,
                "clear_down_to_m": clear if status == "clear" else None,
                "contact_z_m": None if status == "clear" else 0.015,
            }
        )
    )
    return path


def _intrinsics(path, device=DEVICE, size=(1280, 720)):
    path.write_text(
        json.dumps(
            {
                "model": "standard",
                "camera_matrix": K.tolist(),
                "dist_coeffs": [0.0] * 5,
                "image_size": list(size),
                "device": device,
            }
        )
    )
    return path


def _sweep_args(tmp_path, *extra, table=None, camera=None, device=DEVICE):
    table = table or _table_file(tmp_path / "table_height.json")
    camera = camera or _intrinsics(tmp_path / "camera_overhead.json")
    return [
        "--go",
        "--z-table",
        "0",
        "--table",
        str(table),
        "--device",
        device,
        "--camera",
        str(camera),
        "--out-dir",
        str(tmp_path),
        "--calibration",
        str(tmp_path / "cal.json"),
        "--mount-z-offset",
        "0.075",
        *extra,
    ]


def _logs(tmp_path, kind="sweep"):
    return sorted(tmp_path.glob(f"handeye_{kind}_*.jsonl"))


def _no_settle(monkeypatch):
    import so101_route

    monkeypatch.setattr(so101_route.time, "sleep", lambda s: None)
    monkeypatch.setattr(verify_table, "settle", lambda s: None)
    monkeypatch.setattr(handeye_sweep, "settle", lambda s: None)


# ---------------------------------------------------------------- kinematics


def test_fk_matches_the_node():
    node_kin = pytest.importorskip("so_arm101_node.kinematics")
    rng = np.random.default_rng(0)
    for _ in range(100):
        j = {n: float(v) for n, v in zip(kin.BODY_JOINTS, rng.uniform(-110, 110, 5))}
        assert kin.tip_xyz(j) == pytest.approx(list(node_kin.tcp_position(j)), abs=1e-12)


def test_every_calibration_pose_is_solved_vertical():
    seed = handeye_sweep.SEED | {"wrist_roll": 0.0}
    for dz in handeye_sweep.CLEARANCES_M:
        for x, y in handeye_sweep.GRID_XY_M:
            t = kin.fk(kin.solve_vertical((x, y, dz), seed))
            assert np.linalg.norm(t[:3, 3] - [x, y, dz]) < 1e-4 and t[2, 2] < -0.999
    with pytest.raises(ValueError, match="no vertical pose"):
        kin.solve_vertical((0.6, 0.0, 0.035), seed)


def test_route_rules_match_the_node():
    hover = kin.solve_vertical((0.2, 0.0, 0.04), handeye_sweep.SEED | {"wrist_roll": 0.0})
    low = kin.solve_vertical((0.2, 0.0, 0.002), handeye_sweep.SEED | {"wrist_roll": 0.0})
    assert kin.floor_problem(hover, low, 0.005, REST) and "below" in kin.floor_problem(
        hover, low, 0.005, REST
    )
    assert kin.floor_problem(hover, low, None, REST) is None
    assert kin.bounds_problem(hover | {"elbow_flex": 108.0}, BOUNDS, 5.0, REST)


# ---------------------------------------------------------------- start conditions


def test_a_node_without_planning_is_refused_before_anything_moves():
    fake = FakeBridge(plan=False)
    with pytest.raises(RouteAbort, match="upgrade"):
        Session.connect(fake)
    assert fake.moves == 0 and not fake.torque


@pytest.mark.parametrize("setup", ["torque_on", "off_rest"])
def test_parts_start_only_at_rest_with_torque_off(setup):
    fake = FakeBridge()
    if setup == "torque_on":
        fake.torque = True
    else:
        fake.joints["shoulder_lift"] = -60.0
    assert verify_table.main(["--go"], bridge=fake) == 1
    assert fake.moves == 0


# ---------------------------------------------------------------- Part B


def test_part_b_dry_run_moves_nothing(capsys):
    fake = FakeBridge()
    assert verify_table.main([], bridge=fake) == 0
    assert "DRY-RUN" in capsys.readouterr().out
    assert not {"move_to_joint_state", "enable_torque", "move_to_named"} & set(fake.verbs())


def test_part_b_without_contact_records_clearance(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    fake = FakeBridge()
    out = tmp_path / "table.json"
    assert verify_table.main(["--go", "--out", str(out)], bridge=fake) == 0
    result = json.loads(out.read_text())
    assert result["status"] == "clear" and result["contact_detected"] is False
    assert result["clear_down_to_m"] == pytest.approx(0.009, abs=0.0005)
    assert "z_table_m" not in result  # a bound, not a measured height
    assert (
        min(p["z_cmd_m"] for p in result["probes"])
        >= fake.floor + verify_table.FLOOR_MARGIN_M - 1e-9
    )
    verbs = fake.verbs()
    moves = [k for k, v in enumerate(verbs) if v == "move_to_joint_state"]
    assert all(verbs[k - 1] == "plan_joint_state" for k in moves)  # every leg planned first
    assert verbs[-3:] == ["plan_named", "move_to_named", "disable_torque"] and not fake.torque


def test_part_b_detects_a_table_above_the_mounting_surface(tmp_path, monkeypatch, capsys):
    _no_settle(monkeypatch)
    fake = FakeBridge(table_z=0.0135)
    out = tmp_path / "table.json"
    assert verify_table.main(["--go", "--out", str(out)], bridge=fake) == 2
    result = json.loads(out.read_text())
    assert result["status"] == "contact" and result["contact_z_m"] == pytest.approx(
        0.015, abs=0.002
    )
    assert result["clear_down_to_m"] is None
    assert "CONTACT" in capsys.readouterr().out
    assert fake.verbs()[-1] == "disable_torque" and fake.joints == REST  # backed off to rest


def test_part_b_failed_move_stops_and_leaves_the_arm_holding(tmp_path, monkeypatch, capsys):
    _no_settle(monkeypatch)
    fake = FakeBridge(fail_leg=4)
    assert verify_table.main(["--go", "--out", str(tmp_path / "t.json")], bridge=fake) == 1
    assert "holding" in capsys.readouterr().out
    verbs = fake.verbs()
    assert "stop" in verbs and "disable_torque" not in verbs and fake.torque
    assert json.loads((tmp_path / "t.json").read_text())["status"] == "aborted"


def test_part_b_ctrl_c_stops(monkeypatch, capsys):
    _no_settle(monkeypatch)
    fake = FakeBridge()
    real = fake.do_move_to_joint_state
    calls = {"n": 0}

    def interrupted(**kw):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return real(**kw)

    fake.do_move_to_joint_state = interrupted
    assert verify_table.main(["--go"], bridge=fake) == 1
    assert "stop" in fake.verbs() and fake.torque


def test_part_b_contact_rules():
    base = [{"z_meas_m": 0.03 - 0.003 * k, "sag_m": 0.0001, "load_pct": 6.0} for k in range(4)]
    nxt = {"z_meas_m": 0.018, "sag_m": 0.0001, "load_pct": 6.0}
    assert verify_table.contact_check([*base, nxt]) is None
    assert "sag" in verify_table.contact_check([*base, nxt | {"sag_m": 0.004}])
    assert "load" in verify_table.contact_check([*base, nxt | {"load_pct": 20.0}])
    stall = [*base, nxt, nxt | {"z_meas_m": 0.0178}, nxt | {"z_meas_m": 0.0177}]
    assert "stopped" in verify_table.contact_check(stall)


# ---------------------------------------------------------------- Part C


def _camera(fake, miss_from=None, noise=0.5):
    rng = np.random.default_rng(0)

    def locate(pose_idx):
        if miss_from is not None and pose_idx >= miss_from:
            return None
        uv, _ = cv2.projectPoints(np.array([kin.tip_xyz(fake.joints)]), RVEC, TVEC, K, np.zeros(5))
        return {
            "marker_uv_px": (uv.reshape(2) + rng.normal(0, noise, 2)).tolist(),
            "image_size": [1280, 720],
        }

    return locate


def test_part_c_dry_run_moves_nothing(capsys):
    fake = FakeBridge()
    table = _table_file(Path("table.json"))
    assert (
        handeye_sweep.main(["--z-table", "0", "--table", str(table), "--no-camera"], bridge=fake)
        == 0
    )
    assert "18 grid poses" in capsys.readouterr().out
    assert "move_to_joint_state" not in fake.verbs()


def test_part_c_sweep_and_fit(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    fake = FakeBridge()
    cal = tmp_path / "cal.json"
    code = handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=_camera(fake))
    assert code == 0
    result = json.loads(cal.read_text())
    assert (
        result["acceptance"]["passed"]
        and result["num_samples"] == 18
        and result["image_size"] == [1280, 720]
    )
    (log,) = _logs(tmp_path)
    events = [json.loads(line) for line in log.read_text().splitlines()]
    kinds = [e["event"] for e in events]
    assert kinds[0] == "start" and kinds[-1] == "end" and kinds.count("calibration_sample") == 18
    assert events[0]["camera"]["intrinsics_sha256"] and events[0]["table_status"] == "clear"
    assert result["samples_file"] == str(log)
    assert fake.verbs()[-3:] == ["plan_named", "move_to_named", "disable_torque"]


def test_part_c_sweep_saves_its_reference_frame_before_moving(tmp_path, monkeypatch):
    """The frame that checks the camera is kept beside the log, with its sha256 in the start
    event: table points are later accepted only from this camera position."""
    import hashlib

    import numpy as np

    _no_settle(monkeypatch)
    fake = FakeBridge()
    frame = (np.arange(720 * 1280, dtype=np.uint32) % 251).astype(np.uint8).reshape(720, 1280)
    grabbed = []

    def grab():
        grabbed.append(fake.verbs().count("move_to_joint_state"))
        return frame

    code = handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=_camera(fake), grab=grab)
    assert code == 0 and grabbed == [0]  # once, before any motion
    (log,) = _logs(tmp_path)
    cam = json.loads(log.read_text().splitlines()[0])["camera"]
    ref = Path(cam["reference_frame"])
    assert ref == log.with_suffix(".reference.png").resolve()
    assert cam["reference_frame_sha256"] == hashlib.sha256(ref.read_bytes()).hexdigest()


def test_part_c_three_misses_end_the_sweep_at_rest(tmp_path, monkeypatch, capsys):
    _no_settle(monkeypatch)
    fake = FakeBridge()
    code = handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=_camera(fake, miss_from=5))
    out = capsys.readouterr().out
    assert "ended early: 3 detector misses" in out and code == 1 and "NOT FITTED" in out
    assert not (tmp_path / "cal.json").exists()
    assert fake.verbs()[-1] == "disable_torque" and fake.joints == REST


def test_part_c_failed_move_stops_and_logs_the_abort(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    fake = FakeBridge(fail_leg=6)
    code = handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=_camera(fake))
    assert code == 1 and "stop" in fake.verbs() and fake.torque
    (log,) = _logs(tmp_path)
    last = json.loads(log.read_text().splitlines()[-1])
    assert last["event"] == "abort" and last["stop_confirmed"] is True


def test_a_route_that_breaks_the_floor_is_refused_before_moving(capsys):
    """With a 50 mm floor the 35 mm grid level breaks the node's rule: refused up front."""
    fake = FakeBridge(floor=0.05)
    table = _table_file(Path("table.json"))
    args = ["--go", "--z-table", "0", "--table", str(table), "--no-camera"]
    assert handeye_sweep.main(args, bridge=fake) == 1
    assert "refused before moving" in capsys.readouterr().out
    assert fake.moves == 0 and not fake.torque


@pytest.mark.parametrize(
    "refusal",
    [
        {"ok": False, "code": "LIMIT_VIOLATION", "msg": "node says no", "data": {}},
        {"ok": True, "code": "0", "msg": "", "data": {"blockers": ["ESTOPPED"]}},
    ],
)
def test_a_leg_the_node_will_not_plan_is_never_moved(monkeypatch, capsys, refusal):
    """The node's plan is the last word, even when the skill's own route check passed."""
    _no_settle(monkeypatch)
    fake = FakeBridge()
    real = fake.do_plan_joint_state
    calls = {"n": 0}

    def plan(**kw):
        calls["n"] += 1
        return refusal if calls["n"] == 3 else real(**kw)

    fake.do_plan_joint_state = plan
    assert verify_table.main(["--go"], bridge=fake) == 1
    assert fake.moves == 2  # the two legs before the refused plan only
    assert "stop" in fake.verbs() and "refused the plan" in capsys.readouterr().out


# ---------------------------------------------------------------- PR #10 review

# P1 #1 · camera failures go through the stop cleanup


@pytest.mark.parametrize(
    "error",
    [
        SystemExit("got a 640x480 frame"),
        __import__("subprocess").CalledProcessError(1, ["v4l2-ctl"]),
    ],
)
def test_a_camera_failure_mid_sweep_stops_and_is_logged(tmp_path, monkeypatch, capsys, error):
    _no_settle(monkeypatch)
    fake = FakeBridge()
    locate = _camera(fake)

    def failing(pose_idx):
        if pose_idx == 3:
            raise error
        return locate(pose_idx)

    assert handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=failing) == 1
    assert "stop" in fake.verbs() and fake.torque  # holding, not abandoned
    (log,) = _logs(tmp_path)
    last = json.loads(log.read_text().splitlines()[-1])
    assert last["event"] == "abort" and last["stop_confirmed"] is True
    assert "holding" in capsys.readouterr().out


# P1 #2 · the torque request is inside the cleanup scope


@pytest.mark.parametrize("part", ["B", "C"])
def test_a_lost_enable_reply_still_sends_stop(tmp_path, monkeypatch, part):
    _no_settle(monkeypatch)
    fake = FakeBridge(enable_lost=True)
    if part == "B":
        assert verify_table.main(["--go"], bridge=fake) == 1
    else:
        assert handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=_camera(fake)) == 1
    verbs = fake.verbs()
    assert verbs.index("stop") > verbs.index("enable_torque") and fake.moves == 0


def test_a_lost_enable_reply_leaves_the_torque_state_unknown(tmp_path, monkeypatch, capsys):
    """The node powered the arm, but the reply never came: the hold cannot be confirmed."""
    _no_settle(monkeypatch)
    fake = FakeBridge(enable_lost=True)
    assert verify_table.main(["--go", "--out", str(tmp_path / "t.json")], bridge=fake) == 1
    out = capsys.readouterr().out
    assert fake.torque and "STOP NOT CONFIRMED" in out and "torque state unknown" in out


# P1 #3 · a failed stop is reported as unconfirmed


@pytest.mark.parametrize("mode", ["hardware_error", "transport"])
def test_a_failed_stop_is_never_reported_as_a_hold(tmp_path, monkeypatch, capsys, mode):
    _no_settle(monkeypatch)
    fake = FakeBridge(fail_leg=4, stop_mode=mode)
    assert verify_table.main(["--go", "--out", str(tmp_path / "t.json")], bridge=fake) == 1
    out = capsys.readouterr().out
    assert "STOP NOT CONFIRMED" in out and "e-stop" in out and "arm holding" not in out


def test_a_failed_stop_is_logged_as_unconfirmed(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    fake = FakeBridge(fail_leg=6, stop_mode="hardware_error")
    assert handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=_camera(fake)) == 1
    (log,) = _logs(tmp_path)
    last = json.loads(log.read_text().splitlines()[-1])
    assert last["event"] == "abort" and last["stop_confirmed"] is False


# P1 #4 · no contact is a clearance bound, not a table height


def test_a_table_7_mm_up_is_only_bounded_not_measured(tmp_path, monkeypatch, capsys):
    """The probe ends at 9 mm, above a 7 mm table: Part B must not claim z_table = 0."""
    _no_settle(monkeypatch)
    out = tmp_path / "table_height.json"
    assert verify_table.main(["--go", "--out", str(out)], bridge=FakeBridge(table_z=0.007)) == 0
    result = json.loads(out.read_text())
    assert result["status"] == "clear" and "z_table_m" not in result
    assert result["clear_down_to_m"] > 0.007
    assert "bounds the table height" in capsys.readouterr().out
    # Part C needs the known height; one above the verified-clear space is impossible
    fake = FakeBridge()
    args = _sweep_args(tmp_path, table=out)
    args[args.index("--z-table") + 1] = "0.02"
    assert handeye_sweep.main(args, bridge=fake, locate=_camera(fake)) == 1
    assert fake.verbs() == []


def test_part_c_needs_a_known_table_height():
    with pytest.raises(SystemExit):  # --z-table is required
        handeye_sweep.main(["--go", "--no-camera"], bridge=FakeBridge())


# P1 #5 · a failed Part B blocks Part C before any torque


@pytest.mark.parametrize("table", ["contact", "missing", "old_format"])
def test_part_c_refuses_without_a_clear_part_b(tmp_path, monkeypatch, capsys, table):
    _no_settle(monkeypatch)
    fake = FakeBridge()
    path = tmp_path / "table_height.json"
    if table == "contact":
        _table_file(path, status="contact")
    elif table == "old_format":
        path.write_text(json.dumps({"z_table_m": 0.0, "contact_detected": True}))
    code = handeye_sweep.main(_sweep_args(tmp_path, table=path), bridge=fake, locate=_camera(fake))
    assert code == 1 and "before any motion" in capsys.readouterr().out
    assert fake.verbs() == []  # not even the capabilities: nothing reached the node


# P2 #6 · the return to rest is planned


def test_a_refused_return_plan_is_not_moved(tmp_path, monkeypatch, capsys):
    _no_settle(monkeypatch)
    fake = FakeBridge(refuse_return=True)
    assert verify_table.main(["--go", "--out", str(tmp_path / "t.json")], bridge=fake) == 1
    verbs = fake.verbs()
    assert "plan_named" in verbs and "move_to_named" not in verbs and "stop" in verbs
    assert "return to rest" in capsys.readouterr().out


# P2 #7 · intrinsics and capture identity are checked before motion


@pytest.mark.parametrize("problem", ["missing", "other_device", "other_size", "unreadable"])
def test_camera_intrinsics_are_checked_before_any_motion(tmp_path, monkeypatch, capsys, problem):
    _no_settle(monkeypatch)
    fake = FakeBridge()
    camera = tmp_path / "camera_overhead.json"
    if problem == "other_device":
        _intrinsics(camera, device="/dev/v4l/by-id/usb-wrist-video-index0")
    elif problem == "other_size":
        _intrinsics(camera, size=(640, 480))
    elif problem == "unreadable":
        camera.write_text("{not json")
    code = handeye_sweep.main(
        _sweep_args(tmp_path, camera=camera), bridge=fake, locate=_camera(fake)
    )
    assert code == 1 and "before any motion" in capsys.readouterr().out
    assert fake.verbs() == []


def test_a_real_sweep_needs_intrinsics(tmp_path, capsys):
    args = [a for a in _sweep_args(tmp_path)]
    i = args.index("--camera")
    del args[i : i + 2]
    assert handeye_sweep.main(args, bridge=FakeBridge()) == 1
    assert "--camera" in capsys.readouterr().out


# P2 #8 · every run keeps its own log


def test_a_later_rehearsal_does_not_replace_the_accepted_runs_log(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    fake = FakeBridge()
    assert handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=_camera(fake)) == 0
    cal = json.loads((tmp_path / "cal.json").read_text())
    rehearsal = [
        "--go",
        "--z-table",
        "0",
        "--table",
        str(tmp_path / "table_height.json"),
        "--no-camera",
        "--out-dir",
        str(tmp_path),
    ]
    assert handeye_sweep.main(rehearsal, bridge=FakeBridge()) == 0
    assert len(_logs(tmp_path)) == 1 and len(_logs(tmp_path, "rehearsal")) == 1
    kept = Path(cal["samples_file"]).read_text()
    assert kept.count("calibration_sample") == 18


# P2 #9 · an early-ended sweep does not publish


def test_an_early_ended_sweep_does_not_replace_the_calibration(tmp_path, monkeypatch, capsys):
    _no_settle(monkeypatch)
    cal = tmp_path / "cal.json"
    cal.write_text('{"earlier": "accepted"}')
    fake = FakeBridge()
    code = handeye_sweep.main(
        _sweep_args(tmp_path), bridge=fake, locate=_camera(fake, miss_from=14)
    )
    out = capsys.readouterr().out
    assert code == 1 and "NOT FITTED" in out and "13 samples" in out
    assert json.loads(cal.read_text()) == {"earlier": "accepted"}
    assert fake.verbs()[-1] == "disable_torque"  # the arm still went back to rest


def test_partial_results_are_published_only_when_accepted_explicitly(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    fake = FakeBridge()
    args = _sweep_args(tmp_path, "--accept-partial")
    assert handeye_sweep.main(args, bridge=fake, locate=_camera(fake, miss_from=14)) == 0
    result = json.loads((tmp_path / "cal.json").read_text())
    assert result["num_samples"] == 13 and result["acceptance"]["passed"]


def test_two_sweeps_in_the_same_second_keep_separate_logs(tmp_path, monkeypatch):
    _no_settle(monkeypatch)

    class Frozen(handeye_sweep.dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return handeye_sweep.dt.datetime(2026, 11, 26, 12, 0, 0, tzinfo=tz)

    monkeypatch.setattr(handeye_sweep.dt, "datetime", Frozen)
    for _ in range(2):
        fake = FakeBridge()
        assert handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=_camera(fake)) == 0
    logs = _logs(tmp_path)
    assert len(logs) == 2 and all(p.read_text().count("calibration_sample") == 18 for p in logs)


# ---------------------------------------------------------------- PR #10 review round 2

# P1 · a hold is confirmed only positively, never after a failed enable


@pytest.mark.parametrize("part", ["B", "C"])
def test_a_partial_torque_enable_is_never_reported_as_a_hold(tmp_path, monkeypatch, capsys, part):
    _no_settle(monkeypatch)
    fake = FakeBridge(enable_partial=True)
    if part == "B":
        assert verify_table.main(["--go", "--out", str(tmp_path / "t.json")], bridge=fake) == 1
    else:
        assert handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=_camera(fake)) == 1
    out = capsys.readouterr().out
    assert "STOP NOT CONFIRMED" in out and "torque" in out and "arm holding" not in out
    assert "stop" in fake.verbs() and fake.moves == 0


def test_a_limp_arm_after_stop_is_not_a_hold(tmp_path, monkeypatch, capsys):
    """The stop reply is ok and nothing moves, but the node reports torque off: no hold."""
    _no_settle(monkeypatch)
    fake = FakeBridge(fail_leg=4)
    real_stop = fake.do_stop

    def stop_and_drop(arm=None):
        fake.torque = False  # e.g. the arm lost power
        return real_stop(arm)

    fake.do_stop = stop_and_drop
    assert verify_table.main(["--go", "--out", str(tmp_path / "t.json")], bridge=fake) == 1
    assert "STOP NOT CONFIRMED" in capsys.readouterr().out


# P1 · a new live Part B run invalidates the previous result


def test_an_aborted_part_b_invalidates_the_old_clear_result(tmp_path, monkeypatch, capsys):
    _no_settle(monkeypatch)
    table = _table_file(tmp_path / "table_height.json")  # an earlier clear result
    seen = {}
    fake = FakeBridge(fail_leg=4)
    fake.on_enable = lambda: seen.setdefault("status", json.loads(table.read_text())["status"])
    assert verify_table.main(["--go", "--out", str(table)], bridge=fake) == 1
    assert seen["status"] == "in_progress"  # invalidated before the arm was powered
    assert json.loads(table.read_text())["status"] == "aborted"
    capsys.readouterr()
    sweep = FakeBridge()
    code = handeye_sweep.main(
        _sweep_args(tmp_path, table=table), bridge=sweep, locate=_camera(sweep)
    )
    assert code == 1 and "before any motion" in capsys.readouterr().out and sweep.verbs() == []


def test_a_part_b_dry_run_leaves_the_result_alone(tmp_path):
    table = _table_file(tmp_path / "table_height.json")
    before = table.read_text()
    assert verify_table.main(["--out", str(table)], bridge=FakeBridge()) == 0
    assert table.read_text() == before


# P1 · non-finite heights are rejected


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_a_non_finite_table_height_is_rejected(tmp_path, capsys, value):
    fake = FakeBridge()
    args = _sweep_args(tmp_path)
    i = args.index("--z-table")
    args[i : i + 2] = [f"--z-table={value}"]  # '=' so argparse accepts '-inf' as a value
    assert handeye_sweep.main(args, bridge=fake, locate=_camera(fake)) == 1
    assert "before any motion" in capsys.readouterr().out and fake.verbs() == []


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "9 mm"])
def test_a_non_finite_part_b_result_is_rejected(tmp_path, capsys, value):
    fake = FakeBridge()
    table = tmp_path / "table_height.json"
    table.write_text(json.dumps({"status": "clear", "clear_down_to_m": value}))
    code = handeye_sweep.main(_sweep_args(tmp_path, table=table), bridge=fake, locate=_camera(fake))
    assert code == 1 and "before any motion" in capsys.readouterr().out and fake.verbs() == []


# P2 · the fit uses the intrinsics that were checked before motion

BAD_MATRICES = [
    [[683.5, 0, 649.3], [0, 681.6, 344.3]],  # 2 x 3
    [[0, 0, 649.3], [0, 681.6, 344.3], [0, 0, 1]],  # fx = 0
    [[float("nan"), 0, 649.3], [0, 681.6, 344.3], [0, 0, 1]],  # not finite
    [[683.5, 0, 5000.0], [0, 681.6, 344.3], [0, 0, 1]],  # principal point outside the image
    [[683.5, 0, 649.3], [0, 681.6, 344.3], [0, 0, 2]],  # not a camera matrix
]


@pytest.mark.parametrize("matrix", BAD_MATRICES)
def test_a_malformed_camera_matrix_is_refused_before_motion(tmp_path, capsys, matrix):
    fake = FakeBridge()
    camera = _intrinsics(tmp_path / "camera_overhead.json")
    camera.write_text(json.dumps(json.loads(camera.read_text()) | {"camera_matrix": matrix}))
    code = handeye_sweep.main(
        _sweep_args(tmp_path, camera=camera), bridge=fake, locate=_camera(fake)
    )
    assert code == 1 and "before any motion" in capsys.readouterr().out and fake.verbs() == []


def test_replacing_the_intrinsics_mid_sweep_does_not_change_the_fit(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    fake = FakeBridge()
    camera = _intrinsics(tmp_path / "camera_overhead.json")
    locate = _camera(fake)

    def swapping(pose_idx):
        if pose_idx == 5:  # someone replaces the file during the sweep
            other = json.loads(camera.read_text()) | {"dist_coeffs": [-0.4, 0.2, 0, 0, 0]}
            camera.write_text(json.dumps(other))
        return locate(pose_idx)

    assert (
        handeye_sweep.main(_sweep_args(tmp_path, camera=camera), bridge=fake, locate=swapping) == 0
    )
    (log,) = _logs(tmp_path)
    start = json.loads(log.read_text().splitlines()[0])
    cal = json.loads((tmp_path / "cal.json").read_text())
    assert cal["camera_intrinsics"]["sha256"] == start["camera"]["intrinsics_sha256"]
    assert (
        cal["camera_intrinsics"]["dist_coeffs"] == [0.0] * 5
    )  # the checked snapshot, not the swap


# ---------------------------------------------------------------- PR #10 review round 3


@pytest.mark.parametrize("part", ["B", "C"])
def test_a_failed_torque_off_is_never_reported_as_a_hold(tmp_path, monkeypatch, capsys, part):
    """The servos went limp but the disable reply failed: the node still says torque on."""
    _no_settle(monkeypatch)
    fake = FakeBridge()

    def failing_disable(arm="arm"):
        fake.limp = True  # all six servos switched off; the node's own flag still says on
        return {
            "ok": False,
            "code": "HARDWARE_ERROR",
            "msg": "serial failure after torque off",
            "data": {},
        }

    fake.do_disable_torque = failing_disable
    if part == "B":
        assert verify_table.main(["--go", "--out", str(tmp_path / "t.json")], bridge=fake) == 1
    else:
        assert handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=_camera(fake)) == 1
    out = capsys.readouterr().out
    assert fake.torque  # the node still reports torque on ...
    assert "STOP NOT CONFIRMED" in out and "arm holding" not in out  # ... but no hold is claimed
    assert "torque state unknown" in out


# ---------------------------------------------------------------- camera time limits in the sweep


def test_a_slow_camera_control_mid_sweep_triggers_the_stop_handler(tmp_path, monkeypatch, capsys):
    import detect_marker as dm

    _no_settle(monkeypatch)
    clock = [0.0]
    monkeypatch.setattr(dm.time, "monotonic", lambda: clock[0])

    class Camera:
        def __init__(self, *a):
            pass

        def isOpened(self):
            return True

        def set(self, *a):
            return True

        def get(self, prop):
            return 4.0

        def read(self):
            return True, np.full((720, 1280, 3), 128, np.uint8)

        def release(self):
            pass

    def slow_run(cmd, timeout=None, **kw):  # v4l2-ctl hangs for 30 s
        if timeout is not None and timeout < 30:
            clock[0] += timeout
            raise __import__("subprocess").TimeoutExpired(cmd, timeout)
        clock[0] += 30
        return __import__("subprocess").CompletedProcess(cmd, 0)

    monkeypatch.setattr(dm.cv2, "VideoCapture", Camera)
    monkeypatch.setattr(dm.subprocess, "run", slow_run)
    fake = FakeBridge()
    locate = handeye_sweep.camera_locator(
        DEVICE, ["gain=32", "exposure_time_absolute=250"], (1280, 720),
        SCRIPTS.parent / "config" / "marker_detect.json",
    )  # fmt: skip
    assert handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=locate) == 1
    assert "stop" in fake.verbs() and fake.torque  # the stop handler ran: holding
    assert clock[0] <= 10.0  # reached within the grab's 10 s limit, not 60 s
    (log,) = _logs(tmp_path)
    last = json.loads(log.read_text().splitlines()[-1])
    assert last["event"] == "abort" and "v4l2-ctl" in last["reason"]


# ---------------------------------------------------------------- the measured marker height


def test_part_c_records_the_measured_marker_height(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    fake = FakeBridge()
    assert handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=_camera(fake)) == 0
    assert json.loads((tmp_path / "cal.json").read_text())["mount_z_offset_m"] == 0.075


@pytest.mark.parametrize("value", [None, "nan", "-0.01", "0.5", "abc"])
def test_part_c_refuses_a_missing_or_implausible_marker_height_before_moving(
    tmp_path, monkeypatch, capsys, value
):
    _no_settle(monkeypatch)
    args = _sweep_args(tmp_path)
    i = args.index("--mount-z-offset")
    if value is None:
        del args[i : i + 2]
    else:
        args[i + 1] = value
    fake = FakeBridge()
    try:
        code = handeye_sweep.main(args, bridge=fake, locate=_camera(fake))
    except SystemExit:  # argparse: not a number
        code = 2
    assert code != 0
    assert not [c for c in fake.calls if "torque" in c[0] or "move" in c[0]]
    if value is None:  # say what to measure, not just that a number is wrong
        assert "give --mount-z-offset" in capsys.readouterr().out


def test_a_rehearsal_without_a_camera_needs_no_marker_height(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    table = _table_file(tmp_path / "table_height.json")
    args = ["--z-table", "0", "--table", str(table), "--no-camera", "--out-dir", str(tmp_path)]
    assert handeye_sweep.main(args, bridge=FakeBridge()) == 0


# ---------------------------------------------------------------- Part C regularization


def test_part_c_fits_with_the_validated_default_and_takes_reg_lambda(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    fake = FakeBridge()
    assert handeye_sweep.main(_sweep_args(tmp_path), bridge=fake, locate=_camera(fake)) == 0
    cal = json.loads((tmp_path / "cal.json").read_text())
    assert cal["reg_lambda"] == 1.0 and cal["mount_z_offset_source"] == "--mount-z-offset"
    fake = FakeBridge()
    args = _sweep_args(tmp_path, "--reg-lambda", "5", "--calibration", str(tmp_path / "c5.json"))
    assert handeye_sweep.main(args, bridge=fake, locate=_camera(fake)) == 0
    assert json.loads((tmp_path / "c5.json").read_text())["reg_lambda"] == 5.0


@pytest.mark.parametrize("bad", ["-1", "nan"])
def test_part_c_refuses_an_invalid_reg_lambda_before_moving(tmp_path, monkeypatch, bad):
    _no_settle(monkeypatch)
    fake = FakeBridge()
    code = handeye_sweep.main(_sweep_args(tmp_path, "--reg-lambda", bad), bridge=fake,
                              locate=_camera(fake))  # fmt: skip
    assert code != 0
    assert not [c for c in fake.calls if "torque" in c[0] or "move" in c[0]]


# ---------------------------------------------------------------- marking table points


def _mark_module():
    import importlib

    return importlib.import_module("mark_table_points")


class _Person:
    """Writes the current hold's token into the confirm file on the n-th wait at each point,
    as a person who marked it (the module's hold_token is made deterministic: tok<k>)."""

    def __init__(self, confirm, fake, waits_before_marking=1, token=lambda k: f"tok{k}"):
        self.confirm = confirm
        self.fake = fake
        self.waits_before_marking = waits_before_marking
        self.token = token
        self.calls_seen_while_waiting: list[int] = []
        self.waits = 0
        self.point = 1
        self._pending = waits_before_marking

    def sleep(self, seconds):
        self.waits += 1
        self.calls_seen_while_waiting.append(len(self.fake.calls))
        self._pending -= 1
        if self._pending <= 0:
            self.confirm.write_text(self.token(self.point) + "\n")
            self.point += 1
            self._pending = self.waits_before_marking


def _patch_marking(monkeypatch, mtp, person):
    monkeypatch.setattr(mtp, "settle", lambda s: None)
    monkeypatch.setattr(mtp, "hold_token", lambda k: f"tok{k}")
    monkeypatch.setattr(mtp.time, "sleep", person.sleep)


def _mark_args(tmp_path, *extra, table=None):
    table = table or _table_file(tmp_path / "table_height.json")
    return [
        "--z-table", "0", "--table", str(table),
        "--confirm-file", str(tmp_path / "mark_next"),
        "--out", str(tmp_path / "marked.json"), *extra,
    ]  # fmt: skip


def test_marking_dry_run_moves_nothing(tmp_path, capsys):
    fake = FakeBridge()
    assert _mark_module().main(_mark_args(tmp_path), bridge=fake) == 0
    assert not [c for c in fake.calls if "torque" in c[0] or "move" in c[0]]
    out = capsys.readouterr().out
    assert "DRY-RUN" in out and "hold_1" in out
    assert not (tmp_path / "marked.json").exists()


def test_marking_holds_each_point_until_confirmed_and_records_the_measured_tip(
    tmp_path, monkeypatch
):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    fake = FakeBridge()
    person = _Person(tmp_path / "mark_next", fake, waits_before_marking=3)
    _patch_marking(monkeypatch, mtp, person)
    assert mtp.main(["--go", *_mark_args(tmp_path)], bridge=fake) == 0
    result = json.loads((tmp_path / "marked.json").read_text())
    assert result["status"] == "done" and len(result["points"]) == len(mtp.DEFAULT_POINTS_M)
    for p, (x, y) in zip(result["points"], mtp.DEFAULT_POINTS_M):
        assert p["tip_xyz_m"][:2] == pytest.approx([x, y], abs=0.001)
        assert p["tip_xyz_m"][2] == pytest.approx(mtp.HOVER_M, abs=0.001)
    # nothing was commanded while it waited for the person (3 waits per point): only the
    # state was read, to watch the hold
    assert person.waits == 3 * len(mtp.DEFAULT_POINTS_M)
    for k in range(len(mtp.DEFAULT_POINTS_M)):
        seen = person.calls_seen_while_waiting[3 * k : 3 * k + 3]
        during = {v for v, _ in fake.calls[seen[0] : seen[-1]]}
        assert during == {f"{NS}.get_joint_state"}
    assert not fake.torque and fake.joints == pytest.approx(REST, abs=0.01)


def test_a_leftover_confirm_file_does_not_skip_a_point(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    (tmp_path / "mark_next").write_text("old")
    fake = FakeBridge()
    person = _Person(tmp_path / "mark_next", fake)
    _patch_marking(monkeypatch, mtp, person)
    assert mtp.main(["--go", *_mark_args(tmp_path)], bridge=fake) == 0
    assert person.waits == len(mtp.DEFAULT_POINTS_M)  # one real wait at every point


def test_no_confirmation_in_time_stops_and_holds(tmp_path, monkeypatch, capsys):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    clock = [0.0]
    monkeypatch.setattr(mtp, "settle", lambda s: None)
    monkeypatch.setattr(mtp.time, "monotonic", lambda: clock[0])

    def sleep(seconds):
        clock[0] += seconds
        assert clock[0] < 1000, "still waiting long after the 30 s confirmation limit"

    monkeypatch.setattr(mtp.time, "sleep", sleep)
    fake = FakeBridge()
    code = mtp.main(["--go", *_mark_args(tmp_path, "--confirm-timeout", "30")], bridge=fake)
    assert code == 1
    assert "stop" in fake.verbs() and fake.torque  # holding where it waited
    result = json.loads((tmp_path / "marked.json").read_text())
    assert result["status"] == "aborted" and result["points"] == []  # nothing confirmed
    assert result["pending"]["point"] == 1  # the point it waited at, not marked
    assert "no confirmation" in result["abort"]["reason"]  # the limit, not anything else
    assert clock[0] <= 31  # it gave up at the 30 s limit
    assert "holding" in capsys.readouterr().out


@pytest.mark.parametrize(
    "extra, table_status, clear",
    [
        ((), "contact", 0.0091),  # Part B did not end clear
        (("--hover", "0.006"), "clear", 0.0091),  # the hover is below what Part B cleared
        (("--hover", "0.2"), "clear", 0.0091),
        (("--points", "0.185,-0.025 0.9,0.0"), "clear", 0.0091),  # out of reach
        (("--points", "0.185,nan"), "clear", 0.0091),
    ],
)
def test_marking_refuses_before_any_motion(tmp_path, monkeypatch, extra, table_status, clear):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    table = _table_file(tmp_path / "t.json", status=table_status, clear=clear)

    def no_wait(seconds):
        raise AssertionError("refused input reached a hold")

    monkeypatch.setattr(mtp.time, "sleep", no_wait)
    fake = FakeBridge()
    code = mtp.main(["--go", *_mark_args(tmp_path, *extra, table=table)], bridge=fake)
    assert code != 0
    assert not [c for c in fake.calls if "torque" in c[0] or "move" in c[0]]


def test_the_ground_truth_is_the_measured_tip_not_the_target(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    mtp = _mark_module()

    class Sagging(FakeBridge):  # the elbow settles 1 degree off the goal
        def do_get_joint_state(self, arm="arm"):
            reply = super().do_get_joint_state(arm)
            if self.torque:
                reply["data"]["arms"]["arm"]["joints"]["elbow_flex"] += 1.0
            return reply

    fake = Sagging()
    person = _Person(tmp_path / "mark_next", fake)
    _patch_marking(monkeypatch, mtp, person)
    assert mtp.main(["--go", *_mark_args(tmp_path)], bridge=fake) == 0
    for p in json.loads((tmp_path / "marked.json").read_text())["points"]:
        assert p["tip_xyz_m"] == pytest.approx(kin.tip_xyz(p["q_meas_deg"]), abs=1e-4)
        off = np.hypot(
            p["tip_xyz_m"][0] - p["target_xy_m"][0], p["tip_xyz_m"][1] - p["target_xy_m"][1]
        )
        assert off > 0.001  # 1 degree of elbow moves the tip by millimetres


# ---------------------------------------------------------------- marking: confirmation and holds


def test_the_confirm_file_must_not_be_a_file_the_run_writes_or_reads(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    mtp = _mark_module()

    def no_wait(seconds):
        raise AssertionError("an aliased confirm file reached a hold")

    monkeypatch.setattr(mtp, "settle", lambda s: None)
    monkeypatch.setattr(mtp.time, "sleep", no_wait)
    table = _table_file(tmp_path / "table_height.json")
    (tmp_path / "alias").symlink_to(tmp_path / "marked.json")
    for confirm in (tmp_path / "marked.json", table, tmp_path / "alias"):
        fake = FakeBridge()
        args = _mark_args(tmp_path, table=table)
        args[args.index("--confirm-file") + 1] = str(confirm)
        assert mtp.main(["--go", *args], bridge=fake) == 1
        assert not [c for c in fake.calls if "torque" in c[0] or "move" in c[0]]


def test_a_file_created_during_travel_does_not_confirm_the_next_hold(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    confirm = tmp_path / "mark_next"

    class Eager(FakeBridge):  # someone writes the next token while the arm still travels
        def do_move_to_joint_state(self, **kw):
            confirm.write_text(f"tok{person.point}")
            return super().do_move_to_joint_state(**kw)

    fake = Eager()
    person = _Person(confirm, fake)
    _patch_marking(monkeypatch, mtp, person)
    assert mtp.main(["--go", *_mark_args(tmp_path)], bridge=fake) == 0
    assert person.waits == len(mtp.DEFAULT_POINTS_M)  # every hold waited for a fresh one


def test_only_the_current_holds_token_confirms(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    clock = [0.0]
    monkeypatch.setattr(mtp.time, "monotonic", lambda: clock[0])
    fake = FakeBridge()
    # a person writing a stale or wrong acknowledgment ("marked", the previous point's token)
    person = _Person(tmp_path / "mark_next", fake, token=lambda k: "marked")

    def sleep(seconds):
        clock[0] += seconds
        person.sleep(seconds)
        assert clock[0] < 1000

    _patch_marking(monkeypatch, mtp, person)
    monkeypatch.setattr(mtp.time, "sleep", sleep)
    code = mtp.main(["--go", *_mark_args(tmp_path, "--confirm-timeout", "30")], bridge=fake)
    result = json.loads((tmp_path / "marked.json").read_text())
    assert code == 1 and result["points"] == [] and "no confirmation" in result["abort"]["reason"]


@pytest.mark.parametrize("state", ["moving", "not_confirmed", "limp"])
def test_no_one_is_invited_in_without_a_confirmed_hold(tmp_path, monkeypatch, capsys, state):
    _no_settle(monkeypatch)
    mtp = _mark_module()

    class Unsettled(FakeBridge):
        def do_get_joint_state(self, arm="arm"):
            reply = super().do_get_joint_state(arm)
            st = reply["data"]["arms"]["arm"]
            if self.torque and "stop" not in self.verbs():
                if state == "moving":
                    st["moving"] = True
                elif state == "not_confirmed":
                    st["hold_confirmed"] = False
                else:
                    st["torque"] = False
            return reply

    fake = Unsettled()
    person = _Person(tmp_path / "mark_next", fake)
    _patch_marking(monkeypatch, mtp, person)
    assert mtp.main(["--go", *_mark_args(tmp_path)], bridge=fake) == 1
    assert "HOLDING" not in capsys.readouterr().out and person.waits == 0
    assert "stop" in fake.verbs()


@pytest.mark.parametrize("elbow_bias_deg", [6.0, -6.0])  # tip far below / above the hover
def test_no_one_is_invited_in_when_the_measured_tip_is_off(tmp_path, monkeypatch, capsys,
                                                           elbow_bias_deg):  # fmt: skip
    _no_settle(monkeypatch)
    mtp = _mark_module()

    class Biased(FakeBridge):
        def do_get_joint_state(self, arm="arm"):
            reply = super().do_get_joint_state(arm)
            if self.torque and "stop" not in self.verbs():
                reply["data"]["arms"]["arm"]["joints"]["elbow_flex"] += elbow_bias_deg
            return reply

    fake = Biased()
    person = _Person(tmp_path / "mark_next", fake)
    _patch_marking(monkeypatch, mtp, person)
    assert mtp.main(["--go", *_mark_args(tmp_path)], bridge=fake) == 1
    assert "HOLDING" not in capsys.readouterr().out and person.waits == 0
    result = json.loads((tmp_path / "marked.json").read_text())
    assert "mm above the table" in result["abort"]["reason"]


@pytest.mark.parametrize("bad", ["nan", "inf", "0", "-5", "7200"])
def test_an_unusable_confirmation_timeout_is_refused_before_motion(tmp_path, monkeypatch, bad):
    _no_settle(monkeypatch)
    mtp = _mark_module()

    def no_wait(seconds):
        raise AssertionError("an unusable timeout reached a hold")

    monkeypatch.setattr(mtp, "settle", lambda s: None)
    monkeypatch.setattr(mtp.time, "sleep", no_wait)
    fake = FakeBridge()
    args = ["--go", *_mark_args(tmp_path, "--confirm-timeout", bad)]
    assert mtp.main(args, bridge=fake) == 1
    assert not [c for c in fake.calls if "torque" in c[0] or "move" in c[0]]


class _SaggingPerson(_Person):
    """Marks as usual, but the arm sags at the n-th wait of the first point, as if pushed
    while the person marks (elbow +3 deg moves the tip ~13 mm, down to ~4 mm above the table;
    +0.6 deg ~2.6 mm; +0.3 deg ~1.3 mm)."""

    def __init__(self, confirm, fake, sag_at_wait, sag_deg=3.0, **kw):
        super().__init__(confirm, fake, **kw)
        self.sag_at_wait = sag_at_wait
        self.sag_deg = sag_deg

    def sleep(self, seconds):
        if self.waits + 1 == self.sag_at_wait:
            self.fake.joints["elbow_flex"] += self.sag_deg
        super().sleep(seconds)


@pytest.mark.parametrize(
    "sag_at_wait, sag_deg",
    [(1, 3.0), (3, 3.0), (2, 0.6)],  # mid-wait, together with the token, just over 2 mm
)
def test_a_hold_that_drifts_while_marking_invalidates_the_mark(tmp_path, monkeypatch, capsys,
                                                               sag_at_wait, sag_deg):  # fmt: skip
    _no_settle(monkeypatch)
    mtp = _mark_module()
    fake = FakeBridge()
    person = _SaggingPerson(
        tmp_path / "mark_next", fake, sag_at_wait, sag_deg, waits_before_marking=3
    )
    _patch_marking(monkeypatch, mtp, person)
    assert mtp.main(["--go", *_mark_args(tmp_path)], bridge=fake) == 1
    result = json.loads((tmp_path / "marked.json").read_text())
    assert result["status"] == "aborted" and result["points"] == []  # the mark is not kept
    assert "moved" in result["abort"]["reason"]
    assert result["pending"]["point"] == 1 and "moved" in result["pending"]["invalid"]
    assert person.waits == sag_at_wait  # caught at the next look, not later
    assert "stop" in fake.verbs()
    out = capsys.readouterr().out
    assert "not recorded" in out


def test_a_settling_wobble_under_2_mm_keeps_the_mark(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    fake = FakeBridge()
    person = _SaggingPerson(tmp_path / "mark_next", fake, 2, 0.3, waits_before_marking=3)
    _patch_marking(monkeypatch, mtp, person)
    assert mtp.main(["--go", *_mark_args(tmp_path)], bridge=fake) == 0
    result = json.loads((tmp_path / "marked.json").read_text())
    assert len(result["points"]) == len(mtp.DEFAULT_POINTS_M)


def test_the_hold_is_watched_without_moving_the_arm_while_waiting(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    fake = FakeBridge()
    person = _Person(tmp_path / "mark_next", fake, waits_before_marking=3)
    _patch_marking(monkeypatch, mtp, person)
    assert mtp.main(["--go", *_mark_args(tmp_path)], bridge=fake) == 0
    first, last = person.calls_seen_while_waiting[0], person.calls_seen_while_waiting[2]
    during = [v for v, _ in fake.calls[first:last]]
    assert during and set(during) == {f"{NS}.get_joint_state"}  # watched, never commanded


def test_a_token_after_the_deadline_does_not_continue(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    clock = [0.0]
    monkeypatch.setattr(mtp.time, "monotonic", lambda: clock[0])
    fake = FakeBridge()
    person = _Person(tmp_path / "mark_next", fake)
    _patch_marking(monkeypatch, mtp, person)
    real_sleep = person.sleep

    def sleep(seconds):
        clock[0] += 0.2  # the poll wakes up after the 0.1 s limit, with the token there
        real_sleep(seconds)

    monkeypatch.setattr(mtp.time, "sleep", sleep)
    args = ["--go", *_mark_args(tmp_path, "--confirm-timeout", "0.1")]
    assert mtp.main(args, bridge=fake) == 1
    result = json.loads((tmp_path / "marked.json").read_text())
    assert result["points"] == [] and "no confirmation" in result["abort"]["reason"]
    moves = [c for c in fake.calls if c[0].endswith("move_to_joint_state")]
    assert len(moves) == 3  # clear, above_1, hold_1: it never rose to leave point 1


def test_a_failed_abort_record_does_not_hide_an_unconfirmed_stop():
    fake = FakeBridge(stop_mode="hardware_error")
    s = Session.connect(fake)

    def unwritable(record):
        raise OSError(28, "No space left on device")

    with pytest.raises(RouteAbort) as e:
        with s.guarded(on_abort=unwritable):
            raise RuntimeError("move failed")
    msg = str(e.value)
    assert "STOP NOT CONFIRMED" in msg and "e-stop" in msg
    assert "No space left on device" in msg  # the lost record is reported too


def test_marking_reports_the_stop_when_the_result_file_cannot_be_written(tmp_path, monkeypatch,
                                                                         capsys):  # fmt: skip
    _no_settle(monkeypatch)
    mtp = _mark_module()
    fake = FakeBridge(stop_mode="hardware_error", fail_leg=2)
    real_write = mtp.write_json_atomic

    def write(path, data):
        if data.get("status") == "aborted":
            raise OSError(28, "No space left on device")
        real_write(path, data)

    monkeypatch.setattr(mtp, "write_json_atomic", write)
    person = _Person(tmp_path / "mark_next", fake)
    _patch_marking(monkeypatch, mtp, person)
    assert mtp.main(["--go", *_mark_args(tmp_path)], bridge=fake) == 1
    out = capsys.readouterr().out
    assert "STOP NOT CONFIRMED" in out and "e-stop" in out and "No space left" in out


def test_a_drift_between_the_last_look_and_the_token_is_caught(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    confirm = tmp_path / "mark_next"

    class SagsAsTokenArrives(FakeBridge):
        """Right after a state read during the wait, the arm sags and the token arrives."""

        reads_while_waiting = 0

        def do_get_joint_state(self, arm="arm"):
            reply = super().do_get_joint_state(arm)
            if "HOLDING" in "".join(printed):
                self.reads_while_waiting += 1
                if self.reads_while_waiting == 2:
                    self.joints["elbow_flex"] += 3.0
                    confirm.write_text("tok1")
            return reply

    printed: list[str] = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: printed.append(" ".join(map(str, a))))
    fake = SagsAsTokenArrives()
    person = _Person(confirm, fake, waits_before_marking=100)  # never writes in time
    _patch_marking(monkeypatch, mtp, person)
    assert mtp.main(["--go", *_mark_args(tmp_path)], bridge=fake) == 1
    result = json.loads((tmp_path / "marked.json").read_text())
    assert result["points"] == [] and "moved" in result["pending"]["invalid"]


@pytest.mark.parametrize("lost", ["moving", "limp"])
def test_a_hold_lost_while_marking_invalidates_the_mark(tmp_path, monkeypatch, lost):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    fake = FakeBridge()

    class Loses(_Person):
        def sleep(self, seconds):
            if self.waits == 0:
                if lost == "moving":
                    self.fake.hold_confirmed = False
                else:
                    self.fake.torque = False
            super().sleep(seconds)

    person = Loses(tmp_path / "mark_next", fake, waits_before_marking=3)
    _patch_marking(monkeypatch, mtp, person)
    assert mtp.main(["--go", *_mark_args(tmp_path)], bridge=fake) == 1
    result = json.loads((tmp_path / "marked.json").read_text())
    assert result["points"] == [] and "hold was lost" in result["pending"]["invalid"]
    assert person.waits == 1


def test_a_tip_below_the_hold_floor_is_not_kept_even_within_the_drift_limit():
    mtp = _mark_module()
    seed = handeye_sweep.SEED | {"wrist_roll": 0.0}
    q = kin.solve_vertical((0.185, 0.0, 0.0045), seed, wrist_roll=0.0)

    class Holding:
        def state(self):
            return {"torque": True, "moving": False, "hold_confirmed": True, "joints": q}

    measured = list(kin.tip_xyz(q))
    earlier = [measured[0], measured[1], measured[2] + 0.001]  # 1 mm: within the drift limit
    problem = mtp.hold_drift_problem(Holding(), earlier, 0.0)
    assert problem and "4.5 mm above the table" in problem
    assert mtp.hold_drift_problem(Holding(), measured, -0.001) is None  # 5.5 mm up: fine


@pytest.mark.parametrize("slow", ["read", "final_hold_check"])
def test_a_confirmation_that_completes_after_the_deadline_does_not_count(tmp_path, monkeypatch,
                                                                         slow):  # fmt: skip
    _no_settle(monkeypatch)
    mtp = _mark_module()
    clock = [0.0]
    monkeypatch.setattr(mtp.time, "monotonic", lambda: clock[0])
    confirm = tmp_path / "mark_next"
    read = mtp.read_confirmation
    token_read = []
    calls_at_late_read = []

    def slow_read(path):
        text = read(path)
        if text == "tok1":
            token_read.append(True)
            if slow == "read":
                clock[0] += 31.0  # the read of the token finishes after the 30 s limit
                calls_at_late_read.append(len(fake.calls))
        return text

    monkeypatch.setattr(mtp, "read_confirmation", slow_read)

    class SlowAfterToken(FakeBridge):
        def do_get_joint_state(self, arm="arm"):
            if slow == "final_hold_check" and len(token_read) == 1:
                token_read.append(True)
                clock[0] += 31.0  # the hold check right after the token finishes too late
            return super().do_get_joint_state(arm)

    fake = SlowAfterToken()
    person = _Person(confirm, fake)  # writes tok1 during the first wait, well in time
    _patch_marking(monkeypatch, mtp, person)
    args = ["--go", *_mark_args(tmp_path, "--confirm-timeout", "30")]
    assert mtp.main(args, bridge=fake) == 1
    result = json.loads((tmp_path / "marked.json").read_text())
    assert result["points"] == [] and "no confirmation" in result["abort"]["reason"]
    moves = [c for c in fake.calls if c[0].endswith("move_to_joint_state")]
    assert len(moves) == 3  # clear, above_1, hold_1: it never rose to leave point 1
    if slow == "read":  # judged right after the read: the next call is the stop itself
        assert fake.calls[calls_at_late_read[0]][0] == f"{NS}.stop"


def _run_unblockable(mtp, args, fake, pipe):
    """main() in a thread; if a read blocks on ``pipe`` for 10 s, open its write end to
    release it (so the suite never hangs) and fail."""
    import os
    import threading

    result = {}
    worker = threading.Thread(
        target=lambda: result.update(code=mtp.main(args, bridge=fake)), daemon=True
    )
    worker.start()
    worker.join(timeout=10)
    if worker.is_alive():  # (daemon: a thread blocked again cannot keep the suite alive)
        os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
        pytest.fail("the confirmation read blocked on a pipe")
    return result["code"]


def test_a_pipe_at_the_confirm_path_does_not_block_the_hold_watch(tmp_path, monkeypatch):
    import os

    _no_settle(monkeypatch)
    mtp = _mark_module()
    clock = [0.0]
    monkeypatch.setattr(mtp.time, "monotonic", lambda: clock[0])
    confirm = tmp_path / "mark_next"
    fake = FakeBridge()

    class PipeMaker(_Person):
        def sleep(self, seconds):
            clock[0] += seconds
            if not confirm.exists():
                os.mkfifo(confirm)  # a reader blocks on open() until a writer appears

    _patch_marking(monkeypatch, mtp, PipeMaker(confirm, fake))
    args = ["--go", *_mark_args(tmp_path, "--confirm-timeout", "30")]
    assert _run_unblockable(mtp, args, fake, confirm) == 1
    marked = json.loads((tmp_path / "marked.json").read_text())
    assert "no confirmation" in marked["abort"]["reason"] and marked["points"] == []
    reads = [v for v, _ in fake.calls].count(f"{NS}.get_joint_state")
    assert reads > 100  # the hold kept being watched for the whole 30 s (0.2 s polls)


@pytest.mark.parametrize("kind", ["directory", "symlink_to_pipe"])
def test_only_a_regular_file_can_confirm(tmp_path, monkeypatch, kind):
    import os

    _no_settle(monkeypatch)
    mtp = _mark_module()
    clock = [0.0]
    monkeypatch.setattr(mtp.time, "monotonic", lambda: clock[0])
    confirm = tmp_path / "mark_next"
    pipe = tmp_path / "pipe"
    fake = FakeBridge()

    class Odd(_Person):
        def sleep(self, seconds):
            clock[0] += seconds
            if not confirm.exists() and not confirm.is_symlink():
                if kind == "directory":
                    confirm.mkdir()
                else:
                    os.mkfifo(pipe)
                    confirm.symlink_to(pipe)

    _patch_marking(monkeypatch, mtp, Odd(confirm, fake))
    args = ["--go", *_mark_args(tmp_path, "--confirm-timeout", "5")]
    assert _run_unblockable(mtp, args, fake, pipe) == 1
    marked = json.loads((tmp_path / "marked.json").read_text())
    assert "no confirmation" in marked["abort"]["reason"]


def test_a_pipe_carrying_the_token_does_not_confirm(tmp_path, monkeypatch):
    import os

    _no_settle(monkeypatch)
    mtp = _mark_module()
    clock = [0.0]
    monkeypatch.setattr(mtp.time, "monotonic", lambda: clock[0])
    confirm = tmp_path / "mark_next"
    fake = FakeBridge()
    held = []

    class PipeWithToken(_Person):
        def sleep(self, seconds):
            clock[0] += seconds
            if not confirm.exists():
                os.mkfifo(confirm)
                held.append(os.open(confirm, os.O_RDONLY | os.O_NONBLOCK))  # keep a reader
                writer = os.open(confirm, os.O_WRONLY | os.O_NONBLOCK)
                os.write(writer, b"tok1\n")  # the token is waiting in the pipe
                held.append(writer)

    _patch_marking(monkeypatch, mtp, PipeWithToken(confirm, fake))
    args = ["--go", *_mark_args(tmp_path, "--confirm-timeout", "5")]
    try:
        assert _run_unblockable(mtp, args, fake, confirm) == 1
    finally:
        for fd in held:
            os.close(fd)
    marked = json.loads((tmp_path / "marked.json").read_text())
    assert marked["points"] == [] and "no confirmation" in marked["abort"]["reason"]


def test_no_read_starts_after_the_deadline(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    clock = [0.0]
    monkeypatch.setattr(mtp.time, "monotonic", lambda: clock[0])
    read = mtp.read_confirmation
    late_reads = []

    def spy(path):
        if clock[0] >= 30.0:
            late_reads.append(clock[0])
        return read(path)

    monkeypatch.setattr(mtp, "read_confirmation", spy)

    class SlowStateRead(FakeBridge):
        def do_get_joint_state(self, arm="arm"):
            if (tmp_path / "mark_next").exists():
                clock[0] += 31.0  # a hold check during the wait runs past the limit
            return super().do_get_joint_state(arm)

    fake = SlowStateRead()
    _patch_marking(monkeypatch, mtp, _Person(tmp_path / "mark_next", fake))
    assert mtp.main(["--go", *_mark_args(tmp_path, "--confirm-timeout", "30")], bridge=fake) == 1
    assert late_reads == []


def test_no_hold_check_starts_after_the_deadline(tmp_path, monkeypatch):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    clock = [0.0]
    monkeypatch.setattr(mtp.time, "monotonic", lambda: clock[0])

    class Timed(FakeBridge):
        def __init__(self):
            super().__init__()
            self.reads_at: list[tuple[int, float]] = []

        def do_get_joint_state(self, arm="arm"):
            self.reads_at.append((len(self.calls) - 1, clock[0]))  # index of this call
            return super().do_get_joint_state(arm)

    fake = Timed()

    class SlowPoll(_Person):
        def sleep(self, seconds):
            clock[0] += 40.0  # each poll interval overruns the 0.1 s limit by far

    _patch_marking(monkeypatch, mtp, SlowPoll(tmp_path / "mark_next", fake))
    args = ["--go", *_mark_args(tmp_path, "--confirm-timeout", "0.1")]
    assert mtp.main(args, bridge=fake) == 1
    stop_at = [v for v, _ in fake.calls].index(f"{NS}.stop")
    late = [t for i, t in fake.reads_at if i < stop_at and t >= 0.1]
    assert late == []  # expired: straight to the stop, no further state read
    marked = json.loads((tmp_path / "marked.json").read_text())
    assert "no confirmation" in marked["abort"]["reason"]


@pytest.mark.parametrize(
    "content, confirms",
    [
        ("tok1" + " " * 300 + "X", False),  # the token is only a prefix of the file
        ("tok1" + " " * 300, False),  # over the size limit, whatever it holds
        ("tok1\n" + " " * 200, True),  # within the limit: the whole file is the token
    ],
)
def test_an_oversized_confirm_file_never_confirms(tmp_path, monkeypatch, content, confirms):
    _no_settle(monkeypatch)
    mtp = _mark_module()
    clock = [0.0]
    monkeypatch.setattr(mtp.time, "monotonic", lambda: clock[0])
    confirm = tmp_path / "mark_next"
    fake = FakeBridge()

    class Writer(_Person):
        def sleep(self, seconds):
            clock[0] += seconds
            if not confirm.exists():
                confirm.write_text(content.replace("tok1", f"tok{self.point}"))
                self.point += 1

    _patch_marking(monkeypatch, mtp, Writer(confirm, fake))
    args = ["--go", *_mark_args(tmp_path, "--confirm-timeout", "5")]
    assert mtp.main(args, bridge=fake) == (0 if confirms else 1)
    marked = json.loads((tmp_path / "marked.json").read_text())
    if not confirms:
        assert marked["points"] == [] and "no confirmation" in marked["abort"]["reason"]


# ---------------------------------------------------------------- the motion lease


def test_inside_a_lease_only_the_covered_commands_carry_its_token():
    fake = FakeBridge()
    s = Session.connect(fake)
    s.call(f"{NS}.plan_named", arm="arm", name="rest")  # before: no lease, no token
    with s.leased("test", 30.0):
        s.call(f"{NS}.plan_named", arm="arm", name="rest")
        s.enable_torque()
        s.call(f"{NS}.get_joint_state", arm="arm")  # not covered: no token
        s.stop("test")
    s.call(f"{NS}.plan_named", arm="arm", name="rest")  # after: none either
    assert [(v.removeprefix(f"{NS}."), t) for v, t in fake.tokens] == [
        ("robot.get_capabilities", None),
        ("plan_named", None),
        ("robot.acquire_control", None),
        ("plan_named", "lease-1"),
        ("enable_torque", "lease-1"),
        ("get_joint_state", None),
        ("stop", None),
        ("get_joint_state", None),
        ("robot.release_control", None),
        ("plan_named", None),
    ]
    assert fake.calls[-2] == ("robot.release_control", {"lease_id": "lease-1"})


def test_a_lease_that_cannot_be_released_is_logged_not_raised():
    fake = FakeBridge()
    s = Session.connect(fake)

    def unreachable(lease_id=None):
        raise RouteAbort("bridge at http://fake not reachable: connection refused")

    fake.do_robot_release_control = unreachable
    with s.leased("test", 30.0):
        pass
    assert s.lease_id is None
    assert s.log[-1]["event"] == "lease_released" and s.log[-1]["ok"] is False
    assert "connection refused" in s.log[-1]["detail"]


def test_a_lease_refused_by_the_node_runs_nothing():
    fake = FakeBridge()
    fake.lease_id = "someone-else"
    s = Session.connect(fake)
    ran = []
    with pytest.raises(RouteAbort, match="not free: CONTROLLER_BUSY"):
        with s.leased("test", 30.0):
            ran.append(True)
    assert not ran and s.lease_id is None
    assert "robot.release_control" not in fake.verbs()
