"""Hand-eye calibration as a camera pose plus the marker's position on the gripper.

Google's 3x4 fit assumes the marker sits straight above the gripper tip. A marker on the
wrist-camera plate sits several centimetres in front of it; the 3x4 fit absorbs that at the
sampled heights and misplaces table points. ``fit-camera`` fits the overhead camera's pose
(with the known intrinsics) and the marker's position in the gripper frame instead, from the
joint angles logged by the sweep.

Synthetic data: the real arm kinematics over Part C's grid, a camera 0.65 m above the work
area, a marker 40 mm in front of and 95 mm above the tip.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "so101-calibration" / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name):
    spec = importlib.util.spec_from_file_location(f"so101cam_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


he = _load("handeye_fit")
kin = _load("so101_kinematics")

K = np.array([[940.0, 0.0, 640.0], [0.0, 940.0, 366.0], [0.0, 0.0, 1.0]])
DIST = np.array([0.01, -0.11, 0.0, 0.0, 0.11])
R0 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
TILT, _ = cv2.Rodrigues(np.array([0.05, -0.04, 0.08]))
R = TILT @ R0
CENTRE = np.array([0.27, 0.04, 0.65])
RVEC, _ = cv2.Rodrigues(R)
TVEC = -R @ CENTRE
MARKER_WORLD = (0.040, 0.0, 0.095)  # forward, left, up from the tip, gripper pointing down
GRID = [(x, y) for x in (0.155, 0.185, 0.215) for y in (0.02, -0.025, -0.07)]
SEED = {"shoulder_pan": 0.0, "shoulder_lift": -35.0, "elbow_flex": 55.0, "wrist_flex": 70.0}
TABLE = [(x, y, 0.0) for x in (0.15, 0.2, 0.25) for y in (-0.08, -0.02, 0.05)]


def _camera(centre):
    rvec, _ = cv2.Rodrigues(R)
    return rvec, -R @ np.asarray(centre, float)


def _sweep_rows(noise=0.3, marker_world=MARKER_WORLD, z_table=0.0, centre=CENTRE,
                heights=(0.035, 0.065), repeats=1):  # fmt: skip
    p = he.marker_in_gripper(marker_world)
    rvec, tvec = _camera(centre)
    rows = [{"event": "start", "z_table_m": z_table}]
    rng = np.random.default_rng(4)
    i = 0
    for dz in heights:
        for x, y in GRID:
            q = kin.solve_vertical((x, y, z_table + dz), SEED | {"wrist_roll": 0.0},
                                   wrist_roll=0.0)  # fmt: skip
            marker = (kin.fk(q) @ np.array([*p, 1.0]))[:3]
            uv, _ = cv2.projectPoints(marker.reshape(1, 3), rvec, tvec, K, DIST)
            i += 1
            for _ in range(repeats):  # the same pose measured again
                rows.append(
                    {
                        "event": "calibration_sample",
                        "pose_idx": i,
                        "tip_xyz_m": [float(v) for v in kin.tip_xyz(q)],
                        "q_meas_deg": {j: float(v) for j, v in q.items()},
                        "marker_uv_px": (uv.reshape(2) + rng.normal(0, noise, 2)).tolist(),
                        "image_size": [1280, 720],
                    }
                )
    return rows


def _scene(scale=1.0, stickers=()):
    """A textured overhead view of the table (the same every time). ``scale``: the camera
    moved along its axis (a 40 mm move at 0.65 m is about 1.06); ``stickers``: pixels where
    marks were stuck on since."""
    rng = np.random.default_rng(7)
    img = cv2.GaussianBlur((rng.random((720, 1280)) * 255).astype(np.uint8), (0, 0), 2)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    if scale != 1.0:
        m = cv2.getRotationMatrix2D((640.0, 360.0), 0.0, scale)
        img = cv2.warpAffine(img, m, (1280, 720), borderMode=cv2.BORDER_REFLECT)
    for u, v in stickers:
        cv2.circle(img, (int(u), int(v)), 9, 255, -1)
    return img


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _files(tmp_path, rows=None, reference=True):
    """The sweep log, its camera intrinsics and (``reference``) the reference frame the
    sweep saves before it moves, recorded in its start event."""
    camera = tmp_path / "camera_overhead.json"
    camera.write_text(
        json.dumps(
            {"model": "standard", "camera_matrix": K.tolist(), "dist_coeffs": DIST.tolist(),
             "image_size": [1280, 720], "passed": True}
        )
    )  # fmt: skip
    rows = list(rows or _sweep_rows())
    if reference:
        ref = tmp_path / "handeye_sweep_x.reference.png"
        cv2.imwrite(str(ref), _scene())
        cam = dict(rows[0].get("camera") or {"intrinsics_sha256": _sha(camera)})
        cam |= {"reference_frame": str(ref), "reference_frame_sha256": _sha(ref)}
        rows[0] = rows[0] | {"camera": cam}
    log = tmp_path / "handeye_sweep_x.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return log, camera


def _fit_camera(tmp_path, *extra, rows=None, name="cal.json", z_table="0", reference=True):
    log, camera = _files(tmp_path, rows, reference)
    out = tmp_path / name
    argv = ["fit-camera", "--samples", str(log), "--camera", str(camera)]
    if z_table is not None:
        argv += ["--z-table", z_table]
    return he.main([*argv, "--out", str(out), *extra]), out


def _table_pixels(points):
    uv, _ = cv2.projectPoints(np.array(points, float), RVEC, TVEC, K, DIST)
    return uv.reshape(-1, 2)


def _unproject(out, uv, capsys, *extra):
    capsys.readouterr()
    assert he.main(["unproject", "--calibration", str(out), "--uv", str(uv[0]), str(uv[1]),
                    *extra]) == 0  # fmt: skip
    return json.loads(capsys.readouterr().out)["xy_m"]


def _worst_table_error_mm(out, capsys, points=TABLE):
    worst = 0.0
    for p, uv in zip(points, _table_pixels(points)):
        x, y = _unproject(out, uv, capsys)
        worst = max(worst, 1000 * float(np.hypot(x - p[0], y - p[1])))
    return worst


# measured to about 3 mm (the truth: 40 / 0 / 95 mm, camera 0.65 m above the table)
MEASURED = ("--marker-offset", "0.038", "0.0", "0.093", "--camera-height", "0.648",
            "--prior-sigma", "0.003")  # fmt: skip


def test_the_camera_model_recovers_the_camera_and_the_marker(tmp_path):
    code, out = _fit_camera(tmp_path, *MEASURED)
    cal = json.loads(out.read_text())
    assert code == 0 and cal["acceptance"]["passed"] and cal["model"] == "camera_pose"
    assert cal["camera_xyz_m"] == pytest.approx(CENTRE.tolist(), abs=0.01)
    # the marker's height leans on the measurement (a vertical gripper cannot fix it):
    # within 1 cm of the truth here, with the measurement 2 mm off; table points are exact
    assert cal["marker_offset_m"] == pytest.approx(MARKER_WORLD, abs=0.01)
    assert cal["rmse_reprojection_px"] < 1.0


def test_table_points_come_back_where_they_are(tmp_path, capsys):
    code, out = _fit_camera(tmp_path, *MEASURED)
    assert code == 0
    assert _worst_table_error_mm(out, capsys) <= 3.0
    # an object's top: unproject at its height, no marker-height shift for this model
    top = (0.2, -0.03, 0.03)
    assert _unproject(out, _table_pixels([top])[0], capsys, "--z", "0.03") == pytest.approx(
        top[:2], abs=0.003
    )


def test_the_3x4_fit_misplaces_table_points_with_a_forward_marker(tmp_path, capsys):
    # the same samples through Google's model, even with the right height: centimetres off
    log, camera = _files(tmp_path)
    out = tmp_path / "proj.json"
    argv = ["fit", "--samples", str(log), "--camera", str(camera), "--z-table", "0"]
    assert he.main([*argv, "--mount-z-offset", "0.095", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["acceptance"]["passed"]  # its own check passes
    assert _worst_table_error_mm(out, capsys) > 20.0


def test_measurements_resolve_what_two_heights_cannot(tmp_path, capsys):
    # The sweep's two heights barely fix the depth; the measured marker and camera heights do.
    code, out = _fit_camera(tmp_path, *MEASURED)
    assert code == 0 and _worst_table_error_mm(out, capsys) <= 3.0
    cal = json.loads(out.read_text())
    assert cal["priors"]["marker_offset_m"] == [0.038, 0.0, 0.093]
    assert cal["priors"]["camera_height_m"] == 0.648


def test_the_fit_needs_the_logged_joint_angles(tmp_path):
    rows = [{k: v for k, v in r.items() if k != "q_meas_deg"} for r in _sweep_rows()]
    with pytest.raises(SystemExit, match="q_meas_deg"):
        _fit_camera(tmp_path, *MEASURED, rows=rows)


def test_the_fit_needs_the_camera_intrinsics(tmp_path):
    log, _ = _files(tmp_path)
    with pytest.raises(SystemExit):
        he.main(["fit-camera", "--samples", str(log), "--z-table", "0",
                 "--out", str(tmp_path / "c.json")])  # fmt: skip


@pytest.mark.parametrize(
    "extra",
    [
        ("--marker-offset", "0.035", "0.0", "-0.09"),  # below the tip
        ("--marker-offset", "0.035", "0.0", "0.5"),  # implausible
        ("--marker-offset", "nan", "0.0", "0.09"),
        ("--camera-height", "-0.6"),
        ("--camera-height", "nan"),
        ("--prior-sigma", "0"),
    ],
)
def test_implausible_measurements_are_refused(tmp_path, extra):
    with pytest.raises(SystemExit):
        _fit_camera(tmp_path, *extra)
    assert not (tmp_path / "cal.json").exists()


def test_a_rejected_camera_fit_does_not_replace_the_calibration(tmp_path):
    rows = _sweep_rows(noise=25.0)  # detections far too noisy
    code, out = _fit_camera(tmp_path, *MEASURED, rows=rows)
    assert code == 1 and not out.exists()
    assert (tmp_path / "cal.rejected.json").exists()


def test_unproject_refuses_a_rejected_camera_calibration(tmp_path, capsys):
    code, out = _fit_camera(tmp_path, *MEASURED)
    assert code == 0
    cal = json.loads(out.read_text())
    out.write_text(json.dumps(cal | {"acceptance": {"passed": False}}))
    with pytest.raises(SystemExit, match="not accepted"):
        _unproject(out, (640.0, 400.0), capsys)


def test_unproject_takes_no_marker_height_for_a_camera_calibration(tmp_path, capsys):
    code, out = _fit_camera(tmp_path, *MEASURED)
    assert code == 0
    with pytest.raises(SystemExit, match="mount"):
        _unproject(out, (640.0, 400.0), capsys, "--mount-z-offset", "0.09")


def test_marker_in_gripper_round_trips_through_a_vertical_pose():
    p = he.marker_in_gripper(MARKER_WORLD)
    q = kin.solve_vertical((0.185, 0.0, 0.035), SEED | {"wrist_roll": 0.0}, wrist_roll=0.0)
    t = kin.fk(q)
    offset = (t @ np.array([*p, 1.0]))[:3] - t[:3, 3]
    assert offset == pytest.approx(MARKER_WORLD, abs=1e-6)


def test_the_camera_height_measurement_is_used(tmp_path):
    # trusted tightly, a measurement 1 cm above the truth pulls the fit up to it
    code, out = _fit_camera(tmp_path, "--camera-height", "0.66", "--prior-sigma", "0.001")
    assert code == 0
    assert json.loads(out.read_text())["camera_xyz_m"][2] == pytest.approx(0.66, abs=0.004)


def test_the_held_out_error_is_measured(tmp_path):
    code, out = _fit_camera(tmp_path, *MEASURED)
    cal = json.loads(out.read_text())
    assert code == 0 and cal["holdout_reprojection_px"] > 0
    assert cal["holdout_reprojection_px"] >= 0.9 * cal["rmse_reprojection_px"]


# ---------------------------------------------------------------- underconstrained fits


def test_a_single_height_sweep_is_refused(tmp_path, capsys):
    rows = _sweep_rows(heights=(0.035,))
    code, out = _fit_camera(tmp_path, *MEASURED, rows=rows)
    assert code == 1 and not out.exists()
    assert not (tmp_path / "cal.rejected.json").exists()  # refused before any fit is written
    assert "one plane" in capsys.readouterr().out


def test_without_measurements_the_table_uncertainty_keeps_it_unpublished(tmp_path, capsys):
    # The gripper points straight down at every pose, so raising the marker along it and
    # lowering the camera by the same amount give the same pixels: no sweep of this kind
    # separates them. The direction is reported as unresolved, not as a small number.
    code, out = _fit_camera(tmp_path)
    assert code == 1 and not out.exists()
    text = (tmp_path / "cal.rejected.json").read_text()
    rejected = json.loads(text)  # valid JSON: no Infinity
    assert "Infinity" not in text and rejected["table_uncertainty_mm"] is None
    check = rejected["acceptance"]["checks"]["table_uncertainty_mm"]
    assert not check["ok"] and check["value"] == "unresolved"
    # with the measurements the same samples are published, uncertainty within 3 mm
    code, out = _fit_camera(tmp_path, *MEASURED, name="measured.json")
    cal = json.loads(out.read_text())
    assert code == 0 and cal["acceptance"]["checks"]["table_uncertainty_mm"]["value"] <= 3.0


def test_repeated_poses_are_held_out_together(tmp_path, monkeypatch):
    # three measurements per pose: every held-out refit must leave all three out, or the
    # held-out error would be judged with the pose's twins still in the fit
    sizes = []
    solve = he._solve_camera

    def recording(frames, uv, k, priors, starts):
        sizes.append(len(uv))
        return solve(frames, uv, k, priors, starts)

    monkeypatch.setattr(he, "_solve_camera", recording)
    rows = _sweep_rows(repeats=3)
    n = len(rows) - 1
    code, _ = _fit_camera(tmp_path, *MEASURED, rows=rows)
    assert code == 0
    fits = [k for k in sizes if k == n]  # the fit itself (re-solved as its weights settle)
    holdout = [k for k in sizes if k != n]
    assert fits and sizes[: len(fits)] == fits  # all full fits come first
    assert len(holdout) == n // 3 and set(holdout) == {n - 3}


@pytest.mark.parametrize(
    "camera, axis, offset, why",
    [
        ((0.27, 0.04, -4.0), (0, 0, -1), (0.04, 0, 0.09), "above the table"),
        ((0.27, 0.04, 0.65), (0, 0, 1), (0.04, 0, 0.09), "look down"),
        ((0.27, 0.04, 0.65), (0, 0, -1), (0.04, 0, -0.05), "marker"),
        ((0.27, 0.04, 0.65), (0, 0, -1), (0.6, 0, 0.09), "marker"),
        ((5.0, 0.04, 0.65), (0, 0, -1), (0.04, 0, 0.09), "far"),
    ],
)
def test_physically_impossible_results_are_named(camera, axis, offset, why):
    problem = he.camera_plausibility_problem(np.array(camera), np.array(axis, float),
                                             np.array(offset), 0.0)  # fmt: skip
    assert problem is not None and why in problem
    assert he.camera_plausibility_problem(np.array((0.27, 0.04, 0.65)), np.array((0, 0, -1.0)),
                                          np.array((0.04, 0, 0.09)), 0.0) is None  # fmt: skip


def test_the_camera_height_is_measured_above_the_table(tmp_path, capsys):
    # a table 24 mm below the base: the lens is 0.65 m above the table, 0.626 m above the base
    z_table = -0.024
    centre = (0.27, 0.04, z_table + 0.65)
    rows = _sweep_rows(z_table=z_table, centre=centre)
    code, out = _fit_camera(tmp_path, "--marker-offset", "0.04", "0.0", "0.095",
                            "--camera-height", "0.65", "--prior-sigma", "0.003", rows=rows,
                            z_table=str(z_table))  # fmt: skip
    cal = json.loads(out.read_text())
    assert code == 0 and cal["camera_xyz_m"][2] == pytest.approx(centre[2], abs=0.005)
    rvec, tvec = _camera(centre)
    worst = 0.0
    for x, y in ((0.15, -0.08), (0.25, 0.05), (0.2, -0.02)):
        uv, _ = cv2.projectPoints(np.array([[x, y, z_table]]), rvec, tvec, K, DIST)
        gx, gy = _unproject(out, uv.reshape(2), capsys)
        worst = max(worst, 1000 * float(np.hypot(gx - x, gy - y)))
    assert worst <= 3.0


def test_a_camera_height_needs_the_table_height(tmp_path):
    with pytest.raises(SystemExit, match="z-table"):
        _fit_camera(tmp_path, "--camera-height", "0.65", z_table=None)


def test_an_implausible_fit_is_never_accepted():
    good = {"rmse_reprojection_px": 0.5, "holdout_reprojection_px": 0.7,
            "rmse_localization_mm": 0.3, "table_uncertainty_mm": 1.0,
            "plausibility_problem": None}  # fmt: skip
    assert he.camera_acceptance(good)["passed"]
    bad = good | {"plausibility_problem": "the camera must be above the table"}
    acc = he.camera_acceptance(bad)
    assert not acc["passed"] and not acc["checks"]["physically_plausible"]["ok"]


@pytest.mark.parametrize(
    "wrong",
    [
        ("--camera-height", "0.62"),  # 3 cm low, nothing else measured
        ("--marker-offset", "0.04", "0.0", "0.075"),  # 2 cm low, nothing else measured
        ("--marker-offset", "0.04", "0.0", "0.075", "--camera-height", "0.62"),
        ("--marker-offset", "0.04", "0.0", "0.115", "--camera-height", "0.65"),
    ],
)
def test_a_wrong_measurement_is_never_accepted_with_a_smaller_uncertainty(tmp_path, capsys,
                                                                         wrong):  # fmt: skip
    # 18 poses at two heights, 0.3 px noise: the measurements decide the depth, and their
    # sigma (default 10 mm) must carry into the table uncertainty, not shrink with the pixels
    code, out = _fit_camera(tmp_path, *wrong)
    if code == 0:
        unc = json.loads(out.read_text())["table_uncertainty_mm"]
        assert _worst_table_error_mm(out, capsys, [(x, y, 0.0) for x, y in GRID]) <= unc
    else:
        rejected = json.loads((tmp_path / "cal.rejected.json").read_text())
        assert not rejected["acceptance"]["checks"]["table_uncertainty_mm"]["ok"]


def test_a_measurement_counts_with_its_own_sigma(tmp_path):
    # the same measured values: trusted to 10 mm they cannot promise 3 mm on the table,
    # trusted to 3 mm they can
    loose = [a for a in MEASURED if a not in ("--prior-sigma", "0.003")]
    code, _ = _fit_camera(tmp_path, *loose, name="loose.json")
    rejected = json.loads((tmp_path / "loose.rejected.json").read_text())
    assert code == 1 and rejected["table_uncertainty_mm"] > 3.0
    code, out = _fit_camera(tmp_path, *MEASURED, name="tight.json")
    assert code == 0 and json.loads(out.read_text())["table_uncertainty_mm"] <= 3.0


def test_an_unresolved_direction_is_reported_not_dropped():
    rng = np.random.default_rng(0)
    jac = rng.normal(size=(40, 4))
    cov = he.parameter_covariance(jac)
    assert cov == pytest.approx(np.linalg.inv(jac.T @ jac), rel=1e-6)
    units = jac * np.array([1e6, 1.0, 1.0, 1e-3])  # same data, other units: still resolved
    assert he.parameter_covariance(units) == pytest.approx(np.linalg.inv(units.T @ units), rel=1e-6)
    jac[:, 3] = jac[:, 2] * 1000.0  # two parameters only ever seen together (any units)
    assert he.parameter_covariance(jac) is None
    jac[:, 3] += rng.normal(scale=1e-3, size=40)  # the same to 1e-6, as a numeric derivative
    assert he.parameter_covariance(jac) is None


@pytest.mark.parametrize("model", ["camera", "3x4"])
@pytest.mark.parametrize("z", ["nan", "inf", "-inf"])
def test_unproject_needs_a_finite_height(tmp_path, capsys, model, z):
    out = _accepted(tmp_path, model)
    capsys.readouterr()
    with pytest.raises(SystemExit, match="finite"):
        he.main(["unproject", "--calibration", str(out), "--uv", "640", "400", f"--z={z}"])
    assert capsys.readouterr().out == ""  # no JSON with NaN in it


def test_unproject_refuses_a_plane_behind_the_camera(tmp_path, capsys):
    out = _accepted(tmp_path, "camera")  # the camera is 0.65 m above the table
    assert len(_unproject(out, (640.0, 400.0), capsys, "--z", "0.3")) == 2  # in front: fine
    capsys.readouterr()
    with pytest.raises(SystemExit, match="behind the camera"):
        he.main(["unproject", "--calibration", str(out), "--uv", "640", "400", "--z", "1.5"])
    assert capsys.readouterr().out == ""


def _accepted(tmp_path, model):
    if model == "camera":
        code, out = _fit_camera(tmp_path, *MEASURED)
    else:
        log, camera = _files(tmp_path)
        out = tmp_path / "proj.json"
        argv = ["fit", "--samples", str(log), "--camera", str(camera), "--z-table", "0"]
        code = he.main([*argv, "--mount-z-offset", "0.095", "--out", str(out)])
    assert code == 0
    return out


def test_fit_camera_uses_only_the_intrinsics_the_sweep_recorded(tmp_path):
    import hashlib

    rows = _sweep_rows()
    _, camera = _files(tmp_path)
    device = "/dev/v4l/by-id/usb-test-overhead-video-index0"
    rows[0]["camera"] = {"device": device, "intrinsics_sha256": "0" * 64}  # another file
    code, out = _fit_camera(tmp_path, *MEASURED, rows=rows)
    assert code == 1 and not out.exists() and not (tmp_path / "cal.rejected.json").exists()
    rows[0]["camera"]["intrinsics_sha256"] = hashlib.sha256(camera.read_bytes()).hexdigest()
    code, out = _fit_camera(tmp_path, *MEASURED, rows=rows)
    assert code == 0 and json.loads(out.read_text())["sweep_camera"]["device"] == device


@pytest.mark.parametrize("noise", [0.3, 1.5])  # the real sweep showed ~1.5 px
def test_the_uncertainty_uses_the_weights_the_solver_used(tmp_path, noise):
    rows = _sweep_rows(noise=noise)
    code, out = _fit_camera(tmp_path, *MEASURED, rows=rows)
    cal = json.loads((out if code == 0 else tmp_path / "cal.rejected.json").read_text())
    samples = [r for r in rows if r["event"] == "calibration_sample"]
    intr = {"model": "standard", "camera_matrix": K, "dist_coeffs": DIST}
    uv = he.undistort_pixels(np.array([s["marker_uv_px"] for s in samples]), intr)
    frames = he.sample_gripper_frames(samples)
    priors = he.camera_priors([0.038, 0.0, 0.093], 0.648, 0.003, 0.0045, 0.0,
                              cal["pixel_sigma_px"])  # fmt: skip
    x = np.r_[cal["camera_rvec"], cal["camera_tvec"], cal["marker_in_gripper_m"]]
    res = he._camera_residuals(frames, uv, K, priors)
    r = res(x)
    jac = he._numeric_jacobian(res, x)
    # 1. the solver minimized this weighted objective: one more Gauss-Newton step moves
    #    no table point measurably
    step = -np.linalg.solve(jac.T @ jac, jac.T @ r)
    for gx, gy in he.TABLE_CHECK_XY_M:
        uv0 = he._project_pinhole(np.array([[gx, gy, 0.0]]), x[:3], x[3:6], K)[0]
        a = he.ray_to_plane(x[:3], x[3:6], K, uv0[0], uv0[1], 0.0)
        b = he.ray_to_plane((x + step)[:3], (x + step)[3:6], K, uv0[0], uv0[1], 0.0)
        assert 1000 * np.hypot(a[0] - b[0], a[1] - b[1]) < 0.01
    # 2. the pixel weight is the noise the pixel residuals show
    n_px = 2 * len(samples)
    assert float(r[:n_px] @ r[:n_px]) / (n_px - x.size) == pytest.approx(1.0, rel=0.02)
    # 3. the reported uncertainty is that objective's covariance, nothing re-weighted
    unc = he.table_uncertainty_mm(x, frames, uv, K, priors, 0.0)
    assert cal["table_uncertainty_mm"] == pytest.approx(unc, abs=0.01)


def _equivalent_on_the_table(m, z_plane, a):
    """The same table mapping, another third row: on the plane Z = z_plane only
    M[2,2] * z_plane + M[2,3] matters, so both may change together."""
    m = np.array(m, float)
    m[2, 2] += a
    m[2, 3] -= a * z_plane
    return m


def test_a_legacy_3x4_matrix_locates_what_it_located_before(tmp_path, capsys):
    # A 3x4 fit is no physical camera: its scale and sign are arbitrary, and its third row
    # is weakly fixed by the sweep, so its depth sign away from the samples (at the base,
    # say) means nothing. unproject applies no depth check to it.
    out = _accepted(tmp_path, "3x4")
    cal = json.loads(out.read_text())
    m = np.array(cal["projection_matrix_3x4"])
    table = [(x, y, 0.0) for x, y in GRID]
    ref = [_unproject(out, uv, capsys) for uv in _table_pixels(table)]
    z_plane = 0.0 - cal["mount_z_offset_m"]
    variants = {
        "scaled": m * 2.5,
        "negated": -m,
        "base_behind": _equivalent_on_the_table(m, z_plane, -20.0),  # M[2,3] < 0 now
    }
    assert variants["base_behind"][2, 3] < 0
    for name, mv in variants.items():
        legacy = tmp_path / f"legacy_{name}.json"
        legacy.write_text(json.dumps(cal | {"projection_matrix_3x4": mv.tolist()}))
        got = [_unproject(legacy, uv, capsys) for uv in _table_pixels(table)]
        assert np.array(got) == pytest.approx(np.array(ref), abs=1e-6), name


# ---------------------------------------------------------------- table points in the fit

TABLE_XY = [(0.15, 0.04), (0.25, 0.04), (0.15, -0.09), (0.25, -0.09),  # workspace corners
            (0.2, -0.02), (0.17, 0.0), (0.23, -0.06)]  # fmt: skip


def _write_table_points(tmp_path, data, name, frame_scale=1.0):
    """The table-points file and the overhead frame its pixels were read from (the scene with
    the stickers on; ``frame_scale`` != 1: taken after the camera moved)."""
    frame = tmp_path / (Path(name).stem + ".frame.png")
    stickers = [p["uv_px"] for p in data["points"]
                if "uv_px" in p and np.all(np.isfinite(p["uv_px"]))]  # fmt: skip
    cv2.imwrite(str(frame), _scene(frame_scale, stickers))
    path = tmp_path / name  # the photo's hash, recorded when its pixels were read
    path.write_text(json.dumps({"frame": frame.name, "frame_sha256": _sha(frame)} | data))
    return path


def _table_points_file(tmp_path, xys=TABLE_XY, shift_mm=None, name="tp.json", edit=None,
                       frame_scale=1.0):  # fmt: skip
    """Points marked with the tip (xy_m) and their stickers' raw pixels, as a person would
    collect them after mark_table_points.py. ``shift_mm``: {index: (dx, dy)} misplaced marks."""
    points = []
    for n, (x, y) in enumerate(xys):
        (u, v) = _table_pixels([(x, y, 0.0)])[0]
        dx, dy = (shift_mm or {}).get(n, (0.0, 0.0))
        points.append({"point": n + 1, "xy_m": [x + dx / 1000, y + dy / 1000],
                       "uv_px": [float(u), float(v)]})  # fmt: skip
    data = {"z_table_m": 0.0, "points": points}
    if edit:
        edit(data)
    return _write_table_points(tmp_path, data, name, frame_scale)


def _calibration(out):
    p = Path(out)
    return json.loads((p if p.exists() else p.with_name(p.stem + ".rejected.json")).read_text())


def test_table_points_resolve_what_no_sweep_can(tmp_path, capsys):
    # no measurements at all: the marker/camera height trade-off is fixed by the table points
    code, _ = _fit_camera(tmp_path, name="sweep_only.json")
    assert code == 1  # unresolved without them (see above)
    tp = _table_points_file(tmp_path)
    code, out = _fit_camera(tmp_path, "--table-points", str(tp))
    cal = json.loads(out.read_text())
    assert code == 0 and cal["acceptance"]["passed"]
    assert cal["table_uncertainty_mm"] <= 3.0
    assert cal["table_loo_rmse_mm"] <= 2.0  # the sweep's 0.3 px noise, nothing more
    assert cal["camera_xyz_m"] == pytest.approx(CENTRE.tolist(), abs=0.005)
    assert cal["marker_offset_m"] == pytest.approx(MARKER_WORLD, abs=0.005)
    assert _worst_table_error_mm(out, capsys) <= 2.0


def test_each_point_is_judged_with_itself_left_out(tmp_path):
    # one mark 20 mm off: in the fit it pulls the camera toward itself, so its in-fit miss is
    # smaller; held out, it is judged against a camera fitted without it
    tp = _table_points_file(tmp_path, shift_mm={4: (20.0, 0.0)})
    code, out = _fit_camera(tmp_path, "--table-points", str(tp))
    cal = _calibration(out)
    bad = cal["table_points"][4]
    assert bad["loo_error_mm"] == pytest.approx(20.0, abs=1.5)  # judged without itself
    assert bad["error_mm"] < bad["loo_error_mm"] - 1.0  # in the fit it pulls the camera
    assert code == 1 and cal["table_loo_rmse_mm"] > 3.0


def test_marks_that_disagree_keep_it_unpublished(tmp_path):
    # the fit is confident, but the marks disagree with each other by 5 mm: held out, they
    # say so
    shifts = {n: ((5.0 if n % 2 else -5.0), 0.0) for n in range(len(TABLE_XY))}
    tp = _table_points_file(tmp_path, shift_mm=shifts)
    code, out = _fit_camera(tmp_path, "--table-points", str(tp))
    cal = _calibration(out)
    checks = cal["acceptance"]["checks"]
    assert code == 1 and not out.exists()
    assert checks["table_uncertainty_mm"]["ok"] and not checks["table_loo_rmse_mm"]["ok"]
    assert all("loo_error_mm" in p and "error_mm" in p for p in cal["table_points"])


def test_table_point_pixels_go_through_the_lens_model(tmp_path, monkeypatch):
    # a strong wide-angle lens, a noise-free sweep and exact marks: only a skipped lens
    # model could leave a miss
    monkeypatch.setitem(globals(), "DIST", np.array([-0.38, 0.22, 0.0, 0.0, -0.08]))
    tp = _table_points_file(tmp_path)
    _, out = _fit_camera(tmp_path, "--table-points", str(tp), rows=_sweep_rows(noise=0.0))
    cal = json.loads(out.read_text())
    assert max(p["error_mm"] for p in cal["table_points"]) < 0.1


@pytest.mark.parametrize(
    "edit, why",
    [
        (lambda d: d["points"][0].update(uv_px=[float("nan"), 3.0]), "finite"),
        (lambda d: d["points"][0].update(uv_px=[1500.0, 300.0]), "outside"),
        (lambda d: d["points"][0].pop("xy_m"), "xy_m"),
        (lambda d: d.update(z_table_m=0.02), "z_table"),
        (lambda d: d.update(points=d["points"][:5]), "at least 6"),
        (lambda d: d["points"][0].update(role="check"), "role"),  # roles are gone: say so
    ],
)
def test_a_bad_table_points_file_is_refused_before_fitting(tmp_path, capsys, edit, why):
    tp = _table_points_file(tmp_path, edit=edit)
    with pytest.raises(SystemExit, match=why):
        _fit_camera(tmp_path, "--table-points", str(tp))
    assert not (tmp_path / "cal.json").exists() and not (tmp_path / "cal.rejected.json").exists()


@pytest.mark.parametrize("bad", ["0", "-0.002", "nan"])
def test_the_table_sigma_must_be_positive(tmp_path, bad):
    tp = _table_points_file(tmp_path)
    with pytest.raises(SystemExit, match="table-sigma"):
        _fit_camera(tmp_path, "--table-points", str(tp), "--table-sigma", bad)


# ---------------------------------------------------------------- joint offsets in the fit

OFFSETS = {"shoulder_lift": 1.5, "elbow_flex": -3.0, "wrist_flex": -4.0}  # the arm's true error


def _shifted(q, offsets):
    return q | {j: q[j] + v for j, v in offsets.items()}


def _offset_arm_files(tmp_path, offsets=OFFSETS, xys=TABLE_XY, with_q=True):
    """A sweep and marked points from an arm whose joint readings are off by ``offsets``:
    the logs hold the readings, the marker and the tip are where the true angles put them."""
    p = he.marker_in_gripper(MARKER_WORLD)
    rvec, tvec = _camera(CENTRE)
    rng = np.random.default_rng(4)
    rows = [{"event": "start", "z_table_m": 0.0}]
    for i, (dz, (x, y)) in enumerate(((dz, g) for dz in (0.035, 0.065) for g in GRID), 1):
        q = kin.solve_vertical((x, y, dz), SEED | {"wrist_roll": 0.0}, wrist_roll=0.0)
        marker = (kin.fk(_shifted(q, offsets)) @ np.array([*p, 1.0]))[:3]
        uv, _ = cv2.projectPoints(marker.reshape(1, 3), rvec, tvec, K, DIST)
        rows.append({"event": "calibration_sample", "pose_idx": i,
                     "tip_xyz_m": [float(v) for v in kin.tip_xyz(q)],
                     "q_meas_deg": {j: float(v) for j, v in q.items()},
                     "marker_uv_px": (uv.reshape(2) + rng.normal(0, 0.3, 2)).tolist(),
                     "image_size": [1280, 720]})  # fmt: skip
    points = []
    for x, y in xys:
        q = kin.solve_vertical((x, y, 0.01), SEED | {"wrist_roll": 0.0}, wrist_roll=0.0)
        true_tip = kin.tip_xyz(_shifted(q, offsets))
        (u, v) = _table_pixels([(true_tip[0], true_tip[1], 0.0)])[0]
        point = {"point": len(points) + 1,
                 "xy_m": [float(c) for c in kin.tip_xyz(q)[:2]],  # what the run records
                 "uv_px": [float(u), float(v)]}  # fmt: skip
        if with_q:
            point["q_meas_deg"] = {j: float(c) for j, c in q.items()}
        points.append(point)
    tp = _write_table_points(tmp_path, {"z_table_m": 0.0, "points": points}, "tp_offsets.json")
    return rows, tp


MORE_XY = [*TABLE_XY, (0.16, -0.05), (0.24, 0.02)]


def test_joint_offsets_explain_what_no_camera_pose_can(tmp_path):
    rows, tp = _offset_arm_files(tmp_path, xys=MORE_XY)
    code, _ = _fit_camera(tmp_path, "--table-points", str(tp), rows=rows, name="plain.json")
    plain = json.loads((tmp_path / "plain.rejected.json").read_text())
    assert code == 1 and plain["table_loo_rmse_mm"] > 3.0  # the camera cannot absorb them
    code, out = _fit_camera(tmp_path, "--table-points", str(tp), "--fit-joint-offsets",
                            rows=rows)  # fmt: skip
    cal = json.loads(he.diagnostic_path(out).read_text())
    assert code == 1 and not out.exists()  # a diagnosis, never the calibration
    assert cal["acceptance"]["fit_checks_passed"] and cal["table_loo_rmse_mm"] <= 1.5
    for joint, true in OFFSETS.items():
        assert cal["joint_offsets_deg"][joint] == pytest.approx(true, abs=1.0), joint
    assert cal["camera_xyz_m"] == pytest.approx(CENTRE.tolist(), abs=0.01)


def test_a_correct_arm_gets_offsets_near_zero(tmp_path):
    rows, tp = _offset_arm_files(tmp_path, offsets={})
    _, out = _fit_camera(tmp_path, "--table-points", str(tp), "--fit-joint-offsets",
                         rows=rows)  # fmt: skip
    cal = json.loads(he.diagnostic_path(out).read_text())
    assert max(abs(v) for v in cal["joint_offsets_deg"].values()) < 1.0


def test_joint_offsets_need_table_points_with_joint_angles(tmp_path):
    rows, tp = _offset_arm_files(tmp_path, with_q=False)
    with pytest.raises(SystemExit, match="q_meas_deg"):
        _fit_camera(tmp_path, "--table-points", str(tp), "--fit-joint-offsets", rows=rows)
    with pytest.raises(SystemExit, match="table-points"):
        _fit_camera(tmp_path, "--fit-joint-offsets", rows=rows)
    assert not (tmp_path / "cal.json").exists() and not (tmp_path / "cal.rejected.json").exists()


@pytest.mark.parametrize("bad", ["0", "-2", "nan"])
def test_the_joint_sigma_must_be_positive(tmp_path, bad):
    rows, tp = _offset_arm_files(tmp_path)
    with pytest.raises(SystemExit, match="joint-sigma"):
        _fit_camera(tmp_path, "--table-points", str(tp), "--fit-joint-offsets",
                    "--joint-sigma", bad, rows=rows)  # fmt: skip


def test_without_the_option_no_offsets_are_reported(tmp_path):
    tp = _table_points_file(tmp_path)
    _, out = _fit_camera(tmp_path, "--table-points", str(tp))
    assert json.loads(out.read_text())["joint_offsets_deg"] is None


def test_the_joint_sigma_bounds_the_offsets(tmp_path):
    rows, tp = _offset_arm_files(tmp_path, xys=MORE_XY)
    _, out = _fit_camera(tmp_path, "--table-points", str(tp), "--fit-joint-offsets",
                         "--joint-sigma", "0.01", rows=rows)  # fmt: skip
    cal = json.loads(he.diagnostic_path(out).read_text())
    assert max(abs(v) for v in cal["joint_offsets_deg"].values()) < 0.1  # held near zero


def test_a_joint_offset_fit_never_becomes_the_calibration(tmp_path, capsys):
    """The offsets correct joint angles the arm does not use: the camera fitted with them
    locates wrongly for the uncorrected arm, so it is a diagnosis, not a calibration."""
    rows, tp = _offset_arm_files(tmp_path, xys=MORE_XY)
    accepted = tmp_path / "cal.json"
    accepted.write_text('{"previous": "calibration"}')
    code, out = _fit_camera(tmp_path, "--table-points", str(tp), "--fit-joint-offsets",
                            rows=rows)  # fmt: skip
    diag = he.diagnostic_path(out)
    cal = json.loads(diag.read_text())
    assert code == 1 and json.loads(accepted.read_text()) == {"previous": "calibration"}
    assert cal["acceptance"]["fit_checks_passed"]  # a good diagnosis...
    assert not cal["acceptance"]["passed"] and "no calibration" in cal["diagnostic"]
    assert "DIAGNOSTIC ONLY" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="joint-offset diagnosis"):  # ...that never locates
        he.load_object_calibration(diag)
    forged = tmp_path / "forged.json"  # even marked accepted by hand
    forged.write_text(json.dumps(cal | {"acceptance": {"passed": True}, "diagnostic": None}))
    with pytest.raises(SystemExit, match="joint-offset diagnosis"):
        he.load_object_calibration(forged)


# ---------------------------------------------------------------- one camera session


def test_marks_from_another_camera_position_are_refused(tmp_path, capsys):
    """The marks' pixels were read from a frame taken after the camera moved 40 mm: they may
    fit well among themselves, but they are not the sweep's camera, so nothing is published."""
    tp = _table_points_file(tmp_path, frame_scale=1.06)
    code, out = _fit_camera(tmp_path, "--table-points", str(tp))
    text = capsys.readouterr().out
    assert code == 1 and "the camera moved" in text
    assert not out.exists() and not he.rejected_path(out).exists()


def test_the_session_check_is_recorded(tmp_path):
    tp = _table_points_file(tmp_path)
    code, out = _fit_camera(tmp_path, "--table-points", str(tp))
    session = json.loads(out.read_text())["table_points_session"]
    assert code == 0 and session["camera_shift_px"] < 0.5  # stickers added, camera still
    assert session["frame_sha256"] == _sha(tmp_path / "tp.frame.png")


@pytest.mark.parametrize(
    "case, why",
    [
        ("no reference", "records no reference frame"),
        ("reference replaced", "not the one the sweep saved"),
        ("no frame named", "does not name the overhead frame"),
        ("frame missing", "not found"),
        ("blank frame", "too few features"),
    ],
)
def test_table_points_need_a_frame_from_the_sweeps_camera(tmp_path, capsys, case, why):
    tp = _table_points_file(tmp_path)
    data = json.loads(tp.read_text())
    if case == "no frame named":
        tp.write_text(json.dumps({k: v for k, v in data.items() if k != "frame"}))
    if case == "frame missing":
        (tmp_path / data["frame"]).unlink()
    if case == "blank frame":  # annotated as such: its hash is the recorded one
        cv2.imwrite(str(tmp_path / data["frame"]), np.full((720, 1280), 128, np.uint8))
        tp.write_text(json.dumps(data | {"frame_sha256": _sha(tmp_path / data["frame"])}))
    if case == "reference replaced":
        log, camera = _files(tmp_path)
        cv2.imwrite(str(tmp_path / "handeye_sweep_x.reference.png"), _scene(1.06))
        code = he.main(["fit-camera", "--samples", str(log), "--camera", str(camera),
                        "--z-table", "0", "--table-points", str(tp),
                        "--out", str(tmp_path / "cal.json")])  # fmt: skip
    else:
        code, _ = _fit_camera(tmp_path, "--table-points", str(tp),
                              reference=case != "no reference")  # fmt: skip
    assert code == 1 and why in capsys.readouterr().out
    assert not (tmp_path / "cal.json").exists()


def test_camera_shift_tells_a_still_camera_from_a_moved_one():
    still = he.camera_shift_px(_scene(), _scene(1.0, [(300, 200), (900, 500)]))
    nudged = he.camera_shift_px(_scene(), _scene(1.003))  # a 2 mm move along the axis
    moved = he.camera_shift_px(_scene(), _scene(1.06))
    assert still < 0.5 < he.MAX_CAMERA_SHIFT_PX < nudged < moved


def test_a_camera_tilt_that_moves_one_corner_is_caught():
    corners = np.float32([[0, 0], [1279, 0], [1279, 719], [0, 719]])
    tilted = corners + np.float32([[3, 2], [0, 0], [0, 0], [0, 0]])  # one corner moves ~3.6 px
    warped = cv2.warpPerspective(_scene(), cv2.getPerspectiveTransform(corners, tilted),
                                 (1280, 720), borderMode=cv2.BORDER_REFLECT)  # fmt: skip
    assert he.camera_shift_px(_scene(), warped) == pytest.approx(3.6, abs=0.5)


def test_another_scene_cannot_be_compared():
    other = np.random.default_rng(99).random((720, 1280))
    other = cv2.normalize(cv2.GaussianBlur((other * 255).astype(np.uint8), (0, 0), 2), None,
                          0, 255, cv2.NORM_MINMAX)  # fmt: skip
    assert he.camera_shift_px(_scene(), other) is None  # some matches, no consistent camera


# ---------------------------------------------------------------- distinct physical marks


def test_copied_rows_are_not_more_marks(tmp_path):
    """Six rows copied from two marks are two marks, not six."""
    two = [TABLE_XY[0], TABLE_XY[3]] * 3
    def relabel(d):
        for p in d["points"]:
            p["point"] = p["point"] % 2

    tp = _table_points_file(tmp_path, xys=two, edit=relabel)
    with pytest.raises(SystemExit, match=r"at least 6 distinct marks \(has 2 in 6 rows"):
        _fit_camera(tmp_path, "--table-points", str(tp))


def test_repeating_marks_does_not_change_the_verdict(tmp_path):
    """One mark is 9 mm off. Repeating three good marks must neither lower the held-out
    RMS nor move the fit: each mark weighs one, however often it was recorded."""
    shift = {4: (9.0, 0.0)}
    tp = _table_points_file(tmp_path, shift_mm=shift, name="tp_once.json")
    code, out = _fit_camera(tmp_path, "--table-points", str(tp), name="once.json")
    once = _calibration(out)

    def repeat(d):
        d["points"] += [dict(p) for p in d["points"][:3]]

    tp = _table_points_file(tmp_path, shift_mm=shift, name="tp_twice.json", edit=repeat)
    code2, out = _fit_camera(tmp_path, "--table-points", str(tp), name="twice.json")
    twice = _calibration(out)
    assert twice["table_marks"] == once["table_marks"] == len(TABLE_XY)
    assert twice["table_loo_rmse_mm"] == pytest.approx(once["table_loo_rmse_mm"], abs=0.01)
    assert twice["camera_xyz_m"] == pytest.approx(once["camera_xyz_m"], abs=1e-4)
    assert code == code2 == 1 and twice["table_loo_rmse_mm"] > he.MAX_TABLE_LOO_RMSE_MM


def test_every_row_of_a_mark_is_held_out_together(tmp_path):
    """A mark 20 mm off, recorded twice: held out one row at a time, the other copy would
    keep it in the fit and hide it; held out together, both rows show the 20 mm."""
    def again(d):
        p = d["points"][4]  # observed again: the tip and the pixel 1 mm / 1 px off
        d["points"].append(p | {"xy_m": [p["xy_m"][0] + 0.001, p["xy_m"][1]],
                                "uv_px": [p["uv_px"][0] + 1.0, p["uv_px"][1]]})  # fmt: skip

    tp = _table_points_file(tmp_path, shift_mm={4: (20.0, 0.0)}, edit=again)
    _, out = _fit_camera(tmp_path, "--table-points", str(tp))
    rows = [p for p in _calibration(out)["table_points"] if p["point"] == 5]
    assert len(rows) == 2 and rows[0]["mark"] == rows[1]["mark"]
    assert all(p["loo_error_mm"] == pytest.approx(20.0, abs=1.5) for p in rows)


def test_marks_bunched_in_one_corner_do_not_cover_the_workspace(tmp_path):
    bunch = [(0.15 + 0.012 * i, 0.03 + 0.012 * j) for i in range(3) for j in range(2)]
    tp = _table_points_file(tmp_path, xys=bunch)
    code, out = _fit_camera(tmp_path, "--table-points", str(tp))
    check = _calibration(out)["acceptance"]["checks"]["table_mark_coverage"]
    assert code == 1 and not out.exists()
    assert not check["ok"] and check["value"] < he.MIN_MARK_COVERAGE


def test_rows_are_grouped_by_label_tip_or_sticker_pixel():
    rows = [{"point": 1, "xy_m": [0.20, 0.00], "uv_px": [100, 100]},
            {"point": 2, "xy_m": [0.205, 0.004], "uv_px": [104, 103]},  # tip within 1 cm
            {"point": 3, "xy_m": [0.30, 0.10], "uv_px": [500, 300]},
            {"point": 1, "xy_m": [0.202, 0.001], "uv_px": [101, 99]},  # label
            {"point": 4, "xy_m": [0.30, 0.0], "uv_px": [600, 400]},
            {"point": 5, "xy_m": [0.301, 0.0], "uv_px": [600, 404]}]  # pixel and tip
    marks = he.group_marks(rows)
    assert marks == [1, 1, 2, 1, 3, 3] and he.mark_conflict(rows, marks) is None


@pytest.mark.parametrize(
    "row, why",
    [
        ({"point": 9, "xy_m": [0.28, 0.07], "uv_px": [100, 100]}, "tips"),  # one sticker, 2 tips
        ({"point": 9, "xy_m": [0.20, 0.0], "uv_px": [400, 400]}, "pixels"),  # one tip, 2 stickers
        ({"point": 1, "xy_m": [0.28, 0.07], "uv_px": [400, 400]}, "same label"),
    ],
)
def test_rows_of_one_mark_that_disagree_are_refused(row, why):
    rows = [{"point": 1, "xy_m": [0.20, 0.0], "uv_px": [100, 100]}, row]
    problem = he.mark_conflict(rows, he.group_marks(rows))
    assert problem and why in problem


def test_a_direct_fit_refuses_rows_that_disagree():
    samples = [r for r in _sweep_rows() if r["event"] == "calibration_sample"]
    rows = [{"point": n + 1, "xy_m": list(xy), "uv_px": [100.0 + 80 * n, 300.0]}
            for n, xy in enumerate(TABLE_XY)]  # fmt: skip
    rows.append({"point": 99, "xy_m": [0.21, 0.06], "uv_px": rows[0]["uv_px"]})
    with pytest.raises(ValueError, match="but disagree"):
        he.fit_camera_handeye(samples, K, table_points=rows)


def test_one_sticker_cannot_be_two_marks(tmp_path):
    """Five stickers and a sixth row that reuses sticker 1's pixel under another label and
    tip: not six marks, and not a mark whose tip and pixel disagree."""
    def reuse(d):
        d["points"].append({"point": 99, "xy_m": [0.21, 0.06], "uv_px": d["points"][0]["uv_px"]})

    tp = _table_points_file(tmp_path, xys=TABLE_XY[:5], edit=reuse)
    with pytest.raises(SystemExit, match=r"are one mark .* but disagree"):
        _fit_camera(tmp_path, "--table-points", str(tp))
    assert not (tmp_path / "cal.json").exists() and not (tmp_path / "cal.rejected.json").exists()


def test_the_same_sticker_under_another_label_counts_once(tmp_path):
    def relabel(d):
        d["points"].append(dict(d["points"][0]) | {"point": 99})

    tp = _table_points_file(tmp_path, xys=TABLE_XY[:5], edit=relabel)
    with pytest.raises(SystemExit, match=r"at least 6 distinct marks \(has 5 in 6 rows"):
        _fit_camera(tmp_path, "--table-points", str(tp))


# ---------------------------------------------------------------- coverage is overlap


def _samples_at(xys):
    return [{"tip_xyz_m": [x, y, 0.035]} for x, y in xys]


def _rows_at(xys):
    return [{"mark": i, "xy_m": [x, y]} for i, (x, y) in enumerate(xys)]


def test_coverage_is_the_shared_area_over_the_sweeps():
    sweep = _samples_at([(0, 0), (1, 0), (1, 1), (0, 1)])

    def cover(xys):
        return he.mark_coverage(_rows_at(xys), sweep)

    assert cover([(0, 0), (1, 0), (1, 1), (0, 1)]) == pytest.approx(1)
    assert cover([(-1, -1), (3, -1), (3, 3), (-1, 3)]) == pytest.approx(1)  # larger: still 1
    assert cover([(0, 0), (0.5, 0), (0.5, 1), (0, 1)]) == pytest.approx(0.5)
    assert cover([(2, 0), (3, 0), (3, 1), (2, 1)]) == 0.0  # beside it


def test_marks_outside_the_sweep_do_not_cover_it(tmp_path):
    """Six marks well spread, but all beside the sweep's grid: they cover none of it."""
    beside = [(0.24, 0.03), (0.30, 0.03), (0.24, 0.10), (0.30, 0.10), (0.27, 0.065),
              (0.255, 0.05)]  # fmt: skip
    tp = _table_points_file(tmp_path, xys=beside)
    code, out = _fit_camera(tmp_path, "--table-points", str(tp))
    check = _calibration(out)["acceptance"]["checks"]["table_mark_coverage"]
    assert code == 1 and not out.exists() and check["value"] == 0.0 and not check["ok"]


# ---------------------------------------------------------------- the photo the pixels came from


def test_a_replaced_photo_with_the_same_name_is_refused(tmp_path, capsys):
    """A fresh photo from the same camera position saved over the annotated one: the
    camera did not move, but the recorded pixels are not this photo's."""
    tp = _table_points_file(tmp_path)
    data = json.loads(tp.read_text())
    frame = tmp_path / data["frame"]
    cv2.imwrite(str(frame), _scene(1.0, [(300, 200)]))  # stickers elsewhere now
    code, out = _fit_camera(tmp_path, "--table-points", str(tp))
    text = capsys.readouterr().out
    assert code == 1 and "not the photo the pixels were read from" in text
    assert not out.exists() and not he.rejected_path(out).exists()


@pytest.mark.parametrize("sha", [None, "", "abc", "Z" * 64, 7])
def test_the_photos_hash_must_be_recorded(tmp_path, capsys, sha):
    tp = _table_points_file(tmp_path)
    data = json.loads(tp.read_text())
    data.pop("frame_sha256") if sha is None else data.update(frame_sha256=sha)
    tp.write_text(json.dumps(data))
    code, _ = _fit_camera(tmp_path, "--table-points", str(tp))
    assert code == 1 and "does not record the sha256 of its frame" in capsys.readouterr().out


# ---------------------------------------------------------------- exact coverage, unrounded

# Six marks whose hull overlaps 38 % of the sweep's: OpenCV's float32 convex intersection
# reports all of it (1.0) for this configuration.
OPENCV_OVERREPORTS = [(0.2132, 0.0199), (0.2558, -0.0562), (0.1742, -0.0679),
                      (0.2366, 0.0623), (0.1595, -0.094), (0.1661, -0.1081)]  # fmt: skip


def test_coverage_is_exact_where_opencv_overreports():
    sweep = [{"tip_xyz_m": [x, y, 0.035]} for x, y in GRID]
    rows = [{"mark": i, "xy_m": list(xy)} for i, xy in enumerate(OPENCV_OVERREPORTS)]
    assert he.mark_coverage(rows, sweep) == pytest.approx(0.383, abs=0.005)


def test_marks_covering_a_third_of_the_sweep_are_not_accepted(tmp_path):
    tp = _table_points_file(tmp_path, xys=OPENCV_OVERREPORTS)
    code, out = _fit_camera(tmp_path, "--table-points", str(tp))
    check = _calibration(out)["acceptance"]["checks"]["table_mark_coverage"]
    assert code == 1 and not out.exists() and not check["ok"]
    assert check["value"] == pytest.approx(0.383, abs=0.005)


def test_the_coverage_verdict_uses_the_unrounded_value(tmp_path):
    """Marks covering 49.98 % of the sweep (0.500 when rounded) are below the 0.5 limit."""
    edge = 0.155 + 0.4998 * 0.06
    xys = [(0.10, -0.09), (edge, -0.09), (edge, 0.04), (0.10, 0.04), (0.10, -0.025),
           (edge, -0.025)]  # fmt: skip
    tp = _table_points_file(tmp_path, xys=xys)
    code, out = _fit_camera(tmp_path, "--table-points", str(tp))
    check = _calibration(out)["acceptance"]["checks"]["table_mark_coverage"]
    assert 0.4995 < check["value"] < 0.5 and not check["ok"] and code == 1


def test_hull_and_clip_are_exact_on_known_shapes():
    square = he.convex_hull([(0, 0), (1, 0), (1, 1), (0, 1), (0.5, 0.5), (1, 0.5)])
    assert sorted(square) == [(0, 0), (0, 1), (1, 0), (1, 1)] and he.polygon_area(square) == 1
    tri = he.convex_hull([(0, 0), (1.5, 0), (0, 1.5)])  # cuts the square's far corner off
    assert he.polygon_area(he.clip_convex(tri, square)) == pytest.approx(0.875)
    assert he.clip_convex(he.convex_hull([(2, 2), (3, 2), (3, 3)]), square) == []


# ---------------------------------------------------------------- a copied row adds nothing


def test_copying_one_observation_of_a_mark_changes_nothing(tmp_path):
    """A mark observed twice (two slightly different rows) and one of them copied: the copy
    is the same observation, so neither the camera nor the held-out RMS may move."""
    def second_look(d):
        p = d["points"][1]
        d["points"].append(p | {"xy_m": [p["xy_m"][0] + 0.003, p["xy_m"][1]],
                                "uv_px": [p["uv_px"][0] + 2.0, p["uv_px"][1]]})  # fmt: skip

    def and_a_copy(d):
        second_look(d)
        d["points"].append(dict(d["points"][1]))

    shift = {4: (6.0, 0.0)}
    tp = _table_points_file(tmp_path, shift_mm=shift, name="tp_two.json", edit=second_look)
    _, out = _fit_camera(tmp_path, "--table-points", str(tp), name="two.json")
    two = _calibration(out)
    tp = _table_points_file(tmp_path, shift_mm=shift, name="tp_copy.json", edit=and_a_copy)
    _, out = _fit_camera(tmp_path, "--table-points", str(tp), name="copy.json")
    copy = _calibration(out)
    assert copy["table_repeated_rows_dropped"] == 1 and two["table_repeated_rows_dropped"] == 0
    assert copy["table_loo_rmse_mm"] == two["table_loo_rmse_mm"]
    assert copy["camera_xyz_m"] == two["camera_xyz_m"]
    assert copy["acceptance"]["passed"] == two["acceptance"]["passed"]


# ---------------------------------------------------------------- one read of the annotation


def test_the_annotation_is_read_once(tmp_path, monkeypatch, capsys):
    """The annotated photo was replaced. Between reads, the annotation file is swapped for
    one naming a fresh photo with its correct hash: the coordinates used would come from
    the first version and the check from the second. One read: the old hash, refused."""
    tp = _table_points_file(tmp_path)  # pixels of the stickers in tp.frame.png
    old = json.loads(tp.read_text())
    cv2.imwrite(str(tmp_path / old["frame"]), _scene(1.0, [(300, 200)]))  # replaced photo
    fresh = tmp_path / "fresh.png"
    cv2.imwrite(str(fresh), _scene(1.0, [(300, 200)]))
    real = he.load_table_points

    def then_swap(*a, **k):
        points = real(*a, **k)
        tp.write_text(json.dumps(old | {"frame": fresh.name, "frame_sha256": _sha(fresh)}))
        return points

    monkeypatch.setattr(he, "load_table_points", then_swap)
    code, out = _fit_camera(tmp_path, "--table-points", str(tp))
    assert code == 1 and "not the photo the pixels were read from" in capsys.readouterr().out
    assert not out.exists()


@pytest.mark.parametrize("rewrite", [
    lambda v: int(v) if float(v).is_integer() else v,  # 0.0 written as 0
    lambda v: -0.0 if v == 0 else v,  # 0 written as -0.0
])  # fmt: skip
def test_a_copy_written_differently_is_still_the_same_observation(tmp_path, rewrite):
    """The copy's numbers are the same, only written differently: still one observation."""
    def with_q(d):
        for p in d["points"]:
            p["q_meas_deg"] = {"shoulder_pan": 0.0, "shoulder_lift": -30.0, "elbow_flex": 45.5}
        p = d["points"][1]
        d["points"].append(p | {"xy_m": [rewrite(v) for v in p["xy_m"]],
                                "uv_px": [rewrite(v) for v in p["uv_px"]],
                                "q_meas_deg": {k: rewrite(v) for k, v in p["q_meas_deg"].items()}})

    tp = _table_points_file(tmp_path, edit=with_q)
    _, out = _fit_camera(tmp_path, "--table-points", str(tp))
    assert _calibration(out)["table_repeated_rows_dropped"] == 1


def test_numbers_are_compared_as_numbers():
    assert he._numeric_key({"a": 0, "b": [1, -0.0]}) == he._numeric_key({"b": [1.0, 0.0], "a": 0.0})
    assert he._numeric_key([0.1]) != he._numeric_key([0.1000001])
