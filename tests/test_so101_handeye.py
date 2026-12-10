"""Tests for skills/so101-calibration: the Part A marker detector and the offline hand-eye fit.

Synthetic data only: an overhead camera with a known pose projects Google's hand-eye
grid, and rendered images carry a blue triangle marker on a white mount plate.
Needs OpenCV; skipped where it is not installed.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

SCRIPTS = Path(__file__).resolve().parents[1] / "skills" / "so101-calibration" / "scripts"
CONFIG = SCRIPTS.parent / "config" / "marker_detect.json"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"so101cal_{name}", SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


he = _load("handeye_fit")
dm = _load("detect_marker")

# Google's hand-eye grid (handeye_calib.grid_xy_m) at its two clearances above the table,
# plus the touch-down pose on the table, in our base frame (table at z = 0).
GRID_XY = [
    (0.155, 0.02),
    (0.155, -0.025),
    (0.155, -0.07),
    (0.185, -0.07),
    (0.185, -0.025),
    (0.185, 0.02),
    (0.215, 0.02),
    (0.215, -0.025),
    (0.215, -0.07),
]
Z_TABLE = 0.0
POINTS = [(0.2, -0.025, Z_TABLE)] + [
    (x, y, Z_TABLE + dz) for dz in (0.035, 0.065) for x, y in GRID_XY
]

K = np.array([[683.5, 0.0, 649.3], [0.0, 681.6, 344.3], [0.0, 0.0, 1.0]])
# Camera 0.75 m above (0.19, -0.02), looking straight down, slightly rotated.
R0 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
TILT, _ = cv2.Rodrigues(np.array([0.05, -0.03, 0.2]))
R = TILT @ R0
CENTRE = np.array([0.19, -0.02, 0.75])
RVEC, _ = cv2.Rodrigues(R)
TVEC = -R @ CENTRE


def _pixels(points, dist=None):
    uv, _ = cv2.projectPoints(
        np.array(points, float), RVEC, TVEC, K, np.zeros(5) if dist is None else dist
    )
    return uv.reshape(-1, 2)


def _samples(points=POINTS, dist=None, noise=0.0, seed=0):
    uv = _pixels(points, dist) + np.random.default_rng(seed).normal(0, noise, (len(points), 2))
    return [
        {"pose_idx": i, "tip_xyz_m": list(p), "marker_uv_px": list(map(float, q))}
        for i, (p, q) in enumerate(zip(points, uv))
    ]


# ---------------------------------------------------------------- hand-eye fit


def test_exact_pinhole_data_is_recovered():
    samples = _samples()
    fit = he.fit_projective_handeye(samples)
    # the default regularisation trades a little exactness for stability
    assert fit["rmse_reprojection_px"] < 1.5
    assert fit["rmse_localization_mm"] < 1.5
    m = np.array(fit["projection_matrix_3x4"])
    assert m[2, 3] == 1.0
    for s in samples:  # unprojection lands on the tip, on its own plane
        x, y = he.pixel_to_world_at_z(m, *s["marker_uv_px"], s["tip_xyz_m"][2])
        assert (x, y) == pytest.approx(s["tip_xyz_m"][:2], abs=0.003)


def test_google_regularisation_matches_the_unregularised_fit_on_clean_data():
    samples = _samples()
    plain = he.fit_projective_handeye(samples, reg_lambda=0.0)
    assert plain["rmse_reprojection_px"] < 0.01  # an exact pinhole camera is a 3x4 projection


def test_noisy_detections_still_pass_the_acceptance_criteria():
    samples = _samples(noise=1.0)
    fit = he.fit_projective_handeye(samples)
    holdout = he.holdout_rmse_px(samples)
    acc = he.acceptance(fit, holdout)
    assert acc["passed"], acc
    assert fit["rmse_reprojection_px"] <= holdout  # predicting unseen poses is harder


def test_bad_detections_fail_the_acceptance_criteria():
    samples = _samples(noise=12.0, seed=3)
    fit = he.fit_projective_handeye(samples)
    acc = he.acceptance(fit, he.holdout_rmse_px(samples))
    assert not acc["passed"]
    assert not acc["checks"]["rmse_reprojection_px"]["ok"]


def test_too_few_samples_are_refused():
    with pytest.raises(ValueError, match="at least 8"):
        he.fit_projective_handeye(_samples()[:7])
    with pytest.raises(ValueError, match="hold-out"):
        he.holdout_rmse_px(_samples()[:8])


DIST = np.array([-0.42, 0.27, -0.005, 0.001, -0.12])  # the overhead camera's standard-model fit
# Table points away from the calibration poses, out towards the image edge.
FAR_TABLE = [(0.25, -0.10, 0.0), (0.30, 0.10, 0.0), (0.10, -0.15, 0.0), (0.33, -0.17, 0.0)]


def _camera_file(tmp_path, dist=DIST):
    camera = tmp_path / "camera_overhead.json"
    camera.write_text(
        json.dumps(
            {
                "model": "standard",
                "camera_matrix": K.tolist(),
                "dist_coeffs": dist.tolist(),
                "image_size": [1280, 720],
            }
        )
    )
    return camera


def _table_error_mm(m, uv, points):
    return [
        float(np.hypot(*(np.array(he.pixel_to_world_at_z(m, u, v, p[2])) - p[:2]))) * 1000
        for (u, v), p in zip(uv, np.array(points))
    ]


def test_undistorting_a_wide_lens_first_helps_away_from_the_grid(tmp_path):
    """Near the grid the 3x4 matrix absorbs the distortion; further out it cannot."""
    intr = he.load_intrinsics(_camera_file(tmp_path))
    samples = _samples(dist=DIST)
    uv = np.array([s["marker_uv_px"] for s in samples])
    raw = np.array(he.fit_projective_handeye(samples)["projection_matrix_3x4"])
    und_samples = he.with_pixels(samples, he.undistort_pixels(uv, intr))
    und = np.array(he.fit_projective_handeye(und_samples)["projection_matrix_3x4"])
    far_uv = _pixels(FAR_TABLE, DIST)
    raw_err = _table_error_mm(raw, far_uv, FAR_TABLE)
    und_err = _table_error_mm(und, he.undistort_pixels(far_uv, intr), FAR_TABLE)
    assert np.mean(und_err) < 0.85 * np.mean(raw_err)


def test_far_table_points_depend_on_the_regularisation():
    """Google's 3 mm criterion is measured on the calibration poses. With Google's
    reg_lambda 500, table points far from the 6 x 9 cm grid come out much worse; that was
    the regularisation's bias, not the distance: the default keeps them within 3 mm on clean
    data. Detection noise still grows with the distance, so Phase 2 should check its area."""
    samples = _samples()
    google = he.fit_projective_handeye(samples, reg_lambda=he.GOOGLE_REG_LAMBDA)
    m = np.array(google["projection_matrix_3x4"])
    assert google["rmse_localization_mm"] < he.MAX_RMSE_LOCALIZATION_MM
    assert max(_table_error_mm(m, _pixels(FAR_TABLE), FAR_TABLE)) > 3 * he.MAX_RMSE_LOCALIZATION_MM
    default = np.array(he.fit_projective_handeye(samples)["projection_matrix_3x4"])
    assert max(_table_error_mm(default, _pixels(FAR_TABLE), FAR_TABLE)) <= 3.0


def test_fit_and_unproject_commands(tmp_path, capsys):
    samples = [{k: v for k, v in r.items() if k != "event"} for r in _marker_samples(0.075)]
    events = [{"event": "start"}, *({"event": "calibration_sample", **s} for s in samples)]
    log = tmp_path / "handeye_sweep_log.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in events))
    camera = _camera_file(tmp_path)
    out = tmp_path / "handeye_calibration.json"
    code = he.main(
        [
            "fit",
            "--mount-z-offset",
            "0.075",
            "--samples",
            str(log),
            "--camera",
            str(camera),
            "--z-table",
            str(Z_TABLE),
            "--out",
            str(out),
        ]
    )
    cal = json.loads(out.read_text())
    assert code == 0 and cal["acceptance"]["passed"] and cal["num_samples"] == len(POINTS)
    assert cal["pixels"].startswith("undistorted") and cal["holdout_reprojection_px"] is not None

    capsys.readouterr()
    target = (0.2, -0.05, Z_TABLE)  # a table point that is not a calibration pose
    u, v = _pixels([target], DIST)[0]
    assert he.main(["unproject", "--calibration", str(out), "--uv", str(u), str(v)]) == 0
    xy = json.loads(capsys.readouterr().out)["xy_m"]
    assert xy == pytest.approx(target[:2], abs=0.003)  # within the 3 mm criterion


def test_samples_need_tip_and_pixel(tmp_path):
    bad = tmp_path / "s.json"
    bad.write_text(json.dumps([{"tip_xyz_m": [0, 0, 0]}]))
    with pytest.raises(SystemExit, match="marker_uv_px"):
        he.load_samples(bad)


# ---------------------------------------------------------------- marker detector


def _scene(plates=((640, 360),), specks=()):
    """Grey table, white mount plates carrying a blue triangle, and blue specks on dark tape."""
    img = np.full((720, 1280, 3), (90, 95, 100), np.uint8)
    for cx, cy in plates:
        cv2.circle(img, (cx, cy), 40, (235, 235, 235), -1)
        tri = np.array([[cx, cy - 9], [cx - 9, cy + 7], [cx + 9, cy + 7]], np.int32)
        cv2.fillPoly(img, [tri], (200, 90, 30))  # BGR royal blue
    for sx, sy in specks:
        cv2.circle(img, (sx, sy), 45, (30, 30, 30), -1)
        cv2.rectangle(img, (sx - 5, sy - 5), (sx + 5, sy + 5), (200, 90, 30), -1)
    return img


def test_marker_on_a_white_plate_is_found_once():
    cfg = json.loads(CONFIG.read_text())
    res = dm.detect_gripper_marker(_scene(specks=[(200, 200), (1000, 600)]), cfg)
    assert res["detected"] and res["num_accepted"] == 1, res
    assert res["num_cue1_candidates"] == 3  # the specks pass cue 1 (colour) ...
    assert res["accepted"][0]["centroid_px"] == pytest.approx([640, 362], abs=3)  # ... not cue 2


def test_two_markers_are_ambiguous_and_none_is_none():
    cfg = json.loads(CONFIG.read_text())
    two = dm.detect_gripper_marker(_scene(plates=[(400, 300), (900, 400)]), cfg)
    assert not two["detected"] and two["reason"].startswith("AMBIGUOUS")
    none = dm.detect_gripper_marker(_scene(plates=[]), cfg)
    assert not none["detected"] and none["reason"].startswith("NONE")


def test_detect_marker_command_writes_results_and_sets_the_exit_status(tmp_path):
    for plates, expected in (([(640, 360)], 0), ([], 1)):
        image = tmp_path / f"scene{len(plates)}.png"
        cv2.imwrite(str(image), _scene(plates=plates))
        out_png, out_json = tmp_path / f"v{len(plates)}.png", tmp_path / f"v{len(plates)}.json"
        code = dm.main(
            ["--image", str(image), "--output-image", str(out_png), "--output-json", str(out_json)]
        )
        assert code == expected
        assert out_png.stat().st_size > 0
        assert json.loads(out_json.read_text())["detected"] is (expected == 0)
    with pytest.raises(SystemExit, match="cannot read"):
        dm.main(["--image", str(tmp_path / "missing.png")])


# ---------------------------------------------------------------- review round 1

ONE_HEIGHT = [(x, y, Z_TABLE + 0.035) for x, y in GRID_XY]  # an incomplete sweep: one level only


def test_samples_from_a_single_height_are_refused():
    """Coplanar tips cannot determine a 3D projection; the fit must not pass them."""
    samples = _samples(ONE_HEIGHT, noise=0.3)
    with pytest.raises(ValueError, match="degenerate"):
        he.fit_projective_handeye(samples)


def test_a_hold_out_fold_without_3d_spread_is_refused():
    """Two poses off the plane determine the fit; leaving one out leaves only one, which
    cannot fix the height terms, so that hold-out fold is degenerate."""
    one_off = [*ONE_HEIGHT, (0.2, -0.025, Z_TABLE)]
    with pytest.raises(ValueError, match="degenerate"):  # one off-plane pose: refused outright
        he.fit_projective_handeye(_samples(one_off, noise=0.3))
    samples = _samples([*one_off, (0.17, 0.0, Z_TABLE)], noise=0.3)
    he.fit_projective_handeye(samples)  # two off-plane poses: the full set is determined
    with pytest.raises(ValueError, match="hold-out"):
        he.holdout_rmse_px(samples)


def test_fit_command_refuses_degenerate_samples_without_writing(tmp_path, capsys):
    samples = tmp_path / "s.json"
    samples.write_text(json.dumps(_samples(ONE_HEIGHT, noise=0.3)))
    out = tmp_path / "cal.json"
    assert (
        he.main(["fit", "--mount-z-offset", "0.075", "--samples", str(samples), "--out", str(out)])
        == 1
    )
    assert not out.exists()
    assert "degenerate" in capsys.readouterr().out


def test_a_rejected_fit_keeps_the_last_accepted_calibration(tmp_path):
    out = tmp_path / "cal.json"
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_samples(noise=0.3)))
    assert (
        he.main(
            [
                "fit",
                "--mount-z-offset",
                "0.075",
                "--samples",
                str(good),
                "--z-table",
                "0",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    accepted = out.read_text()

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(_samples(noise=12.0, seed=3)))
    assert (
        he.main(
            [
                "fit",
                "--mount-z-offset",
                "0.075",
                "--samples",
                str(bad),
                "--z-table",
                "0",
                "--out",
                str(out),
            ]
        )
        == 1
    )
    assert out.read_text() == accepted  # untouched
    rejected = json.loads((tmp_path / "cal.rejected.json").read_text())
    assert rejected["acceptance"]["passed"] is False

    with pytest.raises(SystemExit, match="not accepted"):
        he.main(
            [
                "unproject",
                "--calibration",
                str(tmp_path / "cal.rejected.json"),
                "--uv",
                "640",
                "360",
            ]
        )


def test_unproject_refuses_a_file_without_an_acceptance(tmp_path):
    cal = tmp_path / "cal.json"
    m = he.fit_projective_handeye(_samples())
    cal.write_text(
        json.dumps({"projection_matrix_3x4": m["projection_matrix_3x4"], "z_table_m": 0.0})
    )
    with pytest.raises(SystemExit, match="not accepted"):
        he.main(["unproject", "--calibration", str(cal), "--uv", "640", "360"])


def test_the_calibration_embeds_the_intrinsics_it_used(tmp_path, capsys):
    samples = tmp_path / "s.json"
    samples.write_text(json.dumps(_samples(dist=DIST, noise=0.3)))
    camera = _camera_file(tmp_path)
    out = tmp_path / "cal.json"
    assert (
        he.main(
            [
                "fit",
                "--mount-z-offset",
                "0.075",
                "--samples",
                str(samples),
                "--camera",
                str(camera),
                "--z-table",
                "0",
                "--out",
                str(out),
            ]
        )
        == 0
    )
    cal = json.loads(out.read_text())
    assert cal["camera_intrinsics"]["camera_matrix"] == K.tolist()
    assert cal["camera_intrinsics"]["image_size"] == [1280, 720]
    capsys.readouterr()
    assert he.main(["unproject", "--calibration", str(out), "--uv", "640", "360"]) == 0
    before = capsys.readouterr().out
    _camera_file(tmp_path, dist=np.zeros(5))  # the intrinsics file is replaced later ...
    assert he.main(["unproject", "--calibration", str(out), "--uv", "640", "360"]) == 0
    assert capsys.readouterr().out == before  # ... and the calibration's output does not change


def test_unproject_refuses_pixels_outside_the_calibrated_image(tmp_path):
    samples = tmp_path / "s.json"
    samples.write_text(json.dumps(_samples(dist=DIST, noise=0.3)))
    out = tmp_path / "cal.json"
    he.main(
        [
            "fit",
            "--mount-z-offset",
            "0.075",
            "--samples",
            str(samples),
            "--camera",
            str(_camera_file(tmp_path)),
            "--z-table",
            "0",
            "--out",
            str(out),
        ]
    )
    with pytest.raises(SystemExit, match="outside"):
        he.main(["unproject", "--calibration", str(out), "--uv", "1500", "360"])


def test_live_capture_refuses_a_frame_of_the_wrong_size(monkeypatch):
    class Fake:
        def __init__(self, *a):
            pass

        def isOpened(self):
            return True

        def set(self, *a):
            return True

        def get(self, prop):
            return 0.0

        def read(self):
            return True, np.zeros((480, 640, 3), np.uint8)  # driver gave 640x480

        def release(self):
            pass

    monkeypatch.setattr(dm.cv2, "VideoCapture", Fake)
    with pytest.raises(SystemExit, match="640x480"):
        dm.grab_frame("/dev/v4l/by-id/fake", (1280, 720), [], warmup=0)


# ---------------------------------------------------------------- review round 2

FOUR_POSES = [(0.155, 0.02, 0.0), (0.215, 0.02, 0.035), (0.155, -0.07, 0.065), (0.215, -0.07, 0.0)]
SKEW_LINES = [(0.15 + 0.02 * k, -0.07, 0.02 * k) for k in range(4)] + [
    (0.15, -0.07 + 0.03 * k, 0.065 - 0.02 * k) for k in range(4)
]  # 8 distinct poses with 3D spread, but on two lines: the projection is not determined


def _write(tmp_path, name, samples):
    path = tmp_path / name
    path.write_text(json.dumps(samples))
    return path


def test_repeated_poses_do_not_count_as_samples():
    samples = _samples(FOUR_POSES * 3, noise=0.3)
    with pytest.raises(ValueError, match="distinct poses"):
        he.fit_projective_handeye(samples)


def test_poses_on_two_lines_are_rank_deficient_even_with_noise():
    for noise in (0.0, 1.0):
        with pytest.raises(ValueError, match="rank"):
            he.fit_projective_handeye(_samples(SKEW_LINES, noise=noise))


def test_hold_out_leaves_out_every_repeat_of_a_pose():
    """Repeats of a held-out pose must not stay in training (that hid errors as 0 px)."""
    samples = _samples(POINTS + POINTS[1:4], noise=1.0)  # three poses measured twice
    groups = he.pose_groups(samples)
    assert len(groups) == len(POINTS)
    assert sorted(len(g) for g in groups)[-3:] == [2, 2, 2]
    assert he.holdout_rmse_px(samples) > 0.5


def test_fit_refuses_samples_from_another_resolution(tmp_path, capsys):
    """Samples recorded at 640x360 cannot be corrected with 1280x720 intrinsics."""
    small = [
        s | {"marker_uv_px": [c / 2 for c in s["marker_uv_px"]], "image_size": [640, 360]}
        for s in _samples(dist=DIST, noise=0.3)
    ]
    out = tmp_path / "cal.json"
    code = he.main(
        [
            "fit",
            "--mount-z-offset",
            "0.075",
            "--samples",
            str(_write(tmp_path, "s.json", small)),
            "--camera",
            str(_camera_file(tmp_path)),
            "--out",
            str(out),
        ]
    )
    assert code == 1 and not out.exists()
    assert "640x360" in capsys.readouterr().out


def test_fit_refuses_mixed_resolutions_and_out_of_image_pixels(tmp_path, capsys):
    samples = _samples(noise=0.3)
    mixed = [
        s | {"image_size": [1280, 720] if k % 2 else [640, 360]} for k, s in enumerate(samples)
    ]
    outside = [*samples[:-1], samples[-1] | {"marker_uv_px": [1500.0, 300.0]}]
    for name, bad in (("mixed.json", mixed), ("outside.json", outside)):
        out = tmp_path / f"{name}.cal"
        assert (
            he.main(
                [
                    "fit",
                    "--mount-z-offset",
                    "0.075",
                    "--samples",
                    str(_write(tmp_path, name, bad)),
                    "--out",
                    str(out),
                ]
            )
            == 1
        )
        assert not out.exists()
    text = capsys.readouterr().out
    assert "mixed" in text and "outside" in text


def test_a_calibration_records_the_sample_resolution(tmp_path):
    """Half-resolution samples without intrinsics give a half-resolution calibration."""
    half = [
        s | {"marker_uv_px": [c / 2 for c in s["marker_uv_px"]], "image_size": [640, 360]}
        for s in _samples(noise=0.3)
    ]
    out = tmp_path / "cal.json"
    assert (
        he.main(
            [
                "fit",
                "--mount-z-offset",
                "0.075",
                "--samples",
                str(_write(tmp_path, "s.json", half)),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    assert json.loads(out.read_text())["image_size"] == [640, 360]
    with pytest.raises(SystemExit, match="outside"):  # a full-resolution query is refused
        he.main(["unproject", "--calibration", str(out), "--uv", "1000", "600"])


def test_concurrent_writers_never_publish_each_others_file(tmp_path, monkeypatch):
    """Each write uses its own temporary file, so interleaved writers stay separate."""
    target = tmp_path / "cal.json"
    target.write_text("{}")  # an earlier calibration
    staged = []
    real_replace = he.os.replace
    monkeypatch.setattr(he.os, "replace", lambda src, dst: staged.append((Path(src), dst)))
    he.write_json_atomic(target, {"writer": "A"})
    he.write_json_atomic(target, {"writer": "B"})  # B stages before A publishes
    (a_tmp, _), (b_tmp, _) = staged
    assert a_tmp != b_tmp and a_tmp.parent == b_tmp.parent == tmp_path
    assert json.loads(a_tmp.read_text()) == {"writer": "A"}
    assert json.loads(b_tmp.read_text()) == {"writer": "B"}
    monkeypatch.setattr(he.os, "replace", real_replace)
    real_replace(b_tmp, target)
    real_replace(a_tmp, target)
    assert json.loads(target.read_text()) == {"writer": "A"}  # A published A's own content
    assert not list(tmp_path.glob(".cal.json.*"))  # no temporary file left behind


# ---------------------------------------------------------------- review round 3


def _straddling_repeats(poses, jitter_m=14e-6):
    """Each pose measured 4 times, jittered by <= 28 um across a 0.5 mm bucket boundary."""
    out = []
    for x, y, z in poses:
        bx, by, bz = ((round(c / 0.0005) + 0.5) * 0.0005 for c in (x, y, z))  # on a boundary
        for dx, dy, dz in ((-1, -1, -1), (1, 1, 1), (-1, 1, -1), (1, -1, 1)):
            out.append((bx + dx * jitter_m, by + dy * jitter_m, bz + dz * jitter_m))
    return out


def test_near_identical_repeats_across_a_bucket_boundary_are_one_pose():
    """Fixed rounding buckets split these 4 poses into 16; grouping by distance must not."""
    samples = _samples(_straddling_repeats(FOUR_POSES), noise=0.3)
    assert len(he.pose_groups(samples)) == 4
    with pytest.raises(ValueError, match="distinct poses"):
        he.fit_projective_handeye(samples)


def test_a_stable_pose_id_groups_repeats_that_drifted_apart():
    """Repeats of one sweep pose share pose_idx even if the measured tip drifted 2 mm."""
    samples = _samples(POINTS, noise=0.3)
    drifted = samples[3] | {"tip_xyz_m": [c + 0.002 for c in samples[3]["tip_xyz_m"]]}
    groups = he.pose_groups([*samples, drifted])
    assert len(groups) == len(POINTS)
    assert sorted(next(g for g in groups if 3 in g)) == [3, len(POINTS)]


def test_distinct_grid_poses_stay_distinct():
    groups = he.pose_groups(_samples(POINTS))
    assert sorted(len(g) for g in groups) == [1] * len(POINTS)


# ---------------------------------------------------------------- camera controls vs stream start


class _V4L2Camera:
    """A V4L2-like camera for grab_frame.

    ``queued`` frames were captured before any control was set and come out first (the
    driver's buffer queue); every later frame shows the brightness of the controls in force
    when it was captured (50 before, 200 after). ``after_controls`` scripts the reads after
    the controls ("ok" / "fail"); a failed read (a timeout) dequeues nothing. ``clock``, if
    given, advances by ``read_s`` on every read, like a read that waits for the camera.
    """

    def __init__(self, queued=4, bad_first_reads=0, after_controls=(), clock=None, read_s=0.0):
        self.events: list[str] = []
        self.level = 50
        self.queue = [50] * queued
        self.queued = queued
        self.bad_first_reads = bad_first_reads
        self.after_controls = list(after_controls)
        self.clock = clock
        self.read_s = read_s

    def _read(self):
        if self.clock is not None:
            self.clock[0] += self.read_s
        if self.bad_first_reads > 0:
            self.bad_first_reads -= 1
            self.events.append("fail")
            return False, None
        if self.level == 200 and self.after_controls and self.after_controls.pop(0) == "fail":
            self.events.append("fail")
            return False, None
        self.queue.append(self.level)
        value = self.queue.pop(0)
        self.events.append(f"read {value}")
        return True, np.full((720, 1280, 3), value, np.uint8)

    def capture_class(self):
        cam = self

        class Fake:
            def __init__(self, *a):
                pass

            def isOpened(self):
                return True

            def set(self, *a):
                return True

            def get(self, prop):
                return float(cam.queued) if prop == dm.cv2.CAP_PROP_BUFFERSIZE else 0.0

            def read(self):
                return cam._read()

            def release(self):
                pass

        return Fake

    def run(self, cmd, **kw):
        self.events.append("ctrl " + cmd[-1])
        self.level = 200


def _grab(monkeypatch, cam, warmup=2, controls=("gain=32", "exposure_time_absolute=250")):
    monkeypatch.setattr(dm.cv2, "VideoCapture", cam.capture_class())
    monkeypatch.setattr(dm.subprocess, "run", cam.run)
    return dm.grab_frame("/dev/v4l/by-id/fake", (1280, 720), list(controls), warmup=warmup)


@pytest.mark.parametrize("bad_first_reads", [0, 3])
def test_grab_frame_sets_controls_only_once_the_stream_runs(monkeypatch, bad_first_reads):
    # Some UVC cameras (Logitech C920) do not reliably keep exposure and gain that are set
    # before the stream starts; the same settings set after the first frame hold every time.
    cam = _V4L2Camera(bad_first_reads=bad_first_reads)
    frame = _grab(monkeypatch, cam)
    first_ctrl = next(i for i, e in enumerate(cam.events) if e.startswith("ctrl"))
    assert "read 50" in cam.events[:first_ctrl]  # a real frame arrived before any control
    assert cam.events[first_ctrl : first_ctrl + 2] == [
        "ctrl gain=32",
        "ctrl exposure_time_absolute=250",
    ]
    assert frame.mean() == 200


@pytest.mark.parametrize("queued", [1, 4, 10])
@pytest.mark.parametrize("warmup", [0, 5])
def test_grab_frame_never_returns_a_frame_queued_before_the_controls(monkeypatch, queued, warmup):
    cam = _V4L2Camera(queued=queued)
    assert _grab(monkeypatch, cam, warmup=warmup).mean() == 200


def test_failed_warmup_reads_do_not_let_an_older_frame_through(monkeypatch):
    # One queued pre-control frame, then five failed reads: the frame returned must still be
    # a fresh one taken after the controls, not the last good (queued) one.
    cam = _V4L2Camera(queued=1, after_controls=["ok"] + ["fail"] * 5)
    assert _grab(monkeypatch, cam, warmup=5).mean() == 200


def test_grab_frame_without_any_frame_sets_no_controls(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(dm.time, "monotonic", lambda: clock[0])
    cam = _V4L2Camera(bad_first_reads=10**6, clock=clock, read_s=0.1)
    with pytest.raises(SystemExit, match="no frame"):
        _grab(monkeypatch, cam)
    assert not any(e.startswith("ctrl") for e in cam.events)


@pytest.mark.parametrize("silent", ["from the start", "after the controls"])
def test_a_silent_camera_ends_the_grab_within_its_time_limit(monkeypatch, silent):
    # Each read of a silent camera waits for the backend's read timeout; the grab as a whole
    # must give up after GRAB_TIMEOUT_S, so a sweep reaches its abort handler quickly.
    clock = [0.0]
    monkeypatch.setattr(dm.time, "monotonic", lambda: clock[0])
    per_read = dm.V4L_SELECT_TIMEOUT_S
    if silent == "from the start":
        cam = _V4L2Camera(bad_first_reads=10**6, clock=clock, read_s=per_read)
    else:
        cam = _V4L2Camera(after_controls=["fail"] * 10**6, clock=clock, read_s=per_read)
    with pytest.raises(SystemExit, match="no frame"):
        _grab(monkeypatch, cam)
    assert clock[0] <= 10.0 + per_read  # at most 10 s, plus the read in progress


def test_the_v4l_read_wait_is_bounded(monkeypatch):
    # OpenCV's V4L2 backend waits OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT seconds per read
    # (default 10); loading the module bounds it unless the user set it.
    monkeypatch.delenv("OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT", raising=False)
    fresh = _load("detect_marker")
    assert __import__("os").environ["OPENCV_VIDEOIO_V4L_SELECT_TIMEOUT"] == str(
        fresh.V4L_SELECT_TIMEOUT_S
    )
    assert fresh.V4L_SELECT_TIMEOUT_S <= 2


class _SlowV4l2Ctl:
    """v4l2-ctl that takes ``seconds`` per call on the fake clock, honouring ``timeout``."""

    def __init__(self, clock, seconds=30.0):
        self.clock = clock
        self.seconds = seconds
        self.timeouts: list[float | None] = []

    def run(self, cmd, timeout=None, **kw):
        self.timeouts.append(timeout)
        if timeout is not None and timeout < self.seconds:
            self.clock[0] += timeout
            raise __import__("subprocess").TimeoutExpired(cmd, timeout)
        self.clock[0] += self.seconds
        return __import__("subprocess").CompletedProcess(cmd, 0)


def test_slow_camera_controls_end_the_grab_within_its_time_limit(monkeypatch):
    # Two 30 s v4l2-ctl calls used to take 60 s before the 10 s limit was noticed.
    clock = [0.0]
    monkeypatch.setattr(dm.time, "monotonic", lambda: clock[0])
    cam = _V4L2Camera()
    slow = _SlowV4l2Ctl(clock)
    monkeypatch.setattr(dm.cv2, "VideoCapture", cam.capture_class())
    monkeypatch.setattr(dm.subprocess, "run", slow.run)
    with pytest.raises(SystemExit, match="v4l2-ctl"):
        dm.grab_frame("/dev/v4l/by-id/fake", (1280, 720), ["gain=32", "exposure=250"], warmup=2)
    assert clock[0] <= 10.0  # the remaining time, not 30 s per call
    assert all(t is not None and t <= 10.0 for t in slow.timeouts)


def test_negative_warmup_is_refused(monkeypatch):
    # With 4 queued frames, warmup -4 would cancel the drain and return a pre-control frame.
    cam = _V4L2Camera(queued=4)
    with pytest.raises(ValueError, match="warmup"):
        _grab(monkeypatch, cam, warmup=-4)
    with pytest.raises(SystemExit) as refused:
        dm.main(["--image", "x.png", "--warmup", "-1"])
    assert refused.value.code == 2  # argparse, before the image is even looked at


# ---------------------------------------------------------------- object points vs marker height


def _marker_samples(mount_m, noise=0.3):
    """The marker is mount_m straight above the tip: its pixel is that point's projection."""
    lifted = [(x, y, z + mount_m) for x, y, z in POINTS]
    uv = _pixels(lifted, DIST) + np.random.default_rng(1).normal(0, noise, (len(POINTS), 2))
    return [
        {"event": "calibration_sample", "pose_idx": i, "tip_xyz_m": list(p),
         "marker_uv_px": list(map(float, q))}
        for i, (p, q) in enumerate(zip(POINTS, uv))
    ]  # fmt: skip


def _fit_with_mount(tmp_path, mount_m, recorded_m=None):
    log = tmp_path / "sweep.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in _marker_samples(mount_m)))
    out = tmp_path / "cal.json"
    # reg_lambda 1, as on the real arm: Google's 500 biases the perspective terms, which an
    # object plane ~8-10 cm below the sampled marker heights amplifies to over a centimetre.
    argv = [
        "fit",
        "--mount-z-offset", "0.075",
        "--samples", str(log),
        "--camera", str(_camera_file(tmp_path)),
        "--z-table", str(Z_TABLE),
        "--reg-lambda", "1",
        "--out", str(out),
    ]  # fmt: skip
    if recorded_m is not None:
        argv += ["--mount-z-offset", str(recorded_m)]
    assert he.main(argv) == 0
    return out


def _unproject(out, point, capsys, *extra):
    u, v = _pixels([point], DIST)[0]
    capsys.readouterr()
    assert he.main(["unproject", "--calibration", str(out), "--uv", str(u), str(v), *extra]) == 0
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("mount_m", [0.075, 0.098])
def test_unproject_finds_object_points_for_the_recorded_marker_height(tmp_path, capsys, mount_m):
    # M maps the tip to the marker pixel; an object point at height z shows where a marker
    # would be if the tip were at z - mount, so that is the plane to intersect.
    out = _fit_with_mount(tmp_path, mount_m, recorded_m=mount_m)
    on_table = (0.2, -0.05, Z_TABLE)
    assert _unproject(out, on_table, capsys)["xy_m"] == pytest.approx(on_table[:2], abs=0.003)
    cube_top = (0.17, 0.01, Z_TABLE + 0.03)
    got = _unproject(out, cube_top, capsys, "--z", str(cube_top[2]))
    assert got["xy_m"] == pytest.approx(cube_top[:2], abs=0.003)
    assert got["z_m"] == cube_top[2] and got["mount_z_offset_m"] == mount_m


def test_unproject_refuses_a_calibration_without_a_marker_height(tmp_path):
    out = _fit_with_mount(tmp_path, 0.075, recorded_m=0.075)
    cal = json.loads(out.read_text())
    for bad in (None, float("nan"), "0.075"):
        broken = dict(cal)
        if bad is None:
            del broken["mount_z_offset_m"]
        else:
            broken["mount_z_offset_m"] = bad
        out.write_text(json.dumps(broken))
        with pytest.raises(SystemExit, match="mount"):
            he.main(["unproject", "--calibration", str(out), "--uv", "640", "360"])


# ---------------------------------------------------------------- PR #12 review


SWEEP_POINTS = [p for p in POINTS if p[2] > Z_TABLE]  # Part C never puts the tip on the table
TABLE_POINTS = [(x, y, Z_TABLE) for x, y in GRID_XY] + [(0.25, 0.05, Z_TABLE), (0.15, -0.09, 0.0)]


def _sweep_log(tmp_path, mount_m=0.075, logged_mount=None, noise=0.3):
    lifted = [(x, y, z + mount_m) for x, y, z in SWEEP_POINTS]
    uv = _pixels(lifted, DIST) + np.random.default_rng(2).normal(0, noise, (len(lifted), 2))
    start = {"event": "start"}
    if logged_mount is not None:
        start["mount_z_offset_m"] = logged_mount
    rows = [start] + [
        {"event": "calibration_sample", "pose_idx": i, "tip_xyz_m": list(p),
         "marker_uv_px": list(map(float, q))}
        for i, (p, q) in enumerate(zip(SWEEP_POINTS, uv))
    ]  # fmt: skip
    log = tmp_path / "handeye_sweep_x.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return log


def _fit(tmp_path, log, *extra, name="cal.json"):
    out = tmp_path / name
    code = he.main(["fit", "--samples", str(log), "--camera", str(_camera_file(tmp_path)),
                    "--z-table", str(Z_TABLE), "--out", str(out), *extra])  # fmt: skip
    return code, out


def _worst_table_error_mm(out, capsys):
    worst = 0.0
    for p in TABLE_POINTS:
        x, y = _unproject(out, p, capsys)["xy_m"]
        worst = max(worst, 1000 * float(np.hypot(x - p[0], y - p[1])))
    return worst


def test_the_default_fit_locates_known_table_points_from_a_simulated_sweep(tmp_path, capsys):
    # P1: the acceptance check measures error at the sampled marker heights only; the object
    # plane is 8-10 cm below them. The default must also be right on the table.
    log = _sweep_log(tmp_path)
    code, out = _fit(tmp_path, log, "--mount-z-offset", "0.075")
    assert code == 0 and json.loads(out.read_text())["reg_lambda"] == 1.0
    assert _worst_table_error_mm(out, capsys) <= 3.0
    # Google's 500 passes its own acceptance on the same samples, yet misplaces the table
    code, google = _fit(tmp_path, log, "--mount-z-offset", "0.075", "--reg-lambda", "500",
                        name="google.json")  # fmt: skip
    assert code == 0 and json.loads(google.read_text())["acceptance"]["passed"]
    assert _worst_table_error_mm(google, capsys) > 3.0


@pytest.mark.parametrize("bad", ["-1", "nan", "inf"])
def test_the_fit_refuses_an_invalid_reg_lambda(tmp_path, bad):
    with pytest.raises(SystemExit, match="reg-lambda"):
        _fit(tmp_path, _sweep_log(tmp_path), "--mount-z-offset", "0.075", "--reg-lambda", bad)


def test_an_offline_fit_needs_a_measured_marker_height(tmp_path):
    # P2: no silent 0.098; a JSON sample list has no log to take it from
    samples = [{k: v for k, v in r.items() if k != "event"} for r in _marker_samples(0.075)]
    with pytest.raises(SystemExit, match="mount-z-offset"):
        he.main(["fit", "--samples", str(_write(tmp_path, "s.json", samples)),
                 "--out", str(tmp_path / "cal.json")])  # fmt: skip
    assert not (tmp_path / "cal.json").exists()


def test_the_fit_takes_the_marker_height_from_the_sweep_log(tmp_path, capsys):
    code, out = _fit(tmp_path, _sweep_log(tmp_path, logged_mount=0.075))
    cal = json.loads(out.read_text())
    assert code == 0 and cal["mount_z_offset_m"] == 0.075
    assert cal["mount_z_offset_source"] == "sweep log"
    code, out = _fit(tmp_path, _sweep_log(tmp_path), "--mount-z-offset", "0.075", name="b.json")
    assert json.loads(out.read_text())["mount_z_offset_source"] == "--mount-z-offset"


@pytest.mark.parametrize(
    "logged, flag", [(0.075, "0.098"), (None, "-0.01"), (None, "0"), (None, "0.5"), (None, "nan"),
                     (-0.02, None), ("0.075", None)]
)  # fmt: skip
def test_the_fit_refuses_a_conflicting_or_implausible_marker_height(tmp_path, logged, flag):
    extra = ["--mount-z-offset", flag] if flag is not None else []
    with pytest.raises(SystemExit, match="mount"):
        _fit(tmp_path, _sweep_log(tmp_path, logged_mount=logged), *extra)
    assert not (tmp_path / "cal.json").exists()


def test_a_legacy_calibration_needs_a_confirmed_marker_height(tmp_path, capsys):
    # Old files stored 0.098 by default, measured or not: unproject must not trust it.
    code, out = _fit(tmp_path, _sweep_log(tmp_path), "--mount-z-offset", "0.075")
    assert code == 0
    measured = _unproject(out, TABLE_POINTS[0], capsys)["xy_m"]
    cal = json.loads(out.read_text())
    legacy = dict(cal)
    del legacy["mount_z_offset_source"]
    legacy["mount_z_offset_m"] = 0.098
    out.write_text(json.dumps(legacy))
    with pytest.raises(SystemExit, match=r"refit|--mount-z-offset"):
        _unproject(out, TABLE_POINTS[0], capsys)
    confirmed = _unproject(out, TABLE_POINTS[0], capsys, "--mount-z-offset", "0.075")
    assert confirmed["xy_m"] == measured and confirmed["mount_z_offset_m"] == 0.075
    for bad in ("-0.01", "0.5", "nan"):
        with pytest.raises(SystemExit, match="mount"):
            _unproject(out, TABLE_POINTS[0], capsys, "--mount-z-offset", bad)


def test_unproject_refuses_to_override_a_measured_marker_height(tmp_path, capsys):
    code, out = _fit(tmp_path, _sweep_log(tmp_path), "--mount-z-offset", "0.075")
    assert code == 0
    with pytest.raises(SystemExit, match="mount"):
        _unproject(out, TABLE_POINTS[0], capsys, "--mount-z-offset", "0.098")
    assert _unproject(out, TABLE_POINTS[0], capsys, "--mount-z-offset", "0.075")["xy_m"]


def test_a_recorded_marker_height_out_of_range_is_refused(tmp_path, capsys):
    code, out = _fit(tmp_path, _sweep_log(tmp_path), "--mount-z-offset", "0.075")
    assert code == 0
    cal = json.loads(out.read_text())
    out.write_text(json.dumps(cal | {"mount_z_offset_m": -0.02}))
    with pytest.raises(SystemExit, match="mount"):
        _unproject(out, TABLE_POINTS[0], capsys)
