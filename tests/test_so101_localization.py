"""Phase 2 baseline: colour segmentation + hand-eye unprojection (so101-localization).

A synthetic overhead camera (with lens distortion) gives a calibration fitted from a
simulated Part C sweep (marker 75 mm above the tip); cubes rendered at known table
positions must come back at those positions.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

ROOT = Path(__file__).resolve().parents[1] / "skills"
CAL_SCRIPTS = ROOT / "so101-calibration" / "scripts"
SCRIPTS = ROOT / "so101-localization" / "scripts"


def _load(name, folder):
    spec = importlib.util.spec_from_file_location(f"so101loc_{name}", folder / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


he = _load("handeye_fit", CAL_SCRIPTS)
loc = _load("locate_object", SCRIPTS)

K = np.array([[930.0, 0.0, 640.0], [0.0, 930.0, 366.0], [0.0, 0.0, 1.0]])
DIST = np.array([-0.38, 0.22, 0.0, 0.0, -0.08])  # a strong wide-angle lens, like the DSJ
R0 = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
TILT, _ = cv2.Rodrigues(np.array([0.04, -0.03, 0.1]))
R = TILT @ R0
CENTRE = np.array([0.19, -0.02, 0.65])
RVEC, _ = cv2.Rodrigues(R)
TVEC = -R @ CENTRE
MOUNT = 0.075
DEVICE = "/dev/v4l/by-id/usb-test-overhead-video-index0"
GRID = [(x, y) for x in (0.155, 0.185, 0.215) for y in (0.02, -0.025, -0.07)]
SWEEP = [(x, y, z) for z in (0.035, 0.065) for x, y in GRID]
RED, ORANGE, GREEN = (30, 30, 200), (20, 130, 240), (40, 170, 40)


def _project(points):
    uv, _ = cv2.projectPoints(np.array(points, float), RVEC, TVEC, K, DIST)
    return uv.reshape(-1, 2)


def _intrinsics_file(path, k=K, dist=DIST, device=DEVICE):
    path.write_text(
        json.dumps(
            {"model": "standard", "camera_matrix": np.asarray(k).tolist(),
             "dist_coeffs": np.asarray(dist).tolist(), "image_size": [1280, 720],
             "passed": True, "device": device}
        )
    )  # fmt: skip
    return path


def _sweep_log(d, camera, record_camera=True):
    """A Part C log as handeye_sweep.py writes it: the start event names the camera and the
    hash of the intrinsics checked before motion (frozen as a snapshot beside the log)."""
    import hashlib

    uv = _project([(x, y, z + MOUNT) for x, y, z in SWEEP])
    uv += np.random.default_rng(3).normal(0, 0.3, uv.shape)
    log = d / "handeye_sweep_x.jsonl"
    start = {"event": "start", "mount_z_offset_m": MOUNT}
    if record_camera:
        snapshot = log.with_suffix(".intrinsics.json")
        snapshot.write_bytes(camera.read_bytes())
        start["camera"] = {
            "intrinsics": str(camera),
            "intrinsics_sha256": hashlib.sha256(camera.read_bytes()).hexdigest(),
            "intrinsics_device": DEVICE,
            "device": DEVICE,
            "intrinsics_snapshot": str(snapshot),
        }
    rows = [start] + [
        {"event": "calibration_sample", "pose_idx": i, "tip_xyz_m": list(p),
         "marker_uv_px": list(map(float, q))}
        for i, (p, q) in enumerate(zip(SWEEP, uv))
    ]  # fmt: skip
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return log


def _fit(log, camera, out):
    argv = ["fit", "--samples", str(log), "--camera", str(camera), "--z-table", "0"]
    return he.main([*argv, "--out", str(out)])


@pytest.fixture(scope="module")
def calibration(tmp_path_factory):
    d = tmp_path_factory.mktemp("cal")
    camera = _intrinsics_file(d / "camera_overhead.json")
    out = d / "cal.json"
    assert _fit(_sweep_log(d, camera), camera, out) == 0
    return out


def _scene(tmp_path, cubes, size=0.03, name="scene.png"):
    """White table with cubes [(x, y, bgr)]: the visible hull of each cube, shaded sides."""
    img = np.full((720, 1280, 3), 225, np.uint8)
    for x, y, bgr in cubes:
        h = size / 2
        bottom = [(x - h, y - h, 0), (x + h, y - h, 0), (x + h, y + h, 0), (x - h, y + h, 0)]
        top = [(px, py, size) for px, py, _ in bottom]
        hull = cv2.convexHull(_project(bottom + top).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(img, hull, tuple(int(c * 0.7) for c in bgr))  # sides, darker
        cv2.fillConvexPoly(img, _project(top).astype(np.int32), bgr)
    path = tmp_path / name
    cv2.imwrite(str(path), img)
    return path


def _locate(calibration, image, tmp_path, *extra):
    out = tmp_path / "found.json"
    code = loc.main(["--calibration", str(calibration), "--image", str(image),
                     "--out-json", str(out), *extra])  # fmt: skip
    return code, json.loads(out.read_text())


@pytest.mark.parametrize(
    "xy", [(0.185, -0.025), (0.155, 0.02), (0.215, -0.07), (0.24, 0.04), (0.27, 0.09)]
)
def test_a_red_cube_is_found_at_its_table_position(calibration, tmp_path, xy):
    image = _scene(tmp_path, [(*xy, RED)])
    code, found = _locate(calibration, image, tmp_path, "--color", "red")
    assert code == 0 and found["count"] == 1
    (obj,) = found["objects"]
    assert obj["xy_m"] == pytest.approx(xy, abs=0.003)
    assert found["z_m"] == pytest.approx(0.015)  # half the 3 cm cube


def test_colours_are_told_apart(calibration, tmp_path):
    image = _scene(tmp_path, [(0.17, 0.0, RED), (0.21, -0.05, ORANGE), (0.2, 0.03, GREEN)])
    for colour, xy in (("red", (0.17, 0.0)), ("orange", (0.21, -0.05)), ("green", (0.2, 0.03))):
        code, found = _locate(calibration, image, tmp_path, "--color", colour)
        assert code == 0 and found["count"] == 1, colour
        assert found["objects"][0]["xy_m"] == pytest.approx(xy, abs=0.003)


def test_two_objects_are_reported_as_ambiguous(calibration, tmp_path):
    image = _scene(tmp_path, [(0.16, 0.0, RED), (0.22, -0.06, RED)])
    code, found = _locate(calibration, image, tmp_path, "--color", "red")
    assert code == 1 and found["count"] == 2 and "ambiguous" in found["status"]


def test_an_excluded_area_is_ignored(calibration, tmp_path):
    image = _scene(tmp_path, [(0.16, 0.0, RED), (0.22, -0.06, RED)])
    u, v = _project([(0.22, -0.06, 0.0)])[0]
    corners = [(u - 40, v - 40), (u + 40, v - 40), (u + 40, v + 40), (u - 40, v + 40)]
    box = " ".join(f"{x:.0f},{y:.0f}" for x, y in corners)
    code, found = _locate(calibration, image, tmp_path, "--color", "red", "--exclude", box)
    assert code == 0 and found["count"] == 1
    assert found["objects"][0]["xy_m"] == pytest.approx((0.16, 0.0), abs=0.003)


def test_no_object_is_reported_not_guessed(calibration, tmp_path):
    code, found = _locate(calibration, _scene(tmp_path, []), tmp_path, "--color", "red")
    assert code == 1 and found["count"] == 0 and found["status"] == "none"


def test_specks_below_the_minimum_area_are_ignored(calibration, tmp_path):
    image = _scene(tmp_path, [(0.185, -0.025, RED)])
    img = cv2.imread(str(image))
    cv2.circle(img, (200, 200), 3, RED, -1)  # a few red pixels elsewhere
    cv2.imwrite(str(image), img)
    code, found = _locate(calibration, image, tmp_path, "--color", "red")
    assert code == 0 and found["count"] == 1


def test_custom_hsv_ranges(calibration, tmp_path):
    image = _scene(tmp_path, [(0.2, -0.02, GREEN)])
    code, found = _locate(
        calibration, image, tmp_path, "--hsv", "40", "70", "50", "85", "255", "255"
    )
    assert code == 0 and found["objects"][0]["xy_m"] == pytest.approx((0.2, -0.02), abs=0.003)


@pytest.mark.parametrize("bad", ["-0.01", "nan", "0.5"])
def test_an_implausible_object_height_is_refused(calibration, tmp_path, bad):
    image = _scene(tmp_path, [(0.185, -0.025, RED)])
    with pytest.raises(SystemExit, match="object-height"):
        _locate(calibration, image, tmp_path, "--color", "red", "--object-height", bad)


def test_a_calibration_that_is_not_accepted_is_refused(calibration, tmp_path):
    cal = json.loads(calibration.read_text())
    bad = tmp_path / "rejected.json"
    bad.write_text(json.dumps(cal | {"acceptance": {"passed": False}}))
    with pytest.raises(SystemExit, match="not accepted"):
        _locate(bad, _scene(tmp_path, [(0.185, -0.025, RED)]), tmp_path, "--color", "red")


def test_an_image_of_another_size_is_refused(calibration, tmp_path):
    small = tmp_path / "small.png"
    cv2.imwrite(str(small), np.full((360, 640, 3), 225, np.uint8))
    with pytest.raises(SystemExit, match="640x360"):
        _locate(calibration, small, tmp_path, "--color", "red")


BLACK, SHADOW = (45, 45, 45), (110, 110, 110)


def _box(cx, cy, half):
    corners = [(cx - half, cy - half), (cx + half, cy - half), (cx + half, cy + half)]
    return " ".join(f"{x},{y}" for x, y in [*corners, (cx - half, cy + half)])


def test_a_black_cube_is_found_inside_the_table_area_only(calibration, tmp_path):
    image = _scene(tmp_path, [(0.185, -0.025, BLACK)])
    img = cv2.imread(str(image))
    cv2.rectangle(img, (20, 20), (300, 200), (20, 20, 20), -1)  # a dark monitor off the table
    cv2.rectangle(img, (700, 100), (900, 140), SHADOW, -1)  # a grey shadow on the table
    cv2.imwrite(str(image), img)
    code, found = _locate(calibration, image, tmp_path, "--color", "black")
    assert code == 1 and found["count"] == 2  # the monitor too, but never the shadow
    table = "320,0 1279,0 1279,719 320,719"
    code, found = _locate(calibration, image, tmp_path, "--color", "black", "--include", table)
    assert code == 0 and found["count"] == 1
    assert found["objects"][0]["xy_m"] == pytest.approx((0.185, -0.025), abs=0.003)


def test_several_include_areas_are_combined(calibration, tmp_path):
    image = _scene(tmp_path, [(0.16, 0.0, RED), (0.22, -0.06, RED)])
    (u1, v1), (u2, v2) = _project([(0.16, 0.0, 0.0), (0.22, -0.06, 0.0)])
    a, b = _box(round(u1), round(v1), 50), _box(round(u2), round(v2), 50)
    code, found = _locate(calibration, image, tmp_path, "--color", "red", "--include", a)
    assert code == 0 and found["objects"][0]["xy_m"] == pytest.approx((0.16, 0.0), abs=0.003)
    code, found = _locate(calibration, image, tmp_path, "--color", "red", "--include", a,
                          "--include", b)  # fmt: skip
    assert code == 1 and found["count"] == 2


# ---------------------------------------------------------------- review: areas, table, camera


def test_overlapping_include_areas_are_a_union(calibration, tmp_path):
    image = _scene(tmp_path, [(0.185, -0.025, RED)])
    u, v = (round(c) for c in _project([(0.185, -0.025, 0.0)])[0])
    a = f"{u - 60},{v - 60} {u + 20},{v - 60} {u + 20},{v + 60} {u - 60},{v + 60}"
    b = f"{u - 20},{v - 60} {u + 60},{v - 60} {u + 60},{v + 60} {u - 20},{v + 60}"
    code, found = _locate(calibration, image, tmp_path, "--color", "red", "--include", a,
                          "--include", b)  # fmt: skip
    assert code == 0 and found["count"] == 1  # the object lies where the two overlap
    assert found["objects"][0]["xy_m"] == pytest.approx((0.185, -0.025), abs=0.003)


def test_a_missing_table_height_is_never_assumed(calibration, tmp_path):
    cal = json.loads(calibration.read_text())
    cal.pop("z_table_m")
    bare = tmp_path / "no_table.json"
    bare.write_text(json.dumps(cal))
    image = _scene(tmp_path, [(0.185, -0.025, RED)])
    with pytest.raises(SystemExit, match="table height"):
        _locate(bare, image, tmp_path, "--color", "red")
    with pytest.raises(SystemExit, match="z-table"):
        _locate(bare, image, tmp_path, "--color", "red", "--z-table", "nan")
    code, found = _locate(bare, image, tmp_path, "--color", "red", "--z-table", "0")
    assert code == 0 and found["objects"][0]["xy_m"] == pytest.approx((0.185, -0.025), abs=0.003)


def _live(monkeypatch, calibration, tmp_path, device, cal=None):
    image = cv2.imread(str(_scene(tmp_path, [(0.185, -0.025, RED)])))
    monkeypatch.setattr(loc, "grab_frame", lambda dev, size, ctrl, warmup: image.copy())
    out = tmp_path / "live.json"
    code = loc.main(["--calibration", str(cal or calibration), "--device", device,
                     "--color", "red", "--out-json", str(out)])  # fmt: skip
    return code, json.loads(out.read_text())


def test_the_live_camera_must_be_the_calibrated_one(calibration, tmp_path, monkeypatch):
    code, found = _live(monkeypatch, calibration, tmp_path, DEVICE)
    assert code == 0 and found["camera_verified"] is True
    with pytest.raises(SystemExit, match="not the camera"):
        _live(monkeypatch, calibration, tmp_path, "/dev/v4l/by-id/usb-other-camera-video-index0")


def test_an_older_calibration_names_its_camera_through_its_sweep_log(
    calibration, tmp_path, monkeypatch
):
    cal = json.loads(calibration.read_text())
    cal.pop("sweep_camera")  # written before the fit recorded the sweep's camera
    cal["camera_intrinsics"].pop("device", None)
    older = tmp_path / "older.json"
    older.write_text(json.dumps(cal))
    code, found = _live(monkeypatch, calibration, tmp_path, DEVICE, cal=older)
    assert code == 0 and found["camera_verified"] is True  # the log's camera, same intrinsics
    cal["camera_intrinsics"]["sha256"] = "0" * 64  # fitted with other intrinsics than the sweep's
    cal["camera_intrinsics"]["device"] = DEVICE  # whatever that file claims
    older.write_text(json.dumps(cal))
    with pytest.raises(SystemExit, match="cannot verify"):
        _live(monkeypatch, calibration, tmp_path, DEVICE, cal=older)


def test_the_fit_refuses_intrinsics_the_sweep_was_not_recorded_with(tmp_path, monkeypatch):
    camera_a = _intrinsics_file(tmp_path / "camera_a.json")
    log = _sweep_log(tmp_path, camera_a)  # the sweep was recorded through camera A
    k_b = K.copy()
    k_b[0, 0] = k_b[1, 1] = 1000.0
    camera_b = _intrinsics_file(tmp_path / "camera_b.json", k=k_b)  # same size, other lens
    out = tmp_path / "cal.json"
    assert _fit(log, camera_b, out) == 1
    assert not out.exists() and not he.rejected_path(out).exists()
    camera_a_moved = _intrinsics_file(tmp_path / "camera_a.json", device="/dev/video7")
    assert _fit(log, camera_a_moved, out) == 1  # same lens numbers, edited since: refused too
    snapshot = log.with_suffix(".intrinsics.json")
    assert _fit(log, snapshot, out) == 0  # the snapshot the sweep froze is accepted
    assert json.loads(out.read_text())["sweep_camera"]["device"] == DEVICE


def test_a_fit_whose_sweep_names_no_camera_cannot_verify_a_live_camera(tmp_path, monkeypatch):
    camera = _intrinsics_file(tmp_path / "camera_overhead.json")
    out = tmp_path / "cal.json"
    assert _fit(_sweep_log(tmp_path, camera, record_camera=False), camera, out) == 0
    assert json.loads(out.read_text())["sweep_camera"] is None
    with pytest.raises(SystemExit, match="cannot verify"):
        _live(monkeypatch, out, tmp_path, DEVICE)
    code, found = _locate(out, _scene(tmp_path, [(0.185, -0.025, RED)]), tmp_path,
                          "--color", "red")  # fmt: skip
    assert code == 0 and found["camera_verified"] is False  # a saved image still works


def test_a_saved_image_is_located_but_marked_unverified(calibration, tmp_path):
    code, found = _locate(calibration, _scene(tmp_path, [(0.185, -0.025, RED)]), tmp_path,
                          "--color", "red")  # fmt: skip
    assert code == 0 and found["camera_verified"] is False


def test_the_fit_refuses_intrinsics_for_another_device_than_the_sweeps(tmp_path):
    camera = _intrinsics_file(tmp_path / "camera_overhead.json")
    log = _sweep_log(tmp_path, camera)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    rows[0]["camera"]["device"] = "/dev/v4l/by-id/usb-other-camera-video-index0"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert _fit(log, camera, tmp_path / "cal.json") == 1


def test_a_raw_fit_cannot_skip_the_intrinsics_the_sweep_recorded(tmp_path, monkeypatch, capsys):
    camera = _intrinsics_file(tmp_path / "camera_overhead.json")
    log = _sweep_log(tmp_path, camera)  # the sweep recorded its intrinsics
    out = tmp_path / "cal.json"
    argv = ["fit", "--samples", str(log), "--z-table", "0", "--out", str(out)]  # no --camera
    assert he.main(argv) == 1
    assert not out.exists() and not he.rejected_path(out).exists()
    assert str(log.with_suffix(".intrinsics.json")) in capsys.readouterr().out


def test_a_calibration_without_the_sweeps_intrinsics_cannot_verify_a_live_camera(
    calibration, tmp_path, monkeypatch
):
    cal = json.loads(calibration.read_text())
    cal["camera_intrinsics"] = None  # a raw fit that still names the sweep's camera
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(cal))
    with pytest.raises(SystemExit, match="cannot verify"):
        _live(monkeypatch, calibration, tmp_path, DEVICE, cal=edited)
