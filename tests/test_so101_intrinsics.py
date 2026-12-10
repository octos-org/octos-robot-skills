"""Tests for skills/so101-calibration/scripts/intrinsics.py on synthetic data.

Corner sets are made by projecting the board through a known camera, so the
fit must recover that camera. A rendered board image checks detection and the
end-to-end calibrate command. Needs OpenCV; skipped where it is not installed
(the CI job installs only the bridge dependencies).
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import math
import sys
from pathlib import Path

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "skills"
    / "so101-calibration"
    / "scripts"
    / "intrinsics.py"
)
_spec = importlib.util.spec_from_file_location("so101_intrinsics", SCRIPT)
intr = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = intr  # dataclasses look the module up while it loads
_spec.loader.exec_module(intr)

SIZE = (1280, 720)
PATTERN = (9, 6)
SQUARE = 25.0
K_TRUE = np.array([[620.0, 0, 646.0], [0, 618.0, 352.0], [0, 0, 1]])


def _poses(n: int, seed: int = 0):
    """Board poses spread over the image, tilted up to about 40 degrees, 300-600 mm away."""
    rng = np.random.default_rng(seed)
    centre = np.array([(PATTERN[0] - 1) * SQUARE / 2, (PATTERN[1] - 1) * SQUARE / 2, 0])
    for _ in range(n):
        rvec = rng.uniform(-0.7, 0.7, 3) * np.array([1, 1, 0.5])
        R, _ = cv2.Rodrigues(rvec)
        z = rng.uniform(300, 600)
        xy = rng.uniform(-0.45, 0.45, 2) * np.array([SIZE[0], SIZE[1]]) * z / 620
        tvec = np.array([xy[0], xy[1], z]) - R @ centre
        yield rvec.reshape(3, 1), tvec.reshape(3, 1)


def _synthetic(model: str, D: np.ndarray, n: int = 25, noise: float = 0.05, seed: int = 0):
    obj = intr.board_points(PATTERN, SQUARE)
    rng = np.random.default_rng(seed + 1)
    obj_pts, img_pts = [], []
    for rvec, tvec in _poses(n, seed):
        pts = intr.project(model, obj, rvec, tvec, K_TRUE, D)
        if not ((pts >= 0).all() and (pts[:, 0] < SIZE[0]).all() and (pts[:, 1] < SIZE[1]).all()):
            continue
        obj_pts.append(obj)
        img_pts.append((pts + rng.normal(0, noise, pts.shape)).astype(np.float32))
    assert len(obj_pts) >= 12
    return obj_pts, img_pts


def test_board_points_layout():
    pts = intr.board_points(PATTERN, SQUARE)
    assert pts.shape == (54, 3)
    assert pts[1].tolist() == [25.0, 0.0, 0.0]  # row-major: x varies fastest
    assert pts[9].tolist() == [0.0, 25.0, 0.0]
    assert pts[-1].tolist() == [200.0, 125.0, 0.0]


@pytest.mark.parametrize(
    "model, D",
    [
        ("standard", np.array([-0.30, 0.10, 0.0005, -0.0003, -0.015])),
        ("rational", np.array([-0.30, 0.10, 0.0005, -0.0003, -0.015, 0.01, 0.002, 0.0])),
        ("fisheye", np.array([0.05, -0.02, 0.01, -0.003])),
    ],
)
def test_fit_recovers_known_camera(model, D):
    obj_pts, img_pts = _synthetic(model, D)
    result = intr.fit(model, obj_pts, img_pts, SIZE)
    assert result.rms_px < 0.1  # noise is 0.05 px per axis
    assert len(result.per_view_rms_px) == len(obj_pts)
    K = result.camera_matrix
    assert K[0, 0] == pytest.approx(620.0, rel=0.01)
    assert K[1, 1] == pytest.approx(618.0, rel=0.01)
    assert K[0, 2] == pytest.approx(646.0, abs=3)
    assert K[1, 2] == pytest.approx(352.0, abs=3)


def test_rejection_drops_a_bad_view():
    D = np.array([-0.30, 0.10, 0.0, 0.0, -0.015])
    obj_pts, img_pts = _synthetic("standard", D)
    img_pts[3] = img_pts[3] + np.random.default_rng(9).normal(0, 3.0, img_pts[3].shape).astype(
        np.float32
    )
    plain = intr.fit("standard", obj_pts, img_pts, SIZE)
    result, rejected = intr.fit_with_rejection("standard", obj_pts, img_pts, SIZE, 3.0, 10)
    assert rejected == [3]
    assert result.rms_px < 0.1 < plain.rms_px
    _, none = intr.fit_with_rejection("standard", obj_pts, img_pts, SIZE, 0, 10)
    assert none == []


def test_rms_matches_opencv_for_standard_model():
    """Our RMS equals the one OpenCV reports for the same optimisation (same criteria).

    With OpenCV's default criteria the reference itself may stop early (4.14: 0.63 px
    against 0.07 px converged), so the reference must use the tool's criteria.
    """
    D = np.array([-0.30, 0.10, 0.0, 0.0, -0.015])
    obj_pts, img_pts = _synthetic("standard", D)
    ours = intr.fit("standard", obj_pts, img_pts, SIZE).rms_px
    theirs, *_ = cv2.calibrateCamera(
        [o.astype(np.float32) for o in obj_pts],
        [i.reshape(-1, 1, 2) for i in img_pts],
        SIZE,
        None,
        None,
        criteria=intr.FIT_CRITERIA,
    )
    assert ours == pytest.approx(theirs, rel=1e-3)


def test_pose_signature_and_novelty():
    obj = intr.board_points(PATTERN, SQUARE)
    poses = list(_poses(2, seed=3))
    a = intr.project("standard", obj, *poses[0], K_TRUE, np.zeros(5))
    b = intr.project("standard", obj, *poses[1], K_TRUE, np.zeros(5))
    sa = intr.pose_signature(a, PATTERN, SIZE)
    sb = intr.pose_signature(b, PATTERN, SIZE)
    assert intr.is_novel(sa, [], 0.08)
    assert not intr.is_novel(sa, [sa + 0.01], 0.08)
    assert intr.is_novel(sb, [sa], 0.08)


def test_coverage():
    assert intr.coverage([np.array([[10.0, 10.0]])], SIZE) == pytest.approx(1 / 16)
    corners = np.array([[x, y] for x in np.linspace(0, 1279, 8) for y in np.linspace(0, 719, 8)])
    assert intr.coverage([corners], SIZE) == 1.0


def _render_view(rvec, tvec, square_px: float = 40.0) -> np.ndarray:
    """Render a 10 x 7 board on white paper into a 1280 x 720 grey image via a homography."""
    cols, rows = PATTERN[0] + 1, PATTERN[1] + 1
    margin = square_px
    board = np.full(
        (int(rows * square_px + 2 * margin), int(cols * square_px + 2 * margin)), 235, np.uint8
    )
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                y0, x0 = int(margin + r * square_px), int(margin + c * square_px)
                board[y0 : int(y0 + square_px), x0 : int(x0 + square_px)] = 30
    # board pixel -> mm on the board plane, inner corner (0, 0) at the origin
    mm_per_px = SQUARE / square_px
    corners_px = np.array(
        [[0, 0], [board.shape[1], 0], [board.shape[1], board.shape[0]], [0, board.shape[0]]], float
    )
    corners_mm = np.c_[(corners_px - margin - square_px) * mm_per_px, np.zeros(4)]
    dst = intr.project("standard", corners_mm, rvec, tvec, K_TRUE, np.zeros(5)).astype(np.float32)
    H = cv2.getPerspectiveTransform(corners_px.astype(np.float32), dst)
    img = cv2.warpPerspective(board, H, SIZE, borderValue=160)
    return cv2.GaussianBlur(img, (3, 3), 0.8)


def test_detect_and_calibrate_end_to_end(tmp_path):
    shown = 0
    for k, (rvec, tvec) in enumerate(_poses(30, seed=5)):
        img = _render_view(rvec, tvec)
        if intr.detect_corners(img, PATTERN) is None:
            continue
        cv2.imwrite(str(tmp_path / f"view_{k:03d}.png"), img)
        shown += 1
    assert shown >= 12
    out = tmp_path / "camera_test.json"
    code = intr.main(
        [
            "calibrate",
            "--images",
            str(tmp_path),
            "--name",
            "test",
            "--model",
            "standard",
            "--out",
            str(out),
        ]
    )
    data = json.loads(out.read_text())
    assert code == 0 and data["passed"]
    assert data["image_size"] == [1280, 720]
    assert data["model"] == "standard"
    assert data["rms_reprojection_error_px"] < 0.5
    assert data["fx"] == pytest.approx(620.0, rel=0.02)
    assert data["pattern"] == {"inner_corners": [9, 6], "square_mm": 25.0}
    assert data["holdout_rms_px"] is not None and data["holdout_rms_px"] < 0.5
    assert 0 < data["trusted_radius_px"] <= data["image_corner_radius_px"]
    assert data["fold_radius_px"] is None

    first = sorted(tmp_path.glob("view_*.png"))[0]
    und = tmp_path / "und.png"
    assert (
        intr.main(["undistort", "--camera", str(out), "--image", str(first), "--out", str(und)])
        == 0
    )
    assert cv2.imread(str(und)).shape == (720, 1280, 3)
    assert math.isfinite(data["cx"])


def test_parse_controls():
    assert intr.parse_controls(["auto_exposure=1", "exposure_time_absolute=20"]) == {
        "auto_exposure": "1",
        "exposure_time_absolute": "20",
    }
    with pytest.raises(SystemExit):
        intr.parse_controls(["exposure"])


def test_choose_model_prefers_simpler_on_a_tie():
    # wrist camera case: all equal within noise -> standard
    assert intr.choose_model({"standard": 0.283, "rational": 0.284, "fisheye": 0.280}) == "standard"
    # overhead camera case: rational clearly best on held-out views -> rational
    assert intr.choose_model({"standard": 2.213, "rational": 0.476, "fisheye": 0.503}) == "rational"
    assert intr.choose_model({"rational": 0.4}) == "rational"


def test_holdout_close_to_fit_for_a_well_posed_model():
    D = np.array([-0.30, 0.10, 0.0005, -0.0003, -0.015])
    obj_pts, img_pts = _synthetic("standard", D, n=20)
    fit = intr.fit("standard", obj_pts, img_pts, SIZE).rms_px
    folds = intr.make_folds(len(obj_pts), 5)
    held = intr.holdout_rms("standard", obj_pts, img_pts, SIZE, folds)
    assert fit <= held < 2 * fit


def test_make_folds_cover_every_view_once_and_are_repeatable():
    folds = intr.make_folds(23, 5)
    assert sorted(k for fold in folds for k in fold) == list(range(23))
    assert len(folds) == 5 and all(4 <= len(f) <= 5 for f in folds)
    assert intr.make_folds(23, 5) == folds  # same seed, same folds
    assert intr.make_folds(6, 5) is None  # too few views
    assert intr.make_folds(30, 0) is None  # disabled


def test_outliers_are_rejected_only_inside_training_folds():
    """Rejection cleans the training fits, but every held-out view is still scored."""
    D = np.array([-0.30, 0.10, 0.0, 0.0, -0.015])
    obj_pts, img_pts = _synthetic("standard", D, n=20)
    img_pts[4] = img_pts[4] + np.random.default_rng(9).normal(0, 3.0, img_pts[4].shape).astype(
        np.float32
    )
    folds = intr.make_folds(len(obj_pts), 5)
    plain = intr.holdout_rms("standard", obj_pts, img_pts, SIZE, folds, reject_factor=0)
    cleaned = intr.holdout_rms("standard", obj_pts, img_pts, SIZE, folds, reject_factor=3.0)
    clean_views = [k for k in range(len(obj_pts)) if k != 4]
    reference = intr.holdout_rms(
        "standard",
        [obj_pts[k] for k in clean_views],
        [img_pts[k] for k in clean_views],
        SIZE,
        intr.make_folds(len(clean_views), 5),
    )
    assert cleaned < plain  # the bad view no longer pollutes the training fits
    assert cleaned > 1.5 * reference  # but its own large error is still counted when held out


def test_calibrate_scores_every_model_on_the_same_folds(tmp_path, monkeypatch):
    for k, (rvec, tvec) in enumerate(_poses(30, seed=5)):
        img = _render_view(rvec, tvec)
        if intr.detect_corners(img, PATTERN) is not None:
            cv2.imwrite(str(tmp_path / f"view_{k:03d}.png"), img)
    seen = {}
    real = intr.holdout_rms

    def spy(model, obj_pts, img_pts, size, folds, reject_factor=0.0, min_views=10):
        seen[model] = (folds, len(obj_pts), reject_factor)
        return real(model, obj_pts, img_pts, size, folds, reject_factor, min_views)

    monkeypatch.setattr(intr, "holdout_rms", spy)
    intr.main(
        ["calibrate", "--images", str(tmp_path), "--name", "t", "--out", str(tmp_path / "c.json")]
    )
    assert set(seen) == set(intr.MODELS)
    first = next(iter(seen.values()))
    assert all(v == first for v in seen.values())  # same folds, same views, same rejection


def test_fold_radius():
    K = np.array([[600.0, 0, 640], [0, 600.0, 360], [0, 0, 1]])
    # mild barrel distortion: monotonic over the whole image
    assert intr.fold_radius_px("standard", K, np.array([-0.1, 0.01, 0, 0, 0]), 800) is None
    # strong negative k1 alone: r(1 - 0.4 r^2) peaks at r = sqrt(1/1.2), ~365 px
    fold = intr.fold_radius_px("standard", K, np.array([-0.4, 0, 0, 0, 0]), 800)
    assert fold == pytest.approx(600 * math.sqrt(1 / 1.2) * (1 - 0.4 / 1.2), rel=1e-3)
    # a fold beyond the image does not count
    assert intr.fold_radius_px("standard", K, np.array([-0.4, 0, 0, 0, 0]), 300) is None
    # fisheye with small coefficients: monotonic
    assert intr.fold_radius_px("fisheye", K, np.array([0.05, -0.02, 0.01, -0.003]), 800) is None
    assert intr.corner_radius_px(K, SIZE) == pytest.approx(math.hypot(640, 360))


# ---------------------------------------------------------------- capture


def test_next_view_index_skips_past_gaps():
    paths = [Path(f"view_{k:03d}.png") for k in (0, 1, 2, 4)]  # view_003 was deleted
    assert intr.next_view_index(paths) == 5  # not 4, which would overwrite view_004
    assert intr.next_view_index([]) == 0


def test_save_view_refuses_a_failed_write(tmp_path):
    frame = np.zeros((10, 10, 3), np.uint8)
    intr.save_view(tmp_path / "view_000.png", frame)
    assert (tmp_path / "view_000.png").stat().st_size > 0
    with pytest.raises(SystemExit, match="could not write"):
        intr.save_view(tmp_path / "missing_dir" / "view_001.png", frame)


class _FakeCamera:
    """A still board in front of the camera; read() always succeeds."""

    def __init__(self, frame):
        self.frame = frame

    def get(self, prop):
        return 0.0  # the backend reports no buffer count

    def read(self):
        return True, self.frame.copy()

    def release(self):
        pass


@pytest.fixture
def fake_camera(monkeypatch):
    gray = next(
        img
        for img in (_render_view(r, t) for r, t in _poses(30, seed=5))
        if intr.detect_corners(img, PATTERN) is not None
    )
    frame = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    monkeypatch.setattr(intr, "open_camera", lambda device, size, fourcc: _FakeCamera(frame))
    monkeypatch.setattr(
        intr,
        "apply_controls",
        lambda device, controls, **kw: {k: f"{v} (read back)" for k, v in controls.items()},
    )


def _capture(out, *extra):
    return intr.main(
        [
            "capture", "--device", "/dev/v4l/by-id/fake", "--out", str(out), "--views", "1",
            "--timeout", "5", "--warmup", "0", "--no-preview", *extra,
        ]
    )  # fmt: skip


def test_append_keeps_the_first_sessions_metadata(tmp_path, fake_camera):
    assert _capture(tmp_path, "--ctrl", "exposure_time_absolute=20") == 0
    first = json.loads((tmp_path / "capture.json").read_text())
    (tmp_path / "view_000.png").rename(tmp_path / "view_007.png")  # pretend there were more
    # an append that finds no new pose still records its session, and never overwrites
    _capture(tmp_path, "--append", "--views", "2", "--timeout", "1",
             "--ctrl", "exposure_time_absolute=20")  # fmt: skip
    meta = json.loads((tmp_path / "capture.json").read_text())
    assert {k: meta[k] for k in first if k != "sessions"} == {
        k: first[k] for k in first if k != "sessions"
    }
    assert [s["views_before"] for s in meta["sessions"]] == [0, 1]
    assert sorted(p.name for p in tmp_path.glob("view_*.png")) == ["view_007.png"]


@pytest.mark.parametrize(
    "extra, what",
    [
        (["--size", "640", "480"], "image_size"),
        (["--pattern", "7", "5"], "pattern_inner_corners"),
        (["--fourcc", "YUYV"], "fourcc"),
        (["--ctrl", "exposure_time_absolute=50"], "controls"),
    ],
)
def test_append_refuses_other_camera_settings(tmp_path, fake_camera, extra, what):
    assert _capture(tmp_path, "--ctrl", "exposure_time_absolute=20") == 0
    before = (tmp_path / "capture.json").read_text()
    ctrl = [] if what == "controls" else ["--ctrl", "exposure_time_absolute=20"]
    with pytest.raises(SystemExit, match=what):
        _capture(tmp_path, "--append", *ctrl, *extra)
    assert (tmp_path / "capture.json").read_text() == before
    assert len(list(tmp_path.glob("view_*.png"))) == 1


def test_append_without_metadata_is_refused(tmp_path, fake_camera):
    cv2.imwrite(str(tmp_path / "view_000.png"), np.zeros((720, 1280, 3), np.uint8))
    with pytest.raises(SystemExit, match=r"no capture\.json"):
        _capture(tmp_path, "--append")


def test_a_failed_write_is_not_counted(tmp_path, fake_camera, monkeypatch):
    monkeypatch.setattr(intr.cv2, "imwrite", lambda path, frame: False)
    with pytest.raises(SystemExit, match="could not write"):
        _capture(tmp_path)
    assert list(tmp_path.glob("view_*.png")) == []


def test_undistort_reports_success_only_after_a_checked_write(tmp_path, monkeypatch, capsys):
    K = [[600.0, 0, 640], [0, 600.0, 360], [0, 0, 1]]
    camera = tmp_path / "camera.json"
    camera.write_text(
        json.dumps(
            {"model": "standard", "camera_matrix": K, "dist_coeffs": [-0.1, 0.01, 0, 0, 0],
             "image_size": [1280, 720]}
        )
    )  # fmt: skip
    image = tmp_path / "in.png"
    cv2.imwrite(str(image), np.full((720, 1280, 3), 128, np.uint8))
    args = ["undistort", "--camera", str(camera), "--image", str(image)]

    assert intr.main([*args, "--out", str(tmp_path / "out.png")]) == 0
    assert (tmp_path / "out.png").stat().st_size > 0 and "wrote" in capsys.readouterr().out

    with pytest.raises(SystemExit, match="could not write"):  # directory does not exist
        intr.main([*args, "--out", str(tmp_path / "missing" / "out.png")])
    monkeypatch.setattr(intr.cv2, "imwrite", lambda path, img: False)
    with pytest.raises(SystemExit, match="could not write"):  # imwrite reports failure
        intr.main([*args, "--out", str(tmp_path / "out2.png")])
    assert "wrote" not in capsys.readouterr().out
    assert not (tmp_path / "out2.png").exists()


class _V4L2BoardCamera:
    """A still board seen by a V4L2-like camera with ``queued`` buffered frames.

    Frames captured before the controls are set are darker (``pre``) than later ones
    (``post``); the ``queued`` buffered frames come out first after the controls change.
    A failed read (``empty_first`` at the start, or ``silent_after_controls``) dequeues
    nothing and advances ``clock`` by ``read_s``.
    """

    def __init__(self, post, queued=4, empty_first=0, silent_after_controls=False, clock=None,
                 read_s=0.0):  # fmt: skip
        self.post = post
        self.pre = (post * 0.6).astype(post.dtype)
        self.queued = queued
        self.queue = [self.pre] * queued
        self.controls_set = False
        self.empty_first = empty_first
        self.silent_after_controls = silent_after_controls
        self.clock = clock
        self.read_s = read_s
        self.events: list[str] = []

    def get(self, prop):
        return float(self.queued) if prop == cv2.CAP_PROP_BUFFERSIZE else 0.0

    def read(self):
        if self.clock is not None:
            self.clock[0] += self.read_s
        if self.empty_first or (self.controls_set and self.silent_after_controls):
            self.empty_first = max(0, self.empty_first - 1)
            self.events.append("read-empty")
            return False, None
        self.queue.append(self.post if self.controls_set else self.pre)
        frame = self.queue.pop(0)
        self.events.append("read")
        return True, frame.copy()

    def release(self):
        pass

    def apply(self, device, values, **kw):
        self.events.append("ctrl")
        self.controls_set = True
        return dict(values)


@pytest.fixture
def board_frame():
    gray = next(
        img
        for img in (_render_view(r, t) for r, t in _poses(30, seed=5))
        if intr.detect_corners(img, PATTERN) is not None
    )
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _use(monkeypatch, cam):
    monkeypatch.setattr(intr, "open_camera", lambda device, size, fourcc: cam)
    monkeypatch.setattr(intr, "apply_controls", cam.apply)


def test_capture_sets_controls_only_once_the_stream_runs(tmp_path, monkeypatch, board_frame):
    # Logitech C920: exposure and gain set before the first frame do not reliably hold.
    cam = _V4L2BoardCamera(board_frame, empty_first=2)
    _use(monkeypatch, cam)
    assert _capture(tmp_path, "--ctrl", "gain=32") == 0
    assert cam.events.index("ctrl") > cam.events.index("read")  # a real frame came first


@pytest.mark.parametrize("queued", [1, 4, 10])
def test_capture_never_saves_a_frame_queued_before_the_controls(
    tmp_path, monkeypatch, board_frame, queued
):
    # With --warmup 0 the frames buffered before the controls must still be drained: a
    # saved view must be taken with the controls recorded in capture.json.
    assert intr.detect_corners(cv2.cvtColor((board_frame * 0.6).astype(board_frame.dtype),
                                            cv2.COLOR_BGR2GRAY), PATTERN) is not None  # fmt: skip
    cam = _V4L2BoardCamera(board_frame, queued=queued)
    _use(monkeypatch, cam)
    assert _capture(tmp_path, "--ctrl", "gain=32") == 0
    saved = cv2.imread(str(tmp_path / "view_000.png"))
    assert np.array_equal(saved, board_frame)


def test_capture_with_no_frame_at_all_sets_no_controls(tmp_path, monkeypatch, board_frame):
    clock = [0.0]
    monkeypatch.setattr(intr.time, "monotonic", lambda: clock[0])
    cam = _V4L2BoardCamera(board_frame, empty_first=10**6, clock=clock, read_s=0.1)
    _use(monkeypatch, cam)
    with pytest.raises(SystemExit, match="no frame"):
        _capture(tmp_path, "--ctrl", "gain=32")
    assert "ctrl" not in cam.events


@pytest.mark.parametrize("silent", ["from the start", "after the controls"])
def test_a_silent_camera_ends_capture_start_within_its_time_limit(
    tmp_path, monkeypatch, board_frame, silent
):
    clock = [0.0]
    monkeypatch.setattr(intr.time, "monotonic", lambda: clock[0])
    per_read = intr.V4L_SELECT_TIMEOUT_S
    cam = _V4L2BoardCamera(
        board_frame,
        empty_first=10**6 if silent == "from the start" else 0,
        silent_after_controls=silent == "after the controls",
        clock=clock,
        read_s=per_read,
    )
    _use(monkeypatch, cam)
    with pytest.raises(SystemExit, match="no frame"):
        _capture(tmp_path, "--ctrl", "gain=32")
    assert clock[0] <= 10.0 + per_read  # at most 10 s, plus the read in progress


def test_slow_control_writes_end_capture_start_within_its_time_limit(
    tmp_path, monkeypatch, board_frame
):
    # Control writes and their readback run within the start-up limit, not 30 s each.
    clock = [0.0]
    monkeypatch.setattr(intr.time, "monotonic", lambda: clock[0])
    timeouts: list = []

    def slow_run(cmd, timeout=None, **kw):
        timeouts.append(timeout)
        if timeout is not None and timeout < 30:
            clock[0] += timeout
            raise subprocess.TimeoutExpired(cmd, timeout)
        clock[0] += 30
        return subprocess.CompletedProcess(cmd, 0, stdout="")

    monkeypatch.setattr(intr.subprocess, "run", slow_run)
    monkeypatch.setattr(intr.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(intr, "open_camera", lambda d, s, f: _V4L2BoardCamera(board_frame))
    with pytest.raises(SystemExit, match="v4l2-ctl"):
        _capture(tmp_path, "--ctrl", "gain=32", "--ctrl", "exposure_time_absolute=250")
    assert clock[0] <= 10.0 and all(t is not None and t <= 10.0 for t in timeouts)


def test_capture_refuses_a_negative_warmup(tmp_path, monkeypatch, board_frame):
    _use(monkeypatch, _V4L2BoardCamera(board_frame))
    with pytest.raises(SystemExit) as refused:
        intr.main(["capture", "--device", "/dev/v4l/by-id/fake", "--out", str(tmp_path),
                   "--warmup", "-1", "--views", "1", "--timeout", "1", "--no-preview"])  # fmt: skip
    assert refused.value.code == 2  # argparse


def test_a_slow_control_readback_is_time_limited_too(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(intr.time, "monotonic", lambda: clock[0])

    def run(cmd, timeout=None, **kw):  # writes are instant, the readback (-C) hangs
        if "-C" in cmd:
            if timeout is not None and timeout < 30:
                clock[0] += timeout
                raise subprocess.TimeoutExpired(cmd, timeout)
            clock[0] += 30
        return subprocess.CompletedProcess(cmd, 0, stdout="")

    monkeypatch.setattr(intr.subprocess, "run", run)
    monkeypatch.setattr(intr.shutil, "which", lambda name: "/usr/bin/" + name)
    with pytest.raises(SystemExit, match="v4l2-ctl -C"):
        intr.apply_controls("/dev/v4l/by-id/fake", {"gain": "32"}, deadline=10.0)
    assert clock[0] <= 10.0
