"""Calibration when the corners are out of frame: clicks along court lines are enough."""

import cv2
import numpy as np
import pytest

from vst import calibrate, court
from vst.calibrate import CameraCalib, build_calib, fit_report, run_interactive
from tests.conftest import H, W, SyntheticCamera


@pytest.fixture
def close_cam():
    # Close behind the end line with a narrow lens: no near end line in view, sidelines only
    # half visible, and the only visible line crossings are at the far end.
    return SyntheticCamera(pos=(4.5, -1.0, 3.0), target=(4.5, 12.0, 0.0), f=2300)


def line_clicks(cam, names=None, n=3, noise=0.7, seed=0):
    """n clicks spread along the visible stretch of each court line."""
    rng = np.random.default_rng(seed)
    out = {}
    for name in names or court.COURT_LINES:
        a, b, c = court.COURT_LINES[name]
        t = np.linspace(0, 1, 400)
        seg = np.c_[t * 9, np.full_like(t, -c)] if a == 0 else np.c_[np.full_like(t, -c), t * 18]
        px = cam.project(np.c_[seg, np.zeros(len(seg))])
        vis = px[(px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)]
        if len(vis) < 2:
            continue
        idx = np.linspace(0, len(vis) - 1, n).astype(int)
        out[name] = [tuple(p) for p in vis[idx] + rng.normal(0, noise, (n, 2))]
    return out


def floor_error_m(calib, cam, pts):
    pts = np.asarray(pts, dtype=float)
    px = cam.project(np.c_[pts, np.zeros(len(pts))])
    return np.linalg.norm(calib.img_to_court(px) - pts, axis=1)


def test_no_corners_needed(close_cam):
    lines = line_clicks(close_cam)
    assert "near_end_line" not in lines  # really out of view
    calib = build_calib({}, (W, H), lines_img=lines)
    # accurate where the camera sees, and still sane where it does not (near corners)
    assert floor_error_m(calib, close_cam, [[4.5, 9], [1, 15], [8, 17], [2, 7]]).max() < 0.05
    assert floor_error_m(calib, close_cam, [[0, 0], [9, 0]]).max() < 0.3
    assert max(fit_report(calib).values()) < 3.0


def test_lines_plus_net_tops_give_camera_pose(close_cam):
    lines = line_clicks(close_cam)
    tops = close_cam.clicks(["net_top_left", "net_top_right"])
    calib = build_calib(tops, (W, H), lines_img=lines)
    assert calib.has_pose
    assert abs(calib.K[0, 0] - 2300) / 2300 < 0.05
    assert np.allclose(calib.camera_position(), [4.5, -1.0, 3.0], atol=0.25)


def test_mixed_points_and_lines(close_cam):
    pts = close_cam.clicks(["far_left", "far_right"])
    lines = line_clicks(close_cam, ["right_sideline", "centre_line", "near_attack_line"])
    calib = build_calib(pts, (W, H), lines_img=lines)
    assert floor_error_m(calib, close_cam, [[4.5, 12], [2, 9.5], [7, 5]]).max() < 0.08


@pytest.mark.parametrize("pts, lines", [
    # everything on lines running across the court: it can still bend sideways nearer the camera
    (["far_left", "far_right"], ["centre_line", "near_attack_line"]),
    # same, plus one sideline: still free (it used to come out ~60 m wrong instead of refusing)
    ([], ["centre_line", "far_attack_line", "far_end_line", "near_attack_line", "left_sideline"]),
    # a sideline through an already clicked corner adds only one new constraint
    (["far_left", "far_right"], ["left_sideline", "centre_line"]),
])
def test_insufficient_click_sets_refused_not_guessed(close_cam, pts, lines):
    with pytest.raises(ValueError, match="not enough to fix the court"):
        build_calib(close_cam.clicks(pts) if pts else {}, (W, H), lines_img=line_clicks(close_cam, lines))


def test_what_the_user_hit_now_explains_itself(close_cam):
    # one corner + lines that all run across the court: the court can still slide sideways
    pts = close_cam.clicks(["far_left"])
    lines = line_clicks(close_cam, ["centre_line", "far_attack_line", "far_end_line"])
    with pytest.raises(ValueError, match="sidelines"):
        build_calib(pts, (W, H), lines_img=lines)
    with pytest.raises(ValueError, match="sidelines"):
        build_calib({}, (W, H))


def test_lines_saved_and_loaded(close_cam, tmp_path):
    calib = build_calib({}, (W, H), lines_img=line_clicks(close_cam))
    calib.save(tmp_path / "c.json")
    c2 = CameraCalib.load(tmp_path / "c.json")
    assert c2.lines_img.keys() == calib.lines_img.keys()
    assert np.allclose(c2.H, calib.H)


def test_old_point_only_calibration_still_works(cam):
    calib = build_calib(cam.clicks(), (W, H))
    assert calib.has_pose and calib.reproj_error_px < 0.5


# ---- the interactive session, scripted ------------------------------------------------------


class FakeUI:
    """Replays clicks and key presses through the real run_interactive loop."""

    def __init__(self, monkeypatch, frame_shape, events):
        self.events = list(events)
        self.cb = None
        self.texts = []
        h, w = frame_shape[:2]
        self.scale = min(1.0, 1600 / w, 900 / h)
        monkeypatch.setattr(cv2, "namedWindow", lambda *a, **k: None)
        monkeypatch.setattr(cv2, "destroyWindow", lambda *a, **k: None)
        monkeypatch.setattr(cv2, "imshow", lambda *a, **k: None)
        monkeypatch.setattr(cv2, "setMouseCallback", lambda name, cb: setattr(self, "cb", cb))
        monkeypatch.setattr(cv2, "waitKey", self.wait_key)
        orig = calibrate._Window.show
        monkeypatch.setattr(calibrate._Window, "show",
                            lambda win, img, text: (self.texts.append(list(text)), orig(win, img, text)))

    def wait_key(self, delay=0):
        if not self.events:
            raise AssertionError("script ran out; last screen: " + " | ".join(self.texts[-1]))
        kind, *val = self.events.pop(0)
        if kind == "click":
            x, y = val
            self.cb(cv2.EVENT_LBUTTONDOWN, int(round(x * self.scale)), int(round(y * self.scale)), 0, None)
            return -1
        return ord(val[0]) if isinstance(val[0], str) else val[0]


ENTER = ("key", 13)


def script_lines(lines):
    ev = []
    for name in court.COURT_LINES:  # the order the UI asks
        for p in lines.get(name, []):
            ev.append(("click", *p))
        ev.append(ENTER)  # next line (or skip an invisible one)
    return ev


def test_interactive_session_without_corners(monkeypatch, close_cam):
    lines = line_clicks(close_cam, noise=0.0)
    tops = close_cam.clicks(["net_top_left", "net_top_right"])
    events = (script_lines(lines)
              + [("click", *tops["net_top_left"]), ("click", *tops["net_top_right"]), ("key", "f")]
              + [ENTER]  # accept the preview
              + [("key", "s")])  # skip the referee zone
    ui = FakeUI(monkeypatch, (H, W), events)
    calib = run_interactive(np.zeros((H, W, 3), np.uint8))
    assert calib.has_pose
    assert floor_error_m(calib, close_cam, [[4.5, 9], [1, 15]]).max() < 0.1
    assert any("CHECK" in t[0] for t in ui.texts)  # the preview was shown


def test_interactive_not_enough_then_fixed(monkeypatch, close_cam):
    lines = line_clicks(close_cam, noise=0.0)
    cross_only = {k: v for k, v in lines.items() if "sideline" not in k}
    first = script_lines(cross_only) + [("key", "f")]  # lines across only, no points
    # message screen -> any key -> back to lines: add the sidelines (Enter past the others)
    again = [("key", " ")]
    for name in court.COURT_LINES:
        if "sideline" in name:
            again += [("click", *p) for p in lines[name]]
        again.append(ENTER)
    again += [("key", "f"), ENTER, ("key", "s")]
    ui = FakeUI(monkeypatch, (H, W), first + again)
    calib = run_interactive(np.zeros((H, W, 3), np.uint8))
    assert any(t[0] == "CANNOT CALIBRATE YET:" for t in ui.texts)
    assert set(calib.lines_img) >= {"left_sideline", "right_sideline", "centre_line"}
    assert floor_error_m(calib, close_cam, [[4.5, 9], [1, 15]]).max() < 0.1
