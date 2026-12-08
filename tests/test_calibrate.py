import numpy as np
import pytest

from vst import court
from vst.calibrate import CameraCalib, build_calib
from tests.conftest import F, H, W


def test_homography_round_trip(calib, cam):
    pts = np.array([[1.0, 2.0], [4.5, 9.0], [8.0, 15.0], [0.0, 18.0]])
    px = cam.project(np.c_[pts, np.zeros(len(pts))])
    back = calib.img_to_court(px)
    assert np.abs(back - pts).max() < 1e-3
    px2, valid = calib.court_to_img(pts)
    assert valid.all()
    assert np.abs(px2 - px).max() < 1e-2


def test_camera_pose_recovered_with_net_points(calib, cam):
    assert calib.has_pose
    assert calib.reproj_error_px < 0.5
    assert abs(calib.K[0, 0] - F) / F < 0.03
    assert np.allclose(calib.camera_position(), [4.5, -5.0, 4.0], atol=0.15)


def test_floor_only_has_no_pose(floor_calib):
    assert floor_calib.H is not None
    assert not floor_calib.has_pose


def test_too_few_points():
    with pytest.raises(ValueError):
        build_calib({"near_left": (0, 0), "near_right": (1, 0), "far_left": (0, 1)}, (W, H))


def test_partial_points_still_work(cam):
    # near corners out of frame (camera too close): only the rest are clicked
    names = ["near_attack_left", "near_attack_right", "center_left", "center_right",
             "far_left", "far_right", "net_top_left", "net_top_right"]
    c = build_calib(cam.clicks(names), (W, H))
    assert c.has_pose
    px = cam.project([[4.5, 3.0, 0.0]])
    assert np.allclose(c.img_to_court(px), [[4.5, 3.0]], atol=0.02)


def test_json_round_trip(calib, tmp_path):
    p = tmp_path / "c.json"
    calib.referee_zone = [(1, 2), (3, 4), (5, 6)]
    calib.save(p)
    c2 = CameraCalib.load(p)
    assert np.allclose(c2.H, calib.H) and np.allclose(c2.K, calib.K)
    assert c2.referee_zone == calib.referee_zone


def test_world_point_net_height():
    assert court.world_point("net_top_left", "women")[2] == 2.24
    assert court.world_point("net_top_right", "men")[2] == 2.43
