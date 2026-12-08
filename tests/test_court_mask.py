import numpy as np

from vst import court
from vst.court_mask import CourtMask
from tests.conftest import F


def test_players_on_our_court_kept_neighbours_dropped(calib, cam):
    m = CourtMask(calib)
    feet = cam.project([
        [4.5, 4.0, 0],    # our court
        [1.0, 19.5, 0],   # far serving zone
        [-1.0, 9.0, 0],   # just outside sideline (within margin)
        [14.0, 9.0, 0],   # neighbouring court to the right
        [4.5, 25.0, 0],   # far behind (another court / wall)
    ])
    assert m.feet_in(feet).tolist() == [True, True, True, False, False]


def test_ball_volume_with_pose(calib, cam):
    m = CourtMask(calib)
    balls = cam.project([
        [4.5, 9.0, 3.0],    # above the net
        [2.0, 15.0, 6.0],   # high ball over the far court
        [1.0, 2.0, 2.5],    # pass over the near court
        [24.0, 9.0, 0.5],   # ball on a court two over
        [-20.0, 9.0, 1.0],  # ball far to the left
    ])
    assert m.ball_in(balls).tolist() == [True, True, True, False, False]


def apparent_px(cam, p):
    dist = np.linalg.norm(np.asarray(p) - np.array([4.5, -5.0, 4.0]))
    return F * court.BALL_DIAMETER / dist


def test_adjacent_court_ball_needs_size_check(calib, cam):
    # A low ball on the adjacent court lines up exactly with a ball ~2.75 m above our near end
    # line, so position alone cannot exclude it...
    m = CourtMask(calib)
    adjacent, in_air = [16.0, 9.0, 0.5], [8.61, 0.0, 2.75]
    px = cam.project([adjacent, in_air])
    assert np.allclose(px[0], px[1], atol=1.0)
    assert m.ball_in(px[:1])[0]
    # ...but it looks 3-4x smaller than a ball at that spot over our court would
    sizes = np.array([apparent_px(cam, adjacent), apparent_px(cam, in_air)])
    assert sizes[1] / sizes[0] > 2.5
    assert m.ball_in(px, sizes).tolist() == [False, True]
    # unknown size (NaN) falls back to position only
    assert m.ball_in(px[:1], np.array([np.nan]))[0]


def test_size_check_keeps_real_balls(calib, cam):
    m = CourtMask(calib)
    pts = [[4.5, 9.0, 3.0], [2.0, 15.0, 6.0], [7.0, 3.0, 1.0], [4.5, 20.0, 0.5]]
    sizes = np.array([apparent_px(cam, p) for p in pts])
    assert m.ball_in(cam.project(pts), sizes).all()


def test_ball_volume_floor_only(floor_calib, cam):
    m = CourtMask(floor_calib)
    balls = cam.project([[4.5, 9.0, 3.0], [24.0, 9.0, 0.5]])
    assert m.ball_in(balls).tolist() == [True, False]


def test_landing_in_or_out(calib, cam):
    m = CourtMask(calib)
    inside, xy = m.ball_on_court_floor(cam.project([[3.0, 14.0, 0]])[0])
    assert inside and np.allclose(xy, (3.0, 14.0), atol=0.01)
    inside, _ = m.ball_on_court_floor(cam.project([[9.4, 14.0, 0]])[0])
    assert not inside


def test_referee_zone(calib, cam):
    calib.referee_zone = [(0, 500), (200, 500), (200, 800), (0, 800)]
    m = CourtMask(calib)
    assert m.in_referee_zone(np.array([[100, 600], [900, 600]])).tolist() == [True, False]
