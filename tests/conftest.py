import cv2
import numpy as np
import pytest

from vst import court
from vst.calibrate import build_calib

W, H = 1920, 1080
F = 1400.0


def look_at(cam, target, up=(0, 0, 1)):
    """rvec, tvec for a camera at `cam` looking at `target` (court coords, z up)."""
    cam, target, up = (np.asarray(v, dtype=np.float64) for v in (cam, target, up))
    z = target - cam
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # world -> camera rows
    rvec, _ = cv2.Rodrigues(R)
    tvec = -R @ cam
    return rvec, tvec.reshape(3, 1)


class SyntheticCamera:
    """An elevated phone camera behind the near end line, like the real setup."""

    def __init__(self, pos=(4.5, -5.0, 4.0), target=(4.5, 10.0, 0.0), f=F):
        self.K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
        self.rvec, self.tvec = look_at(pos, target)

    def project(self, pts3d) -> np.ndarray:
        px, _ = cv2.projectPoints(np.asarray(pts3d, dtype=np.float64).reshape(-1, 3),
                                  self.rvec, self.tvec, self.K, None)
        return px.reshape(-1, 2)

    def clicks(self, names=None, net="men") -> dict:
        names = names or list(court.REFERENCE_POINTS)
        pts = self.project([court.world_point(n, net) for n in names])
        return {n: tuple(p) for n, p in zip(names, pts)}


@pytest.fixture
def cam():
    return SyntheticCamera()


@pytest.fixture
def calib(cam):
    return build_calib(cam.clicks(), (W, H))


@pytest.fixture
def floor_calib(cam):
    floor = [n for n, p in court.REFERENCE_POINTS.items() if p[2] == 0.0]
    return build_calib(cam.clicks(floor), (W, H))
