"""Camera calibration: clicked court points -> floor homography (+ full camera pose when possible).

The interactive part (`run_interactive`) needs a display. Everything else is pure and unit-tested.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from vst import court

MIN_FLOOR_POINTS = 4
MIN_POSE_POINTS = 6


@dataclass
class CameraCalib:
    image_size: tuple[int, int]  # (width, height)
    points_img: dict[str, tuple[float, float]]  # clicked pixel per reference-point name
    net: str = "men"
    H: np.ndarray | None = None  # 3x3, image pixel -> court floor (x, y) metres
    K: np.ndarray | None = None  # 3x3 intrinsics (estimated)
    rvec: np.ndarray | None = None
    tvec: np.ndarray | None = None
    reproj_error_px: float | None = None
    referee_zone: list[tuple[float, float]] = field(default_factory=list)  # image polygon

    # ---- geometry -------------------------------------------------------
    @property
    def has_pose(self) -> bool:
        return self.K is not None and self.rvec is not None and self.tvec is not None

    def img_to_court(self, pts: np.ndarray) -> np.ndarray:
        """Map image pixels (N,2) to floor court coords (N,2). Only valid for points on the floor."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return pts
        out = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), self.H)
        return out.reshape(-1, 2)

    def court_to_img(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map floor court coords (N,2) to image pixels. Returns (pixels, valid) where valid is
        False for points behind the camera."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        Hinv = np.linalg.inv(self.H)
        homog = np.c_[pts, np.ones(len(pts))] @ Hinv.T
        w = homog[:, 2]
        valid = w > 1e-9
        px = homog[:, :2] / np.where(np.abs(w) < 1e-12, 1e-12, w)[:, None]
        return px, valid

    def project(self, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project 3D court points (N,3) to pixels. Requires a camera pose.
        Returns (pixels, valid) where valid is False for points behind the camera."""
        if not self.has_pose:
            raise ValueError("camera pose not calibrated (needs net-top points)")
        world = np.asarray(world, dtype=np.float64).reshape(-1, 3)
        R, _ = cv2.Rodrigues(self.rvec)
        cam = world @ R.T + self.tvec.reshape(1, 3)
        valid = cam[:, 2] > 1e-6
        px, _ = cv2.projectPoints(world, self.rvec, self.tvec, self.K, None)
        return px.reshape(-1, 2), valid

    def camera_position(self) -> np.ndarray:
        R, _ = cv2.Rodrigues(self.rvec)
        return (-R.T @ self.tvec.reshape(3, 1)).ravel()

    # ---- io ---------------------------------------------------------------
    def to_json(self) -> dict:
        def arr(a):
            return None if a is None else np.asarray(a).tolist()

        return {
            "image_size": list(self.image_size),
            "net": self.net,
            "points_img": {k: list(v) for k, v in self.points_img.items()},
            "H": arr(self.H),
            "K": arr(self.K),
            "rvec": arr(self.rvec),
            "tvec": arr(self.tvec),
            "reproj_error_px": self.reproj_error_px,
            "referee_zone": [list(p) for p in self.referee_zone],
        }

    @classmethod
    def from_json(cls, d: dict) -> "CameraCalib":
        def arr(a):
            return None if a is None else np.asarray(a, dtype=np.float64)

        return cls(
            image_size=tuple(d["image_size"]),
            points_img={k: tuple(v) for k, v in d["points_img"].items()},
            net=d.get("net", "men"),
            H=arr(d["H"]),
            K=arr(d.get("K")),
            rvec=arr(d.get("rvec")),
            tvec=arr(d.get("tvec")),
            reproj_error_px=d.get("reproj_error_px"),
            referee_zone=[tuple(p) for p in d.get("referee_zone", [])],
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "CameraCalib":
        return cls.from_json(json.loads(Path(path).read_text()))


# ---- fitting ------------------------------------------------------------------


def fit_homography(points_img: dict[str, tuple[float, float]]) -> np.ndarray:
    """Floor homography (image -> court xy) from the clicked floor points."""
    names = [n for n in points_img if court.REFERENCE_POINTS[n][2] == 0.0]
    if len(names) < MIN_FLOOR_POINTS:
        raise ValueError(f"need at least {MIN_FLOOR_POINTS} floor points, got {len(names)}")
    src = np.array([points_img[n] for n in names], dtype=np.float64)
    dst = np.array([court.REFERENCE_POINTS[n][:2] for n in names], dtype=np.float64)
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        raise ValueError("homography fit failed: are the points collinear?")
    # A homography is only defined up to scale (including sign). Fix the sign so that mapping
    # court -> image gives a positive w for visible points; court_to_img uses w > 0 to tell
    # points in front of the camera from points behind it.
    w = np.c_[dst, np.ones(len(dst))] @ np.linalg.inv(H).T
    if np.median(w[:, 2]) < 0:
        H = -H
    return H


def fit_camera(
    points_img: dict[str, tuple[float, float]],
    image_size: tuple[int, int],
    net: str = "men",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Estimate intrinsics (single focal length, centred principal point, no distortion) and pose.

    Searches the focal length that minimises reprojection error. Needs off-floor points (net tops)
    for the focal length to be well determined.
    """
    names = list(points_img)
    if len(names) < MIN_POSE_POINTS:
        raise ValueError(f"need at least {MIN_POSE_POINTS} points for a camera pose")
    obj = np.array([court.world_point(n, net) for n in names], dtype=np.float64)
    img = np.array([points_img[n] for n in names], dtype=np.float64)
    w, h = image_size
    best = None

    def solve(f):
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        return err, K, rvec, tvec

    # coarse then fine search over focal length
    for f in np.geomspace(0.3 * max(w, h), 4.0 * max(w, h), 60):
        r = solve(f)
        if r and (best is None or r[0] < best[0]):
            best = r
    if best is None:
        raise ValueError("camera pose fit failed")
    f0 = best[1][0, 0]
    for f in np.linspace(0.9 * f0, 1.1 * f0, 41):
        r = solve(f)
        if r and r[0] < best[0]:
            best = r
    err, K, rvec, tvec = best
    return K, rvec, tvec, err


def build_calib(
    points_img: dict[str, tuple[float, float]],
    image_size: tuple[int, int],
    net: str = "men",
    referee_zone: list[tuple[float, float]] | None = None,
) -> CameraCalib:
    calib = CameraCalib(
        image_size=tuple(image_size),
        points_img=dict(points_img),
        net=net,
        referee_zone=list(referee_zone or []),
    )
    calib.H = fit_homography(points_img)
    has_off_floor = any(court.REFERENCE_POINTS[n][2] is None for n in points_img)
    if has_off_floor and len(points_img) >= MIN_POSE_POINTS:
        calib.K, calib.rvec, calib.tvec, calib.reproj_error_px = fit_camera(points_img, image_size, net)
    return calib


# ---- interactive UI -------------------------------------------------------------


def read_frame(video: str | Path, frame_idx: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IOError(f"cannot read frame {frame_idx} from {video}")
    return frame


def _fit_to_screen(img: np.ndarray, max_w: int = 1600, max_h: int = 900) -> float:
    h, w = img.shape[:2]
    return min(1.0, max_w / w, max_h / h)


def run_interactive(frame: np.ndarray, net: str = "men") -> CameraCalib:
    """Click each reference point in turn, then the referee zone.

    Keys: left-click = set point, s = skip point (not visible), u = undo,
    Enter = finish current stage, q/Esc = abort.
    """
    scale = _fit_to_screen(frame)
    disp_base = cv2.resize(frame, None, fx=scale, fy=scale) if scale < 1 else frame.copy()
    win = "vst calibrate"
    cv2.namedWindow(win)

    clicks: list[tuple[float, float]] = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x / scale, y / scale))

    cv2.setMouseCallback(win, on_mouse)

    def draw(done: dict, zone: list, prompt: str):
        img = disp_base.copy()
        for n, (px, py) in done.items():
            p = (int(px * scale), int(py * scale))
            cv2.circle(img, p, 5, (0, 255, 255), -1)
            cv2.putText(img, n, (p[0] + 6, p[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        if zone:
            pts = np.array([(int(x * scale), int(y * scale)) for x, y in zone], np.int32)
            cv2.polylines(img, [pts], True, (255, 0, 255), 2)
        cv2.rectangle(img, (0, 0), (img.shape[1], 28), (0, 0, 0), -1)
        cv2.putText(img, prompt, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow(win, img)

    # stage 1: reference points
    done: dict[str, tuple[float, float]] = {}
    order = list(court.REFERENCE_POINTS)
    i = 0
    while i < len(order):
        name = order[i]
        draw(done, [], f"[{i + 1}/{len(order)}] click: {court.POINT_HINTS[name]}   (s=skip u=undo Enter=done)")
        key = cv2.waitKey(30) & 0xFF
        if clicks:
            done[name] = clicks.pop()
            clicks.clear()
            i += 1
        elif key == ord("s"):
            i += 1
        elif key == ord("u") and i > 0:
            i -= 1
            done.pop(order[i], None)
        elif key in (13, 10):
            break
        elif key in (ord("q"), 27):
            cv2.destroyWindow(win)
            raise KeyboardInterrupt("calibration aborted")

    # stage 2: referee zone polygon
    zone: list[tuple[float, float]] = []
    clicks.clear()
    while True:
        draw(done, zone, "click a polygon around the referee (stand/net post), Enter=done, u=undo, s=skip")
        key = cv2.waitKey(30) & 0xFF
        if clicks:
            zone.append(clicks.pop())
            clicks.clear()
        elif key == ord("u") and zone:
            zone.pop()
        elif key == ord("s"):
            zone = []
            break
        elif key in (13, 10):
            break
        elif key in (ord("q"), 27):
            cv2.destroyWindow(win)
            raise KeyboardInterrupt("calibration aborted")
    cv2.destroyWindow(win)

    h, w = frame.shape[:2]
    return build_calib(done, (w, h), net=net, referee_zone=zone)


def draw_overlay(frame: np.ndarray, calib: CameraCalib) -> np.ndarray:
    """Draw the calibrated court lines (and net if pose known) for a visual check."""
    img = frame.copy()
    lines = [
        ((0, 0), (9, 0)), ((0, 18), (9, 18)), ((0, 0), (0, 18)), ((9, 0), (9, 18)),
        ((0, 9), (9, 9)), ((0, 6), (9, 6)), ((0, 12), (9, 12)),
    ]
    for a, b in lines:
        seg = np.linspace(a, b, 50)
        px, valid = calib.court_to_img(seg)
        pts = px[valid].astype(np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, (0, 255, 0), 2)
    if calib.has_pose:
        nh = court.NET_HEIGHT[calib.net]
        px, valid = calib.project(np.array([[0, 9, nh], [9, 9, nh], [0, 9, 0], [9, 9, 0]]))
        if valid.all():
            p = px.astype(int)
            cv2.line(img, tuple(p[0]), tuple(p[1]), (0, 0, 255), 2)
            cv2.line(img, tuple(p[0]), tuple(p[2]), (0, 0, 255), 1)
            cv2.line(img, tuple(p[1]), tuple(p[3]), (0, 0, 255), 1)
    for n, (x, y) in calib.points_img.items():
        cv2.circle(img, (int(x), int(y)), 5, (0, 255, 255), -1)
    if calib.referee_zone:
        cv2.polylines(img, [np.array(calib.referee_zone, np.int32)], True, (255, 0, 255), 2)
    return img
