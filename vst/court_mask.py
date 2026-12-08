"""Court-area mask: keeps players and balls on *our* court, drops neighbouring games."""

from __future__ import annotations

import cv2
import numpy as np

from vst import court
from vst.calibrate import CameraCalib


class CourtMask:
    def __init__(
        self,
        calib: CameraCalib,
        side_margin: float = 2.0,
        end_margin: float = 3.0,
        height: float = 8.0,
        ball_near_y: float = 0.0,
    ):
        """
        side_margin/end_margin: floor area around the court where players are kept (servers
            stand up to ~3 m behind the end lines).
        ball_near_y: where the ball volume starts on the camera side. From an end-line camera,
            almost every line of sight passes through the space just in front of the lens, so a
            volume that extends behind the near end line would swallow balls on neighbouring
            courts. Starting it at the near end line keeps lines of sight that only cross other
            courts outside. (A ball low on the next court can still line up with a ball in the
            air over our near court: that 2D ambiguity is left to track continuity, and removed
            by the second camera.)
        """
        self.calib = calib
        self.side_margin = side_margin
        self.end_margin = end_margin
        self.height = height
        self.x_range = (-side_margin, court.COURT_W + side_margin)
        self.y_range = (-end_margin, court.COURT_L + end_margin)
        self.ball_y_range = (ball_near_y, court.COURT_L + end_margin)
        self.ball_poly = self._ball_polygon()
        self.referee_poly = (
            np.array(calib.referee_zone, dtype=np.float32) if len(calib.referee_zone) >= 3 else None
        )

    # ---- players -------------------------------------------------------------
    def feet_in(self, feet_img: np.ndarray) -> np.ndarray:
        """Boolean mask for player feet points (N,2 pixels) that stand on our court area."""
        feet_img = np.asarray(feet_img, dtype=np.float64).reshape(-1, 2)
        if len(feet_img) == 0:
            return np.zeros(0, dtype=bool)
        xy = self.calib.img_to_court(feet_img)
        return (
            (xy[:, 0] >= self.x_range[0]) & (xy[:, 0] <= self.x_range[1])
            & (xy[:, 1] >= self.y_range[0]) & (xy[:, 1] <= self.y_range[1])
        )

    # ---- ball ----------------------------------------------------------------
    def _ball_polygon(self) -> np.ndarray:
        """Image-space polygon covering the space above our court (plus margins)."""
        w, h = self.calib.image_size
        x0, x1 = self.x_range
        y0, y1 = self.ball_y_range
        # densely sampled floor rectangle outline so that clipping behind the camera works
        n = 40
        outline = np.concatenate([
            np.c_[np.linspace(x0, x1, n), np.full(n, y0)],
            np.c_[np.full(n, x1), np.linspace(y0, y1, n)],
            np.c_[np.linspace(x1, x0, n), np.full(n, y1)],
            np.c_[np.full(n, x0), np.linspace(y1, y0, n)],
        ])
        if self.calib.has_pose:
            floor = np.c_[outline, np.zeros(len(outline))]
            top = np.c_[outline, np.full(len(outline), self.height)]
            px, valid = self.calib.project(np.vstack([floor, top]))
            pts = px[valid]
        else:
            px, valid = self.calib.court_to_img(outline)
            floor_px = px[valid]
            # No camera pose: approximate the volume by extruding the floor polygon upwards
            # by a fraction of its on-screen height. Calibrate with net tops for accuracy.
            extent = floor_px[:, 1].max() - floor_px[:, 1].min() if len(floor_px) else h
            up = max(0.6 * extent, 0.25 * h)
            pts = np.vstack([floor_px, floor_px - np.array([0, up])])
        if len(pts) < 3:
            return np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        # keep it finite: clip to a generous frame around the image
        pts = np.clip(pts, [-w, -h], [2 * w, 2 * h]).astype(np.float32)
        return cv2.convexHull(pts).reshape(-1, 2)

    def ball_in(self, pts_img: np.ndarray, sizes: np.ndarray | None = None) -> np.ndarray:
        """Candidates that can be a ball over our court.

        Position alone rules out little from an end-line camera (the airspace over the near
        court covers most of the image). When the detector gives an apparent ball diameter in
        pixels (`sizes`, NaN = unknown) and the camera pose is known, the size must also match a
        ball somewhere along that line of sight inside our court volume: a ball on the next
        court is 3-4x further away, so it looks 3-4x smaller than a ball it lines up with.
        """
        pts_img = np.asarray(pts_img, dtype=np.float32).reshape(-1, 2)
        poly = self.ball_poly.reshape(-1, 1, 2)
        keep = np.array(
            [cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in pts_img],
            dtype=bool,
        )
        if sizes is not None and self.calib.has_pose:
            sizes = np.asarray(sizes, dtype=np.float64).reshape(-1)
            for i in np.where(keep & np.isfinite(sizes))[0]:
                lo, hi = self.expected_ball_px(pts_img[i])
                keep[i] = lo * (1 - self.size_tol) <= sizes[i] <= hi * (1 + self.size_tol)
        return keep

    size_tol = 0.4  # detector box sizes are rough

    def expected_ball_px(self, pt_img) -> tuple[float, float]:
        """(min, max) apparent ball diameter in pixels for a ball on this pixel's line of sight
        inside our court volume. (0, 0) if the line of sight misses the volume."""
        K, rvec, tvec = self.calib.K, self.calib.rvec, self.calib.tvec
        R, _ = cv2.Rodrigues(rvec)
        C = (-R.T @ tvec.reshape(3, 1)).ravel()
        ray_cam = np.linalg.inv(K) @ np.array([pt_img[0], pt_img[1], 1.0])
        d = R.T @ ray_cam
        d /= np.linalg.norm(d)
        s = np.linspace(0.3, 60.0, 1200)
        p = C[None, :] + s[:, None] * d[None, :]
        x0, x1 = self.x_range
        y0, y1 = self.ball_y_range
        inside = ((p[:, 0] >= x0) & (p[:, 0] <= x1) & (p[:, 1] >= y0) & (p[:, 1] <= y1)
                  & (p[:, 2] >= 0) & (p[:, 2] <= self.height))
        if not inside.any():
            return 0.0, 0.0
        f = float(K[0, 0])
        dist = s[inside]
        return f * court.BALL_DIAMETER / dist.max(), f * court.BALL_DIAMETER / dist.min()

    def on_court_floor(self, pts_img: np.ndarray, tol: float = 0.5) -> np.ndarray:
        """Floor projection of each pixel lands inside our court lines (+tol metres)."""
        pts_img = np.asarray(pts_img, dtype=np.float64).reshape(-1, 2)
        if len(pts_img) == 0:
            return np.zeros(0, dtype=bool)
        xy = self.calib.img_to_court(pts_img)
        return np.array([court.in_court(x, y, tol) for x, y in xy], dtype=bool)

    def ball_on_court_floor(self, pt_img) -> tuple[bool, tuple[float, float]]:
        """For a ball touching the floor: is it inside the court lines, and where (court xy)."""
        xy = self.calib.img_to_court(np.asarray(pt_img).reshape(1, 2))[0]
        return court.in_court(xy[0], xy[1]), (float(xy[0]), float(xy[1]))

    # ---- referee ---------------------------------------------------------------
    def in_referee_zone(self, pts_img: np.ndarray) -> np.ndarray:
        pts_img = np.asarray(pts_img, dtype=np.float32).reshape(-1, 2)
        if self.referee_poly is None:
            return np.zeros(len(pts_img), dtype=bool)
        poly = self.referee_poly.reshape(-1, 1, 2)
        return np.array(
            [cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in pts_img],
            dtype=bool,
        )
