"""Synthetic rallies: ballistic 3D ball flights projected through a synthetic camera."""

from __future__ import annotations

import numpy as np
import pandas as pd

G = 9.81
FPS = 30.0


def flight(p0, p1, T, fps=FPS) -> np.ndarray:
    """Ballistic positions from p0 to p1 taking T seconds (excludes the end point)."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    v = (p1 - p0) / T
    v[2] += 0.5 * G * T
    t = np.arange(0, T - 1e-9, 1 / fps)[:, None]
    pos = p0 + v * t
    pos[:, 2] -= 0.5 * G * t[:, 0] ** 2
    return pos


# A rally: far team receives a near serve, sets, attacks; the ball lands in the near court.
RALLY_POINTS = [
    ((4.5, -1.0, 2.8), 1.0),   # serve contact (server behind near end line)
    ((4.5, 15.0, 1.0), 1.2),   # reception by far player
    ((4.0, 10.0, 3.0), 1.0),   # set (high: its apex must not look like a contact)
    ((1.5, 9.6, 3.1), 0.45),   # attack
    ((6.0, 4.0, 0.11), 0.6),   # lands in the near court, bounces
    ((7.0, 1.0, 0.11), None),
]


def rally_3d(points=RALLY_POINTS, fps=FPS):
    """(positions (N,3), contact frame indices of each point after the first)."""
    segs, contact_frames, f = [], [], 0
    for (p, T), (q, _) in zip(points[:-1], points[1:]):
        s = flight(p, q, T, fps)
        segs.append(s)
        f += len(s)
        contact_frames.append(f)
    return np.vstack(segs), contact_frames[:-1]


def player_box(cam, x, y, height=1.8, width=0.55, lift=0.0):
    """Pixel box of a standing (or jumping, lift metres) player at court (x, y)."""
    pts = cam.project([[x - width / 2, y, lift], [x + width / 2, y, lift],
                       [x, y, lift + height]])
    x1, x2 = sorted([pts[0, 0], pts[1, 0]])
    return x1, pts[2, 1], x2, max(pts[0, 1], pts[1, 1])


def ball_df(px: np.ndarray, n_frames: int | None = None, start: int = 0) -> pd.DataFrame:
    n = n_frames or start + len(px)
    df = pd.DataFrame({"frame": np.arange(n), "x": np.nan, "y": np.nan, "visible": False,
                       "interp": False, "track": -1, "second_ball": False})
    idx = np.arange(start, start + len(px))
    df.loc[idx, "x"] = px[:, 0]
    df.loc[idx, "y"] = px[:, 1]
    df.loc[idx, "visible"] = True
    df.loc[idx, "track"] = 0
    return df
