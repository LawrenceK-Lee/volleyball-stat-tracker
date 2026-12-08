"""Single-camera 3D ball flights from gravity.

Between contacts the ball flies freely: P(t) = p0 + v0 t + 0.5 g t^2 with known g. With a
calibrated camera (3x4 projection M), each observed pixel (u, v) gives two equations

    (m1 - u m3) . [P(t), 1] = 0        (m2 - v m3) . [P(t), 1] = 0

that are *linear* in the six unknowns (p0, v0). A handful of frames therefore fixes the 3D
flight, including its depth along the line of sight, which a single image cannot give. That
3D position tells a floor bounce (z ~ 0) from a dig, the setter from a far player the ball
happens to be drawn above, and our rally ball from a ball on the next court.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

GRAVITY = np.array([0.0, 0.0, -9.81])


def projection_matrix(calib) -> np.ndarray:
    R, _ = cv2.Rodrigues(calib.rvec)
    return calib.K @ np.hstack([R, calib.tvec.reshape(3, 1)])


@dataclass
class Flight:
    start: int  # first frame
    end: int  # last frame
    p0: np.ndarray  # position at `start` (m)
    v0: np.ndarray  # velocity at `start` (m/s)
    rms_px: float
    fps: float

    def at(self, frame: float) -> np.ndarray:
        t = (frame - self.start) / self.fps
        return self.p0 + self.v0 * t + 0.5 * GRAVITY * t * t


def _project(M, X):
    h = X @ M[:, :3].T + M[:, 3]
    return h[:, :2] / h[:, 2:3]


def fit_flight(frames: np.ndarray, uv: np.ndarray, fps: float, M: np.ndarray) -> Flight | None:
    frames = np.asarray(frames, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    if len(frames) < 4:
        return None
    t = (frames - frames[0]) / fps
    rows, rhs = [], []
    for ti, (u, v) in zip(t, uv):
        for coef in (M[0] - u * M[2], M[1] - v * M[2]):
            a = coef[:3]
            # a . (p0 + v0 t + 0.5 g t^2) + coef[3] = 0
            rows.append(np.r_[a, a * ti])
            rhs.append(-(a @ (0.5 * GRAVITY * ti * ti)) - coef[3])
    A, b = np.array(rows), np.array(rhs)
    # equilibrate rows: algebraic equations from far points are scaled differently
    s = np.linalg.norm(A, axis=1, keepdims=True)
    theta, *_ = np.linalg.lstsq(A / s, b / s[:, 0], rcond=None)

    def resid(th):
        P = th[:3] + np.outer(t, th[3:]) + 0.5 * np.outer(t * t, GRAVITY)
        return (_project(M, P) - uv).ravel()

    sol = least_squares(resid, theta, method="lm")
    rms = float(np.sqrt(np.mean(sol.fun ** 2)))
    return Flight(int(frames[0]), int(frames[-1]), sol.x[:3], sol.x[3:], rms, fps)


def flights_between_contacts(ball: pd.DataFrame, contact_frames, fps: float, M: np.ndarray,
                             min_points: int = 5, max_rms_px: float = 6.0, trim: int = 1) -> list[Flight]:
    """Fit one free flight between each pair of consecutive trajectory breaks in a chain.

    `trim` frames are dropped next to each contact (the contact frame itself belongs to both
    flights and is the least reliable). Flights that do not fit (a missed contact inside,
    tracking errors) are dropped.
    """
    ok = (ball["visible"].to_numpy()).astype(bool)  # fit on real observations only
    chain = ball["track"].to_numpy()
    xy = ball[["x", "y"]].to_numpy(dtype=np.float64)
    out = []
    for cid in np.unique(chain[chain >= 0]):
        frames = np.where(chain == cid)[0]
        a0, b0 = frames.min(), frames.max()
        cuts = [a0] + [int(c) for c in sorted(contact_frames) if a0 < c < b0] + [b0]
        for a, b in zip(cuts[:-1], cuts[1:]):
            lo = a + (trim if a != a0 else 0)
            hi = b - (trim if b != b0 else 0)
            idx = np.arange(lo, hi + 1)
            idx = idx[ok[idx] & (chain[idx] == cid)]
            if len(idx) < min_points:
                continue
            fl = fit_flight(idx, xy[idx], fps, M)
            if fl is not None and fl.rms_px <= max_rms_px:
                fl.start, fl.end = int(a), int(b)  # span between the contacts (p0 stays at idx[0])
                out.append(_rebase(fl, idx[0]))
    return out


def _rebase(fl: Flight, fit_start: int) -> Flight:
    """Re-express a flight fitted from `fit_start` so that p0/v0 refer to fl.start."""
    dt = (fl.start - fit_start) / fl.fps
    p = fl.p0 + fl.v0 * dt + 0.5 * GRAVITY * dt * dt
    v = fl.v0 + GRAVITY * dt
    return Flight(fl.start, fl.end, p, v, fl.rms_px, fl.fps)


def contact_points(contact_frames, flights: list[Flight]) -> np.ndarray:
    """3D position (N, 3) of each contact: where the incoming flight ends and the outgoing one
    starts (averaged when both exist). NaN where neither flight was fitted."""
    out = np.full((len(contact_frames), 3), np.nan)
    for i, f in enumerate(contact_frames):
        pts = [fl.at(f) for fl in flights if fl.end == f or fl.start == f]
        if pts:
            out[i] = np.mean(pts, axis=0)
    return out


# ---- joint fit over a chain of flights ------------------------------------------------------
#
# Fitting each flight on its own leaves short, fast flights (attacks) with a poorly determined
# depth: gravity bends them too little. But consecutive flights must *meet* at each contact.
# Parameterise a whole chain by its start position c0 and one velocity per flight; every later
# contact position is then c0 + sum(v_j T_j + g T_j^2 / 2), still linear in the unknowns. Long,
# well-determined flights (passes, sets) now pin down the short ones.


def _chain_design(frames_per_seg, uv_per_seg, seg_T, fps, M):
    K = len(frames_per_seg)
    n_par = 3 + 3 * K
    rows, rhs = [], []
    offset_const = np.zeros(3)  # sum of g T^2/2 of previous segments
    prev = []  # (segment index, T) of previous segments
    for k, (frames, uv) in enumerate(zip(frames_per_seg, uv_per_seg)):
        for f, (u, v) in zip(frames, uv):
            tau = f / fps  # frames are relative to the segment start
            for coef in (M[0] - u * M[2], M[1] - v * M[2]):
                a = coef[:3]
                row = np.zeros(n_par)
                row[:3] = a
                for j, Tj in prev:
                    row[3 + 3 * j: 6 + 3 * j] = a * Tj
                row[3 + 3 * k: 6 + 3 * k] = a * tau
                const = a @ (offset_const + 0.5 * GRAVITY * tau * tau) + coef[3]
                rows.append(row)
                rhs.append(-const)
        prev.append((k, seg_T[k]))
        offset_const = offset_const + 0.5 * GRAVITY * seg_T[k] ** 2
    return np.array(rows), np.array(rhs)


def _chain_positions(theta, seg_T):
    """Position at the start of each segment and at the end of the last one."""
    c = theta[:3].copy()
    out = [c.copy()]
    for k, T in enumerate(seg_T):
        v = theta[3 + 3 * k: 6 + 3 * k]
        c = c + v * T + 0.5 * GRAVITY * T * T
        out.append(c.copy())
    return np.array(out)


def fit_chain_contacts(ball: pd.DataFrame, contact_frames, fps: float, M: np.ndarray,
                       min_points: int = 3, trim: int = 2, max_rms_px: float = 8.0) -> np.ndarray:
    """3D position of every contact (N, 3), from a joint fit of each ball chain. NaN where the
    contact is not inside a chain that could be fitted."""
    contact_frames = np.asarray(contact_frames, dtype=int)
    out = np.full((len(contact_frames), 3), np.nan)
    vis = ball["visible"].to_numpy().astype(bool)
    chain = ball["track"].to_numpy()
    xy = ball[["x", "y"]].to_numpy(dtype=np.float64)
    for cid in np.unique(chain[chain >= 0]):
        frames = np.where(chain == cid)[0]
        a0, b0 = int(frames.min()), int(frames.max())
        inner = [int(c) for c in contact_frames if a0 < c < b0]
        cuts = [a0] + inner + [b0]
        seg_frames, seg_uv, seg_T = [], [], []
        for a, b in zip(cuts[:-1], cuts[1:]):
            idx = np.arange(a + (trim if a != a0 else 0), b - (trim if b != b0 else 0) + 1)
            idx = idx[vis[idx] & (chain[idx] == cid)]
            seg_frames.append(idx - a)
            seg_uv.append(xy[idx])
            seg_T.append((b - a) / fps)
        if any(len(s) < min_points for s in seg_frames):
            # a segment without enough points leaves its velocity unknown: split the chain there
            if not _fit_subchains(cuts, seg_frames, seg_uv, seg_T, fps, M, contact_frames, out,
                                  min_points, max_rms_px):
                continue
            continue
        _solve_into(cuts, seg_frames, seg_uv, seg_T, fps, M, contact_frames, out, max_rms_px)
    return out


def _fit_subchains(cuts, seg_frames, seg_uv, seg_T, fps, M, contact_frames, out, min_points, max_rms_px):
    good = [len(s) >= min_points for s in seg_frames]
    k = 0
    any_fit = False
    while k < len(good):
        if not good[k]:
            k += 1
            continue
        j = k
        while j < len(good) and good[j]:
            j += 1
        _solve_into(cuts[k:j + 1], seg_frames[k:j], seg_uv[k:j], seg_T[k:j], fps, M,
                    contact_frames, out, max_rms_px, ends_are_contacts=True)
        any_fit = True
        k = j
    return any_fit


def _solve_into(cuts, seg_frames, seg_uv, seg_T, fps, M, contact_frames, out, max_rms_px,
                ends_are_contacts=False, max_shift: float = 2.5):
    """Linear initial fit with contacts at whole frames, then a robust nonlinear refinement in
    which each inner contact time may shift by up to `max_shift` frames: real contacts happen
    between frames, and the detected contact frame can be a frame or two off."""
    A, b = _chain_design(seg_frames, seg_uv, seg_T, fps, M)
    if A.shape[0] < A.shape[1] + 2:
        return
    s = np.linalg.norm(A, axis=1, keepdims=True)
    theta, *_ = np.linalg.lstsq(A / s, b / s[:, 0], rcond=None)
    K = len(seg_frames)
    n_inner = K - 1
    abs_frames = [np.asarray(f, dtype=np.float64) + cuts[k] for k, f in enumerate(seg_frames)]
    cuts_f = np.asarray(cuts, dtype=np.float64)

    def times(dl):
        ct = cuts_f.copy()
        ct[1:-1] += dl
        return ct

    def resid(x):
        th, dl = x[:3 + 3 * K], x[3 + 3 * K:]
        ct = times(dl)
        T = np.diff(ct) / fps
        starts = _chain_positions(th, T)
        res = []
        for k in range(K):
            tau = ((abs_frames[k] - ct[k]) / fps)[:, None]
            P = starts[k] + th[3 + 3 * k: 6 + 3 * k] * tau + 0.5 * GRAVITY * tau ** 2
            res.append((_project(M, P) - seg_uv[k]).ravel())
        return np.concatenate(res)

    x0 = np.r_[theta, np.zeros(n_inner)]
    lo = np.r_[np.full(len(theta), -np.inf), np.full(n_inner, -max_shift)]
    hi = np.r_[np.full(len(theta), np.inf), np.full(n_inner, max_shift)]
    sol = least_squares(resid, x0, bounds=(lo, hi), method="trf", loss="soft_l1", f_scale=3.0)
    if np.sqrt(np.median(sol.fun ** 2)) > max_rms_px:
        return
    th, dl = sol.x[:3 + 3 * K], sol.x[3 + 3 * K:]
    pos = _chain_positions(th, np.diff(times(dl)) / fps)
    lookup = {int(c): pos[i] for i, c in enumerate(cuts)}
    # the chain's own first/last frames are where tracking started/stopped, not contacts,
    # unless this is a sub-chain cut out of a longer one
    valid = set(cuts) if ends_are_contacts else set(cuts[1:-1])
    for i, c in enumerate(contact_frames):
        if int(c) in valid:
            out[i] = lookup[int(c)]
