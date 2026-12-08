"""Ball tracking from per-frame detection candidates.

A detector (TrackNetV3 heatmap peaks, or any other) gives zero or more candidates per frame.
This module:
  1. drops candidates outside our court volume (other courts' balls),
  2. links candidates into tracks with gated, motion-predicted association,
  3. picks the *rally ball* by continuity and flags frames where a second ball is on our court,
  4. removes single-frame outliers and fills short gaps.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

Candidates = dict  # frame index -> np.ndarray (N, 3 or 4): x, y, score[, apparent diameter px]


@dataclass
class BallTrackerConfig:
    gate_px: float = 60.0  # association radius for a track seen in the previous frame
    gate_growth_px: float = 25.0  # extra radius per missed frame
    max_missing: int = 12  # frames a track may go unseen before it is closed
    min_track_len: int = 5  # shorter tracks are noise
    static_px: float = 12.0  # tracks that never move further than this are static objects
    second_ball_min_len: int = 10  # a concurrent track this long on court = interruption
    switch_speed_px: float = 100.0  # max ball speed (px/frame) when bridging to a new track
    outlier_px: float = 40.0
    max_interp_gap: int = 12


@dataclass
class _Track:
    id: int
    frames: list = field(default_factory=list)
    pts: list = field(default_factory=list)

    @property
    def last_frame(self) -> int:
        return self.frames[-1]

    def add(self, f: int, p) -> None:
        self.frames.append(f)
        self.pts.append((float(p[0]), float(p[1])))

    def predict(self, f: int) -> np.ndarray:
        n = len(self.pts)
        if n == 1:
            return np.array(self.pts[-1])
        k = min(n, 5)
        t = np.array(self.frames[-k:], dtype=np.float64)
        p = np.array(self.pts[-k:])
        deg = 2 if k >= 4 else 1
        tt = t - t[-1]
        out = []
        for d in range(2):
            c = np.polyfit(tt, p[:, d], deg)
            out.append(np.polyval(c, f - t[-1]))
        return np.array(out)

    def span(self) -> tuple[int, int]:
        return self.frames[0], self.frames[-1]

    def displacement(self) -> float:
        p = np.array(self.pts)
        return float(np.max(np.linalg.norm(p - p[0], axis=1)))


def _as_xy_score(c) -> np.ndarray:
    if c is None:
        return np.zeros((0, 3))
    c = np.asarray(c, dtype=np.float64)
    if c.size == 0:
        return np.zeros((0, 3))
    return c.reshape(-1, c.shape[-1])[:, :3]


def link_tracks(cands: Candidates, n_frames: int, cfg: BallTrackerConfig) -> list[_Track]:
    active: list[_Track] = []
    done: list[_Track] = []
    next_id = 0
    for f in range(n_frames):
        c = cands.get(f)
        c = _as_xy_score(c)
        # close stale tracks
        still = []
        for t in active:
            (done if f - t.last_frame > cfg.max_missing else still).append(t)
        active = still
        assigned = set()
        if len(active) and len(c):
            preds = np.array([t.predict(f) for t in active])
            gates = np.array([cfg.gate_px + cfg.gate_growth_px * (f - t.last_frame - 1) for t in active])
            dist = np.linalg.norm(preds[:, None, :] - c[None, :, :2], axis=2)
            big = 1e9
            cost = np.where(dist <= gates[:, None], dist, big)
            rows, cols = linear_sum_assignment(cost)
            for r, ci in zip(rows, cols):
                if cost[r, ci] < big:
                    active[r].add(f, c[ci])
                    assigned.add(ci)
        for ci in range(len(c)):
            if ci not in assigned:
                t = _Track(next_id)
                next_id += 1
                t.add(f, c[ci])
                active.append(t)
    done.extend(active)
    return [
        t for t in done
        if len(t.frames) >= cfg.min_track_len and t.displacement() > cfg.static_px
    ]


def _remove_outliers(t: _Track, cfg: BallTrackerConfig) -> _Track:
    if len(t.pts) < 3:
        return t
    p = np.array(t.pts)
    keep = np.ones(len(p), dtype=bool)
    for i in range(1, len(p) - 1):
        mid = (p[i - 1] + p[i + 1]) / 2
        if (np.linalg.norm(p[i] - mid) > cfg.outlier_px
                and np.linalg.norm(p[i + 1] - p[i - 1]) < cfg.outlier_px):
            keep[i] = False
    out = _Track(t.id)
    for f, q, k in zip(t.frames, t.pts, keep):
        if k:
            out.add(f, q)
    return out


def select_rally_ball(tracks: list[_Track], n_frames: int, cfg: BallTrackerConfig,
                      on_court_floor=None) -> pd.DataFrame:
    """Per-frame rally-ball position chosen by continuity, plus second-ball flags.

    Tracks linked by continuity form one *chain* (output column `track`): a track usually
    breaks exactly where the ball changes direction sharply (a contact), and the contact
    detector must see both sides of that break as one trajectory.
    """
    spans = {t.id: t.span() for t in tracks}
    by_id = {t.id: t for t in tracks}
    obs = {t.id: dict(zip(t.frames, t.pts)) for t in tracks}
    frames_of = {t.id: np.array(t.frames) for t in tracks}
    # A second ball only counts as an interruption if it is on *our* court: its floor
    # projection lands inside our court lines. A ball over the next court projects further
    # out, so it does not count even when it passes the image mask.
    on_floor = {t.id: (on_court_floor(np.array(t.pts)) if on_court_floor is not None
                       else np.ones(len(t.pts), dtype=bool)) for t in tracks}
    primary = np.full(n_frames, -1, dtype=int)
    chain = np.full(n_frames, -1, dtype=int)
    second = np.zeros(n_frames, dtype=bool)
    cur = -1
    chain_id = -1
    last_pt, last_seen = None, -10**9

    def point_near(tid: int, f: int) -> np.ndarray:
        t = by_id[tid]
        i = int(np.argmin(np.abs(np.array(t.frames) - f)))
        return np.array(t.pts[i])

    # sweep frames keeping the set of tracks whose span covers the frame
    starts = sorted(spans, key=lambda tid: spans[tid][0])
    si = 0
    covering: set = set()
    for f in range(n_frames):
        while si < len(starts) and spans[starts[si]][0] <= f:
            covering.add(starts[si])
            si += 1
        covering = {tid for tid in covering if spans[tid][1] >= f}
        if cur not in covering:
            cur = -1
            if covering:
                if last_pt is not None and f - last_seen <= 2 * cfg.max_missing:
                    # continue from where the rally ball was last seen; never jump to a ball
                    # that is somewhere else (e.g. on the next court) just because it is the
                    # only one visible right now
                    best = min(covering, key=lambda tid: np.linalg.norm(point_near(tid, f) - last_pt))
                    limit = 2 * cfg.gate_px + cfg.switch_speed_px * (f - last_seen)
                    if np.linalg.norm(point_near(best, f) - last_pt) <= limit:
                        cur = best  # same chain
                else:
                    cur = max(covering, key=lambda tid: len(by_id[tid].frames))
                    chain_id += 1  # a new, unrelated trajectory
        primary[f] = cur
        chain[f] = chain_id if cur >= 0 else -1
        if cur >= 0 and f in obs[cur]:
            last_pt, last_seen = np.array(obs[cur][f]), f
        if cur >= 0:
            for tid in covering:
                if (tid != cur and len(by_id[tid].frames) >= cfg.second_ball_min_len
                        and on_floor[tid][int(np.argmin(np.abs(frames_of[tid] - f)))]):
                    second[f] = True

    x = np.full(n_frames, np.nan)
    y = np.full(n_frames, np.nan)
    visible = np.zeros(n_frames, bool)
    for f in np.where(primary >= 0)[0]:
        p = obs[primary[f]].get(int(f))
        if p is not None:
            x[f], y[f] = p
            visible[f] = True
    interp = np.zeros(n_frames, bool)
    # fill short gaps within each chain (including across track breaks)
    for cid in np.unique(chain[chain >= 0]):
        seen = np.where(visible & (chain == cid))[0]
        for a, b in zip(seen[:-1], seen[1:]):
            gap = b - a
            if 1 < gap <= cfg.max_interp_gap:
                k = np.arange(1, gap)
                x[a + k] = x[a] + (x[b] - x[a]) * k / gap
                y[a + k] = y[a] + (y[b] - y[a]) * k / gap
                interp[a + k] = True
                chain[a + k] = cid
    return pd.DataFrame({"frame": np.arange(n_frames), "x": x, "y": y, "visible": visible,
                         "interp": interp, "track": chain, "second_ball": second})


def track_ball(cands: Candidates, n_frames: int, mask=None, cfg: BallTrackerConfig | None = None) -> pd.DataFrame:
    """Full ball pipeline: mask -> link -> clean -> select rally ball."""
    cfg = cfg or BallTrackerConfig()
    if mask is not None:
        filtered = {}
        for f, c in cands.items():
            c = np.asarray(c, dtype=np.float64)
            if c.size:
                c = c.reshape(-1, c.shape[-1])
                sizes = c[:, 3] if c.shape[1] > 3 else None
                c = c[mask.ball_in(c[:, :2], sizes)]
            filtered[f] = c
        cands = filtered
    tracks = [_remove_outliers(t, cfg) for t in link_tracks(cands, n_frames, cfg)]
    tracks = [t for t in tracks if len(t.frames) >= cfg.min_track_len]
    return select_rally_ball(tracks, n_frames, cfg, mask.on_court_floor if mask is not None else None)


def load_tracknet_csv(path) -> tuple[Candidates, int]:
    """Read TrackNetV3 predict.py output (columns Frame, Visibility, X, Y): one candidate per frame."""
    df = pd.read_csv(path)
    cands: Candidates = {}
    for r in df.itertuples(index=False):
        if int(r.Visibility) == 1:
            cands[int(r.Frame)] = np.array([[float(r.X), float(r.Y), 1.0]])
    n = int(df["Frame"].max()) + 1 if len(df) else 0
    return cands, n
