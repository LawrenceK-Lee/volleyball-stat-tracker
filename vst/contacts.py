"""Contact detection on the rally-ball trajectory, and attribution to players.

A free-flying ball follows a parabola in time (projectively distorted, but locally quadratic in
image space). A contact breaks it: one quadratic fits the window around the contact badly, while
two quadratics split at the contact fit well. The top of a high set or lob is still one parabola,
so it does not trigger, which a plain direction-change detector would get wrong.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


@dataclass
class ContactConfig:
    half_window: int = 5  # frames each side of the candidate contact
    min_side_points: int = 4  # observed points needed on each side
    min_break_ratio: float = 6.0  # rss(single) / rss(split)
    min_rss_px2: float = 60.0  # single-fit residual must exceed this (noise floor)
    min_gap_s: float = 0.2  # two contacts are at least this far apart
    refine: int = 3  # frames either side to search for the exact break
    reach_up: float = 0.75  # reach above the head, in body heights (arm + jump)
    reach_side: float = 0.6  # extra reach sideways (each side), in body heights x 0.5
    max_reach: float = 1.0  # normalised distance cut-off for attribution


def _rss(t: np.ndarray, p: np.ndarray, deg: int = 2) -> float:
    if len(t) <= deg:
        return 0.0
    total = 0.0
    for d in range(2):
        c = np.polyfit(t, p[:, d], deg)
        total += float(np.sum((np.polyval(c, t) - p[:, d]) ** 2))
    return total


def _split_rss(xy: np.ndarray, ok: np.ndarray, track: np.ndarray, f: int, k: int, min_side: int):
    """(single cubic rss, two-quadratic split rss) for a window centred on f, or None."""
    n = len(xy)
    if f - k < 0 or f + k >= n or not ok[f]:
        return None
    idx = np.arange(f - k, f + k + 1)
    idx = idx[ok[idx] & (track[idx] == track[f])]
    left = idx[idx <= f]
    right = idx[idx >= f]
    if len(left) < min_side or len(right) < min_side:
        return None
    t = idx.astype(np.float64) - f
    # A cubic absorbs the smooth perspective distortion of a flight toward or away from the
    # camera, but cannot bend around the velocity kink of a contact.
    single = _rss(t, xy[idx], deg=3)
    split = _rss(left - float(f), xy[left]) + _rss(right - float(f), xy[right])
    return single, split


def break_scores(ball: pd.DataFrame, cfg: ContactConfig) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame (break ratio, single-fit rss). NaN where there is not enough data."""
    n = len(ball)
    xy = ball[["x", "y"]].to_numpy(dtype=np.float64)
    ok = (ball["visible"].to_numpy() | ball["interp"].to_numpy()).astype(bool)
    track = ball["track"].to_numpy()
    ratio = np.full(n, np.nan)
    rss1 = np.full(n, np.nan)
    for f in np.where(ok)[0]:
        r = _split_rss(xy, ok, track, int(f), cfg.half_window, cfg.min_side_points)
        if r is None:
            continue
        rss1[f] = r[0]
        ratio[f] = r[0] / (r[1] + 1.0)
    return ratio, rss1


def detect_contacts(ball: pd.DataFrame, fps: float, cfg: ContactConfig | None = None) -> pd.DataFrame:
    """Frames where the ball trajectory breaks. Columns: frame, x, y, score."""
    cfg = cfg or ContactConfig()
    ratio, rss1 = break_scores(ball, cfg)
    score = np.where((rss1 > cfg.min_rss_px2) & np.isfinite(ratio), ratio, 0.0)
    peaks, _ = find_peaks(score, height=cfg.min_break_ratio, distance=max(1, int(cfg.min_gap_s * fps)))
    # refine: the true break is where two parabolas meeting at that frame fit best
    xy = ball[["x", "y"]].to_numpy(dtype=np.float64)
    ok = (ball["visible"].to_numpy() | ball["interp"].to_numpy()).astype(bool)
    track = ball["track"].to_numpy()
    refined = []
    for p in peaks:
        best, best_rss = int(p), np.inf
        for f in range(int(p) - cfg.refine, int(p) + cfg.refine + 1):
            r = _split_rss(xy, ok, track, f, cfg.half_window, cfg.min_side_points)
            if r is not None and r[1] < best_rss:
                best, best_rss = f, r[1]
        refined.append(best)
    refined = np.array(sorted(set(refined)), dtype=int)
    return pd.DataFrame({
        "frame": refined,
        "x": xy[refined, 0] if len(refined) else [],
        "y": xy[refined, 1] if len(refined) else [],
        "score": score[refined] if len(refined) else [],
    })


def attribute(contacts: pd.DataFrame, players: pd.DataFrame, cfg: ContactConfig | None = None,
              search: int = 2) -> pd.DataFrame:
    """Assign each contact to the nearest player within reach.

    players: rows with frame, track_id, x1, y1, x2, y2 (pixels). Looks at frames within +-search
    of the contact. Adds columns:
      player     track id of the closest player within reach, or -1
      reach      its normalised distance (0 = ball inside the reach region)
      kind       "touch" if a player was within reach, else "bounce" (floor/net/wall/unknown)
      candidates "tid:dist;..." for every player within reach. From an end-line camera the ball
                 can sit above several players' heads at once (a near player and a far one);
                 `resolve_by_hands` breaks such ties with pose.
    """
    cfg = cfg or ContactConfig()
    out_player, out_reach, out_cands = [], [], []
    by_frame = {f: g for f, g in players.groupby("frame")} if len(players) else {}
    for c in contacts.itertuples(index=False):
        dists: dict[int, float] = {}
        for f in range(int(c.frame) - search, int(c.frame) + search + 1):
            g = by_frame.get(f)
            if g is None:
                continue
            for p in g.itertuples(index=False):
                d = reach_distance((c.x, c.y), (p.x1, p.y1, p.x2, p.y2), cfg)
                tid = int(p.track_id)
                dists[tid] = min(d, dists.get(tid, np.inf))
        within = sorted(((d, t) for t, d in dists.items() if d <= cfg.max_reach))
        if within:
            out_player.append(within[0][1])
            out_reach.append(within[0][0])
        else:
            out_player.append(-1)
            out_reach.append(min(dists.values()) if dists else np.inf)
        out_cands.append(";".join(f"{t}:{d:.2f}" for d, t in within))
    res = contacts.copy()
    res["player"] = out_player
    res["reach"] = out_reach
    res["kind"] = np.where(res["player"] >= 0, "touch", "bounce")
    res["candidates"] = out_cands
    return res


def attribute_3d(contacts: pd.DataFrame, pts3d: np.ndarray, players: pd.DataFrame,
                 floor_z: float = 0.3, reach_m: float = 1.6, search: int = 2) -> pd.DataFrame:
    """Re-attribute contacts whose 3D position is known (see vst.ballistic).

    z below `floor_z` is the floor: a bounce, whoever is standing nearby. Otherwise the toucher
    is the player whose feet (court x, y) are horizontally nearest the ball, within `reach_m`.
    This removes the end-line camera's depth ambiguity. Contacts without a 3D position keep
    their 2D attribution.
    """
    out = contacts.copy()
    out["bx"], out["by"], out["bz"] = pts3d[:, 0], pts3d[:, 1], pts3d[:, 2]
    out["attributed_3d"] = False
    by_frame = {f: g for f, g in players.groupby("frame")} if len(players) else {}
    for i, c in enumerate(out.itertuples(index=False)):
        X, Y, Z = pts3d[i]
        if not np.isfinite(Z):
            continue
        idx = out.index[i]
        out.at[idx, "attributed_3d"] = True
        if Z < floor_z:
            out.at[idx, "player"], out.at[idx, "kind"] = -1, "bounce"
            continue
        best, best_d = -1, np.inf
        for f in range(int(c.frame) - search, int(c.frame) + search + 1):
            g = by_frame.get(f)
            if g is None:
                continue
            d = np.hypot(g.court_x.to_numpy() - X, g.court_y.to_numpy() - Y)
            j = int(np.argmin(d))
            if d[j] < best_d:
                best, best_d = int(g.track_id.iloc[j]), float(d[j])
        if best_d <= reach_m:
            out.at[idx, "player"], out.at[idx, "kind"] = best, "touch"
            out.at[idx, "reach"] = best_d / reach_m
        else:
            out.at[idx, "player"], out.at[idx, "kind"] = -1, "other"  # net, antenna, wall...
    return out


def parse_candidates(s) -> list[tuple[int, float]]:
    if not isinstance(s, str) or not s:
        return []
    return [(int(t), float(d)) for t, d in (x.split(":") for x in s.split(";"))]


def ambiguous(cands: list[tuple[int, float]], margin: float = 0.15) -> bool:
    """More than one player is (nearly) as close to the ball as the best one."""
    return len(cands) > 1 and cands[1][1] - cands[0][1] <= margin


def resolve_by_hands(ball_xy, wrists: dict[int, np.ndarray | None], box_h: dict[int, float]) -> int | None:
    """Among tied candidates, the player whose nearest wrist is closest to the ball
    (normalised by their own box height). wrists[tid] = (k, 2) pixel positions, or None."""
    best, best_d = None, np.inf
    for tid, w in wrists.items():
        if w is None or len(w) == 0:
            continue
        d = float(np.min(np.linalg.norm(np.asarray(w)[:, :2] - np.asarray(ball_xy), axis=1))) / max(box_h[tid], 1.0)
        if d < best_d:
            best, best_d = tid, d
    return best


def reach_distance(ball_xy, box, cfg: ContactConfig) -> float:
    """Normalised distance from the ball to a player's reachable region (0 = inside).

    The region is the bounding box widened sideways and extended above the head, since a
    player hits above their own box when they jump and reach.
    """
    bx, by = ball_xy
    x1, y1, x2, y2 = box
    h = max(y2 - y1, 1.0)
    rx1, rx2 = x1 - cfg.reach_side * h * 0.5, x2 + cfg.reach_side * h * 0.5
    ry1, ry2 = y1 - cfg.reach_up * h, y2
    dx = max(rx1 - bx, 0.0, bx - rx2)
    dy = max(ry1 - by, 0.0, by - ry2)
    return float(np.hypot(dx, dy) / h)
