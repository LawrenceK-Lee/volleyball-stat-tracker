"""Player identity: tracker IDs -> roster names.

Tracker IDs break whenever players overlap or leave the frame, so one person usually owns many
track IDs. v1 keeps it simple: each track gets a side (near/far) from where it stands, and you
map track IDs to names in roster.json, helped by a thumbnail per track. Several IDs can map to
the same name, which merges them in the stats.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from vst import court


def track_summary(players: pd.DataFrame, touched: set[int] | None = None) -> pd.DataFrame:
    g = players.groupby("track_id")
    s = pd.DataFrame({
        "first_frame": g.frame.min(),
        "last_frame": g.frame.max(),
        "n_frames": g.size(),
        "median_court_x": g.court_x.median().round(2),
        "median_court_y": g.court_y.median().round(2),
    })
    s["side"] = [court.side_of(y) for y in s.median_court_y]
    s["touches"] = [int(t in (touched or set())) for t in s.index]
    return s.reset_index()


def save_thumbnails(video: str, players: pd.DataFrame, track_ids, out_dir: Path) -> None:
    """One crop per track (from the middle of its life) so tracks can be matched to names."""
    out_dir.mkdir(parents=True, exist_ok=True)
    want = {}
    for tid in track_ids:
        rows = players[players.track_id == tid]
        if len(rows):
            r = rows.iloc[len(rows) // 2]
            want.setdefault(int(r.frame), []).append(r)
    cap = cv2.VideoCapture(str(video))
    for f in sorted(want):
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if not ok:
            continue
        for r in want[f]:
            x1, y1, x2, y2 = (int(max(0, v)) for v in (r.x1, r.y1, r.x2, r.y2))
            crop = img[y1:y2, x1:x2]
            if crop.size:
                cv2.imwrite(str(out_dir / f"track_{int(r.track_id)}.jpg"), crop)
    cap.release()


def load_roster(path: Path) -> dict[int, str]:
    """roster.json: {"12": "Alex", "57": "Alex", "13": "Sam"}  (track id -> name)."""
    if not path.exists():
        return {}
    return {int(k): str(v) for k, v in json.loads(path.read_text()).items() if str(v).strip()}


def write_roster_template(path: Path, summary: pd.DataFrame) -> None:
    """Template with every touching track and an empty name, unless a roster already exists."""
    if path.exists():
        return
    touched = summary[summary.touches > 0].sort_values(["side", "first_frame"])
    path.write_text(json.dumps({str(int(t)): "" for t in touched.track_id}, indent=2))


def player_name(tid: int, side: str, roster: dict[int, str]) -> str:
    if tid is None or (isinstance(tid, float) and np.isnan(tid)) or int(tid) < 0:
        return f"unknown ({side})"
    return roster.get(int(tid), f"#{int(tid)} ({side})")
