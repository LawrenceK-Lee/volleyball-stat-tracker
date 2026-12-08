import json

import pandas as pd

from vst.report import compute_stats, write_report

EV_COLS = ["rally", "frame", "time_s", "type", "subtype", "side", "player", "touch_index", "synthetic", "flag"]
R_COLS = ["rally", "start", "end", "start_s", "end_s", "serve_side", "server", "winner", "reason",
          "interrupted", "replayed", "flags", "n_touches"]


def make():
    ev = pd.DataFrame([
        # rally 1: near serve, far side-out kill by player 9
        (1, 0, 0, "serve", "", "near", 1, 0, False, ""),
        (1, 30, 1, "reception", "", "far", 7, 1, False, ""),
        (1, 55, 2, "set", "", "far", 8, 2, False, ""),
        (1, 80, 3, "attack", "hit", "far", 9, 3, False, ""),
        # rally 2: far serve ace (one shanked reception)
        (2, 300, 10, "serve", "", "far", 9, 0, False, ""),
        (2, 330, 11, "reception", "", "near", 2, 1, False, ""),
        # rally 3: replayed after stray ball, not counted
        (3, 600, 20, "serve", "", "far", 9, 0, False, ""),
        (3, 630, 21, "reception", "", "near", 2, 1, False, ""),
        # rally 4: near server out of frame (synthetic), far attack goes out
        (4, 900, 30, "serve", "", "near", -1, 0, True, ""),
        (4, 930, 31, "reception", "", "far", 7, 1, False, ""),
        (4, 955, 32, "set", "", "far", 8, 2, False, ""),
        (4, 980, 33, "attack", "tip", "far", 12, 3, False, ""),
    ], columns=EV_COLS)
    r = pd.DataFrame([
        (1, 0, 100, 0, 3.3, "near", 1, "far", "ball in", False, False, "", 3),
        (2, 300, 360, 10, 12, "far", 9, "far", "ball in", False, False, "", 1),
        (3, 600, 660, 20, 22, "far", 9, None, "", True, True, "second ball on court", 1),
        (4, 900, 1000, 30, 33, "near", -1, "near", "ball out", False, False, "", 3),
    ], columns=R_COLS)
    return ev, r


def test_stats():
    ev, r = make()
    s = compute_stats(ev, r, roster={9: "Sam", 12: "Sam"})
    assert s["teams"]["far"]["points"] == 2 and s["teams"]["near"]["points"] == 1
    assert s["teams"]["far"]["sideouts"] == 1 and s["teams"]["near"]["sideouts"] == 0
    assert s["rallies"]["replayed"] == 1 and s["rallies"]["counted"] == 3
    sam = next(p for p in s["players"] if p["name"] == "Sam")  # tracks 9 and 12 merged
    assert sam["attacks"] == 2 and sam["hits"] == 1 and sam["tips"] == 1
    assert sam["kills"] == 1 and sam["attack_errors"] == 1
    assert sam["serves"] == 2 and sam["aces"] == 1


def test_report_files(tmp_path):
    ev, r = make()
    write_report(tmp_path, ev, r, {}, "match")
    html = (tmp_path / "report.html").read_text(encoding="utf-8")
    assert "REPLAYED" in html and "serve?" in html
    assert json.loads((tmp_path / "stats.json").read_text())["rallies"]["total"] == 4
