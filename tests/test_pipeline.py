"""Model-free end-to-end: synthetic rally -> ball track -> contacts -> rally -> report."""

import numpy as np
import pandas as pd

from vst import court
from vst.ball import track_ball
from vst.contact_type import ATTACK, FREE_BALL
from vst.court_mask import CourtMask
from vst.pipeline import (add_touch_positions, build_rallies, load_candidates, locate_contacts,
                          save_candidates)
from vst.rally import RallyConfig
from vst.report import write_report
from tests.conftest import H
from tests.synth import FPS, player_box, rally_3d

LEAD = 60  # frames of nothing before the rally


def scenario(cam, calib):
    pos, cfs = rally_3d()
    px = cam.project(pos)
    n = LEAD + len(px) + 90
    cands = {LEAD + i: np.array([[x, y, 1.0, np.nan]]) for i, (x, y) in enumerate(px)}
    # far receiver, far setter, far attacker (jumping at the attack), two near defenders.
    # The near server is behind the camera, out of frame: the serve is never seen.
    people = {1: (4.5, 15.3), 2: (4.0, 10.3), 3: (1.5, 9.9), 11: (2.0, 3.0), 12: (7.0, 3.0)}
    rows = []
    for f in range(n):
        for tid, (x, y) in people.items():
            lift = 0.6 if tid == 3 and abs(f - (LEAD + cfs[2])) < 6 else 0.0
            x1, y1, x2, y2 = player_box(cam, x, y, lift=lift)
            rows.append((f, tid, x1, y1, x2, y2, 0.9, x, y))
    players = pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2", "conf",
                                          "court_x", "court_y"])
    return cands, n, players, [LEAD + c for c in cfs]


def test_end_to_end(cam, calib, tmp_path):
    mask = CourtMask(calib)
    cands, n, players, cfs = scenario(cam, calib)
    save_candidates(tmp_path / "c.csv", cands)
    cands = load_candidates(tmp_path / "c.csv")
    ball = track_ball(cands, n, mask)
    # The set is ambiguous in 2D (ball drawn above both setter and far receiver) and the
    # attack's floor bounce lands next to a near defender. The 3D ball flights settle both.
    contacts = locate_contacts(ball, players, FPS, calib, log=None)
    assert contacts.attributed_3d.all()
    contacts = add_touch_positions(contacts, players, RallyConfig())
    contacts["ctype"], contacts["csub"], contacts["cconf"] = FREE_BALL, "", 0.8
    i_att = int(np.argmin(np.abs(contacts.frame - cfs[2])))
    contacts.loc[i_att, ["ctype", "csub"]] = [ATTACK, "hit"]

    events, rallies = build_rallies(ball, contacts, players, FPS, mask, H)
    assert len(rallies) == 1
    r = rallies.iloc[0]
    assert r.serve_side == court.NEAR
    assert events.type.tolist() == ["serve", "reception", "set", "attack"]
    assert events.synthetic.tolist() == [True, False, False, False]  # serve not seen
    assert events.player.tolist()[1:] == [1, 2, 3]
    assert r.winner == court.FAR and "ball in" in r.reason  # attack landed in the near court
    assert not r.interrupted

    stats = write_report(tmp_path, events, rallies, {3: "Alex"}, "synthetic")
    assert stats["teams"]["far"]["points"] == 1
    alex = next(p for p in stats["players"] if p["name"] == "Alex")
    assert alex["kills"] == 1 and alex["hits"] == 1
    assert (tmp_path / "report.html").exists()
