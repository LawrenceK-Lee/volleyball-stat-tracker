import numpy as np
import pandas as pd

from vst.ball import BallTrackerConfig, track_ball
from vst.contacts import ambiguous, attribute, detect_contacts, parse_candidates, resolve_by_hands
from vst.court_mask import CourtMask
from tests.synth import FPS, ball_df, player_box, rally_3d


def test_contacts_found_and_set_apex_ignored(cam):
    pos, contact_frames = rally_3d()
    rng = np.random.default_rng(0)
    px = cam.project(pos) + rng.normal(0, 0.7, (len(pos), 2))
    found = detect_contacts(ball_df(px), FPS).frame.to_numpy()
    # reception, set, attack, floor bounce: every true contact found within 2 frames...
    for cf in contact_frames:
        assert np.min(np.abs(found - cf)) <= 2, (cf, found)
    # ...and nothing else (the slow apex of the high set is a parabola, not a contact)
    assert len(found) == len(contact_frames), (found, contact_frames)


def test_attribution(cam):
    pos, cfs = rally_3d()
    px = cam.project(pos)
    contacts = detect_contacts(ball_df(px), FPS)
    people = {1: (4.5, 15.3, 0.0), 2: (4.0, 10.3, 0.0), 3: (1.5, 9.9, 0.6), 4: (7.5, 12.0, 0.0)}
    rows = []
    for f in range(len(px)):
        for tid, (x, y, lift) in people.items():
            rows.append((f, tid, *player_box(cam, x, y, lift=lift)))
    players = pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2"])
    att = attribute(contacts, players)
    assert att.kind.tolist() == ["touch", "touch", "touch", "bounce"]
    assert att.player[0] == 1 and att.player[2] == 3 and att.player[3] == -1
    # The set: from the end line the ball is above both the setter's head and the far
    # receiver's head. The image alone cannot tell them apart...
    set_cands = parse_candidates(att.candidates[1])
    assert {t for t, _ in set_cands} >= {1, 2} and ambiguous(set_cands)
    # ...the hands can: the setter's wrists are at the ball, the receiver's are not.
    ball = (att.x[1], att.y[1])
    boxes = {t: player_box(cam, *people[t][:2]) for t in (1, 2)}
    wrists = {
        2: np.array([[ball[0] - 4, ball[1] + 6], [ball[0] + 5, ball[1] + 5]]),
        1: np.array([[boxes[1][0], boxes[1][1] + 40], [boxes[1][2], boxes[1][1] + 40]]),
    }
    h = {t: boxes[t][3] - boxes[t][1] for t in boxes}
    assert resolve_by_hands(ball, wrists, h) == 2


def test_tracker_ignores_other_courts_and_flags_second_ball(calib, cam):
    pos, _ = rally_3d()
    n = len(pos)
    rally_px = cam.project(pos)
    rng = np.random.default_rng(1)
    # neighbouring court ball (x = 15 m), moving
    other = cam.project(np.c_[np.full(n, 15.0), np.linspace(2, 16, n), 1 + np.sin(np.arange(n) / 5)])
    # stray ball rolling across our court for 30 frames
    stray = cam.project(np.c_[np.linspace(-1, 6, 30), np.full(30, 12.0), np.full(30, 0.11)])
    # a static ball-like blob at the side of our court
    static = cam.project([[-0.8, 5.0, 0.11]])[0]
    cands = {}
    for f in range(n):
        c = [rally_px[f], other[f], static]
        if 40 <= f < 70:
            c.append(stray[f - 40])
        if rng.random() < 0.1:  # missed detections
            c = c[1:]
        cands[f] = np.c_[np.array(c), np.ones(len(c))]
    ball = track_ball(cands, n, CourtMask(calib), BallTrackerConfig())
    vis = ball.visible.to_numpy()
    assert vis.mean() > 0.85
    err = np.linalg.norm(ball.loc[vis, ["x", "y"]].to_numpy() - rally_px[vis], axis=1)
    assert err.max() < 1e-6, "tracker switched to another ball"
    assert ball.second_ball[45:65].all()
    assert not ball.second_ball[:38].any() and not ball.second_ball[72:].any()
    # missed detections inside the track are interpolated
    assert (ball.visible | ball.interp)[5:n - 5].all()


def test_ballistic_3d_contacts_resolve_depth(calib, cam):
    """One camera + gravity gives the contact's 3D position: the set goes to the setter, not the
    far receiver drawn behind it, and the floor bounce next to a defender is a bounce."""
    from vst.ballistic import fit_chain_contacts, projection_matrix
    from vst.contacts import attribute_3d
    from tests.synth import RALLY_POINTS

    pos, cfs = rally_3d()
    rng = np.random.default_rng(3)
    px = cam.project(pos) + rng.normal(0, 1.0, (len(pos), 2))
    ball = ball_df(px)
    contacts = detect_contacts(ball, FPS)
    M = projection_matrix(calib)
    pts = fit_chain_contacts(ball, contacts.frame.to_numpy(), FPS, M)
    truth = np.array([p for p, _ in RALLY_POINTS[1:5]])
    assert np.isfinite(pts).all()
    assert np.linalg.norm(pts - truth, axis=1).max() < 0.5, np.round(pts - truth, 2)
    assert np.abs(pts[:, 2] - truth[:, 2]).max() < 0.2  # contact heights are tight

    # far receiver, setter, attacker, and a near defender 1.4 m from where the attack lands
    people = {1: (4.5, 15.3), 2: (4.0, 10.3), 3: (1.5, 9.9), 12: (7.0, 3.0)}
    rows = [(f, t, *player_box(cam, x, y), x, y) for f in range(len(px)) for t, (x, y) in people.items()]
    players = pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2", "court_x", "court_y"])
    att2d = attribute(contacts, players)
    assert att2d.kind.tolist()[-1] == "touch"  # 2D alone mistakes the bounce for a dig
    att = attribute_3d(att2d, pts, players)
    assert att.player.tolist() == [1, 2, 3, -1]
    assert att.kind.tolist() == ["touch", "touch", "touch", "bounce"]
