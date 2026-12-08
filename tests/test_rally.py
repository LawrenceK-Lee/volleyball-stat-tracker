import numpy as np
import pandas as pd

from vst.contact_type import ATTACK, FREE_BALL
from vst.court import FAR, NEAR
from vst.rally import (BLOCK, DIG, DUMP, EXTRA, FREE_BALL_PASS, RECEPTION, SERVE, SET, Touch,
                       find_server, label_touches, outcome_from_landing, segment_rallies)
from tests.synth import ball_df

FPS = 30.0


def T(frame, player, side, ctype=FREE_BALL, csub="", conf=0.8, net=False, behind=False):
    return Touch(frame, player, side, ctype, csub, conf, net, behind)


def types(events):
    return [(e.type, e.subtype) if e.subtype else e.type for e in events]


def test_classic_rally_with_block():
    touches = [
        T(0, 1, NEAR, behind=True),                  # serve
        T(30, 7, FAR),                               # reception
        T(55, 8, FAR),                               # set
        T(80, 9, FAR, ATTACK, "hit", net=True),      # attack
        T(84, 2, NEAR, net=True),                    # block (4 frames later, at the net)
        T(110, 3, NEAR),                             # dig (block does not count as a touch)
        T(135, 4, NEAR),                             # set
        T(160, 5, NEAR, ATTACK, "tip", net=True),    # tip over the block = attack
    ]
    ev, serve_side = label_touches(touches, FPS)
    assert serve_side == NEAR
    assert types(ev) == [SERVE, RECEPTION, SET, (ATTACK, "hit"), BLOCK, DIG, SET, (ATTACK, "tip")]
    assert [e.touch_index for e in ev] == [0, 1, 2, 3, 0, 1, 2, 3]


def test_server_out_of_frame_gives_synthetic_serve():
    touches = [T(30, 7, FAR), T(55, 8, FAR), T(80, 9, FAR, ATTACK, "hit")]
    ev, serve_side = label_touches(touches, FPS, server_hint=(42, NEAR))
    assert serve_side == NEAR
    assert ev[0].type == SERVE and ev[0].synthetic and ev[0].player == 42
    assert types(ev)[1:] == [RECEPTION, SET, (ATTACK, "hit")]


def test_far_server_seen_via_hint():
    touches = [T(0, 7, FAR), T(30, 1, NEAR)]
    ev, serve_side = label_touches(touches, FPS, server_hint=(7, FAR))
    assert serve_side == FAR and not ev[0].synthetic
    assert types(ev) == [SERVE, RECEPTION]


def test_free_ball_and_free_ball_pass():
    touches = [
        T(0, 1, NEAR, behind=True),
        T(30, 7, FAR), T(55, 8, FAR),
        T(80, 9, FAR, FREE_BALL),        # third touch, no attack: free ball
        T(110, 3, NEAR),                 # first touch receiving a free ball
        T(135, 4, NEAR, ATTACK, "", conf=0.9),  # second touch attack that goes over: setter dump
        T(160, 7, FAR),
    ]
    ev, _ = label_touches(touches, FPS)
    assert types(ev) == [SERVE, RECEPTION, SET, FREE_BALL, FREE_BALL_PASS, (ATTACK, DUMP), DIG]


def test_second_touch_over_without_attack_is_free_ball():
    touches = [T(0, 1, NEAR, behind=True), T(30, 7, FAR), T(55, 8, FAR), T(85, 2, NEAR)]
    ev, _ = label_touches(touches, FPS)
    assert types(ev) == [SERVE, RECEPTION, FREE_BALL, FREE_BALL_PASS]


def test_fourth_touch_flagged():
    touches = [T(0, 1, NEAR, behind=True), T(30, 7, FAR), T(50, 8, FAR), T(70, 9, FAR), T(90, 10, FAR)]
    ev, _ = label_touches(touches, FPS)
    assert ev[-1].type == EXTRA and ev[-1].flag


def test_late_touch_at_net_is_not_block():
    # far attack, near player at the net touches 1 s later: a dig, not a block
    touches = [T(0, 1, NEAR, behind=True), T(30, 7, FAR), T(55, 8, FAR),
               T(80, 9, FAR, ATTACK, "hit"), T(110, 2, NEAR, net=True)]
    ev, _ = label_touches(touches, FPS)
    assert ev[-1].type == DIG


def test_outcomes():
    ev, _ = label_touches([T(0, 1, NEAR, behind=True), T(30, 7, FAR), T(55, 8, FAR),
                           T(80, 9, FAR, ATTACK, "hit")], FPS)
    assert outcome_from_landing(ev, (True, (3.0, 4.0)))[0] == FAR     # lands in near court
    assert outcome_from_landing(ev, (False, (3.0, -1.0)))[0] == NEAR  # attack out
    assert outcome_from_landing(ev, None)[0] is None


def test_segmentation():
    px = np.c_[np.linspace(0, 100, 200), np.linspace(0, 100, 200)]
    b = ball_df(px, n_frames=600)
    b2 = ball_df(px[:100], n_frames=600, start=300)   # second rally
    for col in ("x", "y", "visible"):
        b.loc[300:399, col] = b2.loc[300:399, col]
    segs = segment_rallies(b, np.array([50, 350]), FPS)
    assert segs == [(0, 199), (300, 399)]
    # no touches in the second segment -> not a rally (e.g. warm-up ball, ball being returned)
    assert segment_rallies(b, np.array([50]), FPS) == [(0, 199)]


def test_find_server_walked_out_of_frame():
    rows = []
    # track 5 walks to the bottom edge and leaves the frame before the rally starts
    for f in range(0, 60):
        rows.append((f, 5, 900, 700 + 6 * f, 1000, 760 + 6 * f, 4.5, 2.0 - f * 0.03))
    for f in range(0, 200):
        rows.append((f, 6, 300, 300, 340, 400, 3.0, 13.0))
    players = pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2", "court_x", "court_y"])
    assert find_server(players, rally_start=150, prev_end=0, fps=FPS, image_h=1080) == (5, NEAR)
