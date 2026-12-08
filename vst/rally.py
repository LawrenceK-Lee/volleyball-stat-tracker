"""Rallies: segmentation, the touch-count grammar that labels contacts, and point outcomes."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from vst import court
from vst.contact_type import ATTACK, FREE_BALL

# event types
SERVE = "serve"
RECEPTION = "reception"
DIG = "dig"
FREE_BALL_PASS = "free_ball_pass"
SET = "set"
BLOCK = "block"
EXTRA = "extra_touch"  # 4th+ touch: usually an attribution error, flagged for review
DUMP = "dump"  # attack subtype on the second touch


@dataclass
class Touch:
    frame: int
    player: int  # track id, -1 = unknown
    side: str  # court.NEAR / court.FAR
    ctype: str = FREE_BALL  # contact_type label: attack / free_ball
    csub: str = ""  # hit / tip
    cconf: float = 0.0
    near_net: bool = False  # player within ~2 m of the net
    behind_end_line: bool = False  # player standing in a serving position


@dataclass
class Event:
    frame: int
    type: str
    side: str
    player: int = -1
    subtype: str = ""
    touch_index: int = 0  # 1..3 within the possession, 0 for serve/block
    synthetic: bool = False  # inferred, not seen (e.g. server out of frame)
    flag: str = ""  # reason to review


@dataclass
class Rally:
    id: int
    start: int
    end: int
    events: list = field(default_factory=list)
    serve_side: str | None = None
    server: int = -1
    winner: str | None = None
    reason: str = ""
    interrupted: bool = False  # a second ball was on court during the rally
    replayed: bool = False
    flags: list = field(default_factory=list)


@dataclass
class RallyConfig:
    max_gap_s: float = 1.5  # ball unseen longer than this ends the rally
    min_len_s: float = 1.5
    block_window_s: float = 0.5  # touch at the net within this time after an attack = block
    near_net_m: float = 2.0
    min_attack_conf_overpass: float = 0.7


# ---- segmentation ---------------------------------------------------------------------


def segment_rallies(ball: pd.DataFrame, touch_frames: np.ndarray, fps: float,
                    cfg: RallyConfig | None = None) -> list[tuple[int, int]]:
    """(start, end) frame ranges where the rally ball is in play.

    Rally start does not need the server to be visible: the ball simply appears (often entering
    from the near edge, the server being behind the camera) and is followed by touches.
    """
    cfg = cfg or RallyConfig()
    seen = (ball["visible"] | ball["interp"]).to_numpy()
    frames = np.where(seen)[0]
    if len(frames) == 0:
        return []
    gap = int(cfg.max_gap_s * fps)
    segs = []
    s = p = frames[0]
    for f in frames[1:]:
        if f - p > gap:
            segs.append((s, p))
            s = f
        p = f
    segs.append((s, p))
    out = []
    for a, b in segs:
        if (b - a) / fps < cfg.min_len_s:
            continue
        if not np.any((touch_frames >= a) & (touch_frames <= b)):
            continue
        out.append((int(a), int(b)))
    return out


# ---- grammar ----------------------------------------------------------------------------


def label_touches(touches: list[Touch], fps: float, server_hint: tuple[int, str | None] = (-1, None),
                  cfg: RallyConfig | None = None) -> tuple[list[Event], str]:
    """Label a rally's touches with the volleyball touch grammar.

    Returns (events, serve_side). server_hint = (track id, side) of a likely server found from
    player movement before the rally (useful when the serve itself is not seen).
    """
    cfg = cfg or RallyConfig()
    if not touches:
        return [], server_hint[1]
    events: list[Event] = []
    first = touches[0]
    hint_player, hint_side = server_hint
    if first.behind_end_line or (hint_side is not None and first.side == hint_side):
        serve_side = first.side
        events.append(Event(first.frame, SERVE, serve_side, first.player))
        rest = touches[1:]
    else:
        # Serve not seen (server out of frame, usually behind the camera): the first touch is
        # the reception, so the serve came from the other side.
        serve_side = court.other_side(first.side)
        player = hint_player if hint_side == serve_side else -1
        events.append(Event(max(first.frame - 1, 0), SERVE, serve_side, player, synthetic=True))
        rest = touches

    prev_side = serve_side
    last_type = SERVE
    last_frame = events[0].frame
    count = 0
    block_window = cfg.block_window_s * fps
    for i, t in enumerate(rest):
        nxt = rest[i + 1] if i + 1 < len(rest) else None
        crossing = t.side != prev_side
        last_of_possession = nxt is None or nxt.side != t.side
        goes_over = nxt is not None and nxt.side != t.side
        sub, flag = "", ""
        if crossing and last_type == ATTACK and t.near_net and t.frame - last_frame <= block_window:
            typ, count = BLOCK, 0  # a block does not count as one of the three touches
            idx = 0
        else:
            count = 1 if crossing else count + 1
            idx = count
            if count == 1:
                if crossing and last_type == SERVE:
                    typ = RECEPTION
                elif crossing and last_type == FREE_BALL:
                    typ = FREE_BALL_PASS
                else:
                    typ = DIG
                if goes_over and t.ctype == ATTACK and t.cconf >= cfg.min_attack_conf_overpass:
                    typ, sub = ATTACK, t.csub
            elif count == 2:
                typ = SET
                if last_of_possession and t.ctype == ATTACK:
                    typ, sub = ATTACK, DUMP
                elif goes_over:
                    typ = FREE_BALL  # set or pass that went straight over
            elif count == 3:
                if t.ctype == ATTACK:
                    typ, sub = ATTACK, t.csub
                else:
                    typ = FREE_BALL
            else:
                typ, flag = EXTRA, "more than 3 touches: check attribution"
        events.append(Event(t.frame, typ, t.side, t.player, sub, idx, flag=flag))
        prev_side, last_type, last_frame = t.side, typ, t.frame
    return events, serve_side


# ---- outcome ------------------------------------------------------------------------------


def outcome_from_landing(events: list[Event], landing: tuple[bool, tuple[float, float]] | None
                         ) -> tuple[str | None, str]:
    """Point winner from where the ball first hit the floor after the last touch.

    landing = (inside court lines, court xy) or None if no floor contact was seen.
    """
    if not events:
        return None, "no touches"
    last = events[-1]
    if landing is None:
        return None, "landing not seen"
    inside, (x, y) = landing
    if inside:
        landed_side = court.side_of(y)
        return court.other_side(landed_side), f"ball in ({landed_side} court)"
    return court.other_side(last.side), f"ball out after {last.type} by {last.side}"


# ---- server -------------------------------------------------------------------------------


def find_server(players: pd.DataFrame, rally_start: int, prev_end: int, fps: float,
                image_h: int, lookback_s: float = 8.0) -> tuple[int, str | None]:
    """Guess who is about to serve from player movement before the rally.

    - Far server: a player standing behind the far end line just before the start.
    - Near server: usually behind the camera. Take the player who walked out of the bottom
      of the frame (behind the near end line) after the previous rally and has not returned.
    """
    lo = max(prev_end, rally_start - int(lookback_s * fps))
    win = players[(players.frame >= lo) & (players.frame <= rally_start)]
    if len(win) == 0:
        return -1, None
    recent = win[win.frame >= rally_start - int(1.0 * fps)]
    far_srv = recent[recent.court_y > court.COURT_L + 0.3]
    if len(far_srv):
        tid = int(far_srv.groupby("track_id").size().idxmax())
        return tid, court.FAR
    near_srv = recent[recent.court_y < -0.3]
    if len(near_srv):
        tid = int(near_srv.groupby("track_id").size().idxmax())
        return tid, court.NEAR
    # walked out of the bottom edge and did not come back before the rally started
    last = win.sort_values("frame").groupby("track_id").tail(1)
    gone = last[(last.y2 > 0.97 * image_h) & (last.frame < rally_start - int(0.5 * fps))]
    gone = gone[gone.court_y < court.NET_Y]
    if len(gone):
        return int(gone.sort_values("frame").iloc[-1].track_id), court.NEAR
    return -1, None
