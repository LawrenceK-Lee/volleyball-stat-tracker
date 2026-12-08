"""End-to-end processing of one video. Each stage caches its output in the output folder."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from vst import court
from vst.ball import BallTrackerConfig, track_ball
from vst.calibrate import CameraCalib
from vst.contact_type import (KP_CONF, L_WR, R_WR, ContactFeatures, ContactTypeModel, arm_features,
                              classify_rules, features_dict, jump_height, out_speed)
from vst.ballistic import fit_chain_contacts, projection_matrix
from vst.contacts import (ambiguous, attribute, attribute_3d, detect_contacts, parse_candidates,
                          resolve_by_hands)
from vst.court_mask import CourtMask
from vst.identity import load_roster, save_thumbnails, track_summary, write_roster_template
from vst.rally import (RallyConfig, Rally, Touch, find_server, label_touches, outcome_from_landing,
                       segment_rallies)
from vst.report import write_annotated_video, write_report


# ---- candidate io -----------------------------------------------------------------------------


def save_candidates(path: Path, cands: dict) -> None:
    rows = []
    for f, c in cands.items():
        c = np.asarray(c, dtype=np.float64)
        if c.size == 0:
            continue
        c = c.reshape(-1, c.shape[-1])
        size = c[:, 3] if c.shape[1] > 3 else np.full(len(c), np.nan)
        rows += [(f, x, y, s, d) for (x, y, s), d in zip(c[:, :3], size)]
    pd.DataFrame(rows, columns=["frame", "x", "y", "score", "size"]).to_csv(path, index=False)


def load_candidates(path: Path) -> dict:
    df = pd.read_csv(path)
    return {int(f): g[["x", "y", "score", "size"]].to_numpy() for f, g in df.groupby("frame")}


class FrameReader:
    """Mostly-sequential frame access (grabbing forward is much faster than seeking)."""

    def __init__(self, video: str):
        self.cap = cv2.VideoCapture(str(video))
        self.pos = 0
        self.cache: dict[int, np.ndarray] = {}

    def get(self, f: int) -> np.ndarray | None:
        if f in self.cache:
            return self.cache[f]
        if f < self.pos or f - self.pos > 300:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            self.pos = f
        while self.pos < f:
            self.cap.grab()
            self.pos += 1
        ok, img = self.cap.read()
        self.pos += 1
        if not ok:
            return None
        if len(self.cache) > 64:
            self.cache.clear()
        self.cache[f] = img
        return img

    def close(self):
        self.cap.release()


# ---- touches ---------------------------------------------------------------------------------


def player_at(players: pd.DataFrame, tid: int, frame: int, search: int = 3):
    rows = players[(players.track_id == tid) & (players.frame.between(frame - search, frame + search))]
    if len(rows) == 0:
        return None
    return rows.iloc[int(np.argmin(np.abs(rows.frame.to_numpy() - frame)))]


def add_touch_positions(contacts: pd.DataFrame, players: pd.DataFrame, cfg: RallyConfig) -> pd.DataFrame:
    sides, near_net, behind, box_h = [], [], [], []
    for c in contacts.itertuples(index=False):
        p = player_at(players, c.player, c.frame) if c.player >= 0 else None
        if p is None:
            sides.append(None); near_net.append(False); behind.append(False); box_h.append(np.nan)
            continue
        sides.append(court.side_of(p.court_y))
        near_net.append(abs(p.court_y - court.NET_Y) <= cfg.near_net_m)
        behind.append(p.court_y < -0.2 or p.court_y > court.COURT_L + 0.2)
        box_h.append(float(p.y2 - p.y1))
    out = contacts.copy()
    out["side"], out["near_net"], out["behind_end_line"], out["box_h"] = sides, near_net, behind, box_h
    return out


def locate_contacts(ball: pd.DataFrame, players: pd.DataFrame, fps: float, calib: CameraCalib,
                    log=print) -> pd.DataFrame:
    """Trajectory breaks -> 2D attribution -> 3D position and 3D attribution (if the camera pose
    is calibrated, i.e. the net tops were clicked)."""
    contacts = attribute(detect_contacts(ball, fps), players)
    contacts["attributed_3d"] = False
    if calib.has_pose and len(contacts):
        pts = fit_chain_contacts(ball, contacts.frame.to_numpy(), fps, projection_matrix(calib))
        contacts = attribute_3d(contacts, pts, players)
        if log:
            log(f"contacts: {int(np.isfinite(pts[:, 2]).sum())}/{len(contacts)} located in 3D from ball flight")
    else:
        for c in ("bx", "by", "bz"):
            contacts[c] = np.nan
        if log:
            log("contacts: no camera pose (net tops not clicked), 2D attribution only")
    return contacts


def resolve_ambiguous(video: str, contacts: pd.DataFrame, players: pd.DataFrame, pose,
                      margin: float = 0.15, log=print) -> pd.DataFrame:
    """Where several players are equally within reach of the ball (common from an end-line
    camera: the ball sits above a near and a far player at once), pick the one whose wrists
    are at the ball."""
    out = contacts.copy()
    out["hands_resolved"] = False
    reader = FrameReader(video)
    changed = checked = 0
    for idx, c in out.iterrows():
        cands = parse_candidates(c.candidates)
        if c.attributed_3d or not ambiguous(cands, margin):
            continue
        img = reader.get(int(c.frame))
        if img is None:
            continue
        checked += 1
        tied = [t for t, d in cands if d - cands[0][1] <= margin]
        wrists, heights = {}, {}
        for t in tied:
            p = player_at(players, t, int(c.frame))
            if p is None:
                continue
            k = pose.estimate(img, (p.x1, p.y1, p.x2, p.y2))
            heights[t] = float(p.y2 - p.y1)
            if k is not None:
                w = k[[L_WR, R_WR]]
                wrists[t] = w[w[:, 2] > KP_CONF][:, :2]
        choice = resolve_by_hands((c.x, c.y), wrists, heights)
        if choice is not None:
            out.at[idx, "hands_resolved"] = True
            if choice != c.player:
                out.at[idx, "player"] = choice
                changed += 1
    reader.close()
    log(f"contacts: {checked} ambiguous attributions checked with pose, {changed} reassigned")
    return out


def landing_after(contacts: pd.DataFrame, frame: int, until: int, mask: CourtMask):
    """First floor bounce after `frame` (before `until`): (inside, court xy) or None."""
    b = contacts[(contacts.kind == "bounce") & (contacts.frame > frame) & (contacts.frame <= until)]
    if len(b) == 0:
        return None
    r = b.iloc[0]
    if "bx" in b.columns and np.isfinite(r.bx):
        return court.in_court(r.bx, r.by), (float(r.bx), float(r.by))
    return mask.ball_on_court_floor((r.x, r.y))


def contact_features(video: str, touches: pd.DataFrame, players: pd.DataFrame, ball: pd.DataFrame,
                     contacts: pd.DataFrame, mask: CourtMask, fps: float, pose=None, log=print) -> pd.DataFrame:
    """Pose + ball features and the attack / free-ball call for every touch."""
    reader = FrameReader(video) if pose is not None else None
    rows = []
    touch_frames = touches.frame.to_numpy()
    for i, t in enumerate(touches.itertuples(index=False)):
        prow = players[players.track_id == t.player]
        box_h = t.box_h if not np.isnan(t.box_h) else float((prow.y2 - prow.y1).median())
        feet_y = dict(zip(prow.frame.to_numpy(), prow.y2.to_numpy()))
        feat = ContactFeatures()
        feat.jump = jump_height(feet_y, box_h, int(t.frame), fps)
        if pose is not None:
            kps = []
            for f in range(int(t.frame) - 2, int(t.frame) + 2):
                p = player_at(players, t.player, f, search=0)
                img = reader.get(f) if p is not None else None
                if img is not None:
                    k = pose.estimate(img, (p.x1, p.y1, p.x2, p.y2))
                    if k is not None:
                        kps.append(k)
            feat.one_hand_overhead, feat.two_hand_overhead, feat.platform = arm_features(kps, box_h)
        feat.out_speed = out_speed(ball, int(t.frame), box_h, fps)
        feat.contact_z = float(t.bz) if "bz" in touches.columns else np.nan
        nxt = touch_frames[i + 1] if i + 1 < len(touch_frames) else int(t.frame) + int(3 * fps)
        land = landing_after(contacts, int(t.frame), int(nxt), mask)
        if land is not None:
            feat.landing_from_net = abs(land[1][1] - court.NET_Y)
        rows.append(feat)
        if log and (i + 1) % 50 == 0:
            log(f"  contact features {i + 1}/{len(touches)}")
    if reader:
        reader.close()
    return rows


# ---- rallies -------------------------------------------------------------------------------


def build_rallies(ball: pd.DataFrame, contacts: pd.DataFrame, players: pd.DataFrame, fps: float,
                  mask: CourtMask, image_h: int, cfg: RallyConfig | None = None
                  ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """contacts must already carry side/near_net/behind_end_line and ctype/csub/cconf for touches."""
    cfg = cfg or RallyConfig()
    touches = contacts[(contacts.kind == "touch") & contacts.side.notna()]
    segs = segment_rallies(ball, touches.frame.to_numpy(), fps, cfg)
    ev_rows, r_rows = [], []
    second = ball["second_ball"].to_numpy()
    prev_end = 0
    for rid, (a, b) in enumerate(segs, start=1):
        tt = touches[touches.frame.between(a, b)]
        tlist = [Touch(int(t.frame), int(t.player), t.side, t.ctype, t.csub if isinstance(t.csub, str) else "",
                       float(t.cconf), bool(t.near_net), bool(t.behind_end_line))
                 for t in tt.itertuples(index=False)]
        hint = find_server(players, a, prev_end, fps, image_h)
        events, serve_side = label_touches(tlist, fps, hint, cfg)
        rally = Rally(rid, a, b, events, serve_side, events[0].player if events else -1)
        rally.interrupted = bool(second[a:b + 1].any())
        last_touch = tlist[-1].frame if tlist else a
        landing = landing_after(contacts, last_touch, b + int(cfg.max_gap_s * fps), mask)
        rally.winner, rally.reason = outcome_from_landing(events, landing)
        if rally.interrupted:
            rally.flags.append("second ball on court: check for replay")
        if rally.winner is None:
            rally.flags.append("winner unknown")
        if events and events[0].synthetic:
            rally.reason = (rally.reason + "; serve not seen").strip("; ")
        for e in events:
            ev_rows.append({"rally": rid, "frame": e.frame, "time_s": round(e.frame / fps, 2), "type": e.type,
                            "subtype": e.subtype, "side": e.side, "player": e.player,
                            "touch_index": e.touch_index, "synthetic": e.synthetic, "flag": e.flag})
        r_rows.append({"rally": rid, "start": a, "end": b, "start_s": round(a / fps, 2),
                       "end_s": round(b / fps, 2), "serve_side": serve_side, "server": rally.server,
                       "winner": rally.winner, "reason": rally.reason, "interrupted": rally.interrupted,
                       "replayed": False, "flags": ";".join(rally.flags),
                       "n_touches": sum(e.type != "serve" for e in events)})
        prev_end = b
    ev_cols = ["rally", "frame", "time_s", "type", "subtype", "side", "player", "touch_index", "synthetic", "flag"]
    r_cols = ["rally", "start", "end", "start_s", "end_s", "serve_side", "server", "winner", "reason",
              "interrupted", "replayed", "flags", "n_touches"]
    return pd.DataFrame(ev_rows, columns=ev_cols), pd.DataFrame(r_rows, columns=r_cols)


# ---- main --------------------------------------------------------------------------------


def process(video: str, calib_path: str, out_dir: str, tracknet_ckpt: str | None = None,
            yolo_model: str = "yolo11m.pt", pose_model: str | None = "yolo11m-pose.pt",
            contact_model: str | None = None, make_video: bool = True, force: bool = False,
            log=print) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    calib = CameraCalib.load(calib_path)
    mask = CourtMask(calib)
    meta_p = out / "meta.json"

    # 1. players (+ fallback ball candidates from the same YOLO pass)
    players_p, yolo_ball_p = out / "players.csv", out / "ball_candidates_yolo.csv"
    if force or not (players_p.exists() and yolo_ball_p.exists() and meta_p.exists()):
        from vst.players import detect_and_track

        log("players: YOLO11 + ByteTrack ...")
        players, ycands, n_frames, fps = detect_and_track(
            video, mask, yolo_model, progress=lambda f: log(f"  frame {f}"))
        players.to_csv(players_p, index=False)
        save_candidates(yolo_ball_p, ycands)
        meta_p.write_text(json.dumps({"video": str(video), "n_frames": n_frames, "fps": fps,
                                      "image_size": list(calib.image_size)}))
    players = pd.read_csv(players_p)
    meta = json.loads(meta_p.read_text())
    n_frames, fps = int(meta["n_frames"]), float(meta["fps"])

    # 2. ball
    ball_p = out / "ball.csv"
    if force or not ball_p.exists():
        if tracknet_ckpt:
            tn_p = out / "ball_candidates_tracknet.csv"
            if force or not tn_p.exists():
                from vst.tracknet import TrackNetDetector

                log("ball: TrackNetV3 ...")
                cands, _ = TrackNetDetector(tracknet_ckpt).detect(video, progress=lambda f: log(f"  frame {f}"))
                save_candidates(tn_p, cands)
            cands = load_candidates(tn_p)
        else:
            log("ball: no TrackNet checkpoint given, using YOLO 'sports ball' detections (low recall)")
            cands = load_candidates(yolo_ball_p)
        ball = track_ball(cands, n_frames, mask, BallTrackerConfig())
        ball.to_csv(ball_p, index=False)
    ball = pd.read_csv(ball_p)

    # 3. contacts
    cfg = RallyConfig()
    pose = None
    if pose_model:
        from vst.pose import PoseEstimator

        pose = PoseEstimator(pose_model)
    contacts = locate_contacts(ball, players, fps, calib, log=log)
    if pose is not None:
        contacts = resolve_ambiguous(video, contacts, players, pose, log=log)
    contacts = add_touch_positions(contacts, players, cfg)
    touches = contacts[(contacts.kind == "touch") & contacts.side.notna()]
    log(f"contacts: {len(contacts)} trajectory breaks, {len(touches)} attributed to players")

    feats = contact_features(video, touches, players, ball, contacts, mask, fps, pose, log)
    model = ContactTypeModel.load(contact_model) if contact_model else None
    calls = [model.predict(f) if model else classify_rules(f) for f in feats]
    contacts["ctype"], contacts["csub"], contacts["cconf"] = None, "", 0.0
    for (idx, _), f, (ct, cs, cc) in zip(touches.iterrows(), feats, calls):
        contacts.loc[idx, ["ctype", "csub", "cconf"]] = [ct, cs, cc]
        for k, v in features_dict(f).items():
            contacts.loc[idx, k] = v
    contacts.to_csv(out / "contacts.csv", index=False)

    # 4. rallies, events, identity
    h = int(calib.image_size[1])
    events, rallies = build_rallies(ball, contacts, players, fps, mask, h, cfg)
    events.to_csv(out / "events.csv", index=False)
    rallies.to_csv(out / "rallies.csv", index=False)
    summary = track_summary(players, set(events.player[events.player >= 0].astype(int)))
    summary.to_csv(out / "tracks.csv", index=False)
    write_roster_template(out / "roster.json", summary)
    save_thumbnails(video, players, summary[summary.touches > 0].track_id, out / "thumbs")
    roster = load_roster(out / "roster.json")

    # 5. outputs
    stats = write_report(out, events, rallies, roster, title=Path(video).stem)
    if make_video:
        log("writing annotated.mp4 ...")
        write_annotated_video(video, out / "annotated.mp4", players, ball, events, rallies, roster, fps,
                              progress=lambda f: log(f"  frame {f}"))
    log(f"done: {len(rallies)} rallies, {len(events)} events -> {out}")
    return stats


def restat(out_dir: str, log=print) -> dict:
    out = Path(out_dir)
    events = pd.read_csv(out / "events.csv")
    rallies = pd.read_csv(out / "rallies.csv")
    roster = load_roster(out / "roster.json")
    meta = json.loads((out / "meta.json").read_text())
    stats = write_report(out, events, rallies, roster, title=Path(meta["video"]).stem)
    log(f"recomputed stats for {len(rallies)} rallies -> {out / 'report.html'}")
    return stats
