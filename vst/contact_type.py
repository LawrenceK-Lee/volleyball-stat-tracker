"""Attack vs free ball (and hit vs tip) for contacts that send the ball over the net.

Pose decides *whether* it is an attack (jump + one-hand overhead contact). Ball speed and
landing point only decide *what kind*: a jumping attacker who softly tips the ball over the
block is still an attack, not a free ball.

Starts with hand-tuned rules; `ContactTypeModel` retrains a small classifier on labelled clips.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# COCO-17 keypoint indices
NOSE, L_SH, R_SH, L_WR, R_WR = 0, 5, 6, 9, 10
KP_CONF = 0.3
PLAYER_HEIGHT_M = 1.8  # used to turn pixels into rough metres via the player's box height

ATTACK, FREE_BALL = "attack", "free_ball"
HIT, TIP = "hit", "tip"


@dataclass
class ContactTypeConfig:
    jump_min: float = 0.12  # body heights of upward bump in feet position = a jump
    no_jump_max: float = 0.05
    hit_speed: float = 10.0  # m/s (2D estimate, underestimates depth motion)
    tip_landing_from_net: float = 3.5  # metres; tips land close to the net
    fallback_attack_speed: float = 12.0  # without usable pose
    attack_min_z: float = 2.5  # contacts this high (m) are overhead attacks or tips, not passes
    pass_max_z: float = 1.6  # forearm/low contacts


@dataclass
class ContactFeatures:
    jump: float = np.nan  # body heights
    one_hand_overhead: float = np.nan  # 1/0, NaN = no pose
    two_hand_overhead: float = np.nan
    platform: float = np.nan
    out_speed: float = np.nan  # approx m/s
    landing_from_net: float = np.nan  # metres, if the next floor bounce is known
    contact_z: float = np.nan  # contact height in metres, from the 3D ball flight

    @property
    def has_pose(self) -> bool:
        return not np.isnan(self.one_hand_overhead)

    def vector(self) -> np.ndarray:
        return np.array([self.jump, self.one_hand_overhead, self.two_hand_overhead,
                         self.platform, self.out_speed, self.landing_from_net, self.contact_z],
                        dtype=np.float64)


FEATURE_NAMES = list(ContactFeatures.__dataclass_fields__)


# ---- feature extraction ------------------------------------------------------------


def jump_height(feet_y: dict[int, float], box_h: float, contact: int, fps: float) -> float:
    """Upward bump of the feet around the contact, in body heights.

    Running toward the net also moves the feet up the image (end-line camera), but roughly
    linearly; a jump is an up-and-back-down bump on top of that, so measure the residual
    against the straight line joining the feet position before take-off and after landing.
    """
    w = max(3, int(round(0.5 * fps)))
    edge = max(1, w // 4)
    before = [feet_y[f] for f in range(contact - w, contact - w + edge) if f in feet_y]
    after = [feet_y[f] for f in range(contact + w - edge, contact + w) if f in feet_y]
    if not before or not after or box_h <= 0:
        return np.nan
    t0, t1 = contact - w + edge / 2, contact + w - edge / 2
    y0, y1 = float(np.mean(before)), float(np.mean(after))
    best = 0.0
    for f in range(contact - max(2, w // 3), contact + 2):
        if f in feet_y:
            line = y0 + (y1 - y0) * (f - t0) / (t1 - t0)
            best = max(best, (line - feet_y[f]) / box_h)  # image y grows downward
    return best


def arm_features(kps: list[np.ndarray], box_h: float) -> tuple[float, float, float]:
    """(one_hand_overhead, two_hand_overhead, platform) from keypoints around the contact."""
    if not kps:
        return np.nan, np.nan, np.nan
    one = two = plat = 0.0
    seen = False
    for k in kps:
        k = np.asarray(k)
        if k.shape[0] < 17:
            continue
        lw, rw = k[L_WR], k[R_WR]
        sh = [k[i] for i in (L_SH, R_SH) if k[i, 2] > KP_CONF]
        if (lw[2] < KP_CONF and rw[2] < KP_CONF) or not sh:
            continue
        seen = True
        sh_y = float(np.mean([s[1] for s in sh]))
        head_y = float(k[NOSE, 1]) if k[NOSE, 2] > KP_CONF else sh_y - 0.12 * box_h
        lw_up = lw[2] > KP_CONF and lw[1] < head_y
        rw_up = rw[2] > KP_CONF and rw[1] < head_y
        both = lw[2] > KP_CONF and rw[2] > KP_CONF
        close = both and abs(lw[0] - rw[0]) < 0.3 * box_h
        if lw_up != rw_up:
            one = 1.0
        if lw_up and rw_up and close:
            two = 1.0
        if both and lw[1] > sh_y and rw[1] > sh_y and np.hypot(*(lw[:2] - rw[:2])) < 0.15 * box_h:
            plat = 1.0
    if not seen:
        return np.nan, np.nan, np.nan
    return one, two, plat


def out_speed(ball: pd.DataFrame, contact: int, box_h: float, fps: float) -> float:
    """Ball speed just after the contact, roughly in m/s (scaled by the player's box height)."""
    k = max(2, int(round(0.15 * fps)))
    seg = ball.iloc[contact: contact + k + 1]
    seg = seg[seg["visible"] | seg["interp"]]
    if len(seg) < 2 or box_h <= 0:
        return np.nan
    d = np.hypot(np.diff(seg["x"]), np.diff(seg["y"]))
    dt = np.diff(seg["frame"])
    px_per_frame = float(np.sum(d) / np.sum(dt))
    return px_per_frame / box_h * PLAYER_HEIGHT_M * fps


# ---- classification ------------------------------------------------------------------


def classify_rules(feat: ContactFeatures, cfg: ContactTypeConfig | None = None) -> tuple[str, str, float]:
    """(label, subtype, confidence) for a contact that sends the ball over the net."""
    cfg = cfg or ContactTypeConfig()

    def subtype() -> str:
        if (not np.isnan(feat.landing_from_net) and feat.landing_from_net <= cfg.tip_landing_from_net
                and (np.isnan(feat.out_speed) or feat.out_speed < cfg.hit_speed * 1.3)):
            return TIP
        if np.isnan(feat.out_speed):
            return HIT
        return HIT if feat.out_speed >= cfg.hit_speed else TIP

    if feat.has_pose and not np.isnan(feat.jump):
        if feat.jump >= cfg.jump_min and feat.one_hand_overhead and not feat.two_hand_overhead:
            return ATTACK, subtype(), 0.85
        if feat.platform or feat.two_hand_overhead or feat.jump <= cfg.no_jump_max:
            if feat.one_hand_overhead and not np.isnan(feat.out_speed) and feat.out_speed >= cfg.hit_speed:
                return ATTACK, HIT, 0.6  # standing one-arm hit (down ball)
            return FREE_BALL, "", 0.75
    # ambiguous or no pose: contact height (3D), then ball speed
    if not np.isnan(feat.contact_z):
        if feat.contact_z >= cfg.attack_min_z:
            return ATTACK, subtype(), 0.6
        if feat.contact_z <= cfg.pass_max_z:
            return FREE_BALL, "", 0.6
    if not np.isnan(feat.out_speed) and feat.out_speed >= cfg.fallback_attack_speed:
        return ATTACK, HIT, 0.5
    return FREE_BALL, "", 0.4


class ContactTypeModel:
    """Gradient-boosting replacement for the rules, trained on hand-labelled contacts.

    Labels are the strings "attack:hit", "attack:tip", "free_ball".
    """

    def __init__(self, clf=None):
        self.clf = clf

    @classmethod
    def train(cls, feats: list[ContactFeatures], labels: list[str]) -> "ContactTypeModel":
        from sklearn.ensemble import HistGradientBoostingClassifier  # handles NaN natively

        X = np.array([f.vector() for f in feats])
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1)
        clf.fit(X, np.array(labels))
        return cls(clf)

    def predict(self, feat: ContactFeatures) -> tuple[str, str, float]:
        proba = self.clf.predict_proba(feat.vector().reshape(1, -1))[0]
        i = int(np.argmax(proba))
        label = str(self.clf.classes_[i])
        main, _, sub = label.partition(":")
        return main, sub, float(proba[i])

    def save(self, path: str | Path) -> None:
        import joblib

        joblib.dump(self.clf, path)

    @classmethod
    def load(cls, path: str | Path) -> "ContactTypeModel":
        import joblib

        return cls(joblib.load(path))


def features_dict(feat: ContactFeatures) -> dict:
    return {f"f_{k}": v for k, v in asdict(feat).items()}
