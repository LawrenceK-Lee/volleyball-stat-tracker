"""Court geometry.

Court coordinates are in metres:
  x: across the court, 0 = left sideline as seen from the main (end-line) camera, 9 = right sideline
  y: along the court, 0 = near end line (camera side), 9 = net, 18 = far end line
  z: up from the floor
"""

from __future__ import annotations

COURT_W = 9.0
COURT_L = 18.0
NET_Y = 9.0
ATTACK_LINE_DIST = 3.0  # attack line distance from the net
NET_HEIGHT = {"men": 2.43, "women": 2.24}
BALL_DIAMETER = 0.21  # metres

NEAR = "near"
FAR = "far"

# Named reference points (x, y, z). z=None means "net height", filled in from the chosen net.
# "left"/"right" are as seen from the main camera behind the near end line.
REFERENCE_POINTS: dict[str, tuple[float, float, float | None]] = {
    "near_left": (0.0, 0.0, 0.0),
    "near_right": (COURT_W, 0.0, 0.0),
    "near_attack_left": (0.0, NET_Y - ATTACK_LINE_DIST, 0.0),
    "near_attack_right": (COURT_W, NET_Y - ATTACK_LINE_DIST, 0.0),
    "center_left": (0.0, NET_Y, 0.0),
    "center_right": (COURT_W, NET_Y, 0.0),
    "far_attack_left": (0.0, NET_Y + ATTACK_LINE_DIST, 0.0),
    "far_attack_right": (COURT_W, NET_Y + ATTACK_LINE_DIST, 0.0),
    "far_left": (0.0, COURT_L, 0.0),
    "far_right": (COURT_W, COURT_L, 0.0),
    # Top of the net at each sideline (where the net tape meets the antenna).
    "net_top_left": (0.0, NET_Y, None),
    "net_top_right": (COURT_W, NET_Y, None),
}

# Short instructions shown while clicking each point during calibration.
POINT_HINTS: dict[str, str] = {
    "near_left": "near end line x left sideline (corner closest to camera, left)",
    "near_right": "near end line x right sideline (corner closest to camera, right)",
    "near_attack_left": "near attack line (3 m line) x left sideline",
    "near_attack_right": "near attack line (3 m line) x right sideline",
    "center_left": "centre line (under the net) x left sideline",
    "center_right": "centre line (under the net) x right sideline",
    "far_attack_left": "far attack line x left sideline",
    "far_attack_right": "far attack line x right sideline",
    "far_left": "far end line x left sideline",
    "far_right": "far end line x right sideline",
    "net_top_left": "top of the net at the left antenna",
    "net_top_right": "top of the net at the right antenna",
}


def world_point(name: str, net: str = "men") -> tuple[float, float, float]:
    x, y, z = REFERENCE_POINTS[name]
    return (x, y, NET_HEIGHT[net] if z is None else z)


def side_of(y: float) -> str:
    """Which half of the court a court-y coordinate is on."""
    return NEAR if y < NET_Y else FAR


def other_side(side: str) -> str:
    return FAR if side == NEAR else NEAR


def in_court(x: float, y: float, tol: float = 0.05) -> bool:
    """True if a floor point is inside the court lines (lines count as in; tol in metres)."""
    return -tol <= x <= COURT_W + tol and -tol <= y <= COURT_L + tol
