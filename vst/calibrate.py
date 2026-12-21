"""Camera calibration: clicked court lines and points -> floor homography (+ camera pose).

Corners are optional: a click anywhere along a known court line (end line, sideline, attack
line, centre line) is a constraint too. A camera close behind the end line often cannot see the
near corners, or any of the near sideline, but it can still see stretches of most lines.

The interactive part (`run_interactive`) needs a display. Everything else is pure and unit-tested.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from scipy.optimize import least_squares

from vst import court

MIN_POSE_POINTS = 6
H_EQUATIONS = 8  # a homography has 8 degrees of freedom


@dataclass
class CameraCalib:
    image_size: tuple[int, int]  # (width, height)
    points_img: dict[str, tuple[float, float]]  # clicked pixel per reference-point name
    net: str = "men"
    H: np.ndarray | None = None  # 3x3, image pixel -> court floor (x, y) metres
    K: np.ndarray | None = None  # 3x3 intrinsics (estimated)
    rvec: np.ndarray | None = None
    tvec: np.ndarray | None = None
    reproj_error_px: float | None = None
    referee_zone: list[tuple[float, float]] = field(default_factory=list)  # image polygon
    lines_img: dict[str, list[tuple[float, float]]] = field(default_factory=dict)  # clicks along lines

    # ---- geometry -------------------------------------------------------
    @property
    def has_pose(self) -> bool:
        return self.K is not None and self.rvec is not None and self.tvec is not None

    def img_to_court(self, pts: np.ndarray) -> np.ndarray:
        """Map image pixels (N,2) to floor court coords (N,2). Only valid for points on the floor."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        if len(pts) == 0:
            return pts
        out = cv2.perspectiveTransform(pts.reshape(-1, 1, 2), self.H)
        return out.reshape(-1, 2)

    def court_to_img(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Map floor court coords (N,2) to image pixels. Returns (pixels, valid) where valid is
        False for points behind the camera."""
        pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
        Hinv = np.linalg.inv(self.H)
        homog = np.c_[pts, np.ones(len(pts))] @ Hinv.T
        w = homog[:, 2]
        valid = w > 1e-9
        px = homog[:, :2] / np.where(np.abs(w) < 1e-12, 1e-12, w)[:, None]
        return px, valid

    def project(self, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project 3D court points (N,3) to pixels. Requires a camera pose.
        Returns (pixels, valid) where valid is False for points behind the camera."""
        if not self.has_pose:
            raise ValueError("camera pose not calibrated (needs net-top points)")
        world = np.asarray(world, dtype=np.float64).reshape(-1, 3)
        R, _ = cv2.Rodrigues(self.rvec)
        cam = world @ R.T + self.tvec.reshape(1, 3)
        valid = cam[:, 2] > 1e-6
        px, _ = cv2.projectPoints(world, self.rvec, self.tvec, self.K, None)
        return px.reshape(-1, 2), valid

    def camera_position(self) -> np.ndarray:
        R, _ = cv2.Rodrigues(self.rvec)
        return (-R.T @ self.tvec.reshape(3, 1)).ravel()

    # ---- io ---------------------------------------------------------------
    def to_json(self) -> dict:
        def arr(a):
            return None if a is None else np.asarray(a).tolist()

        return {
            "image_size": list(self.image_size),
            "net": self.net,
            "points_img": {k: list(v) for k, v in self.points_img.items()},
            "H": arr(self.H),
            "K": arr(self.K),
            "rvec": arr(self.rvec),
            "tvec": arr(self.tvec),
            "reproj_error_px": self.reproj_error_px,
            "referee_zone": [list(p) for p in self.referee_zone],
            "lines_img": {k: [list(p) for p in v] for k, v in self.lines_img.items()},
        }

    @classmethod
    def from_json(cls, d: dict) -> "CameraCalib":
        def arr(a):
            return None if a is None else np.asarray(a, dtype=np.float64)

        return cls(
            image_size=tuple(d["image_size"]),
            points_img={k: tuple(v) for k, v in d["points_img"].items()},
            net=d.get("net", "men"),
            H=arr(d["H"]),
            K=arr(d.get("K")),
            rvec=arr(d.get("rvec")),
            tvec=arr(d.get("tvec")),
            reproj_error_px=d.get("reproj_error_px"),
            referee_zone=[tuple(p) for p in d.get("referee_zone", [])],
            lines_img={k: [tuple(p) for p in v] for k, v in d.get("lines_img", {}).items()},
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "CameraCalib":
        return cls.from_json(json.loads(Path(path).read_text()))


# ---- fitting ------------------------------------------------------------------


def _floor_points(points_img: dict) -> tuple[np.ndarray, np.ndarray]:
    names = [n for n in points_img if court.REFERENCE_POINTS[n][2] == 0.0]
    src = np.array([points_img[n] for n in names], dtype=np.float64).reshape(-1, 2)
    dst = np.array([court.REFERENCE_POINTS[n][:2] for n in names], dtype=np.float64).reshape(-1, 2)
    return src, dst


def _line_clicks(lines_img: dict | None) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(N,2) clicked pixels, (N,3) the court line each lies on, and the names of lines with >= 2
    clicks (a single click on a line is kept, it still constrains)."""
    pts, ls, used = [], [], []
    for name, clicks in (lines_img or {}).items():
        if not clicks:
            continue
        for p in clicks:
            pts.append(p)
            ls.append(court.COURT_LINES[name])
        if len(clicks) >= 2:
            used.append(name)
    return (np.array(pts, dtype=np.float64).reshape(-1, 2),
            np.array(ls, dtype=np.float64).reshape(-1, 3), used)


def _missing_message(points_img: dict, lines_img: dict | None) -> str:
    src, _ = _floor_points(points_img)
    _, _, used = _line_clicks(lines_img)
    across = [n for n in used if n != "left_sideline" and n != "right_sideline"]
    along = [n for n in used if n in ("left_sideline", "right_sideline")]
    have = f"have {len(src)} corner/intersection point(s), lines across: {len(across)}, sidelines: {len(along)}"
    return ("not enough to fix the court: click 2+ points along at least 2 lines that run ACROSS the "
            "court (end/attack/centre lines) and 2 along it (sidelines), or 4 points where lines "
            "meet, or a mix (e.g. 2 far corners + 2 cross lines). Partly visible lines are fine; "
            f"click any 2 spots on them, they do not need to reach a corner ({have})")


def fit_homography(points_img: dict[str, tuple[float, float]],
                   lines_img: dict[str, list[tuple[float, float]]] | None = None) -> np.ndarray:
    """Floor homography (image -> court xy) from clicked points and clicks along court lines.

    A point correspondence p -> (X, Y) gives two linear equations in H; a click p on court line L
    gives one: L . (H p) = 0. Solved by normalised DLT, then refined on pixel error.
    """
    src, dst = _floor_points(points_img)
    lp, ll, _ = _line_clicks(lines_img)

    # Hartley normalisation of the image clicks; fixed normalisation of court metres
    allp = np.vstack([src, lp]) if len(lp) else src
    if len(allp) == 0:
        raise ValueError(_missing_message(points_img, lines_img))
    mean = allp.mean(axis=0)
    scale = np.sqrt(2) / max(np.mean(np.linalg.norm(allp - mean, axis=1)), 1e-9)
    Ti = np.array([[scale, 0, -scale * mean[0]], [0, scale, -scale * mean[1]], [0, 0, 1]])
    Tc = np.array([[1 / 9, 0, -0.5], [0, 1 / 9, -1.0], [0, 0, 1]])  # court centre -> origin
    Tc_inv_T = np.linalg.inv(Tc).T

    rows = []
    for p, q in zip(src, dst):
        pn = Ti @ np.r_[p, 1.0]
        X, Y, _ = Tc @ np.r_[q, 1.0]
        rows.append(np.r_[pn, np.zeros(3), -X * pn])
        rows.append(np.r_[np.zeros(3), pn, -Y * pn])
    for p, L in zip(lp, ll):
        pn = Ti @ np.r_[p, 1.0]
        Ln = Tc_inv_T @ L  # the court line in normalised court coordinates
        rows.append(np.outer(Ln, pn).ravel())
    A = np.array(rows)
    if len(A) < H_EQUATIONS:
        raise ValueError(_missing_message(points_img, lines_img))
    _, sv, Vt = np.linalg.svd(A)
    # A well-posed problem has exactly one null direction. A second (near-)null singular value
    # means the clicks leave the court free to slide or bend: e.g. lines all running one way plus
    # a single sideline, or a sideline through an already clicked corner (which adds only one new
    # constraint). On synthetic cameras good click sets give s7/s0 >= 4e-2 and degenerate ones
    # <= 5e-4 (with click noise), so 5e-3 separates them with margin both ways.
    sv_full = np.r_[sv, np.zeros(max(0, 9 - len(sv)))]
    if sv_full[7] < 5e-3 * sv_full[0]:
        raise ValueError(_missing_message(points_img, lines_img))
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(Tc) @ Hn @ Ti
    H /= np.linalg.norm(H)

    # refine on pixel distances (click noise is in pixels, not metres)
    def resid(h):
        Hm = h.reshape(3, 3)
        Hinv = np.linalg.inv(Hm)
        r = []
        if len(dst):
            q = np.c_[dst, np.ones(len(dst))] @ Hinv.T
            r.append(((q[:, :2] / q[:, 2:3]) - src).ravel())
        if len(lp):
            limg = ll @ Hm  # image line of each court line: l_img = H^T L  (row form)
            d = np.sum(limg * np.c_[lp, np.ones(len(lp))], axis=1) / np.linalg.norm(limg[:, :2], axis=1)
            r.append(d)
        r.append([np.linalg.norm(h) - 1.0])  # fix the scale
        return np.concatenate(r)

    try:
        H = least_squares(resid, H.ravel(), method="lm").x.reshape(3, 3)
    except (ValueError, np.linalg.LinAlgError):
        pass  # keep the linear solution

    # A homography is only defined up to scale (including sign). Fix the sign so that mapping
    # court -> image gives a positive w for visible points; court_to_img uses w > 0 to tell
    # points in front of the camera from points behind it.
    vis = np.vstack([src, lp]) if len(lp) else src
    court_xy = cv2.perspectiveTransform(vis.reshape(-1, 1, 2), H).reshape(-1, 2)
    w = np.c_[court_xy, np.ones(len(court_xy))] @ np.linalg.inv(H).T
    if np.median(w[:, 2]) < 0:
        H = -H
    return H


def fit_report(calib: "CameraCalib") -> dict[str, float]:
    """Pixel error of each clicked point / line click under the fitted homography."""
    out = {}
    src, dst = _floor_points(calib.points_img)
    if len(dst):
        px, _ = calib.court_to_img(dst)
        for n, e in zip([n for n in calib.points_img if court.REFERENCE_POINTS[n][2] == 0.0],
                        np.linalg.norm(px - src, axis=1)):
            out[n] = float(e)
    for name, clicks in calib.lines_img.items():
        if not clicks:
            continue
        L = np.array(court.COURT_LINES[name])
        limg = L @ calib.H
        d = np.abs(np.c_[np.array(clicks), np.ones(len(clicks))] @ limg) / np.linalg.norm(limg[:2])
        out[name] = float(d.max())
    return out


def fit_camera(
    points_img: dict[str, tuple[float, float]],
    image_size: tuple[int, int],
    net: str = "men",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Camera pose from named reference points (see fit_camera_points)."""
    names = list(points_img)
    if len(names) < MIN_POSE_POINTS:
        raise ValueError(f"need at least {MIN_POSE_POINTS} points for a camera pose")
    obj = np.array([court.world_point(n, net) for n in names], dtype=np.float64)
    img = np.array([points_img[n] for n in names], dtype=np.float64)
    return fit_camera_points(obj, img, image_size)


def fit_camera_points(obj: np.ndarray, img: np.ndarray, image_size: tuple[int, int]
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Estimate intrinsics (single focal length, centred principal point, no distortion) and pose.

    Searches the focal length that minimises reprojection error. Needs off-floor points (net tops)
    for the focal length to be well determined.
    """
    obj = np.asarray(obj, dtype=np.float64).reshape(-1, 3)
    img = np.asarray(img, dtype=np.float64).reshape(-1, 2)
    w, h = image_size
    best = None

    def solve(f):
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img, K, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, None)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
        return err, K, rvec, tvec

    # coarse then fine search over focal length
    for f in np.geomspace(0.3 * max(w, h), 4.0 * max(w, h), 60):
        r = solve(f)
        if r and (best is None or r[0] < best[0]):
            best = r
    if best is None:
        raise ValueError("camera pose fit failed")
    f0 = best[1][0, 0]
    for f in np.linspace(0.9 * f0, 1.1 * f0, 41):
        r = solve(f)
        if r and r[0] < best[0]:
            best = r
    err, K, rvec, tvec = best
    return K, rvec, tvec, err


def build_calib(
    points_img: dict[str, tuple[float, float]],
    image_size: tuple[int, int],
    net: str = "men",
    referee_zone: list[tuple[float, float]] | None = None,
    lines_img: dict[str, list[tuple[float, float]]] | None = None,
) -> CameraCalib:
    calib = CameraCalib(
        image_size=tuple(image_size),
        points_img=dict(points_img),
        net=net,
        referee_zone=list(referee_zone or []),
        lines_img={k: list(v) for k, v in (lines_img or {}).items() if v},
    )
    calib.H = fit_homography(points_img, calib.lines_img)
    off_floor = [n for n in points_img if court.REFERENCE_POINTS[n][2] is None]
    if off_floor:
        # The floor is fully known from H, so use every floor reference point (clicked or not,
        # in frame or not) plus the clicked net tops for the camera pose.
        floor = [n for n, p in court.REFERENCE_POINTS.items() if p[2] == 0.0]
        floor_xy = np.array([court.REFERENCE_POINTS[n][:2] for n in floor])
        px, valid = calib.court_to_img(floor_xy)
        w, h = image_size
        near = valid & (np.abs(px[:, 0] - w / 2) < 3 * w) & (np.abs(px[:, 1] - h / 2) < 3 * h)
        obj = [court.world_point(n, net) for n, ok in zip(floor, near) if ok]
        img = [tuple(p) for p, ok in zip(px, near) if ok]
        obj += [court.world_point(n, net) for n in off_floor]
        img += [points_img[n] for n in off_floor]
        if len(obj) >= MIN_POSE_POINTS:
            calib.K, calib.rvec, calib.tvec, calib.reproj_error_px = fit_camera_points(
                np.array(obj), np.array(img), image_size)
    return calib


# ---- interactive UI -------------------------------------------------------------


def read_frame(video: str | Path, frame_idx: int = 0) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IOError(f"cannot read frame {frame_idx} from {video}")
    return frame


def _fit_to_screen(img: np.ndarray, max_w: int = 1600, max_h: int = 900) -> float:
    h, w = img.shape[:2]
    return min(1.0, max_w / w, max_h / h)


ENTER = (13, 10)
QUIT = (ord("q"), 27)


class _Window:
    """Small OpenCV click/key loop shared by the calibration stages."""

    def __init__(self, frame: np.ndarray, name: str = "vst calibrate"):
        self.frame = frame
        self.scale = _fit_to_screen(frame)
        self.name = name
        self.clicks: list[tuple[float, float]] = []
        cv2.namedWindow(name)
        cv2.setMouseCallback(name, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.clicks.append((x / self.scale, y / self.scale))

    def show(self, img: np.ndarray, lines_of_text: list[str]) -> None:
        disp = cv2.resize(img, None, fx=self.scale, fy=self.scale) if self.scale < 1 else img.copy()
        bar = 8 + 22 * len(lines_of_text)
        cv2.rectangle(disp, (0, 0), (disp.shape[1], bar), (0, 0, 0), -1)
        for i, t in enumerate(lines_of_text):
            cv2.putText(disp, t, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.imshow(self.name, disp)

    def poll(self) -> tuple[tuple[float, float] | None, int]:
        """(click or None, key code or -1)."""
        key = cv2.waitKey(30)
        key = -1 if key < 0 else key & 0xFF
        click = self.clicks.pop(0) if self.clicks else None
        return click, key

    def wait_key(self, img: np.ndarray, text: list[str]) -> int:
        while True:
            self.show(img, text)
            _, key = self.poll()
            if key >= 0:
                return key

    def close(self) -> None:
        cv2.destroyWindow(self.name)


def _draw_clicks(frame, lines: dict, points: dict, current: str | None = None) -> np.ndarray:
    img = frame.copy()
    for name, clicks in lines.items():
        col = (0, 200, 255) if name == current else (0, 255, 0)
        for p in clicks:
            cv2.circle(img, (int(p[0]), int(p[1])), 6, col, -1)
        if len(clicks) >= 2:
            pts = np.array(clicks, np.int32)
            cv2.polylines(img, [pts], False, col, 2)
            cv2.putText(img, name, (int(clicks[0][0]) + 8, int(clicks[0][1]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
    for n, (x, y) in points.items():
        cv2.circle(img, (int(x), int(y)), 7, (0, 255, 255), -1)
        cv2.putText(img, n, (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return img


def _collect_lines(win: _Window, lines: dict, points: dict) -> None:
    """Stage 1: for each court line, click 2+ spots anywhere along it."""
    order = list(court.COURT_LINES)
    i = 0
    while i < len(order):
        name = order[i]
        cur = lines.setdefault(name, [])
        win.show(_draw_clicks(win.frame, lines, points, name), [
            f"LINES [{i + 1}/{len(order)}]: click 2+ spots anywhere along the {court.LINE_HINTS[name]}",
            "it does not need to reach a corner.  Enter=next line (skip if not visible)  u=undo  "
            "f=done with lines  q=quit",
        ])
        click, key = win.poll()
        if click is not None:
            cur.append(click)
        elif key in ENTER or key == ord("n") or key == ord("s"):
            i += 1
        elif key == ord("u"):
            if cur:
                cur.pop()
            elif i > 0:
                i -= 1
        elif key == ord("f"):
            return
        elif key in QUIT:
            win.close()
            raise KeyboardInterrupt("calibration aborted")


def _collect_points(win: _Window, points: dict, lines: dict) -> None:
    """Stage 2: net tops (for 3D) then any corners / line crossings that are visible (optional)."""
    order = ["net_top_left", "net_top_right"] + [
        n for n, p in court.REFERENCE_POINTS.items() if p[2] == 0.0]
    i = 0
    while i < len(order):
        name = order[i]
        kind = "for 3D, recommended" if name.startswith("net_top") else "optional, skip if not visible"
        win.show(_draw_clicks(win.frame, lines, points), [
            f"POINTS [{i + 1}/{len(order)}] ({kind}): click {court.POINT_HINTS[name]}",
            "Enter=skip this one  u=undo  f=done with points  q=quit",
        ])
        click, key = win.poll()
        if click is not None:
            points[name] = click
            i += 1
        elif key in ENTER or key == ord("s") or key == ord("n"):
            i += 1
        elif key == ord("u"):
            if i > 0:
                i -= 1
            points.pop(order[i], None)
        elif key == ord("f"):
            return
        elif key in QUIT:
            win.close()
            raise KeyboardInterrupt("calibration aborted")


def _collect_zone(win: _Window, calib: "CameraCalib") -> list[tuple[float, float]]:
    zone: list[tuple[float, float]] = []
    base = draw_overlay(win.frame, calib)
    while True:
        img = base.copy()
        if zone:
            cv2.polylines(img, [np.array(zone, np.int32)], True, (255, 0, 255), 2)
        win.show(img, ["REFEREE: click a polygon around the referee (stand / net post)",
                       "Enter=done  u=undo  s=skip  q=quit"])
        click, key = win.poll()
        if click is not None:
            zone.append(click)
        elif key == ord("u") and zone:
            zone.pop()
        elif key == ord("s"):
            return []
        elif key in ENTER:
            return zone
        elif key in QUIT:
            win.close()
            raise KeyboardInterrupt("calibration aborted")


def run_interactive(frame: np.ndarray, net: str = "men") -> CameraCalib:
    """Calibrate by clicking. Corners are optional: clicks along partly visible lines are enough.

    1. lines: 2+ clicks along each visible court line
    2. points: the two net tops (enables 3D), then any visible corners/crossings
    3. preview of the fitted court: Enter accepts, r goes back to add clicks (nothing is lost)
    4. referee zone
    If the clicks are not enough to fix the court, it says what is missing and goes back.
    """
    win = _Window(frame)
    lines: dict[str, list[tuple[float, float]]] = {}
    points: dict[str, tuple[float, float]] = {}
    h, w = frame.shape[:2]
    while True:
        _collect_lines(win, lines, points)
        _collect_points(win, points, lines)
        try:
            calib = build_calib(points, (w, h), net=net, lines_img=lines)
        except ValueError as e:
            words, rows, row = str(e).split(), [], ""
            for wd in words:  # wrap the message for the window
                if len(row) + len(wd) > 110:
                    rows.append(row)
                    row = ""
                row += wd + " "
            rows.append(row)
            key = win.wait_key(_draw_clicks(frame, lines, points),
                               ["CANNOT CALIBRATE YET:"] + rows + ["press any key to add more clicks (q=quit)"])
            if key in QUIT:
                win.close()
                raise KeyboardInterrupt("calibration aborted")
            continue
        worst = max(fit_report(calib).values(), default=0.0)
        pose = ("3D camera pose OK" if calib.has_pose else
                "no 3D pose (click both net tops for it)")
        key = win.wait_key(draw_overlay(frame, calib), [
            f"CHECK: do the green lines sit on the court lines?  worst click error {worst:.1f}px, {pose}",
            "Enter=accept   r=go back and add/fix clicks   q=quit",
        ])
        if key in QUIT:
            win.close()
            raise KeyboardInterrupt("calibration aborted")
        if key in ENTER:
            break
    calib.referee_zone = _collect_zone(win, calib)
    win.close()
    return calib


def draw_overlay(frame: np.ndarray, calib: CameraCalib) -> np.ndarray:
    """Draw the calibrated court lines (and net if pose known) for a visual check."""
    img = frame.copy()
    lines = [
        ((0, 0), (9, 0)), ((0, 18), (9, 18)), ((0, 0), (0, 18)), ((9, 0), (9, 18)),
        ((0, 9), (9, 9)), ((0, 6), (9, 6)), ((0, 12), (9, 12)),
    ]
    for a, b in lines:
        seg = np.linspace(a, b, 50)
        px, valid = calib.court_to_img(seg)
        pts = px[valid].astype(np.int32)
        if len(pts) > 1:
            cv2.polylines(img, [pts], False, (0, 255, 0), 2)
    if calib.has_pose:
        nh = court.NET_HEIGHT[calib.net]
        px, valid = calib.project(np.array([[0, 9, nh], [9, 9, nh], [0, 9, 0], [9, 9, 0]]))
        if valid.all():
            p = px.astype(int)
            cv2.line(img, tuple(p[0]), tuple(p[1]), (0, 0, 255), 2)
            cv2.line(img, tuple(p[0]), tuple(p[2]), (0, 0, 255), 1)
            cv2.line(img, tuple(p[1]), tuple(p[3]), (0, 0, 255), 1)
    for n, (x, y) in calib.points_img.items():
        cv2.circle(img, (int(x), int(y)), 5, (0, 255, 255), -1)
    for clicks in calib.lines_img.values():
        for x, y in clicks:
            cv2.circle(img, (int(x), int(y)), 5, (0, 200, 255), -1)
    if calib.referee_zone:
        cv2.polylines(img, [np.array(calib.referee_zone, np.int32)], True, (255, 0, 255), 2)
    return img
