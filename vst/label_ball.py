"""Label ball positions on a rally clip, in TrackNetV3's training-data layout.

    data/<split>/match<N>/video/<rally>.mp4
    data/<split>/match<N>/csv/<rally>_ball.csv     columns: Frame, Visibility, X, Y
    data/<split>/match<N>/csv/<rally>_ball.unlabelled.json   frames not labelled yet (resume info)

TrackNetV3 only accepts Visibility 0/1, so frames you haven't reached are written as 0 in the csv
and listed in the sidecar json; reopening the rally restores them as unlabelled.

Keys: left-click = ball here (and next frame), n = no ball visible (and next frame),
      right-click = same position as the previous frame (and next frame),
      d / a = next / previous frame without labelling, D / A (shift) = 10 frames forward / back, r = fill gaps of up to 10 frames between
      labelled frames by interpolation, t = hide/show the trail and label markers, s = save, q / Esc = save and quit (rerun to resume).
"""

from __future__ import annotations

from pathlib import Path

import json

import cv2
import numpy as np
import pandas as pd


def cut_clip(video: str, start_s: float, end_s: float, out_path: Path) -> int:
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start_s * fps)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    n = 0
    for _ in range(int(round((end_s - start_s) * fps))):
        ok, fr = cap.read()
        if not ok:
            break
        vw.write(fr)
        n += 1
    cap.release()
    vw.release()
    return n


def interpolate_gaps(labels: pd.DataFrame, max_gap: int = 10) -> pd.DataFrame:
    """Fill runs of up to `max_gap` unlabelled frames lying between two visible labels."""
    out = labels.copy()
    vis = out[out.Visibility == 1]
    for (fa, xa, ya), (fb, xb, yb) in zip(vis[["Frame", "X", "Y"]].values[:-1], vis[["Frame", "X", "Y"]].values[1:]):
        gap = int(fb - fa)
        if 1 < gap <= max_gap + 1:
            between = out.Frame.between(fa + 1, fb - 1) & (out.Visibility < 0)
            for i in out.index[between]:
                k = (out.at[i, "Frame"] - fa) / gap
                out.loc[i, ["Visibility", "X", "Y"]] = [1, round(xa + (xb - xa) * k), round(ya + (yb - ya) * k)]
    return out


SKIP_FRAMES = 10  # shift+d / shift+a jump
TRAIL_CLEAR_PX = 25  # trail dots closer than this (display px) to the latest label are not drawn


def _sidecar(csv_path: Path) -> Path:
    return csv_path.with_name(csv_path.name.replace("_ball.csv", "") + "_ball.unlabelled.json")


def save_labels(labels: pd.DataFrame, csv_path: Path) -> None:
    """Write TrackNetV3's csv (unlabelled -> not visible) and remember which frames were unlabelled."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    out = labels.copy()
    todo = out.Visibility < 0
    out.loc[todo, ["Visibility", "X", "Y"]] = [0, 0, 0]
    out.astype(int).to_csv(csv_path, index=False)
    side = _sidecar(csv_path)
    if todo.any():
        side.write_text(json.dumps([int(f) for f in out.Frame[todo]]))
    elif side.exists():
        side.unlink()


def load_labels(csv_path: Path, n_frames: int) -> pd.DataFrame:
    """Labels for a clip of n_frames; frames saved as unlabelled come back as Visibility -1."""
    if not csv_path.exists():
        return pd.DataFrame({"Frame": np.arange(n_frames), "Visibility": -1, "X": 0, "Y": 0})
    labels = pd.read_csv(csv_path)
    side = _sidecar(csv_path)
    if side.exists():
        todo = labels.Frame.isin(json.loads(side.read_text()))
        labels.loc[todo, ["Visibility", "X", "Y"]] = [-1, 0, 0]
    return labels


def label(clip: Path, csv_path: Path) -> None:
    cap = cv2.VideoCapture(str(clip))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    n = len(frames)
    labels = load_labels(csv_path, n)  # Visibility -1 = not labelled yet
    h, w = frames[0].shape[:2]
    scale = min(1.0, 1600 / w, 900 / h)
    win = "vst label-ball"
    cv2.namedWindow(win)
    state = {"click": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            state["click"] = ("set", x / scale, y / scale)
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["click"] = ("same", 0, 0)

    cv2.setMouseCallback(win, on_mouse)

    def save():
        save_labels(labels, csv_path)

    todo = np.flatnonzero(labels.Visibility.values < 0)
    i = int(todo[0]) if len(todo) else 0  # resume at the first unlabelled frame
    show_marks = True
    while True:
        img = frames[i]
        disp = cv2.resize(img, None, fx=scale, fy=scale) if scale < 1 else img.copy()
        r = labels.iloc[i]
        if show_marks:  # thin hollow rings so the ball underneath stays visible; t hides them
            trail = labels.iloc[max(0, i - 8):i]
            trail = trail[trail.Visibility == 1][["X", "Y"]].to_numpy(float) * scale
            if len(trail):  # keep the area around the latest position clear: the ball is near there now
                far = np.hypot(*(trail - trail[-1]).T) > TRAIL_CLEAR_PX
                for x, y in trail[far]:
                    cv2.circle(disp, (int(x), int(y)), 2, (0, 200, 255), -1, cv2.LINE_AA)
            if r.Visibility == 1:
                cv2.circle(disp, (int(r.X * scale), int(r.Y * scale)), 14, (0, 255, 0), 1, cv2.LINE_AA)
        done = int((labels.Visibility >= 0).sum())
        status = {-1: "unlabelled", 0: "no ball", 1: "ball"}[int(r.Visibility)]
        cv2.rectangle(disp, (0, 0), (disp.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(disp, f"frame {i}/{n - 1}  [{status}]  labelled {done}/{n}   click=ball n=none rclick=same a/d=move A/D=10 r=interp t=hide marks s=save q=quit",
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(win, disp)
        key = cv2.waitKey(20) & 0xFF
        c, state["click"] = state["click"], None
        if c is not None:
            if c[0] == "set":
                labels.loc[i, ["Visibility", "X", "Y"]] = [1, round(c[1]), round(c[2])]
            elif i > 0 and labels.at[i - 1, "Visibility"] == 1:
                labels.loc[i, ["Visibility", "X", "Y"]] = [1, labels.at[i - 1, "X"], labels.at[i - 1, "Y"]]
            i = min(n - 1, i + 1)
        elif key == ord("n"):
            labels.loc[i, ["Visibility", "X", "Y"]] = [0, 0, 0]
            i = min(n - 1, i + 1)
        elif key == ord("d"):
            i = min(n - 1, i + 1)
        elif key == ord("a"):
            i = max(0, i - 1)
        elif key == ord("D"):  # shift+d
            i = min(n - 1, i + SKIP_FRAMES)
        elif key == ord("A"):  # shift+a
            i = max(0, i - SKIP_FRAMES)
        elif key == ord("r"):
            labels = interpolate_gaps(labels)
        elif key == ord("t"):
            show_marks = not show_marks
        elif key == ord("s"):
            save()
        elif key in (ord("q"), 27):
            save()
            break
    cv2.destroyWindow(win)
    left = int((labels.Visibility < 0).sum())
    msg = f"saved {csv_path} ({int((labels.Visibility == 1).sum())} ball frames of {n}"
    print(msg + (f"; {left} frames still unlabelled, rerun the same command to continue)" if left else ")"))


def run(video: str, start_s: float, end_s: float, data_dir: str, match: int, rally: str,
        split: str = "train") -> None:
    root = Path(data_dir) / split / f"match{match}"
    clip = root / "video" / f"{rally}.mp4"
    if not clip.exists():
        n = cut_clip(video, start_s, end_s, clip)
        print(f"cut {n} frames -> {clip}")
    label(clip, root / "csv" / f"{rally}_ball.csv")
