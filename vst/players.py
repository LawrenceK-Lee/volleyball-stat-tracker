"""Players: YOLO11 person detection + ByteTrack, feet mapped to court coordinates.

The same YOLO pass also yields COCO "sports ball" boxes. They are a weak ball detector (small,
blurred balls are missed) and are only used as a fallback until a volleyball-trained TrackNet
checkpoint is available.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

PERSON, SPORTS_BALL = 0, 32


def detect_and_track(video: str, mask, model_name: str = "yolo11m.pt", imgsz: int = 1280,
                     person_conf: float = 0.3, ball_conf: float = 0.1, device: str | None = None,
                     progress=None) -> tuple[pd.DataFrame, dict, int, float]:
    """Returns (players df, YOLO ball candidates, n_frames, fps).

    players columns: frame, track_id, x1, y1, x2, y2, conf, court_x, court_y.
    Only people standing on our court area (plus margins) are kept; this drops players from
    neighbouring courts and spectators. The referee is handled separately (referee zone).
    """
    import supervision as sv
    import torch
    from ultralytics import YOLO

    model = YOLO(model_name)
    precision = {"quantize": 16} if torch.cuda.is_available() else {}  # FP16: ~1.6x faster
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = sv.ByteTrack(frame_rate=int(round(fps)))
    rows = []
    ball_cands: dict = {}
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, imgsz=imgsz, conf=min(person_conf, ball_conf),
                          classes=[PERSON, SPORTS_BALL], device=device, verbose=False, **precision)[0]
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)

        b = (cls == SPORTS_BALL) & (conf >= ball_conf)
        if b.any():
            c = xyxy[b]
            size = ((c[:, 2] - c[:, 0]) + (c[:, 3] - c[:, 1])) / 2
            ball_cands[f] = np.c_[(c[:, 0] + c[:, 2]) / 2, (c[:, 1] + c[:, 3]) / 2, conf[b], size]

        p = (cls == PERSON) & (conf >= person_conf)
        if p.any():
            feet = np.c_[(xyxy[p, 0] + xyxy[p, 2]) / 2, xyxy[p, 3]]
            keep = mask.feet_in(feet)
            det = sv.Detections(xyxy=xyxy[p][keep], confidence=conf[p][keep],
                                class_id=np.zeros(int(keep.sum()), dtype=int))
        else:
            det = sv.Detections.empty()
        tracked = tracker.update_with_detections(det)
        if len(tracked):
            feet = np.c_[(tracked.xyxy[:, 0] + tracked.xyxy[:, 2]) / 2, tracked.xyxy[:, 3]]
            cxy = mask.calib.img_to_court(feet)
            for (x1, y1, x2, y2), tid, cf, (cx, cy) in zip(
                    tracked.xyxy, tracked.tracker_id, tracked.confidence, cxy):
                rows.append((f, int(tid), x1, y1, x2, y2, float(cf), cx, cy))
        f += 1
        if progress and f % 100 == 0:
            progress(f)
    cap.release()
    df = pd.DataFrame(rows, columns=["frame", "track_id", "x1", "y1", "x2", "y2", "conf",
                                     "court_x", "court_y"])
    return df, ball_cands, f, fps
