"""Pose on player (or referee) crops, with YOLO11-pose. Returns COCO-17 keypoints in frame pixels."""

from __future__ import annotations

import numpy as np


class PoseEstimator:
    def __init__(self, model_name: str = "yolo11m-pose.pt", device: str | None = None, imgsz: int = 384):
        import torch
        from ultralytics import YOLO

        self.model = YOLO(model_name)
        self.precision = {"quantize": 16} if torch.cuda.is_available() else {}
        self.device = device
        self.imgsz = imgsz

    def estimate(self, frame: np.ndarray, box) -> np.ndarray | None:
        """Keypoints (17, 3: x, y, conf) for the person in `box` (x1, y1, x2, y2), or None.

        The crop is padded upwards and sideways so that raised arms are not cut off.
        """
        h_img, w_img = frame.shape[:2]
        x1, y1, x2, y2 = map(float, box)
        bw, bh = x2 - x1, y2 - y1
        cx1 = int(max(0, x1 - 0.4 * bw))
        cx2 = int(min(w_img, x2 + 0.4 * bw))
        cy1 = int(max(0, y1 - 0.5 * bh))
        cy2 = int(min(h_img, y2 + 0.1 * bh))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return None
        r = self.model.predict(crop, imgsz=self.imgsz, device=self.device, verbose=False, **self.precision)[0]
        if r.keypoints is None or len(r.keypoints) == 0:
            return None
        kxy = r.keypoints.xy.cpu().numpy()  # (N, 17, 2)
        kc = r.keypoints.conf
        kc = np.ones(kxy.shape[:2]) if kc is None else kc.cpu().numpy()
        boxes = r.boxes.xyxy.cpu().numpy()
        # choose the detection that best matches the requested box (in crop coordinates)
        target = np.array([x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1])
        i = int(np.argmax([_iou(b, target) for b in boxes]))
        kp = np.concatenate([kxy[i], kc[i][:, None]], axis=1)
        kp[:, 0] += cx1
        kp[:, 1] += cy1
        return kp


def _iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0
