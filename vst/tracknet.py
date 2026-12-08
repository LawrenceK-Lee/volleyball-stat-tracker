"""TrackNetV3 inference that returns *all* heatmap blobs per frame (not just the largest).

Uses the vendored upstream model code in third_party/TrackNetV3 (model.py only). The upstream
checkpoints are trained on badminton shuttlecocks: for volleyball the network must be
fine-tuned on labelled volleyball frames (see README, "Ball model").
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np

TN_DIR = Path(__file__).resolve().parent.parent / "third_party" / "TrackNetV3"
HEIGHT, WIDTH = 288, 512


def _load_tracknet_class():
    spec = importlib.util.spec_from_file_location("tracknetv3_model", TN_DIR / "model.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"TrackNetV3 not found in {TN_DIR}: clone it there (see README)")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.TrackNet


def median_background(video: str, max_samples: int = 300) -> np.ndarray:
    """Median RGB frame from evenly spaced samples, resized to the network input."""
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for idx in np.linspace(0, max(n - 1, 0), min(max_samples, max(n, 1))).astype(int):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, fr = cap.read()
        if ok:
            frames.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (WIDTH, HEIGHT)))
    cap.release()
    if not frames:
        raise IOError(f"cannot read {video}")
    return np.median(np.stack(frames), axis=0).astype(np.float32)


def heatmap_peaks(hm: np.ndarray, threshold: float = 0.5, min_area: int = 2) -> np.ndarray:
    """All blobs above threshold in one heatmap: (N, 3) of x, y (heatmap pixels), peak score."""
    mask = (hm > threshold).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        out.append((cents[i][0], cents[i][1], float(hm[labels == i].max())))
    return np.array(out, dtype=np.float64).reshape(-1, 3)


def _numpy_safe_globals() -> list:
    """numpy types that numpy scalars in a checkpoint unpickle to."""
    core = getattr(np, "_core", None) or np.core
    out = [core.multiarray.scalar, np.dtype]
    dtypes = getattr(np, "dtypes", None)
    if dtypes is not None:
        out += [getattr(dtypes, n) for n in ("Float64DType", "Float32DType", "Int64DType", "Int32DType")
                if hasattr(dtypes, n)]
    return out


class TrackNetDetector:
    def __init__(self, ckpt: str, device: str | None = None, batch: int = 4, threshold: float = 0.5):
        import torch

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        # TrackNetV3's train.py also saves numpy values (e.g. best val accuracy): allow just those
        # types in the safe loader instead of falling back to an unsafe full-pickle load.
        with torch.serialization.safe_globals(_numpy_safe_globals()):
            ck = torch.load(ckpt, map_location=self.device, weights_only=True)
        p = ck["param_dict"]
        self.seq_len = int(p["seq_len"])
        self.bg_mode = p.get("bg_mode", "")
        if self.bg_mode not in ("", "concat"):
            raise ValueError(f"bg_mode {self.bg_mode!r} not supported here (use '' or 'concat')")
        TrackNet = _load_tracknet_class()
        in_dim = (self.seq_len + 1) * 3 if self.bg_mode == "concat" else self.seq_len * 3
        self.model = TrackNet(in_dim=in_dim, out_dim=self.seq_len).to(self.device).eval()
        self.model.load_state_dict(ck["model"])
        self.batch = batch
        self.threshold = threshold

    def detect(self, video: str, progress=None) -> tuple[dict, int]:
        """Run over the whole video. Returns (candidates per frame in original pixels, n_frames)."""
        torch = self.torch
        cap = cv2.VideoCapture(str(video))
        w0 = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        h0 = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        sx, sy = w0 / WIDTH, h0 / HEIGHT
        bg = None
        if self.bg_mode == "concat":
            bg = np.moveaxis(median_background(video), -1, 0)  # (3, H, W)
        cands: dict = {}
        seqs, idxs = [], []
        f = 0
        buf, buf_idx = [], []

        def flush():
            if not seqs:
                return
            x = torch.from_numpy(np.stack(seqs)).float().to(self.device) / 255.0
            with torch.no_grad():
                y = self.model(x).cpu().numpy()  # (B, L, H, W)
            for b, frame_ids in enumerate(idxs):
                for k, fi in enumerate(frame_ids):
                    pk = heatmap_peaks(y[b, k], self.threshold)
                    if len(pk):
                        pk[:, 0] *= sx
                        pk[:, 1] *= sy
                    cands[fi] = pk
            seqs.clear()
            idxs.clear()

        while True:
            ok, fr = cap.read()
            if ok:
                img = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB), (WIDTH, HEIGHT))
                buf.append(np.moveaxis(img, -1, 0).astype(np.float32))
                buf_idx.append(f)
                f += 1
            if len(buf) == self.seq_len or (not ok and buf):
                ids = list(buf_idx)
                while len(buf) < self.seq_len:  # pad the final sequence
                    buf.append(buf[-1])
                    buf_idx.append(buf_idx[-1])
                arr = np.concatenate(buf, axis=0)
                if bg is not None:
                    arr = np.concatenate([bg, arr], axis=0)
                seqs.append(arr)
                idxs.append(ids)
                buf, buf_idx = [], []
                if len(seqs) >= self.batch:
                    flush()
                    if progress:
                        progress(f)
            if not ok:
                break
        flush()
        cap.release()
        return cands, f
