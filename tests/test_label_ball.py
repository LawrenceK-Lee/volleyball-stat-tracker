import cv2
import numpy as np
import pandas as pd

from vst.label_ball import cut_clip, interpolate_gaps


def test_interpolate_gaps():
    labels = pd.DataFrame({"Frame": range(12), "Visibility": -1, "X": 0, "Y": 0})
    labels.loc[0, ["Visibility", "X", "Y"]] = [1, 100, 200]
    labels.loc[4, ["Visibility", "X", "Y"]] = [1, 140, 160]
    labels.loc[11, ["Visibility", "X", "Y"]] = [1, 0, 0]  # 7-frame gap: too long, left alone
    out = interpolate_gaps(labels, max_gap=5)
    assert out.loc[2, ["Visibility", "X", "Y"]].tolist() == [1, 120, 180]
    assert (out.loc[5:10, "Visibility"] == -1).all()


def test_cut_clip(tmp_path):
    src = tmp_path / "v.mp4"
    vw = cv2.VideoWriter(str(src), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for i in range(90):
        vw.write(np.full((48, 64, 3), i, np.uint8))
    vw.release()
    n = cut_clip(str(src), 1.0, 2.0, tmp_path / "data" / "train" / "match1" / "video" / "1_01_00.mp4")
    assert n == 30
