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


def test_resume_keeps_unlabelled_frames(tmp_path):
    from vst.label_ball import load_labels, save_labels

    csv = tmp_path / "csv" / "r01_ball.csv"
    labels = load_labels(csv, 10)
    labels.loc[0, ["Visibility", "X", "Y"]] = [1, 50, 60]
    labels.loc[1, ["Visibility", "X", "Y"]] = [0, 0, 0]  # pressed n
    labels.loc[4, ["Visibility", "X", "Y"]] = [1, 90, 70]
    save_labels(labels, csv)

    written = pd.read_csv(csv)
    assert set(written.Visibility) <= {0, 1}  # TrackNetV3 format
    back = load_labels(csv, 10)
    assert back.Visibility.tolist() == [1, 0, -1, -1, 1, -1, -1, -1, -1, -1]
    assert interpolate_gaps(back).Visibility.tolist()[2:4] == [1, 1]  # i still fills the gap

    back.loc[back.Visibility < 0, "Visibility"] = 0  # finish the rally
    save_labels(back, csv)
    assert not (tmp_path / "csv" / "r01_ball.unlabelled.json").exists()
    assert (load_labels(csv, 10).Visibility >= 0).all()


def test_interpolate_default_fills_up_to_10_missing_frames():
    labels = pd.DataFrame({"Frame": range(25), "Visibility": -1, "X": 0, "Y": 0})
    for f, x in [(0, 0), (11, 110), (23, 230)]:  # 10 missing, then 11 missing
        labels.loc[f, ["Visibility", "X", "Y"]] = [1, x, 0]
    out = interpolate_gaps(labels)
    assert (out.Visibility[1:11] == 1).all() and out.X[5] == 50
    assert (out.Visibility[12:23] == -1).all()
