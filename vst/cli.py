"""Command line: vst calibrate | process | restat."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def cmd_calibrate(a) -> None:
    from vst.calibrate import draw_overlay, read_frame, run_interactive

    frame = read_frame(a.video, a.frame)
    calib = run_interactive(frame, net=a.net)
    calib.save(a.out)
    check = Path(a.out).with_suffix(".check.jpg")
    cv2.imwrite(str(check), draw_overlay(frame, calib))
    n_line_clicks = sum(len(v) for v in calib.lines_img.values())
    msg = f"saved {a.out} ({len(calib.points_img)} points, {len(calib.lines_img)} lines / {n_line_clicks} line clicks"
    if calib.has_pose:
        msg += f", camera pose reprojection error {calib.reproj_error_px:.1f} px"
    else:
        msg += ", floor homography only: click the two net tops for a camera pose"
    print(msg + f"). Check the overlay: {check}")


def cmd_process(a) -> None:
    from vst.pipeline import process

    out = a.out or str(Path("out") / Path(a.video).stem)
    process(a.video, a.calib, out, tracknet_ckpt=a.tracknet, yolo_model=a.yolo,
            pose_model=None if a.no_pose else a.pose, contact_model=a.contact_model,
            make_video=not a.no_video, force=a.force)


def cmd_restat(a) -> None:
    from vst.pipeline import restat

    restat(a.out)


def cmd_label_ball(a) -> None:
    from vst.label_ball import run

    run(a.video, a.start, a.end, a.data, a.match, a.rally, a.split)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="vst", description="Volleyball VOD stat tracker")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("calibrate", help="click court lines/points (and referee zone) on a frame")
    c.add_argument("video")
    c.add_argument("--out", required=True, help="calibration json to write")
    c.add_argument("--frame", type=int, default=0, help="frame to click on (pick one with a clear court)")
    c.add_argument("--net", choices=["men", "women"], default="men", help="net height (2.43 / 2.24 m)")
    c.set_defaults(func=cmd_calibrate)

    p = sub.add_parser("process", help="run the full pipeline on a video")
    p.add_argument("video")
    p.add_argument("--calib", required=True)
    p.add_argument("--out", help="output folder (default out/<video name>)")
    p.add_argument("--tracknet", help="volleyball TrackNetV3 checkpoint (.pt); without it YOLO balls are used")
    p.add_argument("--yolo", default="yolo11m.pt")
    p.add_argument("--pose", default="yolo11m-pose.pt")
    p.add_argument("--no-pose", action="store_true", help="skip pose (attack/free ball from ball speed only)")
    p.add_argument("--contact-model", help="trained attack/free-ball classifier (.joblib)")
    p.add_argument("--no-video", action="store_true", help="skip writing annotated.mp4")
    p.add_argument("--force", action="store_true", help="recompute cached stages")
    p.set_defaults(func=cmd_process)

    r = sub.add_parser("restat", help="recompute stats/report after editing events.csv / rallies.csv")
    r.add_argument("out", help="output folder of a processed video")
    r.set_defaults(func=cmd_restat)

    lb = sub.add_parser("label-ball", help="label ball positions on a rally (TrackNetV3 training data)")
    lb.add_argument("video")
    lb.add_argument("--start", type=float, required=True, help="rally start, seconds")
    lb.add_argument("--end", type=float, required=True, help="rally end, seconds")
    lb.add_argument("--data", default="data", help="TrackNetV3 data root")
    lb.add_argument("--match", type=int, required=True, help="match number (one per recording/venue)")
    lb.add_argument("--rally", required=True, help="rally id, e.g. 1_01_00")
    lb.add_argument("--split", default="train", choices=["train", "test"])
    lb.set_defaults(func=cmd_label_ball)

    a = ap.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
