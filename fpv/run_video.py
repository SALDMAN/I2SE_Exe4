"""Phase 1(a): overlay lane center + Wheel/Speed on real FPV videos.

  python run_video.py                      # all videos in Ex4_FPV/
  python run_video.py --video Ex4_FPV/5.mp4
"""
import argparse
import glob
import os
import time
import cv2
from fpv.detector import LaneDetector, draw_overlay
from fpv.controller import Controller
from fpv.recorder import Recorder


def process(path, out_dir):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    size = (int(cap.get(3)), int(cap.get(4)))
    name = os.path.splitext(os.path.basename(path))[0]
    det, ctl = LaneDetector(), Controller()
    rec = Recorder(out_dir, name, fps, size)
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = det.detect(frame)
        wheel, speed = ctl.step(res)
        rec.write(frame, draw_overlay(frame, res, wheel, speed), wheel, speed)
    rec.close()
    el = time.time() - t0
    print(f"{name}: {rec.n} frames, source {fps:.1f} fps, processed at {rec.n / el:.0f} fps -> {out_dir}")
    return rec.n, fps, rec.n / el


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    for v in ([a.video] if a.video else sorted(glob.glob("Ex4_FPV/[0-9]*.mp4"))):
        process(v, a.out)
