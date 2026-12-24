"""Score the detector on a video without labels: how often the road is found, and how much the line jumps.

  python score_video.py --video Ex4_FPV/5.mp4
"""
import argparse
import cv2
import numpy as np
from fpv.detector import LaneDetector


def score(path):
    cap, det, conf, err = cv2.VideoCapture(path), LaneDetector(), [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = det.detect(frame)
        conf.append(res.confidence)
        err.append(res.error)
    jump = np.abs(np.diff(err))
    return dict(frames=len(conf), found=float(np.mean(np.array(conf) > 0.5)),
                mean_jump=float(jump.mean()), max_jump=float(jump.max()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    a = ap.parse_args()
    r = score(a.video)
    print(f"{a.video}: {r['frames']} frames, road found in {r['found']:.0%}, "
          f"line jump mean {r['mean_jump']:.3f} max {r['max_jump']:.2f}")
