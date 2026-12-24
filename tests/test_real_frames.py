"""Detection on hand-labelled frames from the real car videos.

Labels: x of the left solid line, dashed line and right solid line at image row 382.
`python -m tests.test_real_frames` prints every frame.
"""
import csv
import cv2
import numpy as np
import pytest
from fpv.detector import LaneDetector

ROW = 382
TOLERANCE_PX = 40
PINK = np.array([156, 129, 202]) / 225.0      # board colour from the pink board photo / white board brightness


def frames(board):
    with open("tests/real_labels.csv") as f:
        for r in csv.DictReader(f):
            if ("mat" in r["file"]) != (board == "mat"):
                continue
            img = cv2.imread(r["file"])
            if board == "pink":               # no video of the pink board exists: recolour the white one
                img = np.clip(img * PINK, 0, 255).astype(np.uint8)
            yield r["file"], img, float(r["x_dash"])


def errors(board):
    out = []
    for name, img, x in frames(board):
        det = LaneDetector()
        for _ in range(10):
            res = det.detect(img)
        out.append((name, res.dash_x - x if res.confidence > 0 else np.inf, res.confidence))   # lost = wrong
    return out


@pytest.mark.parametrize("board", ["white", "pink", "mat"])
def test_dashed_line_found(board):
    e = errors(board)
    good = sum(abs(d) <= TOLERANCE_PX for _, d, _ in e)
    print(f"{board}: {good}/{len(e)} within {TOLERANCE_PX} px")
    assert good >= 0.9 * len(e)


if __name__ == "__main__":
    for b in ("white", "pink", "mat"):
        e = errors(b)
        for n, d, c in e:
            print(f"{'ok ' if abs(d) <= TOLERANCE_PX else 'BAD'} {b:5} {n:36} error {d:7.0f} px  confidence {c:.2f}")
        print(f"== {b}: {sum(abs(d) <= TOLERANCE_PX for _, d, _ in e)}/{len(e)}")
