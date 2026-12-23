"""LaneDetector: FPV frame -> lane middle line (classical OpenCV, no training).

The track is a white board with black lines (solid edges, dashed middle).
The car sits in a lane bounded by the nearest dark line on its left and on its
right.  Dashes make one boundary appear/disappear, so we track the expected
lane width per image row and, when a boundary is missing or doubtful, trust
the boundary closest to where the lane center was before.
"""
from dataclasses import dataclass, field
import cv2
import numpy as np


@dataclass
class LaneResult:
    points: np.ndarray            # (N,2) lane-center points (x,y), bottom -> up
    error: float                  # lateral error at look-ahead, -1..1 (+ = lane is to the right)
    heading: float                # lane direction, +right (dx/dy of the center line, in px/px)
    confidence: float             # 0..1
    boundaries: list = field(default_factory=list)   # [(y, xl, xr)] for debug drawing


class LaneDetector:
    def __init__(self, horizon=0.53, roi_top=0.62, roi_bottom=0.97, n_rows=14,
                 lookahead=0.80, width_k=1.8):
        self.horizon = horizon
        self.roi_top, self.roi_bottom = roi_top, roi_bottom
        self.n_rows = n_rows
        self.lookahead = lookahead
        self.k = width_k                 # lane width (as fraction of image W) per ... see _expected_w
        self.prev_cx = {}                # row index -> last center x
        self.last = None

    # ---- helpers -------------------------------------------------------
    def _line_mask(self, gray):
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        local = cv2.blur(blur, (41, 41))
        m = ((blur.astype(np.int16) < local.astype(np.int16) - 35) & (blur < 110))
        return m.astype(np.uint8)

    def _expected_w(self, y, H, W):
        yh = self.horizon * H
        return self.k * (y - yh) * W / 848.0 * (478.0 / H)

    @staticmethod
    def _runs(row):
        d = np.diff(np.concatenate(([0], row, [0])))
        s, e = np.where(d == 1)[0], np.where(d == -1)[0]
        return s, e

    # ---- main ----------------------------------------------------------
    def detect(self, frame):
        H, W = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mask = self._line_mask(gray)
        yh = self.horizon * H
        ys = np.linspace(self.roi_bottom * H, self.roi_top * H, self.n_rows).astype(int)
        pts, bnds = [], []
        below = None                     # center found on the row below (continuity going up)
        for i, y in enumerate(ys):
            row = mask[max(0, y - 1):y + 2].max(axis=0)
            s, e = self._runs(row)
            maxw = 0.12 * W * (y - yh) / (H - yh) + 6
            keep = (e - s) <= maxw
            segs = ((s[keep] + e[keep]) / 2.0)
            ref = below if below is not None else self.prev_cx.get(i, W / 2.0)
            ew = self._expected_w(y, H, W)
            left = segs[segs < ref]
            right = segs[segs >= ref]
            xl = left.max() if len(left) else None
            xr = right.min() if len(right) else None
            cx = None
            if xl is not None and xr is not None:
                w = xr - xl
                if 0.7 * ew <= w <= 1.35 * ew:
                    cx = (xl + xr) / 2
                    self.k = 0.98 * self.k + 0.02 * (w / (ew / self.k))
                elif (ref - xl) < (xr - ref):
                    cx = xl + ew / 2
                else:
                    cx = xr - ew / 2
            elif xl is not None:
                cx = xl + ew / 2
            elif xr is not None:
                cx = xr - ew / 2
            if cx is not None:
                cx = float(np.clip(cx, 0, W - 1))
                pts.append((cx, float(y)))
                below = cx
                self.prev_cx[i] = cx
                bnds.append((int(y), xl, xr))
        conf = len(pts) / self.n_rows
        if len(pts) < 3:
            if self.last is not None:                    # hold last estimate
                r = self.last
                return LaneResult(r.points, r.error, r.heading, 0.0, [])
            return LaneResult(np.zeros((0, 2)), 0.0, 0.0, 0.0, [])
        P = np.array(pts)
        # smooth center line: x as quadratic function of y
        deg = 2 if len(P) >= 8 else 1
        c = np.polyfit(P[:, 1], P[:, 0], 1)          # robust: line first, drop outliers
        for _ in range(2):
            r = np.abs(np.polyval(c, P[:, 1]) - P[:, 0])
            good = r <= max(25.0, 1.5 * np.median(r))
            if good.sum() < 3:
                break
            Q = P[good]
            c = np.polyfit(Q[:, 1], Q[:, 0], 1 if len(Q) < 8 else deg)
            if len(Q) >= 8:
                r = np.abs(np.polyval(c, P[:, 1]) - P[:, 0])
                if (r <= 40).sum() >= 3:
                    P = P[r <= 40] if _ == 1 else P
        c = np.polyfit(P[:, 1], P[:, 0], deg if len(P) >= 8 else 1)
        ysm = np.linspace(P[:, 1].max(), P[:, 1].min(), 20)
        smooth = np.stack([np.polyval(c, ysm), ysm], 1)
        yl = self.lookahead * H
        yl = float(np.clip(yl, P[:, 1].min(), P[:, 1].max()))
        err = (np.polyval(c, yl) - W / 2) / (W / 2)
        head = float(np.polyval(np.polyder(c), yl))
        res = LaneResult(smooth, float(np.clip(err, -1, 1)), head, conf, bnds)
        self.last = res
        return res


def draw_overlay(frame, res, wheel, speed):
    out = frame.copy()
    for y, xl, xr in res.boundaries:
        for x in (xl, xr):
            if x is not None:
                cv2.circle(out, (int(x), int(y)), 3, (255, 200, 0), -1)
    if len(res.points) > 1:
        cv2.polylines(out, [res.points.astype(np.int32).reshape(-1, 1, 2)], False,
                      (0, 255, 255), 4, cv2.LINE_AA)
    H, W = out.shape[:2]
    cv2.putText(out, f"Wheel: {wheel:.0f}%", (int(W * 0.72), int(H * 0.80)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(out, f"Speed: {speed:.0f}%", (int(W * 0.72), int(H * 0.87)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2, cv2.LINE_AA)
    return out
