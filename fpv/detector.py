"""LaneDetector: FPV frame -> line to drive along (classical OpenCV, no training).

The road is solid line + dashed middle line + solid line.  We look at the ground from above
(using the known camera height and angle) and search for the arc whose middle is dashed and whose
two sides, one lane width away, are solid.  Fitting the three lines together keeps the result on
one road when other parts of the track are in view.  Works for dark lines on a light board and for
light lines on a dark mat.
"""
from dataclasses import dataclass, field
import math
import cv2
import numpy as np

W, H = 848, 478                       # all geometry below is for this frame size
HORIZON, HFOV_DEG, CAM_H = 0.53, 100.0, 5.4       # camera, same values as the simulator (cm)
F = (W / 2) / math.tan(math.radians(HFOV_DEG / 2))
CY = HORIZON * H
ROW = 382                             # image row where `dash_x` is measured
CAM_FWD, LOOKAHEAD = 6.0, 18.0        # cm, camera in front of the rear axle; distance of the point we steer at

CELL = 0.25                           # cm per pixel of the top view
X_MAX, Z_MIN, Z_MAX = 32.0, 8.0, 40.0
BW, BH = int(2 * X_MAX / CELL), int((Z_MAX - Z_MIN) / CELL)
Z_REF = CAM_H * F / (ROW - CY)        # ground distance of ROW, about 15 cm

S = np.arange(-9.0, 21.0, 1.5)        # cm along the road, 0 = next to the reference point
WEIGHT = np.where(S > 12, 0.5, 1.0)
DASH_MAX = 10.5                       # cm; a longer mark is a solid line
DASH_FILL = 0.55                      # share of the dashed line that is painted, after softening
BEHIND_LINE = 25.0                     # score lost for each solid line between the car and the road
LANE_MIN, LANE_MAX = 7.0, 17.0        # cm; the white board has about 9, the printed mat about 14.5


@dataclass
class LaneResult:
    points: np.ndarray            # (N,2) image points of the line to follow, near -> far
    error: float                  # sine of the angle to the line's point LOOKAHEAD cm in front, -1..1 (+ = right)
    confidence: float             # 0..1, share of the expected lines really seen
    boundaries: list = field(default_factory=list)   # image polylines of the two solid lines
    dash_x: float = 0.0           # x of the dashed line at ROW
    ground: np.ndarray = None     # (N,2) the line to follow on the ground: cm right of and ahead of the rear axle


def _to_image(x, z):
    return W / 2 + F * x / z, CY + CAM_H * F / z


def _arc(p, side, s):
    """Ground points (x, z) of the line `side` cm right of the road middle. p = (d, angle, curvature)."""
    d, a, k = (np.asarray(v)[..., None] for v in p)
    k = np.where(np.abs(k) < 1e-5, 1e-5, k)
    t = a + k * s
    x = d * np.cos(a) + (np.cos(a) - np.cos(t)) / k + side * np.cos(t)
    z = Z_REF - d * np.sin(a) + (np.sin(t) - np.sin(a)) / k - side * np.sin(t)
    return x, z


def aim(ground):
    """Sine of the angle to the point of the line LOOKAHEAD cm in front of the rear axle (+ = right)."""
    dist = np.hypot(*ground.T)
    i = int(np.argmin(dist))                                               # closest point, then go forward
    i += int(np.argmax(dist[i:] >= LOOKAHEAD)) if dist[-1] >= LOOKAHEAD else len(dist) - 1 - i
    return float(ground[i, 0] / max(dist[i], 1e-6))


class LaneDetector:
    def __init__(self, target="middle"):
        self.offset = {"left": -0.5, "middle": 0.0, "right": 0.5}[target]     # in lane widths
        gx, gz = np.meshgrid((np.arange(BW) + 0.5) * CELL - X_MAX, Z_MAX - (np.arange(BH) + 0.5) * CELL)
        u, v = _to_image(gx, gz)
        self._mx, self._my = u.astype(np.float32), v.astype(np.float32)
        self._seen = ((u >= 0) & (u < W) & (v < H)).astype(np.uint8)
        inner = cv2.erode(cv2.copyMakeBorder(self._seen, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                          np.ones((5, 5), np.uint8))[1:-1, 1:-1]
        self._inner, self._rim = inner > 0, (inner > 0) & (cv2.erode(inner, np.ones((3, 3), np.uint8)) == 0)
        self._seen = cv2.copyMakeBorder(self._seen, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        self._rng = np.random.default_rng(0)
        self.reset()

    def reset(self):
        self.fit, self.dark, self.conf, self.n = None, True, 0.0, 0

    # ---- top view -------------------------------------------------------
    def _channels(self, frame):
        """Top view -> {dark lines?: ((dashes, solid lines, solid or cut-off lines), dash centres in cm)}."""
        top = cv2.remap(cv2.GaussianBlur(frame, (3, 3), 0), self._mx, self._my, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        gray = cv2.cvtColor(top, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(top, cv2.COLOR_BGR2HSV)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        out = {}
        for dark in (True, False):
            thin = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT if dark else cv2.MORPH_TOPHAT, ker) > 35
            colour = np.zeros_like(thin)
            if not dark:
                thin &= (hsv[..., 1] < 90) & (gray > 0.55 * np.percentile(gray[self._inner], 99.5))   # skips grey arrows
                colour = (hsv[..., 1] > 110) & (hsv[..., 2] > 90) & self._inner   # kerbs, grass, yellow blocks: road edge
            thin = (thin & self._inner).astype(np.uint8)
            n, lab, st, mid = cv2.connectedComponentsWithStats(thin)
            size = np.hypot(st[:, 2], st[:, 3]) * CELL
            short = size < DASH_MAX
            big_enough = st[:, 4] * CELL * CELL > 0.4
            cut = np.zeros(n, bool)                       # touches the edge of the view: could be either kind
            cut[np.unique(lab[self._rim])] = True
            is_dash, is_solid, maybe_solid = short & big_enough, ~short, ~short | cut
            is_dash[0] = is_solid[0] = maybe_solid[0] = False
            near_colour = cv2.dilate(colour.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            kerb = colour | (thin.astype(bool) & near_colour)
            maps = tuple(self._soft(m) for m in (is_dash[lab] & ~near_colour, is_solid[lab] | kerb,
                                                 maybe_solid[lab] | kerb))
            mid = mid[is_dash]
            out[dark] = maps, np.stack([(mid[:, 0] + 0.5) * CELL - X_MAX, Z_MAX - (mid[:, 1] + 0.5) * CELL], 1)
        return out

    @staticmethod
    def _soft(m):
        m = cv2.GaussianBlur(cv2.dilate(m.astype(np.float32), np.ones((3, 3), np.uint8)), (5, 5), 0)
        return cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0).ravel()

    # ---- fit ------------------------------------------------------------
    def _indices(self, p):
        """Top-view cell of every sample: rows = middle, left, right, then four lines inside the lanes."""
        w = p[3][:, None]
        out = []
        for side in (0 * w, -w, w, -w / 2, w / 2, -w / 4, w / 4):
            x, z = _arc(p[:3], side, S)
            c = np.clip(np.floor((x + X_MAX) / CELL) + 1, 0, BW + 1).astype(np.int32)
            r = np.clip(np.floor((Z_MAX - z) / CELL) + 1, 0, BH + 1).astype(np.int32)
            out.append(r * (BW + 2) + c)
        return np.stack(out)

    def _score(self, idx, p, maps):
        dash, solid, edge = maps
        seen = self._seen.ravel()[idx] * WEIGHT
        n = seen.sum(-1) + 1e-6                                            # (7, candidates)
        hit_d = (dash[idx[0]] * seen[0]).sum(-1)
        hit_s = (solid[idx] * seen).sum(-1)
        hit_s[1:3] = (edge[idx[1:3]] * seen[1:3]).sum(-1)
        f_dash = np.minimum(hit_d / n[0] / DASH_FILL, 1.0)
        ev = n[0] * (2.4 * f_dash - 1.2) - 1.5 * hit_s[0]
        ev += (1.4 * hit_s[1:3] - 0.6 * n[1:3]).sum(0)
        ev -= 0.8 * hit_s[3:].sum(0) + 1.0 * (dash[idx[3:]] * seen[3:]).sum(-1).sum(0)
        ev -= 60 * np.abs(p[2])                                            # prefer gentle bends
        ev -= 2.0 * np.maximum(np.abs(p[0]) - 8, 0)                        # the car is on this road, not the next one
        ev -= BEHIND_LINE * self._lines_between(p, solid)
        return ev, f_dash, hit_s[1:3] / n[1:3], n

    @staticmethod
    def _lines_between(p, solid):
        """Number of solid lines on the way from the car to the nearest visible point of road p."""
        x, z = _arc(p[:3], 0.0, S)
        far = np.hypot(x, z - Z_MIN) + 1e3 * ((z < Z_MIN) | (np.abs(x) * F > z * W / 2))
        i = far.argmin(-1)[..., None]
        x, z = np.take_along_axis(x, i, -1), np.take_along_axis(z, i, -1)
        t = np.linspace(0.0, 0.9, 40)
        c = np.clip(np.floor((x * t + X_MAX) / CELL) + 1, 0, BW + 1).astype(np.int32)
        r = np.clip(np.floor((Z_MAX - Z_MIN - (z - Z_MIN) * t) / CELL) + 1, 0, BH + 1).astype(np.int32)
        on = solid[r * (BW + 2) + c]
        # the first line counts by its strength, further ones when they are clear
        more = ((on[..., 1:] > 0.5) & (on[..., :-1] <= 0.5)).sum(-1) - 1
        return np.minimum(on.max(-1) / 0.6, 1.0) + np.maximum(more, 0)

    @staticmethod
    def _seeds(dots):
        """Candidate roads through every pair of neighbouring dashes, for a few bends and lane widths."""
        i, j = np.nonzero(np.triu(np.ones((len(dots), len(dots))), 1))
        gap = np.hypot(*(dots[j] - dots[i]).T)
        near = (gap > 3) & (gap < 20)
        a, b = dots[i[near]], dots[j[near]]
        if not len(a):
            return np.zeros((4, 0))
        ang = np.arctan2(b[:, 0] - a[:, 0], b[:, 1] - a[:, 1])
        ang = (ang + np.pi / 2) % np.pi - np.pi / 2                         # always pointing away from the car
        m = (a + b) / 2
        out = []
        for k in (-0.07, -0.04, -0.015, 0.0, 0.015, 0.04, 0.07):
            along = -(m[:, 0] * np.sin(ang) + (m[:, 1] - Z_REF) * np.cos(ang))      # from the pair to the reference point
            t = np.clip(ang + k * along, -1.45, 1.45)
            kk = k if k else 1e-5
            x = m[:, 0] + (np.cos(ang) - np.cos(ang + kk * along)) / kk
            z = m[:, 1] + (np.sin(ang + kk * along) - np.sin(ang)) / kk
            d = x * np.cos(t) - (z - Z_REF) * np.sin(t)
            out += [np.stack([d, t, np.full_like(d, k), np.full_like(d, w)]) for w in (8.0, 10.0, 14.5)]
        return np.concatenate(out, 1)

    def _search(self, channel, start):
        """Best road near `start` (or through any pair of dashes if None) -> (score, params)."""
        maps, dots = channel
        if start is None:
            seeds = self._seeds(dots)
            if not seeds.shape[1]:
                return -np.inf, None
            ev = self._score(self._indices(seeds), seeds, maps)[0]
            seeds = seeds[:, np.argsort(ev)[-8:]]
        else:
            seeds = start[:, None]
        for spread in ((1.2, 0.12, 0.012, 0.8), (0.5, 0.05, 0.006, 0.4), (0.2, 0.02, 0.003, 0.2)):
            noise = self._rng.normal(size=(4, seeds.shape[1], 240 // seeds.shape[1])) * np.array(spread)[:, None, None]
            noise[..., 0] = 0
            p = (seeds[..., None] + noise).reshape(4, -1)
            p[1] = np.clip(p[1], -1.45, 1.45)
            p[2] = np.clip(p[2], -0.09, 0.09)
            p[3] = np.clip(p[3], LANE_MIN, LANE_MAX)
            ev = self._score(self._indices(p), p, maps)[0]
            seeds = p[:, np.argsort(ev)[-3:]]
        return float(ev.max()), seeds[:, -1]

    def _confidence(self, p, maps, known):
        """Share of the lines in view that are there; a `known` road may be followed by one of its lines alone."""
        _, f_dash, f_side, n = self._score(self._indices(p[:, None]), p[:, None], maps)
        parts = [(f_dash[0], n[0, 0])] + [(f_side[i, 0], n[i + 1, 0]) for i in (0, 1)]
        parts = [(min(1.0, f / 0.8), m) for f, m in parts if m > 5]
        if len(parts) == 1 and known:
            return 0.6 * parts[0][0]
        return sum(f * m for f, m in parts) / sum(m for _, m in parts) if len(parts) > 1 else 0.0

    # ---- main -----------------------------------------------------------
    def detect(self, frame):
        h0, w0 = frame.shape[:2]
        if (w0, h0) != (W, H):
            frame = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        ch = self._channels(frame)
        self.n += 1
        lost = self.fit is None or self.conf < 0.4
        cands = []
        if self.fit is not None:                                           # also when lost: it may come back into view
            ev, p = self._search(ch[self.dark], self.fit)
            cands.append((ev + (0 if lost else 4), p, self.dark, True))    # small bonus for staying on the same road
        if lost or self.n % 5 == 0:
            cands += [(*self._search(ch[d], None), d, False) for d in ((True, False) if lost else (self.dark,))]
        kept = []
        for ev, p, dark, known in (c for c in cands if c[1] is not None):
            lines = self._lines_between(p[:, None], ch[dark][0][1])[0]
            conf = self._confidence(p, ch[dark][0], known)
            # behind two solid lines it is another road; behind one too, as long as our own road is still there
            if lines < 2 and (known or lines < 0.8 or not (kept and kept[0][3] >= 0.4)):
                kept.append((ev, p, dark, conf))
        _, p, dark, self.conf = max(kept, key=lambda c: c[0], default=(0, None, self.dark, 0.0))
        if self.conf >= 0.25:
            self.fit, self.dark = p, dark
        else:
            self.conf = 0.0
        return self._result(w0 / W, h0 / H)

    def _result(self, sx, sy):
        if self.fit is None:
            return LaneResult(np.zeros((0, 2)), 0.0, 0.0)
        p, w = self.fit[:3], self.fit[3]
        line = [self._polyline(p, o, sx, sy) for o in (self.offset * w, -w, w)]
        x, z = _arc(p, self.offset * w, np.arange(-20.0, 40.0, 0.5))
        ground = np.stack([x, z + CAM_FWD], 1)
        return LaneResult(line[0], aim(ground), self.conf, line[1:], self._dash_x(p) * sx, ground)

    @staticmethod
    def _polyline(p, side, sx, sy):
        x, z = _arc(p, side, np.arange(-12.0, 21.0, 1.0))
        ok = z > Z_MIN
        u, v = _to_image(x[ok], z[ok])
        return np.stack([u * sx, v * sy], 1)

    @staticmethod
    def _dash_x(p):
        """x of the dashed line where it crosses ROW (nearest approach if it does not)."""
        x, z = _arc(p, 0.0, np.arange(-30.0, 30.0, 0.5))
        x, z = x[z > 3], z[z > 3]
        i = int(np.argmin(np.abs(z - Z_REF) + 0.02 * np.abs(x)))
        i = min(max(i, 1), len(x) - 2)
        u, v = _to_image(x[i - 1:i + 2], z[i - 1:i + 2])
        dv = v[2] - v[0]
        slope = np.clip((u[2] - u[0]) / dv, -8, 8) if abs(dv) > 1e-3 else 0.0
        return float(u[1] + (ROW - v[1]) * slope)


def draw_overlay(frame, res, wheel, speed):
    out = frame.copy()
    for line in res.boundaries:
        if len(line) > 1:
            cv2.polylines(out, [line.astype(np.int32).reshape(-1, 1, 2)], False, (255, 200, 0), 1, cv2.LINE_AA)
    if len(res.points) > 1:
        cv2.polylines(out, [res.points.astype(np.int32).reshape(-1, 1, 2)], False,
                      (0, 255, 255), 4, cv2.LINE_AA)
    h, w = out.shape[:2]
    k = h / 478
    cv2.putText(out, f"Wheel: {wheel:.0f}%", (int(w * 0.72), int(h * 0.80)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8 * k, (0, 255, 0), max(1, round(2 * k)), cv2.LINE_AA)
    cv2.putText(out, f"Speed: {speed:.0f}%", (int(w * 0.72), int(h * 0.87)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8 * k, (0, 255, 0), max(1, round(2 * k)), cv2.LINE_AA)
    return out
