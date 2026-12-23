"""Phase 1(b): pure-Python FPV simulator that mimics the real videos.

Real setup (from Ex4_FPV videos, 848x478): white board, black solid lane edges and a
black dashed middle line, very low camera (~5 cm), looking forward with the horizon at
~53% of the image height, wide FOV (~100 deg).  The car drives in the lane between a solid
edge and the dashed middle line.

World units: cm.  Car: kinematic bicycle driven by Wheel (0-100, 50 = straight) and
Speed (0-100).  Rendering: ground-plane inverse perspective with cv2.remap (no 3D engine).
"""
import math
import cv2
import numpy as np

W, H = 848, 478
HORIZON = 0.53
HFOV_DEG = 100.0
CAM_H = 5.4            # cm
LANE_W = 10.0          # cm, one lane
RES = 0.25             # cm per world pixel
LINE_W = 0.9           # cm, black line width
CAM_FWD = 6.0          # camera is this far ahead of the rear axle


class Track:
    def __init__(self):
        t = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
        # closed loop with an S-bend (all curves wider than the car's turning radius)
        x = 80 * np.cos(t) - 3 * np.cos(2 * t)
        y = 45 * np.sin(t) - 4 * np.sin(2 * t)
        self.center = np.stack([x, y], 1)                 # road middle (dashed line)
        d = np.gradient(self.center, axis=0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.tangent = d
        self.normal = np.stack([d[:, 1], -d[:, 0]], 1)    # left of travel direction (world y points down)
        self.lane_center = self.center + self.normal * LANE_W / 2   # car's lane (left lane)
        seg = np.linalg.norm(np.diff(np.vstack([self.center, self.center[:1]]), axis=0), axis=1)
        self.length = seg.sum()
        self.min_radius = self._min_radius()
        self._raster()

    def _min_radius(self):
        p = self.lane_center
        d1 = np.gradient(p, axis=0)
        d2 = np.gradient(d1, axis=0)
        k = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / (np.linalg.norm(d1, axis=1) ** 3 + 1e-9)
        return 1.0 / k.max()

    def _raster(self):
        m = 40.0
        allp = np.vstack([self.center + self.normal * LANE_W, self.center - self.normal * LANE_W])
        self.x0, self.y0 = allp[:, 0].min() - m, allp[:, 1].min() - m
        w = int((allp[:, 0].max() + m - self.x0) / RES)
        h = int((allp[:, 1].max() + m - self.y0) / RES)
        img = np.full((h, w), 120, np.uint8)               # grey floor
        cv2.rectangle(img, (int(15 / RES), int(15 / RES)), (w - int(15 / RES), h - int(15 / RES)), 235, -1)  # white board
        th = max(1, int(round(LINE_W / RES)))

        def poly(pts):
            return self.to_px(pts).astype(np.int32).reshape(-1, 1, 2)
        for off in (+LANE_W, -LANE_W):                     # solid edges
            cv2.polylines(img, [poly(self.center + self.normal * off)], True, 20, th, cv2.LINE_AA)
        # dashed middle line: 4 cm dash, 6 cm gap
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.center, axis=0, append=self.center[:1]), axis=1))])
        on = (s % 10.0) < 4.0
        i = 0
        n = len(self.center)
        while i < n:
            if on[i]:
                j = i
                while j < n and on[j]:
                    j += 1
                cv2.polylines(img, [poly(self.center[i:min(j + 1, n)])], False, 20, th, cv2.LINE_AA)
                i = j
            else:
                i += 1
        self.img = img

    def to_px(self, pts):
        return np.stack([(pts[:, 0] - self.x0) / RES, (pts[:, 1] - self.y0) / RES], 1)

    def nearest(self, p):
        """(index, signed lateral offset from the car's lane center (+ = left), progress index)"""
        d = np.linalg.norm(self.lane_center - p, axis=1)
        i = int(d.argmin())
        lat = float(np.dot(p - self.lane_center[i], self.normal[i]))
        return i, lat


class Sim:
    """Wheel/Speed in -> FPV frame out."""
    WHEELBASE = 9.0
    MAX_STEER = math.radians(30)
    MAX_SPEED = 45.0      # cm/s at Speed=100
    STEER_TAU = 0.12      # s, steering servo lag
    SPEED_TAU = 0.25      # s, motor lag

    def __init__(self, fps=25.0, seed=0, track=None):
        self.track = track or Track()
        self.dt = 1.0 / fps
        self.fps = fps
        self.rng = np.random.default_rng(seed)
        self._build_camera()
        self.reset()

    def reset(self):
        tr = self.track
        i0 = 0
        self.pos = tr.lane_center[i0].copy()
        self.yaw = math.atan2(*tr.tangent[i0][::-1])
        self.steer = 0.0
        self.v = 0.0
        self.t = 0.0
        self.laps = 0
        self.progress = 0
        self.travelled = 0.0
        self.off_track = False
        self.max_lat = 0.0
        self._last_idx = i0

    def _build_camera(self):
        fx = (W / 2) / math.tan(math.radians(HFOV_DEG / 2))
        cy = HORIZON * H
        u, v = np.meshgrid(np.arange(W), np.arange(H))
        below = v > cy + 1.0
        z = np.where(below, CAM_H * fx / np.maximum(v - cy, 1e-3), 1e4)   # forward distance
        lat = (u - W / 2) / fx * z                                       # + = right
        self._fwd, self._rgt, self._below = z, lat, below
        # sky / background above the horizon (flat room-like colors with a gradient)
        bg = np.zeros((H, W, 3), np.uint8)
        grad = np.linspace(170, 120, H).astype(np.uint8)[:, None]
        bg[:] = grad[..., None]
        self._bg = bg
        self._bg_gray = np.ascontiguousarray(bg[..., 0])

    def _camera_pos(self):
        return self.pos + CAM_FWD * np.array([math.cos(self.yaw), math.sin(self.yaw)])

    def render(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        cam = self._camera_pos()
        # world coords match the raster (y points down): forward (c,s), right (-s,c)
        wx = cam[0] + self._fwd * c - self._rgt * s
        wy = cam[1] + self._fwd * s + self._rgt * c
        px = ((wx - self.track.x0) / RES).astype(np.float32)
        py = ((wy - self.track.y0) / RES).astype(np.float32)
        floor = cv2.remap(self.track.img, px, py, cv2.INTER_LINEAR, borderValue=120)
        # grayscale pipeline (all 3 channels were identical), expanded to BGR at the end
        gray = np.where(self._below, floor, self._bg_gray)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        # realism: brightness jitter and noise
        gain = 0.92 + 0.08 * self.rng.random()
        noise = self.rng.standard_normal(gray.shape, dtype=np.float32) * 3.0
        gray = cv2.convertScaleAbs(gray.astype(np.float32) * gain + noise)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def step(self, wheel, speed):
        wheel = min(100.0, max(0.0, wheel))
        speed = min(100.0, max(0.0, speed))
        dt = self.dt
        tgt_steer = (wheel - 50.0) / 50.0 * self.MAX_STEER      # + = right
        self.steer += (tgt_steer - self.steer) * min(1.0, dt / self.STEER_TAU)
        self.v += (speed / 100.0 * self.MAX_SPEED - self.v) * min(1.0, dt / self.SPEED_TAU)
        # y points down, so turning right = increasing yaw
        self.yaw += self.v / self.WHEELBASE * math.tan(self.steer) * dt
        self.pos = self.pos + self.v * dt * np.array([math.cos(self.yaw), math.sin(self.yaw)])
        self.travelled += self.v * dt
        self.t += dt
        idx, lat = self.track.nearest(self.pos)
        n = len(self.track.lane_center)
        if self._last_idx > 0.9 * n and idx < 0.1 * n:
            self.laps += 1
        self._last_idx = idx
        self.progress = idx
        self.max_lat = max(self.max_lat, abs(lat))
        self.lateral = lat
        if abs(lat) > LANE_W / 2 - 0.5:            # wheels over the line
            self.off_track = True
        return self.off_track
