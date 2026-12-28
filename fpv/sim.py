"""Phase 1(b): pure-Python FPV simulator that mimics the real videos.

Tracks: "oval" (our own), "board1", "board2", "pink": the course boards, dashes traced from photos, and "yair": the
board Yair drew, with its real outer lines and dashes traced from his video (fpv/boards.json).  The board size is not known, so lengths are in "simulator cm": scaled until the lane
looks as wide as in the real videos.

Real setup (from Ex4_FPV videos, 848x478): white board, black solid lane edges and a
black dashed middle line, very low camera (~5 cm), looking forward with the horizon at
~53% of the image height, wide FOV (~100 deg).  The car drives in the lane between a solid
edge and the dashed middle line.

World units: cm.  Car: kinematic bicycle driven by Wheel (0-100, 50 = straight) and
Speed (0-100).  Rendering: ground-plane inverse perspective with cv2.remap (no 3D engine).
"""
import json
import math
import os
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


CAR_W = 6.0             # cm, car width in the same units
COLORS = {              # board, lines (BGR)
    "white": ((235, 235, 235), (20, 20, 20)),
    "pink": ((156, 129, 202), (30, 25, 35)),
    "dark": ((48, 42, 40), (225, 225, 225)),
}


def board_names():
    """All available track names: 'oval' plus every board stored in fpv/boards.json."""
    with open(os.path.join(os.path.dirname(__file__), "boards.json"), encoding="utf-8") as f:
        return ["oval"] + list(json.load(f).keys())


class Track:
    def __init__(self, shape="oval", colors="white", reverse=False):
        self.reverse = bool(reverse)
        self.outer = self.inner = self.dashes = None       # traced lines, if the board has them
        if shape == "oval":
            t = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
            self.lane, self.dash, self.period = LANE_W, 4.0, 10.0
            self.center = np.stack([80 * np.cos(t) - 3 * np.cos(2 * t), 45 * np.sin(t) - 4 * np.sin(2 * t)], 1)
        else:
            with open(os.path.join(os.path.dirname(__file__), "boards.json")) as f:
                b = json.load(f)[shape]
            self.lane, self.dash, self.period = b["lane"], b["dash"], b["period"]
            self.center = self._smooth_loop(np.array(b["points"]))
            if "outer" in b:
                self.outer, self.inner, self.dashes = (np.array(b[k]) for k in ("outer", "inner", "dashes"))
        if self.reverse:
            self.center = self.center[::-1].copy()
        d = np.roll(self.center, -1, 0) - np.roll(self.center, 1, 0)
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        self.tangent = d
        self.normal = np.stack([d[:, 1], -d[:, 0]], 1)    # left of travel direction (world y points down)
        self.length = np.linalg.norm(np.roll(self.center, -1, 0) - self.center, axis=1).sum()
        self._raster(*COLORS[colors])

    @staticmethod
    def _smooth_loop(p, n=2000):
        """Closed, evenly spaced, slightly smoothed curve through the traced dashes."""
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.roll(p, -1, 0) - p, axis=1))])
        q = np.vstack([p, p[:1]])
        t = np.linspace(0, s[-1], n, endpoint=False)
        c = np.stack([np.interp(t, s, q[:, 0]), np.interp(t, s, q[:, 1])], 1)
        m = int(5.0 / (s[-1] / n)) | 1                    # 5 cm moving average, twice
        for _ in range(2):
            c = np.stack([np.convolve(np.r_[c[-m:, k], c[:, k], c[:m, k]], np.ones(m) / m, "same")[m:-m]
                          for k in (0, 1)], 1)
        return c

    def _raster(self, board, line):
        m = 25.0
        sides = [self.center + self.normal * off for off in (self.lane, -self.lane)] if self.outer is None else \
            [self.outer, self.inner]
        allp = np.vstack(sides)
        self.x0, self.y0 = allp.min(0) - m
        w, h = ((allp.max(0) + m - (self.x0, self.y0)) / RES).astype(int)
        img = np.full((h, w, 3), 120, np.uint8)            # grey floor
        e = int((m - 4) / RES)
        cv2.rectangle(img, (e, e), (w - e, h - e), board, -1)
        th = max(1, int(round(LINE_W / RES)))

        def poly(pts):
            return self.to_px(pts).astype(np.int32).reshape(-1, 1, 2)
        for side in sides:                                 # solid edges
            cv2.polylines(img, [poly(side)], True, line, th, cv2.LINE_AA)
        self.img = img
        if self.dashes is not None:
            for a, b in self.dashes.reshape(-1, 2, 2):
                cv2.polylines(img, [poly(np.stack([a, b]))], False, line, th, cv2.LINE_AA)
            return
        n = len(self.center)
        s = np.arange(n) * self.length / n if self.period != 10.0 else np.concatenate(
            [[0], np.cumsum(np.linalg.norm(np.diff(self.center, axis=0), axis=1))])
        on = (s % self.period) < self.dash
        starts = np.nonzero(on & ~np.roll(on, 1))[0]
        for i in starts:                                   # dashed middle line
            j = i
            while j < n and on[j]:
                j += 1
            cv2.polylines(img, [poly(self.center[i:j])], False, line, th, cv2.LINE_AA)

    def to_px(self, pts):
        return np.stack([(pts[:, 0] - self.x0) / RES, (pts[:, 1] - self.y0) / RES], 1)

    def room(self, p, around):
        """cm from point p to the nearest outer line, negative outside the road."""
        if self.outer is None:
            return self.lane - abs(self.nearest(p, around)[1])
        p = (float(p[0]), float(p[1]))
        return min(cv2.pointPolygonTest(np.float32(self.outer), p, True), -cv2.pointPolygonTest(np.float32(self.inner), p, True))

    def nearest(self, p, around=None):
        """(index, signed distance from the dashed line, + = left); searches near index `around` if given."""
        n = len(self.center)
        ids = np.arange(n) if around is None else np.arange(around - n // 12, around + n // 12) % n
        i = int(ids[np.linalg.norm(self.center[ids] - p, axis=1).argmin()])
        return i, float(np.dot(p - self.center[i], self.normal[i]))


class Sim:
    """Wheel/Speed in -> FPV frame out."""
    WHEELBASE = 9.0
    MAX_STEER = math.radians(30)
    MAX_SPEED = 45.0      # cm/s at Speed=100
    STEER_TAU = 0.12      # s, steering servo lag
    SPEED_TAU = 0.25      # s, motor lag

    def __init__(self, fps=25.0, seed=0, track=None, target="middle", delay=0.0, top_speed=MAX_SPEED,
                 max_steer=None, physics=None, start_idx=0):
        self.physics = dict(physics) if physics else None
        if self.physics:
            delay = float(self.physics.get("delay", delay))
            top_speed = float(self.physics.get("top_speed", top_speed))
        self.max_steer = self.MAX_STEER if max_steer is None else math.radians(max_steer)
        self.track, self.top_speed = track or Track(), top_speed
        self.start_idx = int(start_idx) % len(self.track.center)
        self.late = round(delay * fps)                      # steps before a command reaches the car; like a late picture
        self.target = {"left": 0.5, "middle": 0.0, "right": -0.5}[target] * self.track.lane   # + = left
        self.dt = 1.0 / fps
        self.fps = fps
        self.rng = np.random.default_rng(seed)
        self._build_camera()
        self.reset()

    def reset(self, start_idx=None):
        tr = self.track
        if start_idx is not None:
            self.start_idx = int(start_idx) % len(tr.center)
        i0 = self.start_idx
        self.pos = tr.center[i0] + tr.normal[i0] * self.target
        self.yaw = math.atan2(*tr.tangent[i0][::-1])
        self.steer = 0.0
        self.v = 0.0
        self._waiting = [(50.0, 0.0)] * self.late
        self.t = 0.0
        self.laps = 0
        self.progress = 0
        self.travelled = 0.0
        self.off_track = False
        self.max_lat = 0.0
        self._last_idx = i0
        self._unwrapped = 0

    def _build_camera(self):
        fx = (W / 2) / math.tan(math.radians(HFOV_DEG / 2))
        cy = HORIZON * H
        self._top = int(cy) + 2                                           # first image row that shows the ground
        u, v = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(self._top, H, dtype=np.float32))
        self._fwd = np.float32(CAM_H * fx) / (v - np.float32(cy))         # forward distance
        self._rgt = (u - W / 2) / np.float32(fx) * self._fwd              # + = right
        # background above the horizon (flat room-like colors with a gradient)
        self._bg = np.repeat(np.repeat(np.linspace(170, 120, H).astype(np.uint8)[:, None, None], W, 1), 3, 2)
        self._noise = self.rng.normal(0, 3, (H + 64, W + 64)).astype(np.float32)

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
        img = self._bg.copy()
        img[self._top:] = cv2.remap(self.track.img, px, py, cv2.INTER_LINEAR, borderValue=(120, 120, 120))
        img = cv2.GaussianBlur(img, (5, 5), 0)
        # realism: brightness jitter and noise (a random window of one big noise image)
        gain = 0.92 + 0.08 * self.rng.random()
        a, b = self.rng.integers(0, 64, 2)
        noise = cv2.merge([self._noise[a:a + H, b:b + W]] * 3)
        return cv2.convertScaleAbs(cv2.scaleAdd(img.astype(np.float32), gain, noise))

    def step(self, wheel, speed):
        self._waiting.append((wheel, speed))
        wheel, speed = self._waiting.pop(0)
        wheel = min(100.0, max(0.0, wheel))
        speed = min(100.0, max(0.0, speed))
        dt = self.dt
        speed_scale = 1.0
        turn_drag = 0.0
        turn_boost_comp = 0.0
        yaw_noise_dps = 0.0
        if self.physics:
            bias = float(self.physics.get("trim_bias", 50.0))
            delta = wheel - bias
            if delta >= 0:
                ms = math.radians(float(self.physics.get("right_steer_deg", math.degrees(self.max_steer))))
            else:
                ms = math.radians(float(self.physics.get("left_steer_deg", math.degrees(self.max_steer))))
            x = delta / 50.0
            expo = float(self.physics.get("steer_expo", 0.0))
            if expo > 0.0:
                x = (1.0 - expo) * x + expo * x * abs(x)
            sat = max(0.2, float(self.physics.get("steer_sat", 1.0)))
            x = float(np.clip(x / sat, -1.0, 1.0)) if sat < 1.0 else float(np.clip(x, -1.2, 1.2))
            tgt_steer = x * ms
            speed_scale = float(self.physics.get("speed_scale", 1.0))
            turn_drag = max(0.0, float(self.physics.get("turn_drag", 0.0)))
            turn_boost_comp = max(0.0, float(self.physics.get("turn_boost_comp", 0.0)))
            yaw_noise_dps = max(0.0, float(self.physics.get("yaw_noise_dps", 0.0)))
        else:
            tgt_steer = (wheel - 50.0) / 50.0 * self.max_steer      # + = right
        self.steer += (tgt_steer - self.steer) * min(1.0, dt / self.STEER_TAU)
        net_drag = max(0.0, turn_drag - turn_boost_comp)
        drag_f = max(0.25, 1.0 - net_drag * min(1.0, abs(self.steer) / max(self.max_steer, 1e-3)))
        v_tgt = speed / 100.0 * self.top_speed * speed_scale * drag_f
        self.v += (v_tgt - self.v) * min(1.0, dt / self.SPEED_TAU)
        # y points down, so turning right = increasing yaw
        self.yaw += self.v / self.WHEELBASE * math.tan(self.steer) * dt
        if yaw_noise_dps > 0.0 and self.v > 0.5:
            self.yaw += math.radians(float(self.rng.normal(0.0, yaw_noise_dps))) * dt
        self.pos = self.pos + self.v * dt * np.array([math.cos(self.yaw), math.sin(self.yaw)])
        self.travelled += self.v * dt
        self.t += dt
        idx, lat = self.track.nearest(self.pos, self._last_idx)
        n = len(self.track.center)
        d_idx = (idx - self._last_idx + n // 2) % n - n // 2
        self._unwrapped += d_idx
        self.laps = self._unwrapped // n
        self._last_idx = idx
        self.progress = idx
        self.lateral = lat - self.target
        self.max_lat = max(self.max_lat, abs(self.lateral))
        front = self.pos + self.WHEELBASE * np.array([math.cos(self.yaw), math.sin(self.yaw)])
        # cm left between the car body and an outer line
        self.edge_gap = min(self.track.room(self.pos, idx), self.track.room(front, idx)) - CAR_W / 2
        if self.edge_gap < 0:
            self.off_track = True
        return self.off_track
