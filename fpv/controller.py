"""Controller: LaneResult -> (wheel %, speed %).  Wheel 50 = straight, >50 = right."""
import numpy as np


class Controller:
    def __init__(self, kp=70.0, kh=25.0, kd=20.0, max_speed=100.0, min_speed=95.0, smooth=0.5):
        self.kp, self.kh, self.kd = kp, kh, kd
        self.max_speed, self.min_speed = max_speed, min_speed
        self.smooth = smooth
        self.prev_err = 0.0
        self.wheel = 50.0
        self.speed = min_speed

    def step(self, res):
        if res.confidence == 0.0 and len(res.points) == 0:
            # lost the lane: keep steering, slow down
            self.speed = self.min_speed
            return self.wheel, self.speed
        d_err = res.error - self.prev_err
        self.prev_err = res.error
        raw = 50.0 + self.kp * res.error + self.kh * res.heading + self.kd * d_err
        raw = float(np.clip(raw, 0, 100))
        self.wheel = self.smooth * self.wheel + (1 - self.smooth) * raw
        turn = abs(self.wheel - 50) / 50.0
        target = self.max_speed - (self.max_speed - self.min_speed) * min(1.0, turn * 1.5)
        if res.confidence < 0.4:
            target = min(target, self.min_speed)
        self.speed = 0.7 * self.speed + 0.3 * target
        return float(np.clip(self.wheel, 0, 100)), float(np.clip(self.speed, 0, 100))
