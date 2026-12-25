"""Controller: LaneResult -> (wheel %, speed %).  Wheel 50 = straight, >50 = right."""
import numpy as np


class Controller:
    """Steers at the point of the line a fixed distance ahead ("pure pursuit"), slower in bends."""

    def __init__(self, kp=120.0, kd=20.0, max_speed=70.0, min_speed=35.0, smooth=0.3, max_steer=30.0):
        self.kp, self.kd = kp * 30 / max_steer, kd * 30 / max_steer      # tuned for wheels that turn 30 degrees
        self.max_speed, self.min_speed = max_speed, min_speed
        self.smooth = smooth
        self.prev_err = 0.0
        self.wheel = 50.0
        self.speed = min_speed

    def step(self, res):
        if res.confidence == 0.0:
            # lost the lane: keep steering, slow down
            self.speed = self.min_speed
            return self.wheel, self.speed
        raw = 50.0 + self.kp * res.error + self.kd * (res.error - self.prev_err)
        self.prev_err = res.error
        self.wheel = float(self.smooth * self.wheel + (1 - self.smooth) * np.clip(raw, 0, 100))
        turn = abs(self.wheel - 50) / 50.0
        target = self.max_speed - (self.max_speed - self.min_speed) * min(1.0, turn * 1.5)
        if res.confidence < 0.4:
            target = min(target, self.min_speed)
        self.speed = float(np.clip(0.7 * self.speed + 0.3 * target, 0, 100))
        return self.wheel, self.speed
