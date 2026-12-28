"""Controller: LaneResult -> (wheel %, speed %).  Wheel 50 = straight, >50 = right."""
import math
import numpy as np

BEND_RAD = 0.40          # rad of upcoming road bend that calls for full bend slowdown
FAR_SLOW = 2.0           # how strongly the road offset 30 cm ahead slows the car
STRAIGHT_TOL = 0.22      # ignore small straight-line jitter so straights reach full max_speed
BRAKE_GAIN = 2.4         # smooth proportional throttle lift-off when dropping speed into a bend
BRAKE_FLOOR = 0.78       # never lift off below this share of min_speed (avoids stalling in turns)
MAX_DW = 9.0             # max steering change per step (cuts single-frame twitch spikes)


def _road_ahead(ground):
    """(far_err at ~30 cm along the road, bend angle in rad between near and far tangents)."""
    if ground is None or len(ground) < 6:
        return 0.0, 0.0
    i0 = int(np.argmin(np.hypot(*ground.T)))
    g = ground[i0:]
    if len(g) < 4:
        return 0.0, 0.0
    s = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(g[:, 0]), np.diff(g[:, 1])))])

    def at(ds):
        return g[min(int(np.searchsorted(s, ds)), len(g) - 1)]

    p0, p12, p20, p30, p34 = at(4.0), at(12.0), at(20.0), at(30.0), at(34.0)
    d30 = math.hypot(p30[0], p30[1])
    far_err = float(p30[0] / max(d30, 1e-6)) if p30[1] > 0 else float(np.sign(p30[0]))
    a_near = math.atan2(p12[0] - p0[0], p12[1] - p0[1])
    a_far = math.atan2(p34[0] - p20[0], p34[1] - p20[1])
    bend = (a_far - a_near + math.pi) % (2 * math.pi) - math.pi
    for s1, s2 in ((34.0, 46.0), (44.0, 56.0)):
        if s[-1] >= s2 - 2.0:
            pa, pb = at(s1), at(s2)
            af = math.atan2(pb[0] - pa[0], pb[1] - pa[1])
            b2 = (af - a_near + math.pi) % (2 * math.pi) - math.pi
            if abs(b2) > abs(bend):
                bend = b2
    return far_err, bend


class Controller:
    """Steers at the point of the line a fixed distance ahead ("pure pursuit"), slower in bends."""

    def __init__(self, kp=120.0, kd=18.0, max_speed=70.0, min_speed=35.0, smooth=0.40, max_steer=30.0):
        self.kp, self.kd = kp * 30 / max_steer, kd * 30 / max_steer      # tuned for wheels that turn 30 degrees
        self.max_speed, self.min_speed = max_speed, min_speed
        self.smooth = smooth
        self.prev_err = 0.0
        self.wheel = 50.0
        self.speed = min_speed
        self._cruise = min_speed

    def step(self, res, steer_ff=0.0, pace_hint=None, pace_alpha=0.0):
        if res.confidence == 0.0:
            # lost the lane: keep steering, slow down
            self.speed = self._cruise = self.min_speed
            return self.wheel, self.speed
        self._cruise = min(self._cruise, self.max_speed)
        raw = 50.0 + self.kp * res.error + self.kd * (res.error - self.prev_err) + float(steer_ff)
        self.prev_err = res.error
        tgt_w = float(self.smooth * self.wheel + (1 - self.smooth) * np.clip(raw, 0, 100))
        self.wheel = float(np.clip(tgt_w, self.wheel - MAX_DW, self.wheel + MAX_DW))
        slow = abs(self.wheel - 50) / 50.0 * 1.5
        if res.ground is not None and len(res.ground) >= 6:
            far_err, bend = _road_ahead(res.ground)
            slow = max(slow, abs(bend) / BEND_RAD, abs(far_err) * FAR_SLOW)
        slow = max(0.0, (slow - STRAIGHT_TOL) / (1.0 - STRAIGHT_TOL))
        target = self.max_speed - (self.max_speed - self.min_speed) * min(1.0, slow)
        if pace_hint is not None and pace_alpha > 0.0:
            p = float(np.clip(pace_hint, 0.0, 1.0))
            a = float(np.clip(pace_alpha, 0.0, 1.0))
            map_spd = self.min_speed + p * (self.max_speed - self.min_speed)
            target = (1.0 - a) * target + a * map_spd
        if res.confidence < 0.4:
            target = min(target, self.min_speed)
        if target < self._cruise:
            drop = self._cruise - target
            self._cruise = 0.80 * self._cruise + 0.20 * target
            out = target - BRAKE_GAIN * max(0.0, drop - 2.0)
            self.speed = float(np.clip(max(BRAKE_FLOOR * self.min_speed, out), 0, 100))
        else:
            self._cruise = 0.7 * self._cruise + 0.3 * target
            self.speed = float(np.clip(0.70 * self.speed + 0.30 * self._cruise, 0, 100))
        return self.wheel, self.speed
