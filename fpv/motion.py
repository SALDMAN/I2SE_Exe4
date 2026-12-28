"""How far the car has moved since the picture was taken, worked out from the commands we sent.

The picture reaches us late, so the line has to be moved to where the car is now before we steer.
Lengths are in the detector's cm (camera 5.4 cm high), not real cm.
"""
from dataclasses import replace
import math
import numpy as np
from fpv.controller import _road_ahead
from fpv.detector import aim
from fpv.sim import Sim

STEP = 0.04            # s, longest step of the motion estimate
JUMP = 0.3             # the line's `error` cannot change this much between two pictures: another road was found
REMEMBER_S, REMEMBER_CM = 0.8, 12.0      # the remembered road is trusted over the picture for this long and this far,
FORGET_S = 3.0                           # but never longer than this


def _seen_after(ground, moved):
    x, z, yaw = moved
    c, s = math.cos(yaw), math.sin(yaw)
    return (ground - (x, z)) @ np.array([[c, s], [-s, c]])


def _heading(ground):
    """Direction of the road near its closest point to the car (rad, 0 = straight ahead)."""
    i = int(np.argmin(np.hypot(*ground.T)))
    a, b = ground[max(0, i - 2)], ground[min(len(ground) - 1, i + 4)]
    return math.atan2(b[0] - a[0], b[1] - a[1])


def adaptive_skip(res, wheel, v_cms, delay=0.0, max_skip=2, far_active=False, dt=0.04, omega_dps=0.0):
    """How many upcoming camera frames can safely skip detection without missing turns or blinding governor.

    Skips up to `max_skip - 1` frames on clean straights and at most 1 frame on steady gentle curves.
    Immediately returns 0 (100% full frame rate) on sharp turns, far-horizon bends, rapid yaw
    (|omega_dps| >= 18 deg/s), low confidence, or high speed*delay.
    """
    if max_skip <= 1 or res is None or res.confidence < 0.76 or far_active or abs(omega_dps) >= 16.0:
        return 0
    spare = max(0.0, 1.0 - float(v_cms) * float(delay) / 34.0)
    if spare < 0.22:
        return 0
    step_cm = max(0.35, float(v_cms) * dt)
    far_err, bend = _road_ahead(res.ground) if (res.ground is not None and len(res.ground) >= 6) else (0.0, 0.0)
    steer = abs(wheel - 50.0)
    if (res.confidence >= 0.85 and steer < 12.0 and abs(res.error) < 0.10
            and abs(bend) < 0.18 and abs(far_err) < 0.14 and abs(omega_dps) < 9.0):
        blind_cm = 4.2 * spare
        return min(max_skip - 1, int(blind_cm / step_cm))
    if steer < 24.0 and abs(res.error) < 0.18 and abs(bend) < 0.32 and abs(far_err) < 0.18:
        blind_cm = 2.0 * spare
        return min(1, max_skip - 1, int(blind_cm / step_cm))
    return 0


class Motion:
    def __init__(self, delay, top_speed=Sim.MAX_SPEED, max_steer=math.degrees(Sim.MAX_STEER)):
        self.delay, self.top_speed, self.max_steer = delay, top_speed, math.radians(max_steer)
        self.commands = [(-math.inf, 50.0, 0.0)]        # (time, wheel, speed), the first one is in force at self.time
        self.time, self.steer, self.v = None, 0.0, 0.0  # the car when the newest picture was taken
        self.road, self.seen, self.since = None, -math.inf, 0.0          # last believed line, as seen from the car at self.time

    def sent(self, wheel, speed, now):
        if self.time is None:
            self.time = now - self.delay
        self.commands.append((now, wheel, speed))
        self._forget(now - self.delay)

    def moved(self, now):
        """(right, ahead, turn to the right) of the car during the last `delay` seconds; cm and radians."""
        if self.time is None or self.delay <= 0:
            return 0.0, 0.0, 0.0
        self._forget(now - self.delay)
        return self._run(now)[2:]

    def predict(self, res, now):
        """Project the last detected road to where the car is at `now` (used on skipped camera frames)."""
        if res is None or res.confidence == 0.0 or self.road is None:
            return res
        if self.delay <= 0:
            if self.time is None:
                return res
            self._forget(now)
            return replace(res, ground=self.road, error=aim(self.road))
        moved = self.moved(now)
        ground = _seen_after(self.road, moved)
        return replace(res, ground=ground, error=aim(ground))

    def correct(self, res, now):
        """The same road, seen from where the car is now.

        In sharp bends the detector can lose the road and then find another one.  For a moment we then
        follow the road we remember, at low confidence so that the car slows down.
        """
        if self.delay <= 0:
            if res.confidence >= 0.4 and res.ground is not None:
                self.road, self.seen, self.since = res.ground, now, 0.0
                if self.time is not None:
                    self._forget(now)
                    self.road = res.ground
            return res
        moved = self.moved(now)                         # also moves self.road to the newest picture
        sharp_turn = (
            self.road is not None and res.confidence >= 0.55 and res.ground is not None
            and len(res.ground) >= 6 and np.hypot(*res.ground.T).min() < 38.0
            and abs((_heading(res.ground) - _heading(self.road) + math.pi) % (2 * math.pi) - math.pi) > 0.7
        )
        good = res.confidence >= 0.4 and (
            self.road is None or abs(aim(self.road) - aim(res.ground)) < JUMP or sharp_turn
        )
        age = now - self.seen
        if good or age > FORGET_S or (age > REMEMBER_S and self.since > REMEMBER_CM):
            self.road = res.ground if res.confidence >= 0.4 else None
            if self.road is None:
                return res
            self.seen, self.since = now, 0.0
        else:
            res = replace(res, confidence=0.3)
        ground = _seen_after(self.road, moved)
        return replace(res, ground=ground, error=aim(ground))

    def _forget(self, until):
        if until > self.time:
            self.steer, self.v, *moved = self._run(until)
            if self.road is not None:
                self.road = _seen_after(self.road, moved)
                self.since += math.hypot(moved[0], moved[1])
            self.time = until
            while len(self.commands) > 1 and self.commands[1][0] <= until:
                self.commands.pop(0)

    def _run(self, until):
        steer, v, x, z, yaw = self.steer, self.v, 0.0, 0.0, 0.0
        ends = [c[0] for c in self.commands[1:]] + [until]
        t = self.time
        for (_, wheel, speed), end in zip(self.commands, ends):
            end = min(end, until)
            if end <= t:
                continue
            n = max(1, math.ceil((end - t) / STEP - 1e-6))
            dt, t = (end - t) / n, end
            for _ in range(n):                          # the same car as in Sim.step
                steer += ((wheel - 50) / 50 * self.max_steer - steer) * min(1.0, dt / Sim.STEER_TAU)
                v += (speed / 100 * self.top_speed - v) * min(1.0, dt / Sim.SPEED_TAU)
                yaw += v / Sim.WHEELBASE * math.tan(steer) * dt
                x += v * dt * math.sin(yaw)
                z += v * dt * math.cos(yaw)
        return steer, v, x, z, yaw
