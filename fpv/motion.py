"""How far the car has moved since the picture was taken, worked out from the commands we sent.

The picture reaches us late, so the line has to be moved to where the car is now before we steer.
Lengths are in the detector's cm (camera 5.4 cm high), not real cm.
"""
from dataclasses import replace
import math
import numpy as np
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

    def correct(self, res, now):
        """The same road, seen from where the car is now.

        In sharp bends the detector can lose the road and then find another one.  For a moment we then
        follow the road we remember, at low confidence so that the car slows down.
        """
        if self.delay <= 0:
            return res
        moved = self.moved(now)                         # also moves self.road to the newest picture
        good = res.confidence >= 0.4 and (self.road is None or abs(aim(self.road) - aim(res.ground)) < JUMP)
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
