"""The path the real car drove in Yair's second video, seen through the simulated camera."""
import math
import numpy as np
from fpv.controller import Controller
from fpv.detector import LaneDetector
from fpv.motion import Motion
from fpv.sim import Sim, Track

# time (s), rear axle x, y (cm on the board), heading (degrees); read from the video, just before it left the road
PATH = np.array([(46.4, 70.2, 99.2, 68), (48.0, 73.1, 105.4, 49), (49.4, 78.8, 109.6, 38), (51.0, 83.5, 111.9, 24),
                 (52.4, 89.1, 114.2, 10), (53.4, 93.4, 114.6, 0)])


def test_keeps_turning_left_in_the_hairpin():
    sim, detector = Sim(track=Track("yair")), LaneDetector()
    motion, controller = Motion(0.3, 15, 28), Controller(max_speed=50, min_speed=50, max_steer=28)
    for t in np.arange(PATH[0, 0], PATH[-1, 0], 0.04):
        x, y, heading = (np.interp(t, PATH[:, 0], PATH[:, i]) for i in (1, 2, 3))
        sim.pos, sim.yaw = np.array([x, y]), math.radians(heading)
        wheel, speed = controller.step(motion.correct(detector.detect(sim.render()), t))
        motion.sent(wheel, speed, t)
        assert t < 47.5 or wheel < 45, f"stops turning left at {t:.1f} s"
