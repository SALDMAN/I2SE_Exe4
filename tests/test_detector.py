import cv2
import numpy as np
from fpv.detector import F, W, Z_REF, LaneDetector
from fpv.sim import Sim


def true_dash_x(sim):
    """Where the simulator's dashed line really crosses the measuring row."""
    rel = sim.track.center - sim._camera_pos()
    c, s = np.cos(sim.yaw), np.sin(sim.yaw)
    z, x = rel @ (c, s), rel @ (-s, c)
    i = np.argmin(np.abs(z - Z_REF) + 0.02 * np.abs(x))
    return W / 2 + F * x[i] / z[i]


def test_finds_true_dashed_line_in_sim():
    sim = Sim()
    r = LaneDetector().detect(sim.render())
    assert abs(r.dash_x - true_dash_x(sim)) < 20 and r.confidence > 0.5


def test_light_lines_on_dark():
    f = Sim().render()
    a, b = LaneDetector().detect(f), LaneDetector().detect(255 - f)
    assert abs(a.error - b.error) < 0.05 and b.confidence > 0.5


def test_target_order():
    f = Sim().render()
    e = [LaneDetector(target=t).detect(f).error for t in ("left", "middle", "right")]
    assert e[0] < e[1] < e[2]


def test_blank_frame_has_zero_confidence():
    assert LaneDetector().detect(np.full((478, 848, 3), 200, np.uint8)).confidence == 0


def test_lost_lane_after_good_frames_has_low_confidence():
    d = LaneDetector()
    d.detect(Sim().render())
    assert d.detect(np.full((478, 848, 3), 200, np.uint8)).confidence == 0


def test_other_resolution():
    f = Sim().render()
    g = cv2.resize(f, (640, 360))
    assert abs(LaneDetector().detect(f).error - LaneDetector().detect(g).error) < 0.05
