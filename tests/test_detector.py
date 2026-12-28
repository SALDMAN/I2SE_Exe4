import pytest
import math
import cv2
import numpy as np
from fpv.detector import F, W, Z_REF, LaneDetector
from fpv.sim import Sim, Track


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


@pytest.mark.parametrize("i,lateral,turned", [(715, 0, -0.35), (825, 4, -0.35)])
def test_never_follows_a_road_behind_a_solid_line(i, lateral, turned):
    """Views on Yair's board where the neighbouring road is easier to see than our own."""
    sim = Sim(track=Track("yair"))
    tr = sim.track
    sim.pos = tr.center[i] + tr.normal[i] * lateral
    sim.yaw = math.atan2(*tr.tangent[i][::-1]) + turned
    res = LaneDetector().detect(sim.render())
    assert res.confidence < 0.4 or np.hypot(*res.ground.T).min() < 11


def test_aim_turns_right_into_sharp_crossing_road():
    """A road crossing 75 deg to the right 20 cm ahead must steer right, never backward/left."""
    from fpv.detector import aim
    s = np.arange(-20.0, 40.0, 0.5)
    a = math.radians(75.0)
    ground = np.stack([s * math.sin(a), 20.0 + s * math.cos(a)], 1)
    assert aim(ground) > 0.25


def test_dash_x_handles_arc_behind_camera():
    """An extreme arc whose samples all fall behind z = 3 must not crash with empty argmin."""
    x = LaneDetector._dash_x(np.array([25.0, 1.4, 0.08]))
    assert np.isfinite(x)


def test_far_horizon_spots_upcoming_sharp_corner_before_near_arc():
    """On a straight approaching a 90 deg corner at z~45 cm, ground extends into the bend early."""
    tr = Track("board2", "white")
    sim = Sim(25.0, 0, tr)
    sim.pos = tr.center[1100]
    sim.yaw = math.atan2(tr.tangent[1100, 1], tr.tangent[1100, 0])
    det = LaneDetector()
    res = det.detect(sim.render())
    assert res.confidence > 0.8 and res.ground is not None
    # Near road is still straight (|error| < 0.1), yet far end of ground curves sharply right (> +6 cm)
    assert abs(res.error) < 0.10 and res.ground[-1, 0] > 6.0
