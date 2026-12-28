import math
import numpy as np
import pytest
from fpv.detector import LaneResult, aim
from fpv.motion import Motion
from fpv.sim import Sim, Track

AHEAD = np.stack([np.zeros(81), np.arange(-20.0, 61.0)], 1)      # a straight line, exactly in front of the car


def res(ground=AHEAD, conf=1.0):
    return LaneResult(np.zeros((5, 2)), aim(ground), conf, ground=ground)


def drive(motion, wheel, speed, seconds, start=0.0):
    for t in np.arange(start, start + seconds, 0.04):
        motion.sent(wheel, speed, t)
    return start + seconds


def test_no_delay_changes_nothing():
    m = Motion(0.0)
    now = drive(m, 80, 100, 1)
    assert m.correct(res(), now).error == res().error


def test_straight_driving_moves_by_speed_times_delay():
    m = Motion(0.3, top_speed=40)
    x, z, yaw = m.moved(drive(m, 50, 50, 3))
    assert (x, z, yaw) == (0, pytest.approx(0.3 * 20, rel=0.05), 0)


def test_after_turning_right_a_straight_line_is_to_the_left():
    m = Motion(0.3)
    assert m.correct(res(), drive(m, 80, 80, 2)).error < -0.1


def test_agrees_with_the_simulator():
    sim, m = Sim(track=Track("board1")), Motion(0.4)
    poses = []
    for i in range(40):
        poses.append((sim.pos, sim.yaw))
        wheel, speed = 50 + 30 * math.sin(i / 5), 60 + i
        m.sent(wheel, speed, i * 0.04)
        sim.step(wheel, speed)
    (p0, yaw0), d = poses[30], sim.pos - poses[30][0]
    x, z, yaw = m.moved(40 * 0.04)
    assert yaw == pytest.approx(sim.yaw - yaw0, abs=0.03)
    assert z == pytest.approx(d @ [math.cos(yaw0), math.sin(yaw0)], abs=0.4)
    assert x == pytest.approx(d @ [-math.sin(yaw0), math.cos(yaw0)], abs=0.4)


def test_a_stop_is_taken_into_account():
    m = Motion(0.3)
    now = drive(m, 50, 100, 2)
    now = drive(m, 50, 0, 3, now)
    assert m.moved(now)[1] < 0.1


def test_uses_real_time_not_the_number_of_commands():
    a, b = Motion(0.3), Motion(0.3)
    for t in np.arange(0, 3, 0.02):
        a.sent(60, 70, t)
    for t in (0, 0.5, 0.55, 1.9):
        b.sent(60, 70, t)
    assert a.moved(3) == pytest.approx(b.moved(3), abs=0.1)


def test_nothing_sent_and_lost_road_are_harmless():
    m = Motion(0.3)
    lost = LaneResult(np.zeros((0, 2)), 0.0, 0.0)
    assert m.correct(res(), 5.0).error == res().error
    assert Motion(0.3).correct(lost, 5.0) is lost


def follow_then(picture, seconds):
    """Drive straight along a line 3 cm to the right, then see `picture` for a while; the last corrected result."""
    m, right = Motion(0.3), res(AHEAD + (3, 0))
    for i in range(50):
        m.sent(50, 60, i * 0.04)
        out = m.correct(right, i * 0.04)
    assert out.error > 0.1 and out.confidence == 1
    for i in range(50, 50 + round(seconds / 0.04)):
        m.sent(50, 60, i * 0.04)
        out = m.correct(picture, i * 0.04)
    return out


WRONG_ROAD = res(AHEAD - (9, 0))
LOST = LaneResult(np.zeros((0, 2)), 0.0, 0.0)


@pytest.mark.parametrize("picture", [WRONG_ROAD, LOST])
def test_keeps_the_remembered_road_for_a_moment(picture):
    out = follow_then(picture, 0.3)
    assert out.error == pytest.approx(3 / 18, abs=0.02)
    assert 0 < out.confidence < 0.4                         # the controller steers on, slowly


def test_believes_the_new_road_when_it_stays():
    assert follow_then(WRONG_ROAD, 1.2).error < -0.3


def test_memory_ends_when_the_road_stays_lost():
    assert follow_then(LOST, 1.2).confidence == 0


def test_a_slow_car_remembers_the_road_longer():
    m = Motion(0.3, top_speed=10)
    right = res(AHEAD + (3, 0))
    for i in range(50):
        m.sent(50, 50, i * 0.04)
        m.correct(right, i * 0.04)
    after = {}
    for i in range(50, 200):
        m.sent(50, 50, i * 0.04)
        after[round((i - 50) * 0.04, 2)] = m.correct(WRONG_ROAD, i * 0.04).error
    assert after[2.0] > 0                       # 10 cm further: still in the same bend
    assert after[4.0] < 0                       # but not forever, the car may have been moved by hand


def test_accepts_sharp_90_deg_corner_immediately():
    """A high-confidence sharp corner right ahead must not be rejected as a parallel wrong road."""
    m = Motion(0.4, top_speed=45)
    for i in range(25):
        m.sent(50, 60, i * 0.04)
        m.correct(res(AHEAD - (4, 0)), i * 0.04)
    s = np.arange(-20.0, 40.0, 0.5)
    a = math.radians(80.0)
    corner = np.stack([s * math.sin(a), 32.0 + s * math.cos(a)], 1)
    out = m.correct(res(corner, conf=0.60), 1.0)
    assert out.confidence >= 0.55 and out.error > 0.25


def test_predict_advances_road_on_skipped_frames_and_adaptive_skip_scales_with_risk():
    from fpv.motion import adaptive_skip
    m = Motion(0.4, top_speed=20.0)
    r0 = res(AHEAD + (2, 0))
    for i in range(15):
        t = i * 0.04
        m.sent(50, 80, t)
        m.correct(r0, t)
    # Skip 2 frames while turning right -> predict() must shift the straight road to the left
    m.sent(90, 80, 0.60)
    p1 = m.predict(r0, 0.64)
    m.sent(90, 80, 0.64)
    p2 = m.predict(r0, 0.68)
    assert p1.ground is not None and p2.error < p1.error

    # Straight at 16 cm/s skips frames; sharp bend, low confidence, far bend, yaw onset, or high v*delay stay at 0
    assert adaptive_skip(res(AHEAD, conf=0.95), 50.0, 16.0, delay=0.78, max_skip=4) >= 2
    assert adaptive_skip(res(AHEAD, conf=0.95), 50.0, 16.0, delay=0.78, max_skip=4, omega_dps=20.0) == 0
    assert adaptive_skip(res(AHEAD, conf=0.50), 50.0, 16.0, delay=0.78, max_skip=4) == 0
    assert adaptive_skip(res(AHEAD, conf=0.95), 50.0, 16.0, delay=0.78, max_skip=4, far_active=True) == 0
    assert adaptive_skip(res(AHEAD, conf=0.95), 50.0, 45.0, delay=0.70, max_skip=4) == 0
