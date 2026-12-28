import numpy as np
from fpv.controller import Controller
from fpv.detector import LaneResult


def res(err, conf=1.0):
    return LaneResult(np.zeros((5, 2)), err, conf)


def test_steers_toward_lane():
    assert Controller().step(res(0.3))[0] > 50 > Controller().step(res(-0.3))[0]


def test_limits_and_slowdown():
    a, b = Controller(), Controller()
    for _ in range(30):
        straight, turn = a.step(res(0.0)), b.step(res(1.0))
    assert turn[1] < 0.7 * straight[1]
    assert 0 <= turn[0] <= 100


def test_slows_down_early_for_upcoming_bend():
    straight = np.stack([np.zeros(45), np.arange(0.0, 45.0)], 1)
    # straight up to 18 cm (so error == 0 and wheel stays 50), then curves sharply right beyond 18 cm
    s = np.arange(0.0, 45.0)
    ang = np.clip((s - 18.0) * 0.06, 0.0, 1.4)
    bend = np.stack([np.cumsum(np.sin(ang)), np.cumsum(np.cos(ang))], 1)
    c = Controller(max_speed=60.0, min_speed=50.0)
    for _ in range(20):
        _, spd_straight = c.step(LaneResult(np.zeros((5, 2)), 0.0, 1.0, ground=straight))
    assert spd_straight > 59.0
    _, spd_entry = c.step(LaneResult(np.zeros((5, 2)), 0.0, 1.0, ground=bend))
    assert spd_entry < 50.0                         # brief lift-off when diving into a sharp bend from high speed
    for _ in range(30):
        _, spd_steady = c.step(LaneResult(np.zeros((5, 2)), 0.0, 1.0, ground=bend))
    assert 49.0 <= spd_steady <= 50.5               # settles at min_speed so the car keeps rolling through the bend
