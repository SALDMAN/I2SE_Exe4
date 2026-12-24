import numpy as np
from fpv.controller import Controller
from fpv.detector import LaneResult


def res(err, conf=1.0):
    return LaneResult(np.zeros((5, 2)), err, 0.0, conf)


def test_steers_toward_lane():
    assert Controller().step(res(0.3))[0] > 50 > Controller().step(res(-0.3))[0]


def test_limits_and_slowdown():
    a, b = Controller(), Controller()
    for _ in range(30):
        straight, turn = a.step(res(0.0)), b.step(res(1.0))
    assert turn[1] < 0.7 * straight[1]
    assert 0 <= turn[0] <= 100
