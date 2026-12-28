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


def test_braking_never_stalls_below_floor():
    straight = np.stack([np.zeros(45), np.arange(0.0, 45.0)], 1)
    s = np.arange(0.0, 45.0)
    ang = np.clip((s - 18.0) * 0.06, 0.0, 1.4)
    bend = np.stack([np.cumsum(np.sin(ang)), np.cumsum(np.cos(ang))], 1)
    c = Controller(max_speed=90.0, min_speed=50.0)
    for _ in range(20):
        c.step(LaneResult(np.zeros((5, 2)), 0.0, 1.0, ground=straight))
    _, spd_entry = c.step(LaneResult(np.zeros((5, 2)), 0.0, 1.0, ground=bend))
    assert 37.0 <= spd_entry < 50.0


def test_reaches_full_max_speed_despite_small_straight_jitter():
    # Slight 2 cm/deg straight jitter must still accelerate all the way to max_speed
    z = np.arange(0.0, 45.0)
    jittered = np.stack([0.04 * z, z], 1)
    c = Controller(max_speed=100.0, min_speed=50.0)
    for _ in range(25):
        _, spd = c.step(LaneResult(np.zeros((5, 2)), 0.04, 1.0, ground=jittered))
    assert spd > 99.0


def test_slows_down_early_for_far_horizon_bend_beyond_36cm():
    # Straight out to 38 cm, then bends sharply right between 38 and 60 cm (like far-horizon detection)
    s = np.arange(0.0, 62.0)
    ang = np.clip((s - 38.0) * 0.07, 0.0, 1.5)
    far_bend = np.stack([np.cumsum(np.sin(ang)), np.cumsum(np.cos(ang))], 1)
    straight = np.stack([np.zeros(62), s], 1)
    c = Controller(max_speed=90.0, min_speed=55.0)
    for _ in range(25):
        _, spd_s = c.step(LaneResult(np.zeros((5, 2)), 0.0, 1.0, ground=straight))
    assert spd_s > 88.0
    _, spd_b = c.step(LaneResult(np.zeros((5, 2)), 0.0, 1.0, ground=far_bend))
    assert spd_b < 55.0


def test_speed_recovers_smoothly_without_single_frame_snap_and_wheel_slew_capped():
    straight = np.stack([np.zeros(45), np.arange(0.0, 45.0)], 1)
    s = np.arange(0.0, 45.0)
    ang = np.clip((s - 18.0) * 0.06, 0.0, 1.4)
    bend = np.stack([np.cumsum(np.sin(ang)), np.cumsum(np.cos(ang))], 1)
    c = Controller(max_speed=92.0, min_speed=65.0)
    for _ in range(30):
        c.step(LaneResult(np.zeros((5, 2)), 0.0, 1.0, ground=straight))
    w0, s_brake = c.step(LaneResult(np.zeros((5, 2)), 0.0, 1.0, ground=bend))
    assert s_brake < 60.0
    # Returning to straight for 1 frame must ramp speed up smoothly (never jump +35% in one frame)
    w1, s_rec = c.step(LaneResult(np.zeros((5, 2)), 0.8, 1.0, ground=straight))
    assert s_rec - s_brake < 18.0
    assert abs(w1 - w0) <= 9.01


def test_controller_feedforward_pre_steers_and_blends_pace_with_low_conf_safety():
    straight = np.stack([np.zeros(45), np.arange(0.0, 45.0)], 1)
    s = np.arange(0.0, 45.0)
    ang = np.clip((s - 18.0) * 0.06, 0.0, 1.4)
    bend = np.stack([np.cumsum(np.sin(ang)), np.cumsum(np.cos(ang))], 1)

    # 1. steer_ff pre-steers right even at error == 0 (respecting MAX_DW)
    c = Controller(max_speed=100.0, min_speed=50.0)
    w, _ = c.step(LaneResult(np.zeros((5, 2)), 0.0, 1.0, ground=straight), steer_ff=15.0)
    assert 55.0 < w <= 59.01

    # 2. Bidirectional pace authority: can raise speed on a bend when map says pace=0.9
    c2 = Controller(max_speed=100.0, min_speed=50.0)
    for _ in range(25):
        _, spd_b = c2.step(LaneResult(np.zeros((5, 2)), 0.0, 1.0, ground=bend), pace_hint=0.9, pace_alpha=1.0)
    assert spd_b > 85.0

    # 3. Proactive pre-brake: on a straight, pace=0.0 drops speed smoothly toward min_speed
    c3 = Controller(max_speed=100.0, min_speed=50.0)
    for _ in range(25):
        c3.step(LaneResult(np.zeros((5, 2)), 0.0, 1.0, ground=straight))
    _, spd_pb = c3.step(LaneResult(np.zeros((5, 2)), 0.0, 1.0, ground=straight), pace_hint=0.0, pace_alpha=1.0)
    assert spd_pb < 50.0

    # 4. Low confidence (<0.4) always overrides pace_hint back to <= min_speed
    c4 = Controller(max_speed=100.0, min_speed=50.0)
    for _ in range(25):
        _, spd_low = c4.step(LaneResult(np.zeros((5, 2)), 0.0, 0.3, ground=straight), pace_hint=1.0, pace_alpha=1.0)
    assert spd_low <= 50.5
