import pytest
from run_sim import run


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("track,colors", [("board1", "white"), ("board2", "white"), ("pink", "pink"), ("board1", "dark")])
def test_one_lap_inside_the_outer_lines(track, colors, seed):
    r = run(laps=1, record=False, track=track, colors=colors, seed=seed, max_speed=100, min_speed=60)
    print(track, colors, seed, "lap", round(r["time"], 1), "s, closest to a line", round(r["min_edge_gap_cm"], 1), "cm")
    assert r["laps"] == 1 and not r["off_track"] and r["time"] < 60


def test_speed_limits_are_passed_on():
    slow = run(laps=100, max_time=3, record=False, max_speed=30, min_speed=30)
    fast = run(laps=100, max_time=3, record=False, max_speed=90, min_speed=90)
    assert slow["distance_cm"] < 0.5 * fast["distance_cm"]


def test_off_track_is_noticed():
    from fpv.sim import Sim, Track
    sim = Sim(track=Track("board1"))
    while not sim.step(100, 50):
        assert sim.t < 10
    assert sim.off_track


def test_delay_makes_commands_arrive_late():
    from fpv.sim import Sim, Track
    sim = Sim(track=Track("board1"), delay=0.2)
    for _ in range(5):
        sim.step(50, 100)
    assert sim.travelled == 0
    sim.step(50, 100)
    assert sim.travelled > 0


@pytest.mark.parametrize("track,colors", [("board1", "white"), ("board2", "white"), ("pink", "pink"), ("board1", "dark"),
                                          ("yair", "white")])
def test_one_lap_with_a_late_picture_and_a_wrong_guess_of_the_delay(track, colors):
    r = run(laps=1, record=False, track=track, colors=colors, max_speed=70, min_speed=45, delay=0.4, assumed_delay=0.3)
    assert r["laps"] == 1 and not r["off_track"] and r["time"] < 60


def test_traced_board_uses_its_real_outer_lines():
    from fpv.sim import CAR_W, Sim, Track
    tr = Track("yair")
    sim = Sim(track=tr)
    sim.step(50, 0)
    assert 3 < sim.edge_gap + CAR_W / 2 < 13 and not sim.off_track
    sim.pos = tr.outer[0] + (tr.outer[0] - tr.outer.mean(0)) * 0.05          # just outside the outer line
    sim._last_idx = tr.nearest(sim.pos)[0]
    assert sim.step(50, 0)


def test_weaker_steering_makes_a_wider_circle():
    from fpv.sim import Sim, Track
    turned = []
    for steer in (30, 18):
        sim = Sim(track=Track("board1"), max_steer=steer)
        yaw = sim.yaw
        for _ in range(25):
            sim.step(100, 50)
        turned.append(sim.yaw - yaw)
    assert 0 < turned[1] < 0.7 * turned[0]


def test_reverse_track_flips_direction_and_preserves_room_on_yair():
    import numpy as np
    from fpv.sim import Sim, Track
    fwd = Track("board2", "white", reverse=False)
    rev = Track("board2", "white", reverse=True)
    assert float(np.dot(fwd.tangent[0], rev.tangent[-1])) < -0.95
    # Review Focus #1: explicit-edge polygon room() must stay positive inside the road when reversed
    sim = Sim(track=Track("yair", "white", reverse=True))
    assert not sim.off_track
    sim.step(50, 0)
    assert sim.edge_gap > 1.0 and not sim.off_track


def test_digital_twin_physics_expo_sat_drag_scale_and_start_idx():
    import numpy as np
    from fpv.sim import Sim, Track
    tr = Track("oval")
    # 1. steer_expo softens mid-wheel (65) while matching at full lock (100)
    s_lin = Sim(track=tr, physics={"steer_expo": 0.0, "left_steer_deg": 30.0, "right_steer_deg": 30.0})
    s_exp = Sim(track=tr, physics={"steer_expo": 0.5, "left_steer_deg": 30.0, "right_steer_deg": 30.0})
    y0 = s_lin.yaw
    for _ in range(20):
        s_lin.step(65, 50)
        s_exp.step(65, 50)
    assert 0 < (s_exp.yaw - y0) < 0.78 * (s_lin.yaw - y0)

    s_lin2 = Sim(track=tr, physics={"steer_expo": 0.0, "left_steer_deg": 30.0, "right_steer_deg": 30.0})
    s_exp2 = Sim(track=tr, physics={"steer_expo": 0.5, "left_steer_deg": 30.0, "right_steer_deg": 30.0})
    for _ in range(20):
        s_lin2.step(100, 50)
        s_exp2.step(100, 50)
    assert abs(s_exp2.yaw - s_lin2.yaw) < 1e-6

    # 2. steer_sat=0.7 saturates mechanical steering lock by wheel=85
    s_sat85 = Sim(track=tr, physics={"steer_sat": 0.7, "left_steer_deg": 30.0, "right_steer_deg": 30.0})
    s_sat100 = Sim(track=tr, physics={"steer_sat": 0.7, "left_steer_deg": 30.0, "right_steer_deg": 30.0})
    for _ in range(20):
        s_sat85.step(85, 50)
        s_sat100.step(100, 50)
    assert abs(s_sat85.yaw - s_sat100.yaw) < 1e-6

    # 3. turn_drag slows speed in full-lock turns; turn_boost_comp cancels it
    s_nodrag = Sim(track=tr, physics={"turn_drag": 0.0})
    s_drag = Sim(track=tr, physics={"turn_drag": 0.4})
    s_comp = Sim(track=tr, physics={"turn_drag": 0.4, "turn_boost_comp": 0.4})
    for _ in range(30):
        s_nodrag.step(100, 80)
        s_drag.step(100, 80)
        s_comp.step(100, 80)
    assert s_drag.v < 0.75 * s_nodrag.v
    assert abs(s_comp.v - s_nodrag.v) < 0.5

    # 4. speed_scale scales effective speed (battery voltage simulation)
    s_bat = Sim(track=tr, physics={"speed_scale": 0.85})
    s_nom = Sim(track=tr, physics={"speed_scale": 1.0})
    for _ in range(30):
        s_bat.step(50, 80)
        s_nom.step(50, 80)
    assert abs(s_bat.v / s_nom.v - 0.85) < 0.03

    # 5. start_idx places car anywhere around the loop and still tracks laps accurately
    s_mid = Sim(track=tr, start_idx=500)
    assert np.allclose(s_mid.pos, tr.center[500], atol=1e-4)
