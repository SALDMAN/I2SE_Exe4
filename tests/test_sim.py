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
