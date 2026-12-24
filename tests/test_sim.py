from run_sim import run


def test_one_lap():
    r = run(laps=1, record=False)
    assert r["laps"] == 1 and not r["off_track"] and r["time"] < 60


def test_speed_limits_are_passed_on():
    slow = run(laps=100, max_time=3, record=False, max_speed=30, min_speed=30)
    fast = run(laps=100, max_time=3, record=False, max_speed=90, min_speed=90)
    assert slow["distance_cm"] < 0.5 * fast["distance_cm"]
