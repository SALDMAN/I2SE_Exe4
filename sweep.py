"""Try controller settings in the simulator on every board; a setting is good only if no run leaves the road.

Takes several minutes per setting; prints each one when it is done.
"""
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from run_sim import run

SETTINGS = [dict(max_speed=mx, min_speed=mn, kp=kp) for mx, mn in ((100, 60), (100, 80), (100, 95)) for kp in (100, 120, 150)]
BOARDS = [("board1", "white"), ("board2", "white"), ("pink", "pink"), ("board1", "dark")]


def one(job):
    s, (track, colors), seed = job
    return run(laps=100, max_time=60, record=False, track=track, colors=colors, seed=seed, **s)


if __name__ == "__main__":
    jobs = list(product(SETTINGS, BOARDS, (0, 1, 2)))
    n = len(BOARDS) * 3
    with ProcessPoolExecutor(6) as pool:
        results = pool.map(one, jobs)
        for s in SETTINGS:
            r = [next(results) for _ in range(n)]
            print(s, "laps", min(x["laps"] for x in r), "-", max(x["laps"] for x in r),
                  "| off track:", sum(x["off_track"] for x in r), "of", n,
                  "| closest to a line: %.1f cm" % min(x["min_edge_gap_cm"] for x in r), flush=True)
