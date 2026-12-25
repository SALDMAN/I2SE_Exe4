"""Try speeds in the simulator with a late picture; a setting is good only if no run leaves the road.

  python sweep.py            # all settings, several minutes each
  python sweep.py 80 50      # one setting: top speed, speed in bends

The driving always believes the picture is 0.3 s late and the car does 45 cm/s at 100 %.  A full race with the
truth, then one lap for each way that belief can be wrong.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import cv2
from run_sim import run

SETTINGS = [(80, 50), (90, 50), (100, 60)]
CASES = {"as expected": dict(delay=0.3, laps=100), "delay 0.2 s": dict(delay=0.2), "delay 0.4 s": dict(delay=0.4),
         "car 20 % slower": dict(delay=0.3, top_speed=36.0), "car 20 % faster": dict(delay=0.3, top_speed=54.0), 
         "steers 10 % less": dict(delay=0.3, max_steer=27.0)}
BOARDS = [("board1", "white"), ("board2", "white"), ("pink", "pink"), ("board1", "dark"), ("yair", "white")]


def one(job):
    cv2.setNumThreads(1)
    (mx, mn), case, (track, colors), seed = job
    return run(max_time=60, record=False, track=track, colors=colors, seed=seed, max_speed=mx, min_speed=mn,
               assumed_delay=0.3, **CASES[case])


if __name__ == "__main__":
    settings = [tuple(map(float, sys.argv[1:3]))] if len(sys.argv) > 2 else SETTINGS
    n = len(BOARDS) * 3
    with ProcessPoolExecutor(8) as pool:
        results = pool.map(one, product(settings, CASES, BOARDS, (0, 1, 2)))
        for s, case in product(settings, CASES):
            r = [next(results) for _ in range(n)]
            laps = [t for x in r for t in x["lap_times"]] or [0]
            print(s, case, "| laps", min(x["laps"] for x in r), "-", max(x["laps"] for x in r),
                  "| lap time %.1f - %.1f s" % (min(laps), max(laps)),
                  "| off track:", sum(x["off_track"] for x in r), "of", n,
                  "| closest to a line: %.1f cm" % min(x["min_edge_gap_cm"] for x in r), flush=True)
