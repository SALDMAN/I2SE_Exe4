"""Phase 1(b): autonomous driving in the FPV simulator.

  python run_sim.py                 # drive until 1 lap done / off track / 60 s, save videos + CSV
  python run_sim.py --laps 2 --headless
  python run_sim.py --track pink --colors pink     # tracks: oval board1 board2 pink; colors: white pink dark
"""
import argparse
import cv2
import numpy as np
from fpv.detector import LaneDetector, draw_overlay
from fpv.controller import Controller
from fpv.motion import Motion
from fpv.recorder import Recorder
from fpv.sim import COLORS, Sim, Track, W, H


def run(laps=1, max_time=60.0, fps=25.0, out="out", name="sim", show=False, seed=0, record=True,
        track="oval", colors="white", target="middle", delay=0.0, assumed_delay=None, top_speed=Sim.MAX_SPEED, max_steer=None,
        assumed_steer=30.0, **controller):
    """`assumed_delay` is what the driving believes (default: the truth); `top_speed` and `max_steer`
    change only the car, `assumed_steer` (degrees) is what the driving believes about the steering."""
    sim, det = Sim(fps, seed, Track(track, colors), target, delay, top_speed, max_steer), LaneDetector(target)
    ctl, motion = Controller(max_steer=assumed_steer, **controller), \
        Motion(delay if assumed_delay is None else assumed_delay, max_steer=assumed_steer)
    rec = Recorder(out, name, fps, (W, H)) if record else None
    wheel, speed = 50.0, 0.0
    lap_times, last, gap = [], 0.0, np.inf
    while sim.t < max_time:
        frame = sim.render()
        res = det.detect(frame)
        wheel, speed = ctl.step(motion.correct(res, sim.t))
        motion.sent(wheel, speed, sim.t)
        if rec:
            rec.write(frame, draw_overlay(frame, res, wheel, speed), wheel, speed)
        if show:
            cv2.imshow("FPV sim (q to quit)", draw_overlay(frame, res, wheel, speed))
            if cv2.waitKey(1) == ord("q"):
                break
        off = sim.step(wheel, speed)
        gap = min(gap, sim.edge_gap)
        if sim.laps > len(lap_times):
            lap_times.append(sim.t - last)
            last = sim.t
            if sim.laps >= laps:
                break
        if off:
            break
    if rec:
        rec.close()
    return dict(laps=sim.laps, lap_times=lap_times, time=sim.t, off_track=sim.off_track,
                max_lateral_cm=sim.max_lat, distance_cm=sim.travelled, track_len_cm=float(sim.track.length),
                min_edge_gap_cm=float(gap))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--time", type=float, default=60.0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--out", default="out")
    ap.add_argument("--track", choices=["oval", "board1", "board2", "pink", "yair"], default="oval")
    ap.add_argument("--colors", choices=list(COLORS), default="white")
    ap.add_argument("--target", choices=["left", "middle", "right"], default="middle")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds the picture arrives late")
    a = ap.parse_args()
    r = run(a.laps, a.time, out=a.out, show=not a.headless, track=a.track, colors=a.colors, target=a.target,
            delay=a.delay)
    print(r)
