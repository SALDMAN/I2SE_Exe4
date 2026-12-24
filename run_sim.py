"""Phase 1(b): autonomous driving in the FPV simulator.

  python run_sim.py                 # drive until 1 lap done / off track / 60 s, save videos + CSV
  python run_sim.py --laps 2 --headless
"""
import argparse
import cv2
from fpv.detector import LaneDetector, draw_overlay
from fpv.controller import Controller
from fpv.recorder import Recorder
from fpv.sim import Sim, W, H


def run(laps=1, max_time=60.0, fps=25.0, out="out", name="sim", show=False, seed=0, record=True,
        **controller):
    sim, det, ctl = Sim(fps=fps, seed=seed), LaneDetector(), Controller(**controller)
    rec = Recorder(out, name, fps, (W, H)) if record else None
    wheel, speed = 50.0, 0.0
    lap_times, last = [], 0.0
    while sim.t < max_time:
        frame = sim.render()
        res = det.detect(frame)
        wheel, speed = ctl.step(res)
        if rec:
            rec.write(frame, draw_overlay(frame, res, wheel, speed), wheel, speed)
        if show:
            cv2.imshow("FPV sim (q to quit)", draw_overlay(frame, res, wheel, speed))
            if cv2.waitKey(1) == ord("q"):
                break
        off = sim.step(wheel, speed)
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
                max_lateral_cm=sim.max_lat, distance_cm=sim.travelled, track_len_cm=sim.track.length)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--time", type=float, default=60.0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    r = run(a.laps, a.time, out=a.out, show=not a.headless)
    print(r)
