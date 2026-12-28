"""Phase 1(b): autonomous driving in the FPV simulator.

  python run_sim.py                 # drive until 1 lap done / off track / 60 s, save videos + CSV
  python run_sim.py --laps 2 --headless
  python run_sim.py --track pink --colors pink     # tracks: oval board1 board2 pink; colors: white pink dark
"""
import argparse
import math
import cv2
import numpy as np
from fpv.detector import LaneDetector, draw_overlay
from fpv.controller import Controller
from fpv.motion import Motion, adaptive_skip
from fpv.recorder import Recorder
from fpv.sim import COLORS, Sim, Track, W, H, board_names


def run(laps=1, max_time=60.0, fps=25.0, out="out", name="sim", show=False, seed=0, record=True,
        track="oval", colors="white", target="middle", delay=0.0, assumed_delay=None, top_speed=Sim.MAX_SPEED, max_steer=None,
        assumed_steer=30.0, assumed_top_speed=None, physics=None, max_skip=1,
        reverse=False, start_idx=0, track_map=None, **controller):
    """`assumed_delay` is what the driving believes (default: the truth); `top_speed` and `max_steer`
    change only the car, `assumed_steer` (degrees) is what the driving believes about the steering."""
    sim = Sim(fps, seed, Track(track, colors, reverse=reverse), target, delay, top_speed, max_steer,
              physics=physics, start_idx=start_idx)
    det = LaneDetector(target)
    a_delay = (sim.late / fps if physics else delay) if assumed_delay is None else assumed_delay
    a_ts = Sim.MAX_SPEED if assumed_top_speed is None else assumed_top_speed
    ctl, motion = Controller(max_steer=assumed_steer, **controller), \
        Motion(a_delay, top_speed=a_ts, max_steer=assumed_steer)
    if track_map is not None:
        track_map.reset_episode()
    rec = Recorder(out, name, fps, (W, H)) if record else None
    wheel, speed = 50.0, 0.0
    lap_times, last, gap = [], 0.0, np.inf
    skip_left, frame, res = 0, None, None
    n_tot = n_proc = 0
    map_out = None
    track_confs = []
    while sim.t < max_time:
        n_tot += 1
        if skip_left > 0 and res is not None:
            skip_left -= 1
            cor = motion.predict(res, sim.t)
        else:
            frame = sim.render()
            res = det.detect(frame)
            n_proc += 1
            cor = motion.correct(res, sim.t)
            if max_skip > 1:
                v_est = max(motion.v, 0.5 * a_ts)
                skip_left = adaptive_skip(cor, wheel, v_est, delay=a_delay, max_skip=max_skip,
                                          far_active=(det._far_fit is not None), dt=1.0 / fps)
        if track_map is not None:
            omega_dps = math.degrees(sim.v / Sim.WHEELBASE * math.tan(sim.steer))
            fit_k = float(det.fit[2]) if det.fit is not None else None
            map_out = track_map.step(
                res, 1.0 / fps, v_est=motion.v, omega_dps=omega_dps,
                wheel=wheel, speed=speed, edge_gap=getattr(sim, "edge_gap", None), fit_k=fit_k,
            )
            if map_out["learning_mode"] == "tracking":
                track_confs.append(map_out["loc_conf"])
            wheel, speed = ctl.step(
                cor, steer_ff=map_out["steer_ff"], pace_hint=map_out["pace_hint"], pace_alpha=map_out["alpha"],
            )
        else:
            wheel, speed = ctl.step(cor)
        motion.sent(wheel, speed, sim.t)
        if rec or show:
            ovl = draw_overlay(frame, res, wheel, speed)
            if map_out is not None:
                if map_out["learning_mode"] == "mapping":
                    mtxt = f"MAP:LEARN L1 s={map_out['s_cm']:.0f}cm"
                else:
                    p_str = "--" if map_out["pace_hint"] is None else f"{map_out['pace_hint']:.2f}"
                    mtxt = f"MAP:{map_out['direction'][0].upper()} L{map_out['lap']} {100*map_out['loc_conf']:2.0f}% p={p_str} {map_out['steer_ff']:+.0f}w"
                cv2.putText(ovl, mtxt, (int(W * 0.03), int(H * 0.88)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 220, 255), 2, cv2.LINE_AA)
            if max_skip > 1:
                cv2.putText(ovl, f"SAVED:{100.0*(n_tot-n_proc)/n_tot:2.0f}%", (int(W * 0.03), int(H * 0.94)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.62, (80, 255, 160), 2, cv2.LINE_AA)
            if rec:
                rec.write(frame, ovl, wheel, speed)
            if show:
                cv2.imshow("FPV sim (q to quit)", ovl)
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
    if track_map is not None:
        track_map.finish_run(off_track=sim.off_track, source="sim")
    map_loc = float(np.mean(track_confs[-min(len(track_confs), 250):])) if track_confs else 0.0
    map_laps = int(track_map.board_map.laps_learned) if (track_map is not None and track_map.board_map is not None) else 0
    return dict(laps=sim.laps, lap_times=lap_times, time=sim.t, off_track=sim.off_track,
                max_lateral_cm=sim.max_lat, distance_cm=sim.travelled, track_len_cm=float(sim.track.length),
                min_edge_gap_cm=float(gap), frames_processed=n_proc, frames_saved=n_tot - n_proc,
                frames_saved_pct=round(100.0 * (n_tot - n_proc) / max(1, n_tot), 1),
                map_loc_conf=round(map_loc, 3), map_laps_learned=map_laps)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--time", type=float, default=60.0)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--out", default="out")
    ap.add_argument("--track", choices=board_names(), default="oval")
    ap.add_argument("--colors", choices=list(COLORS), default="white")
    ap.add_argument("--target", choices=["left", "middle", "right"], default="middle")
    ap.add_argument("--delay", type=float, default=0.0, help="seconds the picture arrives late")
    ap.add_argument("--max-skip", type=int, default=1, help="adaptive frame saving (e.g. 4 = up to 1-in-4 frames on straights)")
    ap.add_argument("--reverse", action="store_true", help="drive the board in the opposite (CCW) direction")
    ap.add_argument("--profile", default=None, help="simulate using a learned car profile from profiles/<name>.json")
    ap.add_argument("--no-map", action="store_true", help="disable board lap-map learning/feedforward")
    ap.add_argument("--reset-map", action="store_true", help="ignore any saved board map and learn from scratch")
    ap.add_argument("--save-map", action="store_true", help="persist updated board map back to profiles/<profile>_map.json")
    return ap


if __name__ == "__main__":
    a = build_parser().parse_args()
    if a.profile:
        from fpv.learner import load_profile
        from fpv.track_map import TrackMapDriver, load_map, save_map
        p = load_profile(a.profile)
        ms = math.degrees(math.atan(2.0 * Sim.WHEELBASE / float(p["turn_circle"])))
        tr = p.get("track", a.track) if a.track == "oval" else a.track
        col = p.get("colors", a.colors) if a.colors == "white" else a.colors
        tmap = None
        if not a.no_map:
            bm = None if a.reset_map else load_map(a.profile)
            if bm is not None:
                tr_len = float(Track(tr, col).length)
                ratio = tr_len / max(bm.lap_length_cm, 1.0)
                if ratio < 0.65 or ratio > 1.40:
                    print(f"[map:{a.profile}] note: sim track '{tr}' ({tr_len:.0f}cm) differs in scale from saved map ({bm.lap_length_cm:.0f}cm); pass --reset-map to map the sim track")
            tmap = TrackMapDriver(board_map=bm, name=a.profile, delay=float(p["delay"]),
                                  top_speed=float(p["top_speed"]), turn_circle=float(p["turn_circle"]),
                                  target_yaw=float(p.get("target_yaw", 36.0)), source="sim")
        r = run(a.laps, a.time, out=a.out, show=not a.headless, track=tr, colors=col, target=a.target,
                delay=float(p["delay"]), assumed_delay=float(p["delay"]),
                top_speed=float(p["top_speed"]), assumed_top_speed=float(p["top_speed"]),
                max_steer=ms, assumed_steer=ms, physics=p.get("physics"), max_skip=a.max_skip,
                reverse=a.reverse, track_map=tmap,
                max_speed=float(p["max_speed"]), min_speed=float(p["min_speed"]))
        if a.save_map and tmap is not None and tmap.board_map is not None:
            save_map(tmap.board_map)
    else:
        r = run(a.laps, a.time, out=a.out, show=not a.headless, track=a.track, colors=a.colors, target=a.target,
                delay=a.delay, max_skip=a.max_skip, reverse=a.reverse)
    print(r)
