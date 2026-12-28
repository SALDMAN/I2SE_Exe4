"""Drive the REAL car with the same detector + controller as the simulator.

  python run_car.py                         # DRY RUN: reads camera, shows overlay, sends NOTHING
  python run_car.py --go                    # really sends commands (gentle: speed cap 25 %)
  python run_car.py --go --max-speed 40 --min-speed 25
  python run_car.py --url Ex4_FPV/5.mp4     # practise on a recorded video, no car needed

Stops by itself: no new picture for 0.5 s, road not seen for 1 s, time is up, or the program ends.
Press q in the window to stop.  Connect to the car's Wi-Fi first and keep a hand near the car.
Every run is saved in out/: original video, overlay video and CSV.
"""
import argparse
import math
import sys
import time
import cv2
from fpv.car import POWER, RTSP_URL, STEER_POWER, RealCar, power_steps
from fpv.controller import Controller
from fpv.governor import SpeedGovernor
from fpv.learner import PROFILE_KEYS, PROFILES_DIR, format_summary, learn_from_run, load_profile
from fpv.live import DriveLoop, LatestFrame
from fpv.motion import Motion
from fpv.recorder import Recorder
from fpv.sim import Sim
from fpv.track_map import TrackMapDriver, load_map, save_map


def between(low, high):
    def number(text):
        v = float(text)
        if not low <= v <= high:
            raise argparse.ArgumentTypeError(f"must be between {low} and {high}")
        return v
    return number


percent, steer_limit = between(0, 100), between(0, 50)


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true", help="actually send commands to the car")
    ap.add_argument("--url", default=RTSP_URL, help="camera address or a video file")
    ap.add_argument("--max-speed", type=percent, default=25.0)
    ap.add_argument("--min-speed", type=percent, default=15.0)
    ap.add_argument("--max-steer", type=steer_limit, default=50.0, help="wheel stays within 50 +/- this")
    ap.add_argument("--power", type=power_steps, default=POWER,
                    help="motor strength at speed 100, 1-127; raise in small steps")
    ap.add_argument("--min-power", type=int, default=0,
                    help="motor deadband steps (speed > 0 maps linearly from min-power to power; 0 = stop)")
    ap.add_argument("--steer-power", type=power_steps, default=STEER_POWER,
                    help="how far wheel 0 and 100 turn the front wheels, 1-127")
    ap.add_argument("--left-steer-power", type=power_steps, default=None,
                    help="steps for wheel 0 when left turns stronger than right, 1-127 (default: --steer-power)")
    ap.add_argument("--trim", type=between(-20, 20), default=0.0,
                    help="steering centre offset in wheel %% (+ steers right to fix a left pull)")
    ap.add_argument("--steer-expo", type=between(0, 0.8), default=0.0,
                    help="progressive steering softening around straight-ahead (0=linear, 0.45=smooth straights, full lock kept)")
    ap.add_argument("--turn-boost", type=between(0, 5), default=0.0,
                    help="extra throttle steps at full steering lock to cancel front-tire turning drag")
    ap.add_argument("--turn-circle", type=between(10, 300), default=None,
                    help="cm across the circle the car drives at wheel 100 with this --steer-power (see docs/test_guide.md)")
    ap.add_argument("--delay", type=between(0, 1), default=0.3, help="seconds the picture arrives late")
    ap.add_argument("--top-speed", type=between(1, 200), default=None,
                    help="cm/s at speed 100 with this --power (see docs/test_guide.md)")
    ap.add_argument("--target-yaw", type=between(0, 100), default=0.0,
                    help="live closed-loop corner yaw-rate governor target in deg/s (0 = off; e.g. 34 white, 24 pink)")
    ap.add_argument("--target-speed", type=between(0, 60), default=0.0,
                    help="live closed-loop forward ground-speed cruise target in cm/s (0 = yaw-only; e.g. 11 pink)")
    ap.add_argument("--target", choices=["left", "middle", "right"], default="middle")
    ap.add_argument("--time", type=float, default=None, help="seconds to drive (default: no limit)")
    ap.add_argument("--out", default="out")
    ap.add_argument("--profile", default=None,
                    help="board profile name (e.g. white, pink); loads learned settings and learns from each --go run")
    ap.add_argument("--profiles-dir", default=PROFILES_DIR, help="folder where learned profiles are stored")
    ap.add_argument("--no-learn", action="store_true", help="use --profile without updating it after the run")
    ap.add_argument("--no-sim-tune", action="store_true", help="skip digital-twin simulator tuning after a run")
    ap.add_argument("--no-map", action="store_true", help="disable board lap-map learning and feedforward")
    ap.add_argument("--reset-map", action="store_true", help="ignore any saved board map and learn fresh from Lap 1")
    ap.add_argument("--max-skip", type=int, default=1,
                    help="optional adaptive frame saving: 1 = process every frame (default), 2 = up to 1-in-2 on straights")
    ap.add_argument("--no-record", action="store_true",
                    help="disable MP4/CSV recording for lowest CPU, energy, and latency")
    return ap


def apply_profile(a, argv=None):
    """Fill settings not explicitly given on the command line from the named profile."""
    if not a.profile:
        return a
    raw = list(sys.argv[1:] if argv is None else argv)
    given = {tok.split("=", 1)[0] for tok in raw if tok.startswith("--")}
    prof = load_profile(a.profile, a.profiles_dir)
    for key in PROFILE_KEYS:
        flag = "--" + key.replace("_", "-")
        if flag not in given:
            setattr(a, key, prof[key])
    print(f"profile '{a.profile}' (runs={prof.get('runs', 0)}): "
          f"min-power={a.min_power} power={a.power} steer={a.steer_power}/{a.left_steer_power} "
          f"trim={a.trim} expo={a.steer_expo} turn-boost={a.turn_boost} delay={a.delay} top-speed={a.top_speed} "
          f"turn-circle={a.turn_circle} speed={a.min_speed}-{a.max_speed} "
          f"gov={a.target_yaw}deg/s/{a.target_speed}cm/s")
    return a


def steer_angle(a):
    """Degrees the front wheels turn at wheel 100."""
    if a.turn_circle is not None:
        return math.degrees(math.atan(2 * Sim.WHEELBASE / a.turn_circle))
    # shortcut: guess from Yair's video, where 64 steps gave a circle of about 54 cm; measure --turn-circle to replace it
    return min(30.0, 18.4 * a.steer_power / STEER_POWER)


def top_speed(a):
    """cm/s at speed 100; scales with --power unless measured and passed via --top-speed."""
    if a.top_speed is not None:
        return a.top_speed
    return 15.0 * a.power / POWER


def build(a):
    camera, t0 = LatestFrame(a.url), time.monotonic()
    while camera.frame is None:
        time.sleep(0.05)
        if camera.ended or time.monotonic() - t0 > 10:
            raise SystemExit(f"{a.url} opened but sends no picture.")
    h, w = camera.frame.shape[:2]
    name = time.strftime("car_%Y%m%d_%H%M%S")
    if not camera.is_file:
        nt = camera.cap.get(getattr(cv2, "CAP_PROP_N_THREADS", -1)) if hasattr(camera.cap, "get") else -1
        print(f"camera: low-latency RTSP (threads={int(nt) if nt > 0 else '?'}, nobuffer+stale-drain)")
    print("LIVE: sending to the car" if a.go else "DRY RUN: nothing is sent (use --go)")
    rec = None if a.no_record else Recorder(a.out, name, camera.fps, (w, h))
    print("recording: OFF (--no-record)" if rec is None else f"recording to {a.out}/{name}_*.mp4 and .csv")
    if a.max_skip > 1:
        print(f"adaptive frame saving: ON (up to 1-in-{a.max_skip} frames on straights, 100% rate in sharp turns)")
    r_turn = min(20.0, max(10.0, float(a.turn_circle or 36.0) / 2.0))
    gov = (SpeedGovernor(target_yaw_dps=a.target_yaw, delay=a.delay, target_speed_cms=a.target_speed, turn_radius=r_turn)
           if (a.target_yaw > 0 or a.target_speed > 0) else None)
    tmap = None
    if a.profile and not getattr(a, "no_map", False):
        bm = None if getattr(a, "reset_map", False) else load_map(a.profile, a.profiles_dir)
        tmap = TrackMapDriver(
            board_map=bm, name=a.profile, delay=float(a.delay), top_speed=float(top_speed(a)),
            turn_circle=float(a.turn_circle or 35.0), target_yaw=float(a.target_yaw or 36.0), source="real",
        )
        if bm is not None:
            print(f"map '{a.profile}': loaded (L={bm.lap_length_cm:.0f}cm, laps={bm.laps_learned}, best={bm.best_lpm:.2f} lpm)")
        else:
            print(f"map '{a.profile}': cold start (learning from Lap 1)")
    return DriveLoop(camera, RealCar(dry_run=not a.go, power=a.power, steer_power=a.steer_power,
                                     min_power=a.min_power, trim=a.trim, left_steer_power=a.left_steer_power,
                                     turn_boost=a.turn_boost, steer_expo=a.steer_expo),
                     Controller(max_speed=a.max_speed, min_speed=min(a.min_speed, a.max_speed), max_steer=steer_angle(a)),
                     rec, a.target, a.max_steer,
                     Motion(a.delay, top_speed(a), steer_angle(a)), governor=gov, max_skip=a.max_skip, track_map=tmap)


def finalize_run_learning(a, loop, csv_path, orig_path):
    """Save updated board map and profile calibration ONLY on live `--go` runs when learning is enabled."""
    if not (a.profile and a.go and not a.no_learn):
        return
    map_info = {}
    has_map = loop.track_map is not None
    if has_map:
        map_info = loop.track_map.finish_run(
            off_track=loop._abort_crashed, source="real", allow_partial=not loop._in_lane_lost,
        )
        localized_crash = bool(loop._had_localized_crash or map_info.get("crash_penalized", False))
        if loop.track_map.board_map is not None:
            bm = loop.track_map.board_map
            save_map(bm, a.profiles_dir)
            print(f"[map:{a.profile}] saved L={bm.lap_length_cm:.0f}cm | laps={bm.laps_learned} | "
                  f"runs={bm.runs_learned} | best={bm.best_lpm:.2f} lpm | crash_backoff={localized_crash}")
    else:
        localized_crash = False
    if csv_path and orig_path:
        active = {k: getattr(a, k) for k in PROFILE_KEYS}
        _, stats, notes = learn_from_run(
            a.profile, csv_path, orig_path, active=active,
            profiles_dir=a.profiles_dir, sim_tune=not a.no_sim_tune,
            has_track_map=has_map, map_localized_crash=localized_crash,
        )
        print(format_summary(a.profile, stats, notes))


def main():
    ap = parser()
    ap.add_argument("--no-window", action="store_true")
    a = apply_profile(ap.parse_args())
    loop, state = build(a), None
    csv_path = loop.recorder.csv_path if loop.recorder else None
    orig_path = loop.recorder.orig_path if loop.recorder else None
    loop.start(duration=a.time)
    try:
        while loop.running and not loop.camera.ended:
            loop.camera.wait()
            _, overlay, _, _, new_state = loop.tick()
            if new_state != state:
                state = new_state
                print(state)
            if not a.no_window:
                cv2.imshow("car (q=stop, x=crash)", overlay)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("x"):
                    loop.abort_crash()
                    break
                if key == ord("q"):
                    break
    finally:
        loop.close()
        loop.camera.close()
        cv2.destroyAllWindows()
        print("stopped")
        if loop.frames_total > 0:
            dr = getattr(loop.camera, "frames_drained", 0)
            dr_txt = f", {dr} stale-drained" if dr else ""
            print(f"frames: {loop.frames_total} total, {loop.frames_processed} processed, "
                  f"{loop.frames_saved} saved ({loop.saved_pct:.1f}%){dr_txt}")
    finalize_run_learning(a, loop, csv_path, orig_path)


if __name__ == "__main__":
    main()
