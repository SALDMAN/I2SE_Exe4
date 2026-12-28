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
import time
import cv2
from fpv.car import POWER, RTSP_URL, STEER_POWER, RealCar, power_steps
from fpv.controller import Controller
from fpv.live import DriveLoop, LatestFrame
from fpv.motion import Motion
from fpv.recorder import Recorder
from fpv.sim import Sim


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
    ap.add_argument("--steer-power", type=power_steps, default=STEER_POWER,
                    help="how far wheel 0 and 100 turn the front wheels, 1-127")
    ap.add_argument("--turn-circle", type=between(10, 300), default=None,
                    help="cm across the circle the car drives at wheel 100 with this --steer-power (see docs/test_guide.md)")
    ap.add_argument("--delay", type=between(0, 1), default=0.3, help="seconds the picture arrives late")
    ap.add_argument("--top-speed", type=between(1, 200), default=None,
                    help="cm/s at speed 100 with this --power (see docs/test_guide.md)")
    ap.add_argument("--target", choices=["left", "middle", "right"], default="middle")
    ap.add_argument("--time", type=float, default=None, help="seconds to drive (default: no limit)")
    ap.add_argument("--out", default="out")
    return ap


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
    print("LIVE: sending to the car" if a.go else "DRY RUN: nothing is sent (use --go)")
    print(f"recording to {a.out}/{name}_*.mp4 and .csv")
    return DriveLoop(camera, RealCar(dry_run=not a.go, power=a.power, steer_power=a.steer_power),
                     Controller(max_speed=a.max_speed, min_speed=min(a.min_speed, a.max_speed), max_steer=steer_angle(a)),
                     Recorder(a.out, name, camera.fps, (w, h)), a.target, a.max_steer,
                     Motion(a.delay, top_speed(a), steer_angle(a)))


def main():
    ap = parser()
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args()
    loop, state = build(a), None
    loop.start(duration=a.time)
    try:
        while loop.running and not loop.camera.ended:
            loop.camera.wait()
            _, overlay, _, _, new_state = loop.tick()
            if new_state != state:
                state = new_state
                print(state)
            if not a.no_window:
                cv2.imshow("car (q to stop)", overlay)
                if cv2.waitKey(1) == ord("q"):
                    break
    finally:
        loop.close()
        loop.camera.close()
        cv2.destroyAllWindows()
        print("stopped")


if __name__ == "__main__":
    main()
