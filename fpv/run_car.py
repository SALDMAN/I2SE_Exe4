"""Phase 2: drive the REAL car with the same detector + controller as the simulator.

  python run_car.py                         # DRY RUN: reads camera, shows overlay, sends NOTHING
  python run_car.py --go                    # really sends commands (gentle: speed cap 25 %)
  python run_car.py --go --max-speed 40 --min-speed 25

Safety: dry-run by default, speed capped, car stops if frames stop arriving or the lane is
lost for too long, and always stops on exit.  Press q in the window to stop.
Connect your computer to the car's Wi-Fi first.  Keep a hand near the car / power switch.
"""
import argparse
import time
import cv2
from fpv.detector import LaneDetector, draw_overlay
from fpv.controller import Controller
from fpv.car import RealCar, RTSP_URL, THROTTLE_MAX

LOST_LIMIT_S = 1.0     # lane not detected this long -> stop
FRAME_TIMEOUT_S = 0.5  # no new frame this long -> stop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true", help="actually send commands to the car")
    ap.add_argument("--url", default=RTSP_URL)
    ap.add_argument("--max-speed", type=float, default=25.0)
    ap.add_argument("--min-speed", type=float, default=15.0)
    ap.add_argument("--time", type=float, default=60.0)
    ap.add_argument("--no-window", action="store_true")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.url)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera stream {a.url}. Are you on the car's Wi-Fi?")
    det = LaneDetector()
    ctl = Controller(max_speed=a.max_speed, min_speed=a.min_speed)
    car = RealCar(dry_run=not a.go, throttle_max=THROTTLE_MAX)
    print("LIVE: sending to the car" if a.go else "DRY RUN: nothing is sent (use --go)")
    t0 = last_ok = last_frame = time.time()
    try:
        while time.time() - t0 < a.time:
            ok, frame = cap.read()
            now = time.time()
            if not ok:
                if now - last_frame > FRAME_TIMEOUT_S:
                    car.send(50, 0)
                continue
            last_frame = now
            res = det.detect(frame)
            if res.confidence > 0 or len(res.points) > 0:
                last_ok = now
            if now - last_ok > LOST_LIMIT_S:
                wheel, speed = 50.0, 0.0
                print("lane lost -> stopped")
            else:
                wheel, speed = ctl.step(res)
            car.send(wheel, speed)
            if not a.no_window:
                cv2.imshow("car (q to stop)", draw_overlay(frame, res, wheel, speed))
                if cv2.waitKey(1) == ord("q"):
                    break
    finally:
        car.close()
        cap.release()
        cv2.destroyAllWindows()
        print("stopped")


if __name__ == "__main__":
    main()
