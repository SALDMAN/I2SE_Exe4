"""Live driving: newest camera frame -> detector -> controller -> car, with automatic stops."""
import threading
import time
import cv2
from fpv.detector import LaneDetector, W, draw_overlay
from fpv.motion import Motion

NO_VIDEO_S = 0.5       # newest frame older than this -> stop
LANE_LOST_S = 1.0      # road not seen for this long -> stop
MIN_CONFIDENCE = 0.4
TICK_S = 0.05          # the car expects a command about 20 times a second


class LatestFrame:
    """Reads a stream in its own thread and keeps only the newest frame.

    cap.read() can block for seconds when the Wi-Fi drops, and frames pile up when we are slow;
    here the driving loop never waits and always knows how old its picture is.
    """

    def __init__(self, source):
        self.is_file = isinstance(source, str) and "://" not in source
        self.cap = source
        if isinstance(source, str):
            self.cap = cv2.VideoCapture(source)
            if not self.cap.isOpened():
                raise SystemExit(f"Cannot open the camera {source}. Is this computer on the car's Wi-Fi?")
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 5 <= fps <= 60 else 25.0
        self.frame, self.time, self.ended = None, float("-inf"), False
        self._new, self._open = threading.Event(), True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while self._open:
            ok, frame = self.cap.read()
            if ok:
                if frame.shape[1] > W:      # large pictures only cost time
                    frame = cv2.resize(frame, (W, round(frame.shape[0] * W / frame.shape[1])),
                                       interpolation=cv2.INTER_AREA)
                self.frame, self.time = frame, time.monotonic()
                self._new.set()
            elif self.is_file:
                self.ended = True
                break
            else:
                time.sleep(0.05)
            if self.is_file:
                time.sleep(1 / self.fps)
        self.cap.release()

    def wait(self):
        """Returns when a new frame arrives, or after TICK_S."""
        self._new.wait(TICK_S)
        self._new.clear()

    def read(self):
        """(newest frame or None, its age in seconds)"""
        return self.frame, time.monotonic() - self.time

    def close(self):
        self._open = False


class DriveLoop:
    """Call tick() at least 20 times a second. Drives only between start() and stop()."""

    def __init__(self, camera, car, controller, recorder=None, target="middle", max_steer=50.0, motion=None):
        self.motion = motion or Motion(0.0)
        self.camera, self.car, self.controller, self.recorder = camera, car, controller, recorder
        self.detector, self.max_steer = LaneDetector(target), max_steer
        self.running, self.end, self.last_seen = False, None, 0.0
        self.frame = self.overlay = self.result = None
        self.wheel, self.speed, self.state = 50.0, 0.0, "stopped"
        self._lock = threading.RLock()

    def start(self, now=None, duration=None):
        with self._lock:
            now = time.monotonic() if now is None else now
            self.running, self.last_seen = True, now
            self.end = None if duration is None else now + duration

    def stop(self):
        with self._lock:
            self.running = False
            self.wheel, self.speed, self.state = 50.0, 0.0, "stopped"
            self.car.send(50, 0)

    def tick(self, now=None):
        """One step -> (frame, overlay, wheel, speed, state)."""
        with self._lock:
            now = time.monotonic() if now is None else now
            frame, age = self.camera.read()
            is_new = frame is not None and frame is not self.frame
            if is_new:
                self.frame, self.result = frame, self.detector.detect(frame)
                if self.result.confidence >= MIN_CONFIDENCE:
                    self.last_seen = now
            if self.running and self.end is not None and now >= self.end:
                self.running = False
            self.wheel, self.speed, self.state = self._decide(now, age, is_new)
            self.car.send(self.wheel, self.speed)
            self.motion.sent(self.wheel, self.speed, now)
            if is_new:
                self.overlay = draw_overlay(frame, self.result, self.wheel, self.speed)
                if self.recorder and self.running:
                    self.recorder.write(frame, self.overlay, self.wheel, self.speed)
            return self.frame, self.overlay, self.wheel, self.speed, self.state

    def _decide(self, now, age, is_new):
        if not self.running:
            return 50.0, 0.0, "stopped"
        if self.frame is None or age > NO_VIDEO_S:
            return 50.0, 0.0, "no_video"
        if now - self.last_seen >= LANE_LOST_S:
            return 50.0, 0.0, "lane_lost"
        if not is_new and self.state == "driving":
            return self.wheel, self.speed, "driving"
        wheel, speed = self.controller.step(self.motion.correct(self.result, now))
        return min(50 + self.max_steer, max(50 - self.max_steer, wheel)), speed, "driving"

    def close(self):
        with self._lock:
            self.running = False
            self.car.close()
            if self.recorder:
                self.recorder.close()
                self.recorder = None
