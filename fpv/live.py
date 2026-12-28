"""Live driving: newest camera frame -> detector -> controller -> car, with automatic stops.

Supports adaptive frame saving (`max_skip > 1`): on easy straights and steady curves, `LatestFrame`
drains intermediate frames with `cap.grab()` (no pixel decoding) and `DriveLoop` skips running the
detector, coasting smoothly on `Motion.predict()` at full 20-25 Hz command rate to save energy and
keep command latency minimal. Sharp turns, far-horizon bends, and low confidence wake up to 100%
full frame rate immediately.
"""
import math
import os
import threading
import time
import cv2
from fpv.detector import LaneDetector, W, draw_overlay
from fpv.motion import Motion, adaptive_skip

NO_VIDEO_S = 0.5       # newest frame older than this -> stop
LANE_LOST_S = 1.0      # road not seen for this long -> stop
MIN_CONFIDENCE = 0.34  # single-line tracking in tight hairpins sits at ~0.37-0.39; lost frames drop to 0.0
TICK_S = 0.05          # the car expects a command about 20 times a second

_RTSP_LOW_LATENCY_OPTS = (
    "fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0|probesize;32768|analyzeduration;200000",
    "fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0",
)


def _open_capture(source):
    """Open a video/RTSP source with 1-thread low-delay FFmpeg decoding (avoids 16-frame CPU thread buffering)."""
    n_threads_prop = getattr(cv2, "CAP_PROP_N_THREADS", None)
    ff_params = [n_threads_prop, 1] if n_threads_prop is not None else []
    is_stream = "://" in source
    if is_stream:
        for opts in _RTSP_LOW_LATENCY_OPTS:
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = opts
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, ff_params) if ff_params else cv2.VideoCapture(source, cv2.CAP_FFMPEG)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                return cap
            cap.release()
    elif ff_params:
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, ff_params)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            return cap
        cap.release()
    cap = cv2.VideoCapture(source)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class LatestFrame:
    """Reads a stream in its own thread and keeps only the newest frame.

    cap.read() can block for seconds when the Wi-Fi drops, and frames pile up when we are slow;
    here the driving loop never waits and always knows how old its picture is.
    When `skip_next(k)` is requested on a real OpenCV capture, intermediate frames are drained via
    `cap.grab()` without decoding pixels — saving energy while keeping the stream buffer empty.
    """

    def __init__(self, source, is_live_stream=None):
        self.is_file = (isinstance(source, str) and "://" not in source) if is_live_stream is None else (not bool(is_live_stream))
        self._can_grab = isinstance(source, str) or bool(is_live_stream and hasattr(source, "grab") and hasattr(source, "retrieve"))
        self.cap = source
        if isinstance(source, str):
            self.cap = _open_capture(source)
            if not self.cap.isOpened():
                raise SystemExit(f"Cannot open the camera {source}. Is this computer on the car's Wi-Fi?")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 5 <= fps <= 60 else 25.0
        self.frame, self.time, self._grab_time, self.ended = None, float("-inf"), float("-inf"), False
        self.seq = 0
        self.frames_drained = 0
        self._skip_decode = 0
        self._new, self._open = threading.Event(), True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def skip_next(self, n):
        """Skip decoding (still grab-draining) the next `n` frames to save energy and keep buffer empty."""
        self._skip_decode = max(0, int(n))

    def _run(self):
        while self._open:
            if self._can_grab:
                t_g0 = time.monotonic()
                ok = self.cap.grab()
                dt_g = time.monotonic() - t_g0
                if ok and not self.is_file:
                    # Flush any stale packets already sitting in kernel/FFmpeg buffers (<6 ms grab = already buffered)
                    drained = 0
                    while dt_g < 0.006 and drained < 4 and self._open:
                        t_g0 = time.monotonic()
                        ok_next = self.cap.grab()
                        dt_g = time.monotonic() - t_g0
                        if not ok_next:
                            break
                        drained += 1
                        self.frames_drained += 1
                if ok and self._skip_decode > 0 and self.frame is not None:
                    self._skip_decode -= 1
                    self._grab_time = time.monotonic()
                    self.seq += 1
                    self._new.set()
                    if self.is_file:
                        time.sleep(1 / self.fps)
                    continue
                frame = self.cap.retrieve()[1] if ok else None
                ok = bool(ok and frame is not None)
            else:
                ok, frame = self.cap.read()
            if ok:
                if frame.shape[1] > W:      # large pictures only cost time
                    frame = cv2.resize(frame, (W, round(frame.shape[0] * W / frame.shape[1])),
                                       interpolation=cv2.INTER_LINEAR)
                now = time.monotonic()
                self.frame, self.time, self._grab_time = frame, now, now
                self.seq += 1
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
        """Returns when a new frame (or grabbed tick) arrives, or after TICK_S."""
        self._new.wait(TICK_S)
        self._new.clear()

    def read(self):
        """(newest frame or None, age in seconds since last live frame/grab)"""
        return self.frame, time.monotonic() - max(self.time, self._grab_time)

    def close(self):
        self._open = False


class DriveLoop:
    """Call tick() at least 20 times a second. Drives only between start() and stop()."""

    def __init__(self, camera, car, controller, recorder=None, target="middle", max_steer=50.0,
                 motion=None, governor=None, max_skip=1, track_map=None):
        self.motion = motion or Motion(0.0)
        self.governor = governor
        self.track_map = track_map
        self.map_out = None
        self.max_skip = max(1, int(max_skip))
        self.step_offset = 0.0
        self.camera, self.car, self.controller, self.recorder = camera, car, controller, recorder
        self.detector, self.max_steer = LaneDetector(target), max_steer
        self.running, self.end, self.last_seen = False, None, 0.0
        self.frame = self.overlay = self.result = self._corrected = None
        self.wheel, self.speed, self.state = 50.0, 0.0, "stopped"
        self.frames_total = self.frames_processed = self.frames_saved = 0
        self._skip_left = 0
        self._last_seq = -1
        self._prev_map_t = None
        self._in_lane_lost = False
        self._abort_crashed = False
        self._had_localized_crash = False
        self._turn_radius = min(20.0, max(10.0, float(track_map.turn_circle) / 2.0)) if track_map is not None else 14.0
        self._lock = threading.RLock()

    @property
    def saved_pct(self):
        return 100.0 * self.frames_saved / max(1, self.frames_total)

    def start(self, now=None, duration=None):
        with self._lock:
            now = time.monotonic() if now is None else now
            self.running, self.last_seen = True, now
            self.end = None if duration is None else now + duration
            self._skip_left = 0

    def stop(self):
        with self._lock:
            self.running = False
            self._skip_left = 0
            if hasattr(self.camera, "skip_next"):
                self.camera.skip_next(0)
            self.wheel, self.speed, self.state = 50.0, 0.0, "stopped"
            self.car.send(50, 0)

    def abort_crash(self):
        """Operator crash-abort stop (e.g. `x` key): marks run as crashed for map corner penalty."""
        with self._lock:
            self._abort_crashed = True
            self.stop()

    def tick(self, now=None):
        """One step -> (frame, overlay, wheel, speed, state)."""
        with self._lock:
            now = time.monotonic() if now is None else now
            frame, age = self.camera.read()
            cam_seq = getattr(self.camera, "seq", None)
            is_new_frame = frame is not None and frame is not self.frame
            is_grab_tick = (cam_seq is not None and cam_seq != self._last_seq and not is_new_frame and frame is not None)
            if cam_seq is not None:
                self._last_seq = cam_seq

            if self.running and self.end is not None and now >= self.end:
                self.running = False

            # Decide whether to run heavy vision or save this frame using Motion.predict()
            did_detect = False
            did_skip = False
            cam_can_grab = bool(getattr(self.camera, "_can_grab", False))
            if is_new_frame or is_grab_tick:
                if self.running:
                    self.frames_total += 1
                want_skip = is_grab_tick or (not cam_can_grab and self._skip_left > 0)
                if self.running and want_skip and self.result is not None and self.result.confidence >= MIN_CONFIDENCE:
                    self._skip_left = max(0, self._skip_left - 1)
                    self.frames_saved += 1
                    did_skip = True
                    if is_new_frame:
                        self.frame = frame
                elif is_new_frame:
                    self.frame, self.result = frame, self.detector.detect(frame)
                    self._skip_left = 0
                    did_detect = True
                    if self.running:
                        self.frames_processed += 1
                    if self.result.confidence >= MIN_CONFIDENCE:
                        self.last_seen = now
                    if self.governor is not None and self.running:
                        use_map = self.map_out is not None and self.result.confidence >= 0.45
                        p_hint = self.map_out["pace_hint"] if use_map else None
                        p_alpha = self.map_out["alpha"] if use_map else 0.0
                        self.step_offset = self.governor.update(frame, now, pace_hint=p_hint, pace_alpha=p_alpha)

            if self.running and self.track_map is not None and (did_detect or did_skip) and self.result is not None:
                dt_m = 0.04 if self._prev_map_t is None else min(0.2, max(1e-3, now - self._prev_map_t))
                self._prev_map_t = now
                if self.speed <= 5.0 and self.motion.v < 1.0:
                    v_est = 0.0
                    omega_dps = 0.0
                elif self.governor is not None and self.governor.target_speed_cms > 0:
                    v_vis = max(self.governor.speed_cms, abs(math.radians(self.governor.omega_dps)) * self._turn_radius)
                    v_est = v_vis if v_vis > 1.0 else self.motion.v
                    omega_dps = self.governor.omega_dps
                else:
                    v_est = self.motion.v
                    omega_dps = self.governor.omega_dps if self.governor is not None else 0.0
                fit_k = float(self.detector.fit[2]) if self.detector.fit is not None else None
                self.map_out = self.track_map.step(
                    self.result, dt_m, v_est=v_est, omega_dps=omega_dps,
                    wheel=self.wheel, speed=self.speed, fit_k=fit_k,
                )

            self.wheel, self.speed, self.state = self._decide(now, age, did_detect, did_skip)
            if self.state == "lane_lost":
                if not self._in_lane_lost:
                    self._in_lane_lost = True
                    if self.track_map is not None:
                        if self.track_map.record_crash(source="real"):
                            self._had_localized_crash = True
            elif self.state == "driving":
                self._in_lane_lost = False

            # Send UDP command BEFORE overlay/recording so commands never wait on UI or disk I/O
            if self.governor is not None:
                self.car.send(self.wheel, self.speed, step_offset=self.step_offset)
                self.governor.record_command(self.wheel, self.speed, now)
            else:
                self.car.send(self.wheel, self.speed)
            self.motion.sent(self.wheel, self.speed, now)

            # Schedule adaptive frame skipping after a freshly detected driving frame
            if did_detect and self.state == "driving" and self.max_skip > 1:
                gov_v = self.governor.speed_cms if self.governor is not None else 0.0
                gov_w = abs(self.governor.omega_dps) if self.governor is not None else 0.0
                v_est = max(self.motion.v, 0.5 * self.motion.top_speed, gov_v)
                res_for_skip = self._corrected if self._corrected is not None else self.result
                self._skip_left = adaptive_skip(
                    res_for_skip, self.wheel, v_est, delay=self.motion.delay,
                    max_skip=self.max_skip, far_active=(self.detector._far_fit is not None),
                    omega_dps=gov_w,
                )
                if hasattr(self.camera, "skip_next"):
                    self.camera.skip_next(self._skip_left)
            elif self.state != "driving":
                self._skip_left = 0
                if hasattr(self.camera, "skip_next"):
                    self.camera.skip_next(0)

            if is_new_frame or did_skip:
                self.overlay = draw_overlay(self.frame, self.result, self.wheel, self.speed)
                h, w = self.overlay.shape[:2]
                if self.governor is not None:
                    if self.governor.target_speed_cms > 0:
                        tag = f"GOV:{self.governor.speed_cms:4.1f}cm/s {abs(self.governor.omega_dps):2.0f}d/s {self.step_offset:+.1f}st"
                        x_pos = int(w * 0.54)
                    else:
                        tag = f"GOV:{abs(self.governor.omega_dps):2.0f}d/s {self.step_offset:+.1f}st"
                        x_pos = int(w * 0.66)
                    cv2.putText(self.overlay, tag, (x_pos, int(h * 0.94)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.58 * (h / 478), (0, 220, 255), 2, cv2.LINE_AA)
                if self.map_out is not None:
                    if self.map_out["learning_mode"] == "mapping":
                        mtag = f"MAP:LEARN L1 s={self.map_out['s_cm']:.0f}cm"
                    else:
                        p_str = "--" if self.map_out["pace_hint"] is None else f"{self.map_out['pace_hint']:.2f}"
                        mtag = f"MAP:{self.map_out['direction'][0].upper()} L{self.map_out['lap']} {100*self.map_out['loc_conf']:2.0f}% p={p_str} {self.map_out['steer_ff']:+.0f}w"
                    cv2.putText(self.overlay, mtag, (int(w * 0.03), int(h * 0.88)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.56 * (h / 478), (0, 220, 255), 2, cv2.LINE_AA)
                if self.max_skip > 1 and self.frames_total > 0:
                    cv2.putText(self.overlay, f"SAVED:{self.saved_pct:2.0f}%", (int(w * 0.03), int(h * 0.94)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.62 * (h / 478), (80, 255, 160), 2, cv2.LINE_AA)
                if self.recorder and self.running:
                    self.recorder.write(self.frame, self.overlay, self.wheel, self.speed, now)
            return self.frame, self.overlay, self.wheel, self.speed, self.state

    def _decide(self, now, age, did_detect, did_skip):
        if not self.running:
            return 50.0, 0.0, "stopped"
        if self.frame is None or age > NO_VIDEO_S:
            return 50.0, 0.0, "no_video"
        if now - self.last_seen >= LANE_LOST_S:
            return 50.0, 0.0, "lane_lost"
        if not did_detect and not did_skip and self.state == "driving":
            return self.wheel, self.speed, "driving"
        res = self.motion.predict(self.result, now) if did_skip else self.motion.correct(self.result, now)
        self._corrected = res
        if self.track_map is not None and self.map_out is not None and self.map_out["alpha"] > 0.0:
            wheel, speed = self.controller.step(
                res,
                steer_ff=self.map_out["steer_ff"],
                pace_hint=self.map_out["pace_hint"],
                pace_alpha=self.map_out["alpha"],
            )
        else:
            wheel, speed = self.controller.step(res)
        return min(50 + self.max_steer, max(50 - self.max_steer, wheel)), speed, "driving"

    def close(self):
        with self._lock:
            self.running = False
            self.car.close()
            if self.recorder:
                self.recorder.close()
                self.recorder = None
