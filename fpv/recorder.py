"""Writes Original video, Overlay video and CSV <time,frame,wheel,speed> at the source FPS.

Uses a lightweight background writer thread by default so MP4 encoding never blocks the live
driving loop or adds latency to car commands; `close()` flushes every queued frame cleanly.
"""
import csv
import os
import queue
import threading
import cv2


class Recorder:
    def __init__(self, out_dir, name, fps, size, async_write=True):
        os.makedirs(out_dir, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.orig_path = os.path.join(out_dir, f"{name}_original.mp4")
        self.over_path = os.path.join(out_dir, f"{name}_overlay.mp4")
        self.csv_path = os.path.join(out_dir, f"{name}.csv")
        self.fps = fps
        self.vo = cv2.VideoWriter(self.orig_path, fourcc, fps, size)
        self.vv = cv2.VideoWriter(self.over_path, fourcc, fps, size)
        self.f = open(self.csv_path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["time", "frame", "wheel", "speed"])
        self.n = 0
        self._t0 = None
        self._async = bool(async_write)
        self._q = queue.Queue(maxsize=96) if self._async else None
        self._worker = None
        if self._async:
            self._worker = threading.Thread(target=self._drain, daemon=True)
            self._worker.start()

    def _drain(self):
        while True:
            item = self._q.get()
            if item is None:
                break
            orig, ovl = item
            self.vo.write(orig)
            self.vv.write(ovl)

    def write(self, original, overlay, wheel, speed, now=None):
        if self._async:
            self._q.put((original, overlay))
        else:
            self.vo.write(original)
            self.vv.write(overlay)
        if now is None:
            t = self.n / self.fps
        else:
            if self._t0 is None:
                self._t0 = now
            t = max(0.0, now - self._t0)
        self.w.writerow([f"{t:.4f}", self.n, f"{wheel:.1f}", f"{speed:.1f}"])
        self.n += 1

    def close(self):
        if self._async and self._worker is not None:
            self._q.put(None)
            self._worker.join(timeout=15.0)
            self._worker = None
        self.vo.release()
        self.vv.release()
        self.f.close()
