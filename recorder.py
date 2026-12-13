"""Writes Original video, Overlay video and CSV <time,frame,wheel,speed> at the source FPS."""
import csv
import os
import cv2


class Recorder:
    def __init__(self, out_dir, name, fps, size):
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

    def write(self, original, overlay, wheel, speed):
        self.vo.write(original)
        self.vv.write(overlay)
        self.w.writerow([f"{self.n / self.fps:.4f}", self.n, f"{wheel:.1f}", f"{speed:.1f}"])
        self.n += 1

    def close(self):
        self.vo.release()
        self.vv.release()
        self.f.close()
