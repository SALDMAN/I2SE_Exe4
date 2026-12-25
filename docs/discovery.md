# Discovery (Step 0)

## Inputs found
- `Ex4_FPV/4.mp4 … 8.mp4`: real FPV videos, 848x478, ~25 fps (818 / 1501 / 595 / 899 / 1455 frames, 24–60 s).
- `Ex4_FPV/demo1.mp4`, `demo2.mp4`: third-person recordings of the car on the track (30 fps), not FPV; not used for detection.
- `naomital-my-car-control-e1d820c/` (the `my-car-control` starting repo), inspected:
  - Single script `beginner_car_control.py`: keyboard driving only, no autonomy.
  - Video: RTSP `rtsp://172.16.11.1/live/ch00_1` read with `cv2.VideoCapture` (frames resized to 640x360 there).
  - Control: 16-byte UDP packet to `172.16.11.1:23458`; byte 9 = steering (0x80 center, 0x40..0xC0 range, lower = left),
    byte 10 = throttle (0x80 stop, 0x8A gentle forward, 0x76 backward), byte 14 = XOR of bytes 9, 10, 11. Heartbeat ~20 Hz;
    on exit it sends stop+center 10 times.
  - Its `video/20260629103348.mp4` (1920x1080, 25 fps, 60 s) shows a lab floor with no lane lines, so it is not used as lane input
    (it only confirms the horizon at ~55 % height).
  - Mapping implemented in `fpv/car.py` (dry-run by default): Wheel 0..100 -> byte 0x40..0xC0, Speed 0..100 -> 0x80 up to 0x80 + `--power` (default 16). First test on the real car: 100 % at power 16 is very slow, and the car accepts only one Wi-Fi device at a time.

## Observations from sampled frames (`docs/frames/`)
- Track in the FPV videos: **white board with black lines**: solid black lane edges and a dashed black middle line.
  (The printed mat in the PDF is a different, colored track; the "actual track may change".)
- Camera: very low (a few cm), looking forward, wide FOV, horizon at ~53 % of the image height (y ~ 255 of 478),
  strong motion blur, some camera roll/pitch when the car turns.
- Above the horizon: room (people, furniture). Beyond the board edge: dark grey floor.
- The car drives in a lane between a solid edge and the dashed middle line (lane ~340 px wide at y ~ 440).

