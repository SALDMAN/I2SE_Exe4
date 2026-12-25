# Software Requirements Specification (SRS) — Ex4 Autonomous FPV RC Car

## 1. Purpose & scope
Autonomous control of a mini RC car from its FPV video. Overlay on real videos, a matching
simulator, the real car and a phone page (see README).

## 2. Users
Students of any background (non-CS): must install and run with `pip install` + one command.

## 3. Functional requirements
| ID | Requirement |
|----|-------------|
| F1 | Given an FPV frame, compute the lane middle line and draw it in yellow. |
| F2 | Compute `Wheel` (0–100 %, 50 = straight, >50 right) and `Speed` (0–100 %, no reverse) and draw them as text. |
| F3 | Process a video offline and save Original video, Overlay video, and CSV `time,frame,wheel,speed` with one row per frame at the original FPS. |
| F4 | Provide an FPV simulator (same camera geometry/look as the real videos) driven only by `Wheel`/`Speed`. |
| F5 | Drive the simulator autonomously with the same detector + controller, detect lane departure, count laps. |
| F6 | Save the same three recordings for simulator runs. |
| F7 | Send Wheel/Speed to the real car (protocol from `my-car-control`), only with an explicit `--go`. |
| F8 | Phone page: live overlay video, state, Start, Stop, speed limit. No steering by a person. The phone connects to the computer, because the car accepts one Wi-Fi device. |
| F9 | Stop the car: newest picture older than 0.5 s, road not seen for 1 s, race time over, or program end. |
| F10 | Work on every course board: white #1, white #2, pink (dark lines) and the printed mat (light lines). |
| F11 | Correct for a late picture: steer from where the car is now, using the commands already sent (`--delay`, `--top-speed`). |
| F12 | Follow only the road the car is on: never one that lies behind a solid line. Keep following it when only one of its lines is in view. |

## 4. Non-functional requirements
| ID | Requirement |
|----|-------------|
| N1 | Real time: detector + controller throughput >= video FPS (25–30). |
| N2 | KISS: pure Python (OpenCV, NumPy), no heavy simulators, no GPU, no training data. |
| N3 | Modular interfaces: FrameSource -> LaneDetector -> Controller -> car, so the car/camera can be swapped. |
| N4 | No human in the control loop. |
| N5 | Reproducible: seeded simulator, tests runnable with `pytest`. |

## 5. Interfaces
- `LaneDetector(target).detect(frame) -> LaneResult(points, error, confidence, boundaries, dash_x)`
- `Controller.step(LaneResult) -> (wheel, speed)`
- `Sim.step(wheel, speed)`, `Sim.render() -> BGR frame` (848x478)
- `Motion(delay, top_speed)`: `.sent(wheel, speed, now)`, `.correct(LaneResult, now) -> LaneResult`
- `RealCar.send(wheel, speed)`; `DriveLoop.start() / stop() / tick()` for the live car

## 6. Acceptance criteria
1. Simulator completes >= 1 lap in < 60 s with no lane departure.
2. For every provided FPV video: overlay video, original video and CSV exist; frame counts and CSV rows match; FPS matches.
3. Processing speed >= source FPS.
4. `pytest` passes.
5. The dashed line is found within 40 px on >= 90 % of the labelled frames, for each board.
6. One lap without crossing an outer line on every simulated board, 3 seeds.
   With the picture 0.3 s late: 60 s races, and laps when the real delay is 0.2 or 0.4 s or the car is 20 % faster or slower.
7. Real car (not done yet): one full lap in < 60 s on the board chosen in class.

## 7. Training mechanism & benchmark
No learned model: the controller has a few hand-tuned parameters (`kp`, `kd`, speeds).
Tuning mechanism: `sweep.py` runs a parameter grid on every board with several seeds; keep the setting with
the most laps and zero departures.
Benchmark metrics: lap time, laps in 60 s, lane departures, max/mean lateral error (cm), detector FPS.
On real videos: share of labelled frames where the dashed line is found within 40 px; without labels: detector availability (fraction of frames with confidence > 0.5), center-line
jitter, and visual review of sampled frames.

## 8. Testing strategy
- Unit: controller direction/limits/slow-down in turns; detector on a rendered frame.
- Integration: full simulator lap; video-in -> overlay/CSV-out frame-count consistency.
- Visual: sampled overlay frames of each real video reviewed by the team.
- Safety: frozen video, lost lane, lost network, time limit (fake camera, dry-run car).
- Real car: step-by-step checks in `docs/test_guide.md` before racing.
