# Software Requirements Specification (SRS) — Ex4 Autonomous FPV RC Car

## 1. Purpose & scope
Autonomous control of a mini RC car from its FPV video. Phase 1 = lane-center overlay on real videos and a
matching simulator (see README). Phase 2 = real car + smartphone web app.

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
| F7 | (Phase 2) Send Wheel/Speed to the real car through `my-car-control`; (Phase 2) simple web UI. |

## 4. Non-functional requirements
| ID | Requirement |
|----|-------------|
| N1 | Real time: detector + controller throughput >= video FPS (25–30). |
| N2 | KISS: pure Python (OpenCV, NumPy), no heavy simulators, no GPU, no training data. |
| N3 | Modular interfaces: FrameSource -> LaneDetector -> Controller -> car, so the car/camera can be swapped. |
| N4 | No human in the control loop. |
| N5 | Reproducible: seeded simulator, tests runnable with `pytest`. |

## 5. Interfaces
- `LaneDetector.detect(frame) -> LaneResult(points, error, heading, confidence)`
- `Controller.step(LaneResult) -> (wheel, speed)`
- `Sim.step(wheel, speed)`, `Sim.render() -> BGR frame` (848x478)
- Phase 2: replace `Sim` with an adapter to `my-car-control` (API to be inspected first).

## 6. Acceptance criteria (Phase 1)
1. Simulator completes >= 1 lap in < 60 s with no lane departure.
2. For every provided FPV video: overlay video, original video and CSV exist; frame counts and CSV rows match; FPS matches.
3. Processing speed >= source FPS.
4. `pytest` passes.

## 7. Training mechanism & benchmark
No learned model: the controller is a hand-tuned PD loop with parameters (`kp`, `kh`, `kd`, speeds).
Tuning mechanism: run the simulator headless over a parameter grid / several seeds and keep the setting with
the fastest lap with zero departures.
Benchmark metrics: lap time, laps in 60 s, lane departures, max/mean lateral error (cm), detector FPS.
On real videos (no ground truth): detector availability (fraction of frames with confidence > 0.5), center-line
jitter, and visual review of sampled frames.

## 8. Testing strategy
- Unit: controller direction/limits/slow-down in turns; detector on a rendered frame.
- Integration: full simulator lap; video-in -> overlay/CSV-out frame-count consistency.
- Visual: sampled overlay frames of each real video reviewed by the team.
- Phase 2: hardware-in-the-loop checks (latency, steering calibration) before racing.
