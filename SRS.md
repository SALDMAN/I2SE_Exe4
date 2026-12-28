# Software Requirements Specification (SRS) — Ex4 Autonomous FPV RC Car

## 1. Purpose & scope
Autonomous control of a mini RC car from its FPV video, with the goal of **as many laps as possible in 60 s** (target: 4+).
The system contains a lane detector, a late-picture compensator, a learned board map with feed-forward control, a
digital-twin simulator, a self-calibrating learner, and the interface to the real car (see README).

## 2. Users
Students of any background: install with `pip install -r requirements.txt` and run with one command.

## 3. Functional requirements
| ID | Requirement | Status |
|----|-------------|--------|
| F1 | Given an FPV frame, compute the lane middle line and draw it in yellow. | Done |
| F2 | Compute `Wheel` (0–100 %, 50 = straight, >50 right) and `Speed` (0–100 %, no reverse) and draw them. | Done |
| F3 | Process a video offline; save original video, overlay video and CSV `time,frame,wheel,speed`. | Done |
| F4 | FPV simulator with the real camera geometry, driven only by `Wheel`/`Speed`. | Done |
| F5 | Drive the simulator with the same detector and controller; detect lane departure; count laps. | Done |
| F6 | Save the same three recordings for simulator runs. | Done |
| F7 | Send Wheel/Speed to the real car, only with explicit `--go`. | Done |
| F8 | Stop the car: picture older than 0.5 s, road lost for 1 s, time over, program end. | Done |
| F9 | Work on every course board: white #1/#2, pink (dark lines), printed mat (light lines). | Detector on all; real-car tuned on white |
| F10 | Correct for a late picture using the commands already sent (`--delay`, `--top-speed`). | Done |
| F11 | Follow only the car's own road; keep following when one line is out of view. | Done |
| F12 | Learn the board from lap to lap: 120-bin map of curvature and safe speed, usable in both driving directions, saved to `profiles/<board>_map.json`. | Done |
| F13 | Use the map as feed-forward: start turns on time and raise speed on straights; lap-to-lap correction (ILC) after each lap or crash. | Done |
| F14 | Measure the real car after every run (delay, trim, steering asymmetry, yaw, estimated laps) and update `profiles/<board>.json`. | Done |
| F15 | Digital-twin simulator with measured delay, dead-band, asymmetric steering and turning drag, usable to train the map for many laps. | Done |
| F16 | Optional phone page (`run_web.py`): live overlay, Start, Stop, speed limit. | Kept from the original course tools |

## 4. Non-functional requirements
| ID | Requirement |
|----|-------------|
| N1 | Real time: detector + controller throughput >= camera FPS (25). |
| N2 | End-to-end picture delay <= 0.2 s (achieved 0.12 s). |
| N3 | Pure Python (OpenCV, NumPy), no GPU, no training data set. |
| N4 | Modular: camera -> `LaneDetector` -> `Motion` -> `TrackMapDriver` -> `Controller`/`SpeedGovernor` -> car. |
| N5 | No human in the control loop. |
| N6 | Reproducible: seeded simulator, tests run with `pytest`. |
| N7 | A bad map file must never crash a run: strict validation, fall back to learning from scratch. |

## 5. Interfaces
- `LaneDetector(target).detect(frame) -> LaneResult(points, error, confidence, boundaries, dash_x)`
- `Motion(delay, top_speed)`: `.sent(wheel, speed, now)`, `.correct(LaneResult, now)`
- `BoardMap`: `to_dict()/from_dict()`, 120 angular bins; `TrackMapDriver` localizes (2N histogram), returns `steer_ff` and `pace_hint`
- `Controller.step(LaneResult, ...) -> (wheel, speed)`; `SpeedGovernor` closes the loop on yaw rate and ground speed
- `Sim.step(wheel, speed)`, `Sim.render() -> BGR frame (848x478)`, `Track(name, reverse=False)`
- `RealCar.send(wheel, speed)`; `DriveLoop.start()/stop()/tick()`
- Profiles: `profiles/<name>.json` (settings, learned physics, run history), `profiles/<name>_map.json`

## 6. Acceptance criteria and measured status
| # | Criterion | Status |
|---|-----------|--------|
| 1 | Simulator completes >= 1 lap in < 60 s without lane departure on every board. | Met (tests) |
| 2 | For every FPV video: overlay, original and CSV exist with matching frame counts. | Met |
| 3 | `pytest` passes. | **142 / 142 passed** |
| 4 | Dashed line found within 40 px on >= 90 % of labelled frames, per board. | Met (white, pink recoloured, mat) |
| 5 | Both driving directions localize on the map and complete laps in the simulator. | Met (`tests/test_track_map.py`, `tests/test_sim.py`) |
| 6 | Real car completes a full lap in < 60 s. | **Met** |
| 7 | Real car >= 4 laps in 60 s on the white board. | **Met: 4.70 laps (run 122125), 4.71 laps (run 125611)**; other full runs 3.5–4.5 |
| 8 | Picture delay <= 0.2 s on the real car. | **Met: 0.12 s** (was 0.72 s) |

Not claimed: pink board on the real car (simulator profile only).

## 7. Learning mechanism & benchmark
1. **Per run** (`fpv/learner.py`): phase correlation on the static background gives camera yaw; with the CSV commands it
   yields delay, straight-ahead trim, left/right yaw rate, effective speed and an estimated lap count. The profile is updated with bounded steps.
2. **Per lap** (`fpv/track_map.py`): the board map stores curvature and safe speed per angular bin; lap and crash ILC raise speed
   where margins were large and lower it where the car neared an edge.
3. **In the digital twin** (`fpv/trainer.py`): many laps in both directions on the board, using the learned physics, before the next real drive.

Benchmark metrics: laps in 60 s (camera-yaw estimate), delay (s) and its correlation `r`, centre-line yaw drift (deg/s),
left/right yaw ratio, minimum edge gap in simulation (cm), lane losses, detector FPS.

| Run | Laps / 60 s | delay | r |
|---|---|---|---|
| 20261228_122125 | 4.70 | 0.12 s | 0.88 |
| 20261228_123209 | 4.47 | 0.12 s | 0.93 |
| 20261228_124055 | 4.27 | 0.12 s | 0.92 |
| 20261228_124556 | 4.31 | 0.12 s | 0.95 |
| 20261228_125611 | 4.71 | 0.12 s | 0.85 |
| 20261228_125914 | 3.46 | 0.12 s | 0.90 |

## 8. Testing strategy
- Unit: controller limits, governor, motion correction, detector on rendered and real labelled frames, map schema validation.
- Integration: full simulator laps in both directions, learner on recorded runs, live loop with fake camera and dry-run car.
- Safety: frozen video, lost lane, no video, time limit.
- Real car: `docs/test_guide.md` for calibration; every run is recorded in `out/` and reviewed through the overlay video.
