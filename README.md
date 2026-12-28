# Ex4 â€” The Amazing Race: autonomous FPV control of a mini RC car

## Problem
Given the live FPV video of a mini RC car, compute â€” in real time â€” the lane middle and the controls
(**Wheel** 0â€“100 %, 50 % = straight; **Speed** 0â€“100 %, no reverse) so the car drives as many laps as possible in
one minute, without leaving the lane and **without a human in the loop**.

## Result
On the white board the real car drove **4.70 laps in 59.99 s** (run `car_20261228_122125`), and a later run reached
**4.71 laps** (`car_20261228_125611`). Laps are estimated from the car's own camera yaw (`fpv/learner.py`), not counted by hand.

| | before | after |
|---|---|---|
| Picture delay (RTSP â†’ detector) | 0.72 s | **0.12 s** |
| Laps in 60 s (white board) | 1.6 â€“ 2.8 | **4.3 â€“ 4.7** |

Videos of 17 full-length runs are in [out/](out) (`*_original.mp4` = camera, `*_overlay.mp4` = what the car sees and decides).

## How it works
```
camera (RTSP, 1 decode thread, no buffering)
   -> LaneDetector  (fpv/detector.py)   dashed middle line + solid side lines, ground-plane geometry
   -> Motion        (fpv/motion.py)     moves the line to where the car is NOW (picture is late)
   -> TrackMapDriver(fpv/track_map.py)  learned lap map: where am I on the board, what comes next
   -> Controller    (fpv/controller.py) Wheel %, plus feed-forward steering from the map
   -> SpeedGovernor (fpv/governor.py)   Speed %: fast on straights, slows for bends, closed loop on yaw rate
   -> RealCar       (fpv/car.py)        UDP to the car, only with --go
Recorder (fpv/recorder.py) saves original video, overlay video and CSV for every run.
```
- **Detector** â€” classical OpenCV, no training data. Works on white boards, pink boards and the printed mat.
- **Late picture** â€” the commands sent since the frame was taken are replayed, so steering uses the car's current pose.
- **Board map (new)** â€” every lap the car stores curvature and the speed it could safely hold in 120 angular bins of the
  board. It localizes itself in either driving direction, then looks ahead: turns start on time and speed rises on
  straights. A lap-to-lap learner (ILC) adds speed where it was safe and removes it where the car got close to an edge.
  Maps are in [profiles/white_map.json](profiles/white_map.json) and [profiles/pink_s_map.json](profiles/pink_s_map.json).
- **Digital-twin simulator** â€” [fpv/sim.py](fpv/sim.py) reproduces delay, steering asymmetry, motor dead-band and
  turning drag measured on the real car; [fpv/trainer.py](fpv/trainer.py) trains the map in it for many laps, in both directions.
- **Learner** â€” after each `--go` run [fpv/learner.py](fpv/learner.py) measures delay, trim and yaw from the recorded video and
  updates `profiles/<board>.json`.
- **Safety stops** â€” no new picture for 0.5 s, road lost for 1 s, time up, or program end.

## Quick start (Python 3.10+)
```
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python go.py                       # simulator window, 60 s race (q = quit)
```
Linux / macOS: `python3 -m venv .venv`, `.venv/bin/pip ...`, `.venv/bin/python ...`.

## Driving the real car
Connect the computer to the car's Wi-Fi, then:
```
.\.venv\Scripts\python run_car.py                                            # camera only, sends nothing
.\.venv\Scripts\python run_car.py --go --profile white --delay 0.30 --time 60   # the 4.7-lap setup
```
`--profile white` loads the saved settings (power, steering, turn circle, speeds) and the board map, and learns from the run.
Useful flags: `--power`, `--min-power`, `--steer-power`, `--left-steer-power`, `--trim`, `--steer-expo`, `--turn-boost`,
`--turn-circle`, `--min-speed`, `--max-speed`, `--no-learn`, `--no-map`, `--reset-map`, `--no-record`. See `--help`.
First-time calibration: [docs/test_guide.md](docs/test_guide.md).

## Simulator and training
```
.\.venv\Scripts\python run_sim.py --track board2 --colors white --profile white --headless --laps 5
.\.venv\Scripts\python run_sim.py --track board2 --reverse --profile white      # other direction
.\.venv\Scripts\python go.py --profile white --train 20                         # train the map over 20 simulated episodes
```
Boards: `board1`, `board2`, `pink`, `pink_s`, `yair`, `oval`; colours `white`, `pink`, `dark`.
`--save-map` writes the learned map back to `profiles/<name>_map.json` (off by default so a real map is never overwritten by a simulation).

## Tests
```
.\.venv\Scripts\python -m pytest -q        # 142 tests, about 7 minutes
```
Covers detector (hand-labelled real frames, three boards), controller, motion, governor, simulator, board map, learner and live loop.

## Layout
| Path | Content |
|---|---|
| `fpv/` | detector, motion, controller, governor, track_map, sim, trainer, learner, live loop, car, recorder |
| `profiles/` | learned car settings and board maps (`white`, `pink`, `pink_s`) |
| `tests/` | pytest suite and labelled frames |
| `run_car.py`, `run_sim.py`, `go.py` | real car, simulator, quick demo / trainer |
| `run_web.py`, `run_video.py`, `score_video.py`, `sweep.py` | original course tools: phone page, video overlay, scoring, parameter sweep |
| `out/` | recordings of real runs |
| [SRS.md](SRS.md) | requirements and acceptance status |

## Known limitations
- Tuned and measured on the **white board**; the pink board has a simulator-only profile and is weaker on the real car.
- The lap count is an estimate from camera yaw, verified against the overlay videos, not an external sensor.
- Latency depends on the laptop: the 0.12 s result needs the single-thread low-delay decoder in `fpv/live.py`.
- Battery level changes top speed; re-run the learner (`--profile white`) after a long session.
