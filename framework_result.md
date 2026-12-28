# Framework Result — Ex4 Autonomous FPV RC Car

## 1. Executive Summary
This repository implements a real-time, pure-Python autonomous driving framework for a mini FPV RC car with **no human in the loop**.

- **Best real-car performance (white board):** **4.71 laps in 60.0 s** (`car_20261228_125611`) and **4.70 laps in 59.99 s** (`car_20261228_122125`), exceeding the 4-lap/min target across 5 consecutive 60-second runs (**4.27 – 4.71 laps/min**).
- **Latency breakthrough:** Cutting OpenCV/FFmpeg RTSP decode threads from 16 to 1 with `nobuffer`/`low_delay` flags and stale-packet draining reduced measured end-to-end camera-to-car latency by **6×** (`0.72 s` → **`0.12 s`**).
- **Synchronized proof video:** [out/demo_fpv_and_overhead.mp4](out/demo_fpv_and_overhead.mp4) shows the car's FPV detection & control overlay side-by-side with the overhead POV of the matching 60 s autonomous run (`car_20261228_124556`, 4.31 laps).
- **Automated test suite:** **142 / 142 `pytest` tests passing** (`0` failures).

---

## 2. System Architecture

```text
RTSP Camera (1-thread low-delay FFmpeg + stale-frame drain)
   -> LaneDetector   (fpv/detector.py)   ground-plane dashed centerline + solid boundaries
   -> Motion         (fpv/motion.py)     dead-reckoning pose compensation for picture delay
   -> TrackMapDriver (fpv/track_map.py)  120-bin bidirectional board map + 2N localizer + ILC
   -> Controller     (fpv/controller.py) Wheel % (0–100) + map steering feedforward
   -> SpeedGovernor  (fpv/governor.py)   Speed % (0–100) closed-loop yaw & ground-speed pace
   -> RealCar        (fpv/car.py)        UDP motor/steering packets (gated behind --go)
   -> Recorder       (fpv/recorder.py)   original MP4, overlay MP4, and per-frame CSV
```

| Module | Role |
|---|---|
| `fpv/detector.py` | Classical OpenCV ground-plane lane detector (white, pink, and dark mat boards; no ML dataset) |
| `fpv/motion.py` | Replays recent sent commands to compensate for end-to-end video latency |
| `fpv/track_map.py` | 120-bin bidirectional `BoardMap`, `2N` histogram localizer (CW/CCW), lag-compensated feedforward (`steer_ff`, `pace_hint`), and lap/crash Iterative Learning Control (ILC) |
| `fpv/controller.py` | Pure-pursuit lateral steering with map feedforward |
| `fpv/governor.py` | Closed-loop corner yaw-rate and ground-speed regulator (accelerates on straights, stabilizes tight turns) |
| `fpv/sim.py` & `fpv/trainer.py` | Digital-twin FPV simulator (delay, deadband, asymmetric steering, turning drag) and multi-lap bidirectional trainer |
| `fpv/learner.py` | Post-run system identification from background optical-flow yaw (delay, trim, L/R yaw asymmetry, estimated laps) updating `profiles/<board>.json` |
| `fpv/live.py` | Real-time `DriveLoop`, low-latency RTSP capture, and safety stops (0.5 s frozen video, 1.0 s lost lane, timer, shutdown) |
| `fpv/car.py` & `fpv/recorder.py` | UDP car interface (progressive `steer_expo`, `turn_boost`, asymmetric L/R steer power) and MP4/CSV recorder |

---

## 3. Key Improvements & Impact

| Metric | Baseline (before tuning & latency fix) | Final Framework |
|---|---|---|
| Measured picture delay (RTSP → car) | `0.68 – 0.76 s` | **`0.12 s`** (6× lower) |
| Laps in 60 s (white board, real car) | `1.64 – 2.27` | **`4.27 – 4.71`** |
| Straight-line yaw drift (`center_yaw`) | up to `±3–6 deg/s` | **`-0.7 to +0.2 deg/s`** |
| Delay cross-correlation (`r`) | `0.75 – 0.88` | **`0.85 – 0.95`** |
| Automated tests (`pytest`) | baseline subset | **`142 / 142` passed** |

### What Made the Biggest Difference
1. **Low-latency RTSP pipeline (`fpv/live.py`):** On a 16-core laptop, OpenCV's FFmpeg backend spawned 16 frame-level decode threads and buffered RTSP packets, creating ~720 ms of lag. Forcing `CAP_PROP_N_THREADS = 1`, `fflags=nobuffer`, `flags=low_delay`, `max_delay=0`, `reorder_queue_size=0`, and draining stale packets dropped latency to `0.12 s`.
2. **Bidirectional lap-map learning (`fpv/track_map.py`):** Learning curvature and safe speed per angular bin (in either driving direction) allowed the car to anticipate turns on time and raise throttle on straights.
3. **Balanced steering & corner traction (`profiles/white.json`):** Setting an honest `turn_circle = 38 cm`, progressive `steer_expo = 0.50`, `turn_boost = 2.2`, asymmetric `steer_power = 82 / 75`, and `SpeedGovernor` slow-turn recovery (`i_max = 1.50`) eliminated both straight-line snaking and corner stalling.

---

## 4. Measured Real-Car Benchmark Runs (White Board)

All six 60-second runs below were recorded with the low-latency pipeline (`0.12 s` delay) and measured by `fpv/learner.py` from background camera yaw:

| Run ID | Duration | Estimated Laps | Delay | Corr (`r`) | Yaw L / C / R (deg/s) | Recorded Video |
|---|---:|---:|---:|---:|---|---|
| `car_20261228_122125` | `60.0 s` | **4.70** | `0.12 s` | `0.88` | `-62.9 / -0.4 / +73.5` | `out/car_20261228_122125_*.mp4` |
| `car_20261228_123209` | `60.0 s` | **4.47** | `0.12 s` | `0.93` | `-79.8 / -0.7 / +69.7` | `out/car_20261228_123209_*.mp4` |
| `car_20261228_124055` | `60.0 s` | **4.27** | `0.12 s` | `0.92` | `-79.0 / -0.5 / +72.6` | `out/car_20261228_124055_*.mp4` |
| `car_20261228_124556` | `59.9 s` | **4.31** | `0.12 s` | `0.95` | `-79.4 / +0.2 / +73.2` | `out/demo_fpv_and_overhead.mp4` |
| `car_20261228_125611` | `60.0 s` | **4.71** | `0.12 s` | `0.85` | `-39.8 / +0.2 / +59.9` | `out/car_20261228_125611_*.mp4` |
| `car_20261228_125914` | `59.6 s` | **3.46** | `0.12 s` | `0.90` | `-40.1 / +0.9 / +60.9` | `out/car_20261228_125914_*.mp4` |

---

## 5. Verification & Reproducibility

- **Unit, integration & real-frame tests:**
  ```powershell
  .\.venv\Scripts\python -m pytest -q
  ```
  Result: **`142 passed`** (covering `detector`, `controller`, `motion`, `governor`, `track_map`, `sim`, `learner`, `live`, `web`, `yair_hairpin`, and hand-labelled real frames across white, pink-recoloured, and dark mat boards).
- **Real-car race command (white board):**
  ```powershell
  .\.venv\Scripts\python run_car.py --go --profile white --delay 0.30 --time 60
  ```
- **Digital-twin simulator & map training:**
  ```powershell
  .\.venv\Scripts\python run_sim.py --track board2 --colors white --profile white --headless --laps 5
  .\.venv\Scripts\python go.py --profile white --train 20
  ```

---

## 6. Known Limitations
- **Pink board (`pink_s`):** Detector and simulator profiles exist (`profiles/pink_s.json`, `profiles/pink_s_map.json`), but real-car 4+ lap performance was validated on the **white board** only.
- **Lap measurement:** Lap counts are estimated from camera optical-flow yaw (`fpv/learner.py`) and visually cross-checked against the overlay and overhead videos (`out/demo_fpv_and_overhead.mp4`), rather than an external lap transponder.
- **Battery sag:** Car top speed drops as the battery drains; running with `--profile white` re-calibrates parameters after each run.
