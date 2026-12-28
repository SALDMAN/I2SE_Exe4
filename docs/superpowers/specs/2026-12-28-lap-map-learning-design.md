# Design: Realistic Digital-Twin Simulator & Bidirectional Iterative Lap-Map Learning (4+ Laps/Min)

**Date:** 2026-12-28  
**Project:** `C:\Users\yairs\ex4-sharp` (Ex4 — Autonomous Mini FPV RC Car)  
**Target Boards:** `white` (`board2` / Yair's white board, primary race board) and `pink_s` (secondary), **any driving direction (CW or CCW)**

---

## 1. Intent & Why

On the white board, the reactive vision pipeline (`LaneDetector` -> `Motion` -> `Controller` -> `SpeedGovernor`) already runs `~3.1–3.4` real laps/min (`~17–19 s/lap`) with `0` stops (`car_20261227_230411`, `car_20261228_003540`). Pushing faster purely reactively hits a hard physical wall: under `0.68 s` camera+command lag, the car travels `11–14+ cm` blind before steering or braking hits the wheels, so sharp `90°` corners either force slow conservative straights or cause late-turn fly-offs (`004457`, `005530`, `005701`).

**Goal:** Reach **>= 4.0 laps/min (`<= 15.0 s/lap`)** reliably by teaching the simulator and car **when to speed up on straights, when to pre-brake before sharp corners, and how early to pre-steer**, learning **both lap-by-lap within a run AND persistently across runs** in **either direction (CW or CCW)**.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- **4+ laps/min target:** Learn per-section speed (`pace`) and pre-steer (`steer_ff`) profiles around the closed loop so the car accelerates hard on straights, pre-brakes `~0.68–1.0 s` before tight corners, and pre-steers early enough to beat transport lag.
- **Within-run + cross-run learning:**
  - *Within a run:* Every completed lap immediately updates the board map for the next lap (Lap 1 -> Lap 2 -> Lap 3 -> Lap 4+).
  - *Across runs:* Saved persistently in `profiles/<profile>_map.json`; improves run-by-run and learns from crashes by braking earlier and trimming speed before the failing corner.
- **Bidirectional operation (CW & CCW):** Automatically detects which direction the car is driving within a few seconds regardless of placement, and maintains direction-specific speed & pre-steer profiles.
- **Realistic Digital-Twin Simulator (`fpv/sim.py`) & Multi-Lap Trainer (`fpv/trainer.py`):** Models real car nonlinear steering (`steer_expo`, mechanical end-stop), front-tire turning drag, battery/speed scaling, and both CW/CCW tracks; trains 15–30 laps in seconds with domain randomization.
- **Real-video bootstrapping & scale adaptation:** Can bootstrap a real board map directly from existing clean recordings (e.g. `003540`, `230411`, `214134`) and adapts `lap_length_cm` online so sim-trained maps transfer even when `boards.json` scale differs from real visual-odometry cm.
- **Safe vision fallback & zero regressions:** Feedforward fades smoothly to `0.0` whenever localization confidence drops (`< 0.60`), leaving 100% pure proven vision control active. All existing `112` tests stay green; `fpv/boards.json` stays unmodified.

### Non-Goals
- Deep RL / neural-network black-box policies (Approach 2 — kept as fallback only if Approach 1 fails to hit `4+` laps/min).
- Rewriting the OpenCV ground-plane renderer into a 3D engine or modifying `fpv/boards.json`.
- Adding a web UI / browser server (everything runs from Windows PowerShell CLI).

### Anti-Goals
- **Wrong-corner pre-steering or pre-braking:** Never fire feedforward when unlocalized (`loc_conf < 0.60`); never confuse CW and CCW directions.
- **Breaking real-car safety stops or `SpeedGovernor` overspeed protection:** `NO_VIDEO_S`, `LANE_LOST_S`, `q`/Ctrl+C stop, and `SpeedGovernor` emergency overspeed cuts remain unconditionally active.
- **Slowing the live 25 Hz loop:** Total map localization + feedforward compute must stay `< 1.0 ms/frame`.

---

## 3. Constraints

- Windows PowerShell 5.1, Python 3.14 (`.venv\Scripts\python`), OpenCV 5.1.0, NumPy 2.5.5, pytest 9.2.0 (no extra dependencies).
- Real car hardware: `0.64–0.76 s` lag, nonlinear steering with mechanical stop + `steer_expo`, front-tire drag, ±15% battery voltage drift across a session.
- Never modify `C:\Users\yairs\OneDrive\מסמכים\ex4-sharp` or `fpv/boards.json`.
- Default `Sim(...)` with `physics=None, reverse=False` and `run_sim.run(...)` with `track_map=None` preserve exact backward compatibility for `tests/test_sim.py`.

---

## 4. Approaches Considered

1. **Approach 1 — Realistic Digital-Twin Simulator + Bidirectional Iterative Lap-Map Learning *(Chosen)*:**
   - Upgrade `Sim` to model real steering/drag/battery physics + CW/CCW support; add a shared 1D bidirectional closed-loop `BoardMap` + `2N` histogram self-localizer + Iterative Learning Control (ILC) that learns when to accelerate, pre-brake, and pre-steer across laps and runs.
   - *Why chosen:* Directly eliminates the `0.68 s` reactive lag wall, visibly learns corner-by-corner speed & pre-steer in seconds in `Sim` and 1–3 real runs, supports both CW & CCW automatically, and safely falls back to pure vision.
2. **Approach 2 — Fast Vectorized RL Simulator *(Fallback)*:**
   - Neural/evolutionary policy over thousands of simulated laps. High sim-to-real transfer risk and black-box debugging; reserved if Approach 1 falls short.
3. **Approach 3 — Physics-Only Simulator + Global Parameter Auto-Tuning *(Rejected)*:**
   - No per-corner memory; remains capped by reactive vision under `0.68 s` lag.

---

## 5. Architecture & Detailed Design

### 5.1 Realistic Digital-Twin Simulator (`fpv/sim.py`)
1. **Bidirectional `Track` & `Sim`:**
   - Add optional `reverse=False` parameter to `Track(shape="oval", colors="white", reverse=False)` and `Sim(..., reverse=False, start_idx=0)`.
   - When `reverse=True`, `center` is reversed (`center[::-1]`), `tangent`/`normal` are recomputed automatically, and `outer`/`inner` polygon winding is preserved for `room()` so both CW and CCW simulation work identically on every board (`board1`, `board2`, `pink`, `pink_s`, `yair`, `oval`) without editing `fpv/boards.json`.
2. **Real-car `physics` extensions (all optional, default to ideal behavior when omitted):**
   - `steer_expo` (default `0.0`): applies `(1 - expo) * x + expo * x * |x|` matching `RealCar.wheel_to_byte`.
   - `steer_sat` (default `1.0`): mechanical steering stop (`x = clip(x / steer_sat, -1.0, 1.0)`), matching real hardware end-stop saturation.
   - `turn_drag` (default `0.0`, e.g. `0.25` white / `0.45` pink): slows steady-state forward speed by `1 - turn_drag * |steer / max_steer|` in turns; `turn_boost_comp` (default `0.0`) models `RealCar`'s `turn_boost` drag cancellation.
   - `speed_scale` (default `1.0`): battery voltage multiplier for domain-randomized training (`0.88..1.12`).
   - `yaw_noise_dps` (default `0.0`): small yaw perturbation for robustness validation.
   - `start_idx` (default `0`): start anywhere on the loop so localization never cheats on `s = 0`.
3. **Physics calibration in `fpv/learner.py`:** `fit_physics()` additionally saves measured `steer_expo` and `turn_drag` (estimated from straight vs. turn visual ground-speed ratio) into `profile["physics"]`.

### 5.2 Bidirectional Board Map & Self-Localizer (`fpv/track_map.py`)

#### A. Canonical Data Model (`BoardMap`) — *Engineering Call*
Stored as JSON in `profiles/<profile>_map.json` (`"version": 1`), discretized into `N = 120` uniform arc-length bins around the canonical loop (`0 .. N-1`):
- **Shared geometric fingerprint (canonical direction `dir = +1`):**
  - `lap_length_cm`: learned loop circumference in detector-cm (automatically rescaled if real odometry differs from sim!).
  - `k_ref[N]`: signed road curvature (`1/cm`) — **speed-invariant**.
  - `k_far_ref[N]`: signed far-ahead bend (`rad` from `_road_ahead`) — **speed-invariant**.
  - `omega_cm_ref[N]`: signed yaw per cm (`rad/cm`) — **speed-invariant**.
  - *(For reverse travel `dir = -1`, the geometric reference at bin `i` is simply the canonical loop traversed backward with flipped signs: `(-k_ref[::-1], -k_far_ref[::-1], -omega_cm_ref[::-1])`!)*
- **Per-direction learned control schedules (`fwd` and `rev` dicts, independent because braking zones and L/R asymmetry are NOT mirror-symmetric):**
  - `pace[N]`: **single canonical normalized speed target in `[0.0, 1.0]`** (`0.0` = safest corner minimum, `1.0` = full straight maximum) — transfers seamlessly between `Sim` and real car!
  - `steer_ff[N]`: learned feedforward steering trim in `[-22.0, +22.0]` wheel %.
  - `visits[N]`: observation count per bin.
- **Metadata:** `laps_learned`, `runs_learned`, `best_lap_s`, `best_lpm`, `history` (last 30 laps: `dir`, `lap_s`, `lpm`, `min_gap_cm`, `max_err`, `source`).

#### B. Cold-Start Map Building (Lap 1) & Real-Video Bootstrapping
- **Online cold start (no map yet, or `--reset-map`):**
  - Drives Lap 1 purely on vision while logging `(s_cum, k_near, bend_far, omega_per_cm, err, wheel, speed, conf, edge_gap)`.
  - Uses sensor-only odometry (`v_est = motion.v` in `Sim`; fused `0.65 * v_visual + 0.35 * v_motion` on real car — never cheats with `sim.pos`!).
  - **Automatic Lap Closure:** after `s_cum >= 300 cm` and `|cum_yaw_deg| >= 300°`, correlates the most recent `110 cm` `(k_near, bend_far)` window against the opening `110 cm`. At normalized correlation peak `>= 0.78`, closes the loop (`lap_length_cm = s_peak`), resamples into `N = 120` bins, initializes `fwd.pace` (and mirrored safe initial `rev.pace`) from curvature, and activates Lap 2 immediately.
- **Real-video bootstrapping (`--bootstrap-run out/car_20261228_003540`):**
  - Replays any clean recorded real run through `LaneDetector` + `SpeedGovernor` + `TrackMapDriver` offline to build and save `profiles/<name>_map.json` with the exact physical board circumference (`~412 cm` white, `~340 cm` pink_s) and real curvature fingerprint in ~5 seconds!

#### C. `2N` Bidirectional Circular Histogram Localizer (`< 0.25 ms/frame`)
Maintains two normalized probability halves `bel_fwd[N]` and `bel_rev[N]` with `sum(bel_fwd) + sum(bel_rev) == 1.0`:
1. **Init:** Uniform `1 / (2N)` across all `2N` states — the car can be placed **anywhere on the board, facing either CW or CCW**, with zero manual setup!
2. **Predict (each frame):** shifts `bel_fwd` forward by `+d_bins = (v_est * dt) / bin_cm` and `bel_rev` forward along its reversed index by `+d_bins` (with narrow circular diffusion `[0.12, 0.76, 0.12]`).
3. **Update (each frame):** compares live `(k_near, bend_far, omega_per_cm)` against canonical `(k_ref, k_far_ref, omega_cm_ref)` for `bel_fwd` and sign-flipped reversed reference for `bel_rev`; multiplies likelihoods, adds small uniform escape floor `1e-4 / (2N)` (allows automatic recovery if picked up and moved by hand!), and renormalizes.
4. **Online length-scale adaptation:** when a lap completes cleanly (`loc_conf >= 0.75`), compares measured odometry lap distance `s_lap` against `lap_length_cm`; if off by `5%..35%` (e.g. transferring a `589 cm` sim map to a `412 cm` real board!), smoothly adapts `lap_length_cm` via EMA (`0.35`) so the histogram filter locks tightly on real hardware.
5. **Lock & Safety Gate:**
   - Direction `dir_hat = "fwd"` if `sum(bel_fwd) >= sum(bel_rev)` else `"rev"`.
   - `i_hat = argmax(bel_active)`, `loc_conf = sum(bel_active[(i_hat - 3)..(i_hat + 3) mod N])`.
   - **Feedforward gate:** `alpha = clip((loc_conf - 0.60) / 0.25, 0.0, 1.0)`. When `loc_conf < 0.60`, **`alpha = 0.0`** (100% pure vision).

#### D. Lag-Compensated Feedforward & Control Authority — *Engineering Call*
When `alpha > 0` (using active direction schedule `sched = map.fwd` or `map.rev`):
1. **Pre-steering (`steer_ff_cmd`):**
   - Lookahead `d_steer = v_est * (delay + 0.08)` cm -> bin `j_s`.
   - `steer_ff_cmd = alpha * clip(sched.steer_ff[j_s] + K_CURV_FF * k_active[j_s], -22.0, +22.0)` added inside `Controller.step(res, steer_ff=...)` *before* `smooth` and `MAX_DW` clipping so steering remains silky smooth.
2. **Pre-braking & straight acceleration (`pace_cmd`):**
   - Braking preview window `[i_hat .. i_hat + brake_bins]` (`d_brk = v_est * (delay + 0.35)` cm): `pace_cmd = min(sched.pace[window])`.
   - **In `Controller.step(res, steer_ff=0.0, pace_hint=None, pace_alpha=0.0)`:**
     - Maps `pace_cmd` linearly to `map_speed = min_speed + pace_cmd * (max_speed - min_speed)`.
     - **Bidirectional authority (blended by `pace_alpha`):** `target = (1 - pace_alpha) * reactive_target + pace_alpha * map_speed`, STILL clamped to `min(target, min_speed)` whenever `res.confidence < 0.4`! This lets ILC both pre-brake earlier before hairpins AND carry higher speed through clean sweeping curves (instead of being permanently capped by reactive slowdown).
   - **In `SpeedGovernor.update_from_motion(..., pace_hint=None, pace_alpha=0.0)` (real car):**
     - Scales `v_tgt` smoothly (`0.75x .. 1.35x`) and `target_yaw_dps` (`0.85x .. 1.25x`) based on `pace_hint`, **AND** adds an immediate lag-free feedforward throttle trim `ff_step = pace_alpha * clip((pace_hint - 0.5) * 1.0, -0.60, +0.40)` (suppressed if emergency overspeed cut is active!) — bypassing `SpeedGovernor`'s deadband so proactive pre-braking actually slows the car `0.68 s` *before* a hairpin!

#### E. Iterative Learning Control (ILC) — Lap-by-Lap & Run-by-Run
Triggered on **every completed lap** during a run AND on **run exit / crash**:
- **Per-bin stress `stress[i]`** from the lap trace: max `|err|`, wheel saturation (`|w - 50| >= 47`), low confidence (`conf < 0.5`), overspeed yaw (`|omega| > 1.45 * target_yaw`), and (in `Sim`) tight `edge_gap < 1.2 cm`.
- **`pace[N]` update (smooth circularly over `±2` bins):**
  - Clean bin (`stress < 0.25`): `pace[i] = min(1.0, pace[i] + 0.05)` (speeds up gradually each lap!).
  - Stressed/wide bin (`stress >= 0.55`): `pace[approach_window] -= 0.09` (brakes earlier and slows the wide corner!).
  - **Crash / off-track / `lane_lost` event:** `pace[65 cm approach window] -= 0.18` (immediate safety backoff on that exact corner!).
- **`steer_ff[N]` causal update (shifted back by `delay` bins `bin_act`, smoothed over `±1` bin):**
  - `steer_ff[bin_act] = clip(0.95 * steer_ff[bin_act] + eta_w * clip(mean_err[i], -0.4, 0.4), -22.0, +22.0)`.
- **Slow geometry EMA (`beta = 0.12`):** updates `k_ref`, `k_far_ref`, `omega_cm_ref` on high-confidence bins (`conf >= 0.75`).

### 5.3 Multi-Lap Simulator Trainer (`fpv/trainer.py`, `go.py --train N`)
- Invoked via `python go.py --profile white --train 20` (or `python -m fpv.trainer --profile white --laps 25 --both-dirs`).
- Runs `N` multi-lap episodes on the upgraded digital-twin `Sim`:
  - `60%` nominal physics, `40%` domain-randomized (`speed_scale in [0.88, 1.12]`, `delay ±0.04 s`, random `start_idx`, optional CW + CCW mix).
  - Persists improved `profiles/<name>_map.json` incrementally so running `--train 20` twice builds cumulatively on previous training.
  - Prints a clear lap-by-lap progression (`Ep 1 -> Ep N: laps/min, min_edge_gap, loc_conf`) and runs a clean 60 s validation episode at the end.

### 5.4 Live Car Integration & `fpv/learner.py` Coexistence — *Engineering Calls*
- **`DriveLoop` (`fpv/live.py`):**
  - Accepts optional `track_map=None`. Calls `track_map.step(...)` each detected frame (`< 0.3 ms`), passes `(steer_ff, pace_hint, pace_alpha)` to `Controller` & `SpeedGovernor`, and triggers online lap-by-lap ILC updates automatically during the 60 s run!
  - Draws `MAP:F L2 92% p=0.85 +7w` (or `MAP:LOCKING 35%` / `MAP:LEARN L1`) on the overlay.
  - **Real-car crash-event triggers:** records an immediate crash penalty in `TrackMap` whenever `state` enters `"lane_lost"` mid-run, when the operator presses **`x`** (crash-abort stop, vs **`q`** for clean stop), or if exiting early with severe instability (`conf < 0.35` or `|err| > 0.45` in the last `0.8 s`).
- **Dry-run safety:** `run_car.py` only auto-saves `profiles/<profile>_map.json` when **`--go` is passed** (and not `--no-learn`), so `--url <video>` dry-runs never accidentally overwrite your race map; explicit `--bootstrap-run <prefix>` is provided to intentionally build/update a map from a recorded video.
- **Coexistence with `fpv/learner.py`:** when a `BoardMap` is active for a `--profile` run, `learn_from_run` still updates real hardware physics (`delay`, `trim`, `left_steer_power`, `top_speed`, `turn_drag`), **skips** pure-reactive `optimize_in_sim()` (so it never clobbers map-tuned speeds), and skips global early-crash `max_speed` cuts whenever `TrackMap` was localized (`loc_conf >= 0.60`) and already applied a targeted per-corner penalty.
- **CLI flags (`run_car.py` & `go.py`):** `--no-map`, `--reset-map`, `--train N` (on `go.py`), `--reverse` (on `go.py`/`run_sim.py`), `--bootstrap-run <prefix>` (on `fpv/trainer.py`).

---

## 6. Verification & Success Criteria

1. **Unit & Regression Suite:**
   - All `112` existing tests (`pytest`) stay 100% green (`fpv/boards.json` unmodified).
   - New `tests/test_track_map.py` + `tests/test_sim.py` additions verify:
     - Digital-twin `Sim` (`reverse=True`, `steer_expo`, `steer_sat`, `turn_drag`, `speed_scale`, `start_idx`).
     - Sensor-only Lap 1 closure within `±8%` of true circumference.
     - Bidirectional `2N` histogram localization from random unknown `start_idx` in **both CW and CCW** (`loc_conf > 0.75` within `< 120 cm`), lock retention under `±15%` speed drift, and `alpha -> 0.0` safety fallback when kidnapped.
     - Lap-by-lap & cross-run ILC progression (faster lap times + crash backoff on the specific corner) and JSON persistence.
     - `SpeedGovernor` `pace_hint` feedforward and `fpv/learner.py` coexistence.
2. **60 s Simulator Target Benchmark (`>= 4.0` laps/min):**
   - On `board2` (`white`) and `pink_s` with `0.68 s` lag at `Sim.MAX_SPEED = 45 cm/s` (both CW and CCW): trained `BoardMap` beats reactive baseline substantially and reaches **`>= 4.0` laps/min** with **`0` crashes** across both nominal and `±10%` speed-perturbed 60 s validation runs.
3. **Real-Video Offline Validation (on `003540`, `230411`, and `214134`):**
   - Bootstrapping from `003540` (white CCW) and replaying `230411` (white CCW) achieves localization lock (`loc_conf > 0.75`), detects `dir = "fwd"` / `"rev"` accurately, stays `< 0.5 ms/frame`, and produces sensible high-pace straights + pre-braked hairpins before putting the real car on the board.

---

## 7. Left to Implementation Plan

- Exact histogram likelihood sigmas (`sigma_k`, `sigma_b`, `sigma_o`), ILC step sizes (`+0.05` / `-0.09` / `-0.18`), and curvature preview gain `K_CURV_FF` — tuned and verified quantitatively against `Sim` and Yair's `003540`/`230411`/`214134` real runs during implementation.
