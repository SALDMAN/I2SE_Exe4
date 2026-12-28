# Realistic Digital-Twin Simulator & Bidirectional Iterative Lap-Map Learning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade the FPV simulator into a realistic bidirectional digital twin of the real RC car and add a shared 1D bidirectional lap-map learner (`fpv/track_map.py` + `fpv/trainer.py`) so both the simulator and real car learn when to accelerate, pre-brake, and pre-steer across laps and across runs to exceed 4.0 laps/min.

**Architecture:** `fpv/sim.py` gains optional CW/CCW `reverse`, `start_idx`, and realistic car physics (`steer_expo`, `steer_sat`, `turn_drag`, `speed_scale`). `fpv/track_map.py` implements a 120-bin closed-loop `BoardMap` (persisted as JSON in `profiles/<name>_map.json`), a `< 0.25 ms` `2N` bidirectional circular histogram localizer with a confidence gate (`alpha = 0` below `0.60`), lag-compensated feedforward (`steer_ff` + `pace`), and lap-end/crash Iterative Learning Control (ILC). Feedforward plugs cleanly into `Controller.step()`, `SpeedGovernor.update_from_motion()`, `run_sim.py`/`go.py`/`fpv/trainer.py`, and `DriveLoop`/`run_car.py`/`fpv/learner.py` with automatic pure-vision fallback.

**Tech Stack:** Python 3.14 (`.venv\Scripts\python`), NumPy 2.5.5, OpenCV 5.1.0, pytest 9.2.0, Windows PowerShell 5.1. No new external dependencies.

**Spec:** [docs/superpowers/specs/2026-12-28-lap-map-learning-design.md](file:///C:/Users/yairs/ex4-sharp/docs/superpowers/specs/2026-12-28-lap-map-learning-design.md)

## Global Constraints

- Windows PowerShell 5.1 (`.\.venv\Scripts\python`; never bare `python` or bash `&&`).
- No new third-party dependencies (standard library + NumPy + OpenCV only).
- Never modify `C:\Users\yairs\OneDrive\מסמכים\ex4-sharp` or `fpv/boards.json`.
- Default `Sim(...)` (`physics=None, reverse=False, start_idx=0`), `run_sim.run(...)` (`track_map=None`), `Controller.step(res)`, `SpeedGovernor.update_from_motion(...)`, and `DriveLoop(...)` (`track_map=None`) must stay 100% backward-compatible with all 112 existing `pytest` tests.
- Real-car safety stops (`NO_VIDEO_S`, `LANE_LOST_S`, `q`/Ctrl+C, `SpeedGovernor` overspeed cuts) remain unconditionally active; map overhead must stay `< 1.0 ms/frame`.

## Review Focus

1. **Reversed `Track.room()` polygon winding on explicit-edge boards (`yair`):** reversing `center` must keep `room(pos)` positive inside the road and negative outside so `Sim(track=Track("yair", reverse=True))` does not trigger `off_track` on frame 0 (pinned in Task 1).
2. **Corrupt, empty, or wrong-version `profiles/<name>_map.json` on disk:** `load_map()` must return `None` cleanly instead of crashing `run_car.py` at race time (pinned in Task 2).
3. **Zero-speed / stationary start (`v_est == 0` for 2+ seconds):** `TrackMapDriver.step()` must not divide by zero, advance histogram bins, corrupt curvature bins, or trigger false lap closure while sitting on the start line (pinned in Task 2).
4. **Kidnapped / hand-moved car mid-run (or flipped direction):** histogram filter must drop `alpha -> 0.0` when observations contradict belief and re-lock onto the new position and direction within `< 150 cm` (pinned in Task 2).
5. **Dry-run safety & mid-run `lane_lost` recovery:** `--url <video>` without `--go` must never overwrite `profiles/<name>_map.json`; mid-run `lane_lost` must apply a targeted corner penalty once per event without breaking subsequent frames on recovery (pinned in Task 6).

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `fpv/sim.py` | Modify | Add `Track(..., reverse=False)`, `Sim(..., reverse=False, start_idx=0)`, and `physics` keys (`steer_expo`, `steer_sat`, `turn_drag`, `turn_boost_comp`, `speed_scale`, `yaw_noise_dps`). |
| `fpv/track_map.py` | Create | `BoardMap` (120-bin bidirectional schema + JSON load/save), `TrackMapDriver` (cold-start Lap 1 builder & lap closure, `2N` histogram localizer, online scale adaptation, lag-compensated `steer_ff`/`pace` feedforward, lap-end & crash ILC). |
| `fpv/controller.py` | Modify | Add optional `steer_ff=0.0, pace_hint=None, pace_alpha=0.0` to `Controller.step()`. |
| `fpv/governor.py` | Modify | Add optional `pace_hint=None, pace_alpha=0.0` to `SpeedGovernor.update()` and `update_from_motion()` (dynamic speed/yaw scaling + lag-free `ff_step` trim). |
| `fpv/trainer.py` | Create | Multi-lap digital-twin trainer (`train_board_map` with domain randomization + CW/CCW) and real-video map bootstrapper (`bootstrap_map_from_run`). |
| `run_sim.py`, `go.py` | Modify | Wire `reverse`, `start_idx`, `track_map` into `run_sim.run()`; add `--train N`, `--reverse`, `--no-map`, `--reset-map` CLI flags to `go.py`. |
| `fpv/live.py`, `run_car.py`, `fpv/learner.py` | Modify | Wire `track_map` into `DriveLoop` (overlay, mid-run `lane_lost` penalty, `x` crash-abort vs `q` clean stop, `--go`-only auto-save), extend `fit_physics()`, make `learn_from_run()` map-aware. |
| `tests/test_sim.py`, `tests/test_track_map.py`, `tests/test_controller.py`, `tests/test_governor.py`, `tests/test_live.py`, `tests/test_learner.py` | Create/Modify | Unit, integration, and real-video offline verification tests for all new components and Review Focus cases. |

---

### Task 1: Realistic Bidirectional Digital-Twin Simulator (`fpv/sim.py`)

**Files:**
- Modify: `C:\Users\yairs\ex4-sharp\fpv\sim.py:44-238`
- Test: `C:\Users\yairs\ex4-sharp\tests\test_sim.py`

**Interfaces:**
- Consumes: `fpv/boards.json` (read-only), `fpv.sim.Track`, `fpv.sim.Sim`.
- Produces:
  - `Track(shape="oval", colors="white", reverse=False)`
  - `Sim(fps=25.0, seed=0, track=None, target="middle", delay=0.0, top_speed=MAX_SPEED, max_steer=None, physics=None, start_idx=0)`
  - `Sim.reset(start_idx=None)`
  - Optional `physics` dict keys supported in `Sim.step()`: `steer_expo` (`0.0`), `steer_sat` (`1.0`), `turn_drag` (`0.0`), `turn_boost_comp` (`0.0`), `speed_scale` (`1.0`), `yaw_noise_dps` (`0.0`).

- [ ] **Step 1: Write failing tests in `tests/test_sim.py`**

Add tests checking:
1. `test_reverse_track_flips_direction_and_preserves_room_on_yair`: `Track("board2", reverse=True)` starts with opposite heading (`dot(fwd.tangent[0], rev.tangent[-1]) < -0.95`) and `Sim(track=Track("yair", reverse=True))` starts inside the road (`edge_gap > 1.0`, `not off_track`) and completes a 3 s drive without frame-0 false off-track.
2. `test_digital_twin_physics_expo_sat_drag_scale_and_start_idx`:
   - `steer_expo=0.5` turns less than `steer_expo=0.0` at `wheel=65` while turning identically at `wheel=100`.
   - `steer_sat=0.7` reaches the same yaw rate at `wheel=85` as at `wheel=100`.
   - `turn_drag=0.4` yields lower `sim.v` at `wheel=100, speed=80` than `turn_drag=0.0`, while `turn_boost_comp=0.4` restores straight speed.
   - `speed_scale=0.85` yields `~0.85x` speed of `speed_scale=1.0`.
   - `start_idx=500` places `sim.pos` at `track.center[500]` (with `target` offset).

- [ ] **Step 2: Run new tests to verify failure**

Run: `cd C:\Users\yairs\ex4-sharp; .\.venv\Scripts\python -m pytest tests/test_sim.py -k "reverse_track or digital_twin" -v`
Expected: FAIL (`TypeError: Track.__init__() got an unexpected keyword argument 'reverse'`).

- [ ] **Step 3: Implement bidirectional `Track` and digital-twin `Sim` physics in `fpv/sim.py`**

- In `Track.__init__(self, shape="oval", colors="white", reverse=False)`:
  - Store `self.reverse = bool(reverse)`.
  - If `self.reverse`, reverse `self.center = self.center[::-1].copy()` right before computing `tangent` and `normal` (do NOT reverse `self.outer`/`self.inner` vertex lists so `cv2.pointPolygonTest` signed distances in `room()` stay positive inside and negative outside!).
- In `Sim.__init__(..., start_idx=0)` and `Sim.reset(self, start_idx=None)`:
  - Store `self.start_idx = int(start_idx) % len(self.track.center)` and place the car at `i0 = self.start_idx` in `reset()`.
- In `Sim.step(self, wheel, speed)`:
  - When `self.physics` is set:
    - Apply `steer_expo`: `x = delta / 50.0`; if `expo > 0`: `x = (1.0 - expo) * x + expo * x * abs(x)`.
    - Apply mechanical saturation `steer_sat` (`sat = max(0.2, float(physics.get("steer_sat", 1.0)))`): `x = float(np.clip(x / sat, -1.0, 1.0))` (respecting `left_steer_deg` / `right_steer_deg`).
    - Apply `speed_scale` (`float(physics.get("speed_scale", 1.0))`) and turning drag `drag_f = max(0.25, 1.0 - max(0.0, turn_drag - turn_boost_comp) * abs(self.steer) / max(self.max_steer, 1e-3))` to target steady-state `v`.
    - Add optional `yaw_noise_dps` (`self.rng.normal(0.0, math.radians(yaw_noise_dps)) * dt`) to `self.yaw` when `yaw_noise_dps > 0`.
  - Keep lap crossing logic working for any `start_idx` by tracking cumulative unwrapped progress `(idx - prev_idx + n//2) % n - n//2` and incrementing `self.laps` every `n` indices! (Verify `test_one_lap_inside_the_outer_lines` still behaves identically for `start_idx=0`.)

- [ ] **Step 4: Verify all `tests/test_sim.py` pass (new + existing)**

Run: `cd C:\Users\yairs\ex4-sharp; .\.venv\Scripts\python -m pytest tests/test_sim.py -k "reverse_track or digital_twin or off_track or delay or traced_board or weaker_steering" -v`
Expected: PASS (all fast unit tests green).

- [ ] **Step 5: Commit**

```powershell
cd C:\Users\yairs\ex4-sharp; git add fpv/sim.py tests/test_sim.py; git commit -m "feat(sim): add bidirectional Track and digital-twin real-car physics"
```

---

### Task 2: Bidirectional `BoardMap`, JSON Persistence, Lap Closure & `2N` Histogram Localizer (`fpv/track_map.py`)

**Files:**
- Create: `C:\Users\yairs\ex4-sharp\fpv\track_map.py`
- Create: `C:\Users\yairs\ex4-sharp\tests\test_track_map.py`

**Interfaces:**
- Consumes: `fpv.controller._road_ahead`, `fpv.detector.LaneResult`.
- Produces:
  - Constants: `MAP_BINS = 120`, `MAP_VERSION = 1`, `LOC_MIN_CONF = 0.60`, `LOC_FULL_CONF = 0.85`.
  - `class BoardMap`: fields `name`, `lap_length_cm`, `k_ref`, `k_far_ref`, `omega_cm_ref` (all `np.ndarray` shape `(120,)`), `fwd` & `rev` dicts each containing `pace`, `steer_ff`, `visits` (shape `(120,)`), plus `laps_learned`, `runs_learned`, `best_lap_s`, `best_lpm`, `history`. Methods: `to_dict()`, `BoardMap.from_dict(d)`, `BoardMap.empty(name)`, `ref_for(direction)`.
  - `map_path(name, profiles_dir="profiles") -> str`
  - `load_map(name, profiles_dir="profiles") -> BoardMap | None` (returns `None` on missing, corrupt, or incompatible JSON).
  - `save_map(board_map, profiles_dir="profiles") -> str` (atomic write via temp file + `os.replace`).
  - `class TrackMapDriver`:
    - `__init__(self, board_map=None, name="board", delay=0.68, top_speed=22.0, turn_circle=28.0, min_lap_cm=260.0)`
    - `reset_episode(self)` (keeps learned `board_map`, resets `2N` belief to uniform, clears episode buffer)
    - `step(self, res, dt, v_est, omega_dps=0.0, wheel=50.0, speed=50.0, edge_gap=None, fit_k=None) -> dict` returning `dict(steer_ff, pace_hint, alpha, loc_conf, direction, bin_idx, s_cm, lap, learning_mode)`.

- [ ] **Step 1: Write failing tests in `tests/test_track_map.py`**

Tests covering all core & Review Focus cases:
1. `test_save_and_load_map_roundtrip_and_corrupt_json_fallback(tmp_path)`: valid roundtrip preserves all arrays & metadata; truncated JSON, empty file, and `"version": 99` all return `None` without raising.
2. `test_cold_start_lap_closure_recovers_true_loop_length`: drive a synthetic 450 cm figure-like curvature sequence (`k(s)` with 4 distinct corners) for 1.4 laps -> `TrackMapDriver` closes Lap 1 with `abs(board_map.lap_length_cm - 450.0) / 450.0 < 0.08`, switches `learning_mode` from `"mapping"` to `"tracking"`, and populates `k_ref`/`k_far_ref`/`omega_cm_ref`.
3. `test_zero_speed_stationary_start_does_not_corrupt_or_close_lap`: feed 80 frames with `v_est=0.0, omega_dps=0.0` -> no NaNs, `alpha == 0.0`, `lap == 0`, no false closure.
4. `test_bidirectional_histogram_locks_cw_and_ccw_from_random_start_and_handles_speed_drift`: given a built `BoardMap`, reset belief to uniform, start at `s = 190 cm` going `fwd` with `1.12x` speed mismatch -> locks `direction == "fwd"`, `loc_conf >= 0.75`, `circular_bin_err <= 3` within `140 cm`; repeat going `rev` from `s = 310 cm` with `0.88x` speed mismatch -> locks `direction == "rev"`, `loc_conf >= 0.75`, `circular_bin_err <= 3` within `140 cm`.
5. `test_kidnapped_car_drops_alpha_then_relocks_to_new_direction`: after locking `fwd` at bin 20, teleport observations to `rev` at bin 80 -> `alpha` drops `< 0.2` during conflict, then re-locks to `direction == "rev"` with `loc_conf >= 0.70` within `160 cm`.

- [ ] **Step 2: Run tests to verify failure**

Run: `cd C:\Users\yairs\ex4-sharp; .\.venv\Scripts\python -m pytest tests/test_track_map.py -v`
Expected: FAIL (`ModuleNotFoundError: No module named 'fpv.track_map'`).

- [ ] **Step 3: Implement `BoardMap`, persistence, Lap 1 closure, and `2N` histogram localizer in `fpv/track_map.py`**

Key algorithmic details (pinned by spec):
- Extract live `k_near` from `fit_k` (if passed by `LaneDetector.fit[2]`) or estimated from `res.ground` via 3-point circle curvature; `bend_far` from `_road_ahead(res.ground)[1]`; `omega_cm = math.radians(omega_dps) / max(v_est, 4.0)` only when `v_est >= 4.0`.
- Lap 1 closure: accumulate samples when `v_est >= 2.0`, resample the trace uniformly at `2.0 cm` spacing; once `s_cum >= min_lap_cm` and `abs(cum_yaw_deg) >= 290.0`, compute normalized correlation between opening `100 cm` and trailing `100 cm` on stacked `(k_near / 0.04, bend_far / 0.5)`; trigger closure once correlation peaks (`>= 0.76` and drops for 2 consecutive samples, or reaches `>= 0.88`).
- `2N` filter: `bel_fwd` (`N`), `bel_rev` (`N`) initialized to `1 / (2N)`. On `v_est < 1.0`, skip predict shift and measurement update (return current belief & `alpha`). Predict via circular linear shift by `d_bins = v_est * dt / (L / N)` + `[0.12, 0.76, 0.12]` circular blur. Measurement log-likelihood sums squared residuals on `k_near` (`sigma_k = 0.032`), `bend_far` (`sigma_b = 0.40`), and `omega_cm` (`sigma_o = 0.035`), adds uniform escape floor `2e-4 / (2 * N)`, and renormalizes.
- Online `lap_length_cm` adaptation: on clean lap wrap (`loc_conf >= 0.75` and `0.65 * L <= s_since_wrap <= 1.40 * L`), blend `L = 0.65 * L + 0.35 * s_since_wrap` if `abs(s_since_wrap - L) / L > 0.04`.

- [ ] **Step 4: Run tests to verify pass**

Run: `cd C:\Users\yairs\ex4-sharp; .\.venv\Scripts\python -m pytest tests/test_track_map.py -v`
Expected: PASS (5 passed).

- [ ] **Step 5: Commit**

```powershell
cd C:\Users\yairs\ex4-sharp; git add fpv/track_map.py tests/test_track_map.py; git commit -m "feat(map): add bidirectional BoardMap, lap closure, and 2N histogram localizer"
```

---

### Task 3: Lag-Compensated Feedforward & Iterative Learning Control (ILC) (`fpv/track_map.py`)

**Files:**
- Modify: `C:\Users\yairs\ex4-sharp\fpv\track_map.py`
- Modify: `C:\Users\yairs\ex4-sharp\tests\test_track_map.py`

**Interfaces:**
- Consumes: `BoardMap`, `TrackMapDriver` from Task 2.
- Produces:
  - `TrackMapDriver.step(...)` outputs populated `steer_ff` (`[-22, +22]` wheel %) and `pace_hint` (`[0.0, 1.0]`) gated by `alpha`.
  - `TrackMapDriver.on_lap_complete(lap_time_s=None, source="sim") -> dict` (applies online per-bin `pace`, causal `steer_ff`, and slow geometry EMA update; records history).
  - `TrackMapDriver.record_crash(source="sim", window_cm=65.0) -> bool` (immediately penalizes the `65 cm` approach window ahead of the current/recent bin, returns `True` if applied).
  - `TrackMapDriver.finish_run(off_track=False, source="sim") -> dict` (applies crash penalty if `off_track`, updates `runs_learned`, applies partial-lap safe updates if at least 25% of a lap was cleanly driven).

- [ ] **Step 1: Write failing ILC & feedforward tests in `tests/test_track_map.py`**

Tests:
1. `test_feedforward_pre_brakes_and_pre_steers_ahead_of_upcoming_hairpin`: construct a `BoardMap` with a sharp right hairpin at bins `50..60` (`k_ref = +0.08`, `pace = 0.15`) preceded by a clean straight (`bins 20..49`, `pace = 0.95`). Lock car at bin `40` (`v_est = 25 cm/s`, `delay = 0.68 s` -> lookahead `~19–26 cm` = `5–7` bins ahead): verify `pace_hint < 0.35` (pre-braking BEFORE entering bin 50!) and `steer_ff > 5.0` (pre-steering RIGHT before entering bin 50!). Verify when `loc_conf < 0.60`, `alpha == 0.0` and `steer_ff == 0.0`.
2. `test_ilc_speeds_up_clean_bins_slows_stressed_bins_and_shifts_steer_ff_causally`: run a synthetic lap with clean straight (`bins 0..39`, `|err|=0.03`) and wide right corner (`bins 50..60`, `err=+0.35`, `wheel=99`): after `on_lap_complete()`, assert `pace[10..30]` increased (`+0.03..+0.06`), `pace[42..55]` decreased (braking window ahead of wide corner!), and `steer_ff` increased at causal pre-turn bin `50 - lead_bins`.
3. `test_crash_penalty_backs_off_approach_window_only`: call `record_crash()` while localized at bin `70` -> `pace` drops by `>= 0.12` in bins `55..70` while untouched straight bins `10..30` stay unchanged!

- [ ] **Step 2: Run new tests to verify failure**

Run: `cd C:\Users\yairs\ex4-sharp; .\.venv\Scripts\python -m pytest tests/test_track_map.py -k "feedforward or ilc or crash_penalty" -v`
Expected: FAIL.

- [ ] **Step 3: Implement feedforward lookup, lap-end ILC, and crash backoff in `fpv/track_map.py`**

- Feedforward in `step()`:
  - `steer_lead_bins = int(round(v_est * (self.delay + 0.08) / bin_cm))` -> `j_s = (i_hat + steer_lead_bins) % N`.
  - `K_CURV_FF = 180.0` (wheel % per `1/cm`, e.g. `0.06 * 180 = +10.8%`), `raw_ff = sched["steer_ff"][j_s] + K_CURV_FF * k_active[j_s]`, `steer_ff = alpha * clip(raw_ff, -22.0, +22.0)`.
  - `brake_bins = max(2, int(round(v_est * (self.delay + 0.35) / bin_cm)))` -> `pace_hint = float(np.min(sched["pace"][(i_hat + np.arange(brake_bins + 1)) % N]))`.
- ILC in `on_lap_complete()`:
  - Aggregate per-bin `max_err`, `mean_err`, `sat_frac`, `min_conf`, `min_gap` (when `edge_gap is not None`), `max_yaw`.
  - Compute stress `stress[i]` in `[0, 1]`. Clean (`stress < 0.25`): `delta_p[i] = +0.05`. Stressed (`stress >= 0.55`): apply `-0.09` across `[i - brake_bins .. i]`. Smooth `delta_p` circularly with `[0.2, 0.6, 0.2]`, apply to `sched["pace"]`, clamp `[0.0, 1.0]`.
  - Causal steering ILC: shift bin `i` back by `lead_i = int(round(mean_v[i] * self.delay / bin_cm))` -> `sched["steer_ff"][act] = clip(0.95 * sched["steer_ff"][act] + 18.0 * clip(mean_err[i], -0.4, 0.4), -22.0, 22.0)` with `[0.2, 0.6, 0.2]` circular smoothing.
  - Geometry EMA (`beta = 0.12`) on bins with `mean_conf >= 0.75`.
- `record_crash(window_cm=65.0)`: if localized (`loc_conf >= 0.45` or recently localized within `1.5 s`), subtract `0.18` (tapered `0.5 -> 1.0` across `window_cm` approach bins leading to failure bin) from `sched["pace"]`, clamp `[0.0, 1.0]`.

- [ ] **Step 4: Run all `tests/test_track_map.py` to verify pass**

Run: `cd C:\Users\yairs\ex4-sharp; .\.venv\Scripts\python -m pytest tests/test_track_map.py -v`
Expected: PASS (8 passed).

- [ ] **Step 5: Commit**

```powershell
cd C:\Users\yairs\ex4-sharp; git add fpv/track_map.py tests/test_track_map.py; git commit -m "feat(map): add lag-compensated feedforward and lap/crash ILC"
```

---

### Task 4: Feedforward Hooks in `Controller` & `SpeedGovernor`

**Files:**
- Modify: `C:\Users\yairs\ex4-sharp\fpv\controller.py:42-80`
- Modify: `C:\Users\yairs\ex4-sharp\fpv\governor.py:77-199`
- Modify: `C:\Users\yairs\ex4-sharp\tests\test_controller.py`
- Modify: `C:\Users\yairs\ex4-sharp\tests\test_governor.py`

**Interfaces:**
- Consumes: `Controller`, `SpeedGovernor`.
- Produces:
  - `Controller.step(self, res, steer_ff=0.0, pace_hint=None, pace_alpha=0.0) -> (wheel, speed)`
  - `SpeedGovernor.update(self, frame, now, pace_hint=None, pace_alpha=0.0) -> float`
  - `SpeedGovernor.update_from_motion(self, omega_dps, speed_cms, now, dt=0.04, pace_hint=None, pace_alpha=0.0) -> float`

- [ ] **Step 1: Write failing tests in `tests/test_controller.py` and `tests/test_governor.py`**

1. In `tests/test_controller.py`:
   - `test_controller_feedforward_pre_steers_and_blends_pace_with_low_conf_safety`:
     - With `res(0.0)` and `steer_ff=+15.0`: `wheel > 55.0` (and still respects `MAX_DW`).
     - With a bent ground road where reactive `target == min_speed`, passing `pace_hint=0.9, pace_alpha=1.0` raises output speed above `min_speed + 10` (bidirectional authority!).
     - With a straight road where reactive `target == max_speed`, passing `pace_hint=0.0, pace_alpha=1.0` drops output speed smoothly toward `min_speed` (proactive pre-brake!).
     - With `res.confidence == 0.3` (`< 0.4`), even `pace_hint=1.0, pace_alpha=1.0` still clamps `target <= min_speed` (safety override!).
2. In `tests/test_governor.py`:
   - `test_governor_pace_hint_pre_brakes_and_respects_overspeed_cut`:
     - On a steady `13 cm/s` cruise (`target_speed=13`), passing `pace_hint=0.0, pace_alpha=1.0` immediately produces a negative feedforward cut (`off <= -0.45`) without waiting on the integral deadband.
     - Passing `pace_hint=1.0, pace_alpha=1.0` while overspeeding (`24 cm/s`) STILL applies emergency braking (`off < -0.5` — positive `ff_step` suppressed during overspeed!).

- [ ] **Step 2: Run new tests to verify failure**

Run: `cd C:\Users\yairs\ex4-sharp; .\.venv\Scripts\python -m pytest tests/test_controller.py tests/test_governor.py -k "feedforward or pace_hint" -v`
Expected: FAIL (`TypeError: unexpected keyword argument`).

- [ ] **Step 3: Implement hooks in `fpv/controller.py` and `fpv/governor.py`**

- In `Controller.step(self, res, steer_ff=0.0, pace_hint=None, pace_alpha=0.0)`:
  - Add `float(steer_ff)` into `raw` before `np.clip(raw, 0, 100)` and `smooth`/`MAX_DW`.
  - After computing reactive `target`, if `pace_hint is not None and pace_alpha > 0.0`:
    - `map_spd = self.min_speed + float(np.clip(pace_hint, 0.0, 1.0)) * (self.max_speed - self.min_speed)`
    - `a = float(np.clip(pace_alpha, 0.0, 1.0))`
    - `target = (1.0 - a) * target + a * map_spd`
  - Keep `if res.confidence < 0.4: target = min(target, self.min_speed)` AFTER blending so low-confidence safety always wins!
- In `SpeedGovernor`:
  - Add `self._ff_step = 0.0` (reset to `0.0` in `reset()`).
  - Forward `pace_hint, pace_alpha` from `update()` to `update_from_motion()`.
  - When `pace_hint is not None and pace_alpha > 0.0 and cruise_mode`:
    - `p = float(np.clip(pace_hint, 0.0, 1.0))`, `a = float(np.clip(pace_alpha, 0.0, 1.0))`
    - Effective speed target `v_tgt = self.target_speed_cms * (1.0 + a * (-0.25 + 0.60 * p))` (`0.75x..1.35x`)
    - Effective yaw target `y_base = self.target_yaw_dps * (1.0 + a * (-0.15 + 0.40 * p))` (`0.85x..1.25x`)
    - Immediate feedforward trim `ff = a * float(np.clip((p - 0.5) * 1.1, -0.60, 0.40))`; if `peak_ratio > 1.35` (emergency overspeed) or (not `launched` and `ff > 0`) or (`turning_ok` and `ff > 0`), suppress positive `ff` (`ff = min(0.0, ff)`). Store `self._ff_step = ff` and add `self._ff_step` inside `effective_offset()`.

- [ ] **Step 4: Run all controller & governor tests**

Run: `cd C:\Users\yairs\ex4-sharp; .\.venv\Scripts\python -m pytest tests/test_controller.py tests/test_governor.py -v`
Expected: PASS (all existing + new tests green).

- [ ] **Step 5: Commit**

```powershell
cd C:\Users\yairs\ex4-sharp; git add fpv/controller.py fpv/governor.py tests/test_controller.py tests/test_governor.py; git commit -m "feat(control): add map steer_ff and pace_hint feedforward hooks"
```

---

### Task 5: Simulator Integration & Multi-Lap Trainer (`run_sim.py`, `go.py`, `fpv/trainer.py`)

**Files:**
- Create: `C:\Users\yairs\ex4-sharp\fpv\trainer.py`
- Modify: `C:\Users\yairs\ex4-sharp\run_sim.py:16-104`
- Modify: `C:\Users\yairs\ex4-sharp\go.py:1-34`
- Modify: `C:\Users\yairs\ex4-sharp\tests\test_track_map.py`

**Interfaces:**
- Consumes: `Sim`, `Track` (Task 1), `BoardMap`, `TrackMapDriver`, `load_map`, `save_map` (Tasks 2–3), `Controller.step` (Task 4).
- Produces:
  - `run_sim.run(..., reverse=False, start_idx=0, track_map=None)` returning existing keys plus `map_loc_conf`, `map_laps_learned`.
  - `fpv.trainer.train_board_map(name, episodes=15, track=None, colors=None, delay=None, top_speed=None, max_steer=None, max_speed=100.0, min_speed=45.0, physics=None, profiles_dir="profiles", both_dirs=True, reset_map=False, seed=0) -> (BoardMap, dict)`
  - `fpv.trainer.bootstrap_map_from_run(name, run_prefix, profiles_dir="profiles", delay=0.68, top_speed=20.0, turn_circle=28.0) -> (BoardMap, dict)`
  - `go.py` CLI flags: `--train N`, `--reverse`, `--no-map`, `--reset-map`.

- [ ] **Step 1: Write failing simulator-training tests in `tests/test_track_map.py`**

Tests:
1. `test_run_sim_with_track_map_learns_lap1_and_localizes_lap2`: run 60 s on `pink_s` (`delay=0.3, top_speed=45, max_speed=95, min_speed=45`) with a fresh `TrackMapDriver` -> completes `>= 2` laps, `off_track == False`, `driver.board_map is not None`, `driver.board_map.laps_learned >= 2`, `map_loc_conf >= 0.70`.
2. `test_train_board_map_improves_laps_per_min_across_runs_and_persists(tmp_path)`: run `train_board_map("simtest", episodes=6, track="pink_s", colors="pink", delay=0.68, top_speed=45.0, max_speed=100.0, min_speed=55.0, profiles_dir=str(tmp_path), both_dirs=False)` -> saves `simtest_map.json`, achieves `0` crashes in validation, and reloaded map drives a clean 60 s lap faster than initial conservative Lap 1.

- [ ] **Step 2: Run new tests to verify failure**

Run: `cd C:\Users\yairs\ex4-sharp; .\.venv\Scripts\python -m pytest tests/test_track_map.py -k "run_sim_with_track_map or train_board_map" -v`
Expected: FAIL.

- [ ] **Step 3: Wire `run_sim.py`, create `fpv/trainer.py`, and add CLI flags to `go.py`**

- In `run_sim.py`:
  - Add `reverse=False, start_idx=0, track_map=None` to `run(...)`. Pass `reverse=reverse` to `Track(...)` and `start_idx=start_idx` to `Sim(...)`.
  - When `track_map is not None`: call `track_map.reset_episode()` at start; each frame call `m_out = track_map.step(cor, 1.0 / fps, v_est=motion.v, omega_dps=math.degrees(sim.v / Sim.WHEELBASE * math.tan(sim.steer)), wheel=wheel, speed=speed, edge_gap=sim.edge_gap, fit_k=(float(det.fit[2]) if det.fit is not None else None))`, pass `steer_ff=m_out["steer_ff"], pace_hint=m_out["pace_hint"], pace_alpha=m_out["alpha"]` to `ctl.step(...)`, draw `MAP:...` HUD line when `rec or show`, and call `track_map.finish_run(off_track=sim.off_track, source="sim")` at loop end!
- In `fpv/trainer.py`:
  - `train_board_map(...)`: loads existing map unless `reset_map=True`; runs `episodes` 45–60 s sim episodes (60% nominal, 40% domain-randomized `speed_scale in [0.90, 1.10]`, `delay ±0.03 s`, random `start_idx`; when `both_dirs=True`, alternates `reverse=False` and `reverse=True` after the base loop is established on Ep 1!). Saves map after training and runs a clean 60 s validation episode returning `(board_map, summary)`.
  - `bootstrap_map_from_run(...)`: replays `<run_prefix>.csv` + `<run_prefix>_original.mp4` through `LaneDetector` + `SpeedGovernor` + `TrackMapDriver`, closes the loop from real video, runs ILC over every complete lap in the recording, saves `profiles/<name>_map.json`, and returns `(board_map, summary)`.
  - CLI `python -m fpv.trainer --profile white --laps 20` and `--bootstrap-run out/car_20261228_003540`.
- In `go.py`:
  - Parse `--train N`, `--reverse`, `--no-map`, `--reset-map`. Automatically load `profiles/<name>_map.json` when `--profile` is passed (unless `--no-map` or `--reset-map`).

- [ ] **Step 4: Run `tests/test_track_map.py`**

Run: `cd C:\Users\yairs\ex4-sharp; .\.venv\Scripts\python -m pytest tests/test_track_map.py -v`
Expected: PASS (all 10 tests green).

- [ ] **Step 5: Commit**

```powershell
cd C:\Users\yairs\ex4-sharp; git add fpv/trainer.py run_sim.py go.py tests/test_track_map.py; git commit -m "feat(trainer): add multi-lap digital-twin trainer, real-video bootstrap, and go.py flags"
```

---

### Task 6: Live Car Integration (`fpv/live.py`, `run_car.py`) & `fpv/learner.py` Coexistence

**Files:**
- Modify: `C:\Users\yairs\ex4-sharp\fpv\live.py:100-235`
- Modify: `C:\Users\yairs\ex4-sharp\run_car.py:40-174`
- Modify: `C:\Users\yairs\ex4-sharp\fpv\learner.py:195-470`
- Modify: `C:\Users\yairs\ex4-sharp\tests\test_live.py`
- Modify: `C:\Users\yairs\ex4-sharp\tests\test_learner.py`

**Interfaces:**
- Consumes: `TrackMapDriver`, `load_map`, `save_map` (Tasks 2–3), `Controller.step` & `SpeedGovernor.update` feedforward args (Task 4).
- Produces:
  - `DriveLoop(..., track_map=None)` with `self.map_out`, `self.abort_crash()` (marks manual crash abort for `x` key).
  - `run_car.py` flags: `--no-map`, `--reset-map`; `x` key = crash abort vs `q` key = clean stop; map auto-saved ONLY when `--go` and not `--no-learn`.
  - `fpv.learner.learn_from_run(..., has_track_map=False, map_localized_crash=False)`: skips `optimize_in_sim()` when `has_track_map=True` and skips global early-crash `max_speed` cuts when `map_localized_crash=True`; `fit_physics()` saves `steer_expo` and `turn_drag`.

- [ ] **Step 1: Write failing tests in `tests/test_live.py` and `tests/test_learner.py`**

1. In `tests/test_live.py`:
   - `test_drive_loop_uses_track_map_and_handles_midrun_lane_lost_without_corrupting_recovery`: pass a localized `TrackMapDriver` to `DriveLoop`; verify `steer_ff` shifts wheel command; feed `BLANK` frames for `1.1 s` to trigger `lane_lost` -> verify `record_crash()` fired ONCE (`pace` dropped around current bin); switch back to `ROAD` -> returns to `"driving"` cleanly.
   - `test_dry_run_never_saves_track_map_to_disk(tmp_path)`: verify `run_car.py` helper/CLI flags `--no-map` and `--reset-map` parse cleanly and dry-run (`--go` omitted) does not write `profiles/<name>_map.json`.
2. In `tests/test_learner.py`:
   - `test_learn_from_run_with_track_map_skips_reactive_sim_tune_and_double_crash_penalty(tmp_path)`: verify `learn_from_run(..., has_track_map=True, map_localized_crash=True, sim_tune=True)` updates hardware `delay`/`trim`/`physics` (including `steer_expo`), does NOT run reactive `optimize_in_sim()` or overwrite `max_speed`, and leaves existing `test_learner.py` tests passing.

- [ ] **Step 2: Run new tests to verify failure**

Run: `cd C:\Users\yairs\ex4-sharp; .\.venv\Scripts\python -m pytest tests/test_live.py tests/test_learner.py -k "track_map or dry_run_never" -v`
Expected: FAIL.

- [ ] **Step 3: Implement live integration and `learner.py` coexistence**

- In `fpv/live.py`:
  - Add `track_map=None` to `DriveLoop.__init__`; store `self.track_map`, `self.map_out = None`, `self._prev_tick_t = None`, `self._in_lane_lost = False`, `self._crashed = False`.
  - In `tick()`:
    - On detected driving frames when `self.track_map is not None`: fuse `v_est` from `self.governor` (`max(speed_cms, |omega_rad| * R)`) and `self.motion.v`, call `self.map_out = self.track_map.step(...)`, pass `pace_hint`/`pace_alpha` to `self.governor.update(...)` and `steer_ff`/`pace_hint`/`pace_alpha` to `self.controller.step(...)`.
    - When `self.state == "lane_lost"` and `not self._in_lane_lost`: set `self._in_lane_lost = True`, `self._crashed = True`, call `self.track_map.record_crash(source="real")` once; clear `_in_lane_lost` when returning to `"driving"`.
    - Draw `MAP:...` tag on overlay (bottom-left).
  - Add `abort_crash(self)` for `x` key (marks `self._crashed = True` and calls `self.stop()`).
- In `run_car.py`:
  - Add `--no-map`, `--reset-map` to `parser()`.
  - Load `profiles/<profile>_map.json` when `a.profile and not a.no_map and not a.reset_map` (or start fresh `TrackMapDriver` when `a.profile and not a.no_map`).
  - Handle `key == ord("x")` -> `loop.abort_crash(); break` and `key == ord("q")` -> `break` (window title `"car (q=stop, x=crash)"`).
  - In `finally:` / post-run: ONLY when `a.profile and a.go and not a.no_learn and loop.track_map is not None`: call `loop.track_map.finish_run(off_track=loop._crashed, source="real")`, save `profiles/<profile>_map.json`, print concise `[map:<profile>]` summary, and pass `has_track_map=True, map_localized_crash=loop._crashed` into `learn_from_run(...)`!
- In `fpv/learner.py`:
  - Extend `fit_physics()` to persist `steer_expo = float(profile.get("steer_expo", 0.0))` and optional `turn_drag` when measured.
  - Add optional `skip_crash_cut=False` to `update_profile()` and `has_track_map=False, map_localized_crash=False` to `learn_from_run()`.

- [ ] **Step 4: Run `tests/test_live.py` and `tests/test_learner.py`**

Run: `cd C:\Users\yairs\ex4-sharp; .\.venv\Scripts\python -m pytest tests/test_live.py tests/test_learner.py -v`
Expected: PASS (all existing + new tests green).

- [ ] **Step 5: Commit**

```powershell
cd C:\Users\yairs\ex4-sharp; git add fpv/live.py run_car.py fpv/learner.py tests/test_live.py tests/test_learner.py; git commit -m "feat(live): integrate TrackMapDriver into DriveLoop, run_car, and learner"
```

---

### Task 7: End-to-End 4+ Laps/Min Simulator Benchmark, Real-Video Validation & Full Test Suite

**Files:**
- Modify: `C:\Users\yairs\ex4-sharp\fpv\track_map.py` (only if tuning constants from benchmark/real-video validation)
- Test: full `pytest`, `tests.test_real_frames`, simulator `>= 4.0` laps/min benchmark, offline real-video validation on `003540`, `230411`, and `214134`.

- [ ] **Step 1: Train & verify `>= 4.0` laps/min in the digital-twin simulator (both CW & CCW, nominal & `±10%` speed-perturbed)**

Run `train_board_map` on `board2` (`white`, `delay=0.68`, `top_speed=45`, `both_dirs=True`, 20 episodes) and `pink_s` (`delay=0.72`, `top_speed=45`, `both_dirs=True`, 20 episodes), then validate 60 s runs in both CW and CCW at `speed_scale = 1.0, 0.90, 1.10`:
- Expected: **`>= 4.0` laps/min** on `board2` AND `pink_s` with **`0` crashes** and **`loc_conf >= 0.75`**, visibly accelerating on straights and pre-braking before hairpins! Tune ILC/feedforward constants (`K_CURV_FF`, brake preview lead, ILC step sizes) in `fpv/track_map.py` if needed until all pass cleanly.

- [ ] **Step 2: Offline real-video validation on Yair's actual recordings (`003540`, `230411`, `214134`)**

Run `bootstrap_map_from_run("white", "out/car_20261228_003540")` and replay `out/car_20261227_230411` against the bootstrapped `white_map.json` (plus `bootstrap_map_from_run("pink_s", "out/car_20261227_214134")` and replay `214022`):
- Expected: clean lap closure (`~412 cm` white, `~340 cm` pink_s), real-video `loc_conf >= 0.75`, correct direction lock (`fwd`/`rev`), `< 0.5 ms/frame` compute time, high `pace` on straights and low `pace` pre-braking before sharp corners.
- Also keep `profiles/white_map.json` and `profiles/pink_s_map.json` bootstrapped from Yair's real clean runs so he can test immediately on the real car!

- [ ] **Step 3: Run the ENTIRE test suite (`pytest` all tests + `tests.test_real_frames`)**

Run:
```powershell
cd C:\Users\yairs\ex4-sharp
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m tests.test_real_frames
```
Expected: **100% PASS** (all `112` existing tests + all new tests green; `test_real_frames` `white 28/30, pink 27/30, mat 14/15`).

- [ ] **Step 4: Final commit (if any tuning adjustments were made in Step 1–2)**

```powershell
cd C:\Users\yairs\ex4-sharp; git status; git add fpv/ tests/ profiles/; git commit -m "chore: tune and verify 4+ laps/min lap-map learning"
```
