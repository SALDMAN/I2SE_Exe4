"""Digital-twin car learner: learns real car physics from each run, then optimizes controls in the simulator.

1. Measures real wall-clock delay, straight-ahead trim, left/right steering asymmetry, and effective speed
   from camera background yaw (phase correlation on a uniform 25 Hz time grid).
2. Fits a real-car `physics` model (delay, top_speed, separate left/right steer angles, trim_bias) and
   saves it into `profiles/<name>.json`.
3. Runs a fast parallel Digital-Twin simulator optimization (`optimize_in_sim`) using that learned physics
   on the board (`board1`, `board2`, `pink`, `pink_s`, `yair`) to pick the fastest stable speed & steering
   parameters before the next real drive.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
import os
import cv2
import numpy as np
from fpv.detector import F, HORIZON, W
from fpv.sim import Sim

PROFILES_DIR = "profiles"
PROFILE_KEYS = (
    "min_power", "power", "steer_power", "left_steer_power", "trim", "steer_expo", "turn_boost",
    "delay", "top_speed", "turn_circle", "max_speed", "min_speed", "target_yaw", "target_speed",
)
DEFAULT_PROFILE = {
    "track": "board1",
    "colors": "white",
    "min_power": 15,
    "power": 20,
    "steer_power": 80,
    "left_steer_power": 55,
    "trim": 3.5,
    "steer_expo": 0.0,
    "turn_boost": 0.0,
    "delay": 0.68,
    "top_speed": 22.0,
    "turn_circle": 40.0,
    "max_speed": 100.0,
    "min_speed": 60.0,
    "target_yaw": 34.0,
    "target_speed": 0.0,
    "physics": None,
    "sim_result": None,
    "runs": 0,
    "history": [],
}


def profile_path(name, profiles_dir=PROFILES_DIR):
    safe = "".join(c for c in name if c.isalnum() or c in "-_")
    if not safe:
        raise ValueError("profile name must contain letters or digits")
    return os.path.join(profiles_dir, f"{safe}.json")


def load_profile(name, profiles_dir=PROFILES_DIR):
    p = profile_path(name, profiles_dir)
    data = dict(DEFAULT_PROFILE)
    data["history"] = []
    nl = name.lower()
    if "pink_s" in nl or "chicane" in nl:
        data["track"], data["colors"], data["target_yaw"] = "pink_s", "pink", 26.0
    elif "pink" in nl:
        data["track"], data["colors"], data["target_yaw"] = "pink", "pink", 26.0
    elif "white" in nl:
        data["track"], data["colors"], data["target_yaw"] = "board2", "white", 34.0
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            loaded = json.load(f)
        data.update(loaded)
        data["history"] = list(loaded.get("history", []))
    return data


def save_profile(name, profile, profiles_dir=PROFILES_DIR):
    p = profile_path(name, profiles_dir)
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)
    return p


def _extract_yaw(video_path, max_frames):
    """Frame-to-frame camera yaw (deg, + = right) from the static background above the horizon."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {video_path}")
    dyaws = []
    prev = None
    for _ in range(max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        top_h = max(32, int(h * (HORIZON - 0.06)))
        gray = cv2.cvtColor(frame[:top_h, :], cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is None:
            dyaws.append(0.0)
        else:
            (dx, _), _ = cv2.phaseCorrelate(prev, gray)
            f_px = F * (w / W)
            dyaws.append(math.degrees(-dx / f_px))
        prev = gray
    cap.release()
    return np.array(dyaws, dtype=np.float64)


def _predict_omega(times, wheels, speeds, top_speed, turn_circle):
    """Predicted yaw rate (deg/s) from the kinematic bicycle model in Motion/Sim (without transport delay)."""
    max_steer = math.atan(2.0 * Sim.WHEELBASE / max(10.0, float(turn_circle)))
    steer, v = 0.0, 0.0
    out = np.zeros(len(times), dtype=np.float64)
    for i in range(len(times)):
        dt = float(times[i] - times[i - 1]) if i > 0 else 0.04
        dt = min(0.2, max(1e-3, dt))
        tgt_steer = (wheels[i] - 50.0) / 50.0 * max_steer
        steer += (tgt_steer - steer) * min(1.0, dt / Sim.STEER_TAU)
        v += (speeds[i] / 100.0 * top_speed - v) * min(1.0, dt / Sim.SPEED_TAU)
        out[i] = math.degrees(v / Sim.WHEELBASE * math.tan(steer))
    return out


def measure_run(csv_path, video_path, top_speed=22.0, turn_circle=38.0, real_duration=None):
    """Measure real FPS, lag/delay, steering center, left/right yaw symmetry, and Motion yaw ratio."""
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) < 20:
        return dict(n_frames=len(rows), duration_s=0.0, corr=0.0, reason="too_short")

    dyaws = _extract_yaw(video_path, len(rows))
    n = min(len(rows), len(dyaws))
    if n < 20:
        return dict(n_frames=n, duration_s=0.0, corr=0.0, reason="too_short")

    times = np.array([float(r["time"]) for r in rows[:n]], dtype=np.float64)
    wheels = np.array([float(r["wheel"]) for r in rows[:n]], dtype=np.float64)
    speeds = np.array([float(r["speed"]) for r in rows[:n]], dtype=np.float64)
    dyaws = dyaws[:n]

    if real_duration is not None and real_duration > 0:
        times = np.linspace(0.0, float(real_duration), n)
    duration = float(times[-1] - times[0])
    if duration < 1.0:
        return dict(n_frames=n, duration_s=duration, corr=0.0, reason="too_short")

    real_fps = (n - 1) / duration
    max_dt = float(np.max(np.diff(times))) if n > 1 else 0.0
    dt_g = 0.04
    tg = np.arange(times[0], times[-1], dt_g)
    if len(tg) < 25:
        return dict(n_frames=n, duration_s=duration, corr=0.0, reason="too_short")
    wg = np.interp(tg, times, wheels)
    spg = np.interp(tg, times, speeds)
    cum_yaw = np.cumsum(dyaws)
    omega = np.gradient(np.interp(tg, times, cum_yaw), dt_g)

    min_lag = 1
    max_lag = min(len(tg) - 15, int(round(1.0 / dt_g)))
    best_lag, best_corr = min_lag, -1.0
    for lag in range(min_lag, max_lag + 1):
        w_s, y_s, sp_s = wg[:-lag], omega[lag:], spg[:-lag]
        m = sp_s > 5.0
        if m.sum() < 15 or np.std(w_s[m]) < 1.0 or np.std(y_s[m]) < 1.0:
            continue
        c = float(np.corrcoef(w_s[m], y_s[m])[0, 1])
        if np.isfinite(c) and c > best_corr:
            best_corr, best_lag = c, lag

    lag_s = best_lag * dt_g
    pred_omega = _predict_omega(tg, wg, spg, top_speed, turn_circle)
    best_t_lag, best_t_corr = 0, -1.0
    for lag in range(0, max_lag + 1):
        p_s = pred_omega[:-lag] if lag else pred_omega
        y_s = omega[lag:]
        sp_s = spg[:-lag] if lag else spg
        m = sp_s > 5.0
        if m.sum() < 15 or np.std(p_s[m]) < 1.0 or np.std(y_s[m]) < 1.0:
            continue
        c = float(np.corrcoef(p_s[m], y_s[m])[0, 1])
        if np.isfinite(c) and c > best_t_corr:
            best_t_corr, best_t_lag = c, lag
    delay_s = float(np.clip(best_t_lag * dt_g if best_t_corr >= best_corr - 0.05 else max(0.05, lag_s - Sim.STEER_TAU),
                            0.05, 0.90))

    w_l, y_l, sp_l = wg[:-best_lag], omega[best_lag:], spg[:-best_lag]
    moving = sp_l > 10.0

    def bucket(lo, hi):
        m = moving & (w_l >= lo) & (w_l <= hi)
        return (float(np.median(y_l[m])), int(m.sum())) if m.sum() else (None, 0)

    left_yaw, n_left = bucket(0.0, 20.0)
    center_yaw, n_center = bucket(45.0, 55.0)
    right_yaw, n_right = bucket(80.0, 100.0)

    p_al = pred_omega[:-best_t_lag] if best_t_lag else pred_omega
    y_al = omega[best_t_lag:]
    w_al = wg[:-best_t_lag] if best_t_lag else wg
    sp_al = spg[:-best_t_lag] if best_t_lag else spg
    turn_m = (sp_al > 15.0) & (np.abs(w_al - 50.0) >= 18.0) & (np.abs(p_al) >= 8.0) & (p_al * y_al > 0)
    yaw_ratio = float(np.median(np.abs(y_al[turn_m]) / np.abs(p_al[turn_m]))) if turn_m.sum() >= 10 else None

    return dict(
        n_frames=n,
        duration_s=round(duration, 2),
        real_fps=round(real_fps, 2),
        max_dt=round(max_dt, 2),
        lag_s=round(lag_s, 3),
        delay_s=round(delay_s, 3),
        corr=round(max(best_corr, 0.0), 3),
        left_yaw=None if left_yaw is None else round(left_yaw, 1),
        n_left=n_left,
        center_yaw=None if center_yaw is None else round(center_yaw, 1),
        n_center=n_center,
        right_yaw=None if right_yaw is None else round(right_yaw, 1),
        n_right=n_right,
        yaw_ratio=None if yaw_ratio is None else round(yaw_ratio, 3),
        n_turn=int(turn_m.sum()),
        est_laps=round(abs(float(np.sum(dyaws))) / 360.0, 2),
        mean_speed=round(float(np.mean(speeds)), 1),
        smoothness=round(float(np.mean(np.abs(np.diff(wheels)))), 2),
    )


def fit_physics(profile, stats):
    """Build a digital-twin `physics` dict for Sim from the profile and measured run stats."""
    tc = float(profile["turn_circle"])
    base_steer = math.degrees(math.atan(2.0 * Sim.WHEELBASE / max(15.0, tc)))
    delay = float(profile["delay"])
    top_speed = float(profile["top_speed"])
    ly, ry = stats.get("left_yaw"), stats.get("right_yaw")
    right_deg = base_steer
    left_deg = base_steer
    if ly is not None and ry is not None and ly <= -6.0 and ry >= 6.0:
        # Preserve measured asymmetry ratio (after any new left_steer_power adjustment is damped)
        asym = float(np.clip(abs(ly) / ry, 0.65, 1.55))
        left_deg = round(float(np.clip(base_steer * math.sqrt(asym), 14.0, 34.0)), 1)
        right_deg = round(float(np.clip(base_steer / math.sqrt(asym), 14.0, 34.0)), 1)
    # Small residual trim bias (in wheel % around 50)
    cy = stats.get("center_yaw") or 0.0
    trim_bias = round(float(np.clip(50.0 - cy * 0.15, 46.0, 54.0)), 1)
    return dict(
        delay=round(delay, 2),
        top_speed=round(top_speed, 1),
        left_steer_deg=round(left_deg, 1),
        right_steer_deg=round(right_deg, 1),
        trim_bias=trim_bias,
        steer_expo=round(float(profile.get("steer_expo", 0.0)), 3),
    )


def update_profile(profile, stats, active=None, skip_crash_cut=False, has_track_map=False):
    """Apply damped, bounded calibration updates from `stats` to `profile`. Returns (updated_profile, notes)."""
    out = dict(profile)
    out["history"] = list(profile.get("history", []))
    if active:
        for k in PROFILE_KEYS:
            if k in active and active[k] is not None:
                out[k] = active[k]

    notes = []
    dur, corr = stats.get("duration_s", 0.0), stats.get("corr", 0.0)
    fps, max_dt = stats.get("real_fps", 25.0), stats.get("max_dt", 0.0)
    wifi_lag = (max_dt > 0.80) or (fps < 19.0)
    ly, ry = stats.get("left_yaw"), stats.get("right_yaw")
    peak_yaw = max(abs(ly or 0.0), abs(ry or 0.0))
    yr = stats.get("yaw_ratio")
    ty = float(out.get("target_yaw", 36.0) or 36.0)
    if has_track_map:
        yaw_cut = max(85.0, 1.55 * ty)
        overspeed = (peak_yaw >= yaw_cut) or (yr is not None and yr >= 1.85 and peak_yaw >= 0.9 * yaw_cut)
    else:
        overspeed = (peak_yaw >= 65.0) or (peak_yaw >= 52.0 and dur < 45.0) or (yr is not None and yr >= 1.65 and peak_yaw >= 45.0)
    # Require >=8s & r>=0.55 for normal calibration (prevents 5s noisy crashes from corrupting delay);
    # still accept 3..8s runs with strong correlation for overspeed protection.
    usable = (not wifi_lag) and ((dur >= 8.0 and corr >= 0.55) or (dur >= 3.0 and corr >= 0.70 and overspeed))
    if wifi_lag:
        out = dict(profile)
        out["history"] = list(profile.get("history", []))
        notes.append(f"skipped update (wifi freeze: {fps:.1f}fps, max_dt={max_dt:.2f}s)")
    elif not usable:
        out = dict(profile)
        out["history"] = list(profile.get("history", []))
        notes.append(f"skipped update (duration={dur:.1f}s, corr={corr:.2f})")
    else:
        # 0. Over-speed protection: if the car spun too fast for 0.7s lag, step power down safely!
        if overspeed:
            if int(out["power"]) > int(out["min_power"]) + 3:
                old_p = int(out["power"])
                out["power"] = old_p - 1
                notes.append(f"power {old_p}->{out['power']} (too fast: {peak_yaw:.0f} deg/s)")
            if float(out["min_speed"]) > 65.0:
                old_ms = float(out["min_speed"])
                out["min_speed"] = 60.0
                notes.append(f"min_speed {old_ms:.0f}->60 (too fast)")

        # 0b. Straight-line overshoot / early-crash protection: if the car crashes early (<25s, <0.8 laps),
        # never repeat the exact same speed! Step max_speed down immediately, and step power down on repeat crashes.
        early_crash = (not overspeed) and (dur < 25.0) and (stats.get("est_laps", 0.0) < 0.80)
        if early_crash and not skip_crash_cut:
            prev_crashes = sum(1 for h in out["history"][-2:] if h.get("duration_s", 99) < 25.0 and h.get("est_laps", 9) < 0.80)
            old_mx = float(out["max_speed"])
            old_mn = float(out["min_speed"])
            if (prev_crashes >= 1 or old_mx <= old_mn + 20.0) and int(out["power"]) > int(out["min_power"]) + 3:
                old_p = int(out["power"])
                out["power"] = old_p - 1
                out["max_speed"] = 100.0
                notes.append(f"power {old_p}->{out['power']} (repeated early crash: {dur:.1f}s)")
            elif old_mx > old_mn + 10.0:
                new_mx = max(old_mn + 10.0, old_mx - 15.0)
                out["max_speed"] = new_mx
                notes.append(f"max_speed {old_mx:.0f}->{new_mx:.0f} (early crash: {dur:.1f}s)")
        # 1. Transport delay (delay_s already accounts for STEER_TAU/SPEED_TAU via _predict_omega)
        old_d = float(out["delay"])
        tgt_d = float(np.clip(stats["delay_s"], 0.10, 0.88))
        new_d = round(float(np.clip(old_d + 0.6 * (tgt_d - old_d), 0.10, 0.88)), 2)
        if abs(new_d - old_d) >= 0.01:
            out["delay"] = new_d
            notes.append(f"delay {old_d:.2f}->{new_d:.2f}s")

        # 2. Straight-ahead trim
        if stats.get("center_yaw") is not None and stats.get("n_center", 0) >= 12:
            if ly is not None and ry is not None and (ry - ly) > 10.0:
                slope = (ry - ly) / 80.0
            else:
                slope = 0.7
            delta = float(np.clip(-stats["center_yaw"] / max(0.3, slope), -3.0, 3.0))
            if abs(delta) >= 0.4:
                old_t = float(out["trim"])
                new_t = round(float(np.clip(old_t + 0.5 * delta, -15.0, 15.0)), 1)
                if abs(new_t - old_t) >= 0.1:
                    out["trim"] = new_t
                    notes.append(f"trim {old_t:+.1f}->{new_t:+.1f}")

        # 3. Left vs right steering balance (cap <=75 so left never hits the -90 mechanical binding stop)
        if (ly is not None and ry is not None and stats.get("n_left", 0) >= 10 and stats.get("n_right", 0) >= 10
                and ly <= -8.0 and ry >= 8.0):
            ratio = ry / abs(ly)
            if abs(ratio - 1.0) > 0.12:
                sp_r = int(out["steer_power"])
                old_l = int(out["left_steer_power"] or sp_r)
                tgt_l = old_l * float(np.clip(ratio, 0.50, 1.45))
                step = float(np.clip(0.5 * (tgt_l - old_l), -10.0, 10.0))
                new_l = int(round(np.clip(old_l + step, 20, 75)))
                if new_l != old_l:
                    out["left_steer_power"] = new_l
                    notes.append(f"left_steer_power {old_l}->{new_l}")

        # 4. Effective top_speed (unless we just stepped power down, where old yaw_ratio belongs to higher power)
        if not overspeed and yr is not None and stats.get("n_turn", 0) >= 20 and corr >= 0.50:
            if abs(yr - 1.0) > 0.10:
                old_ts = float(out["top_speed"])
                tgt_ts = old_ts * float(np.clip(yr, 0.55, 1.65))
                step = float(np.clip(0.5 * (tgt_ts - old_ts), -0.25 * old_ts, 0.25 * old_ts))
                min_ts = max(14.0, float(out.get("target_speed", 0.0) or 0.0)) if has_track_map else 14.0
                new_ts = round(float(np.clip(old_ts + step, min_ts, 65.0)), 1)
                if abs(new_ts - old_ts) >= 0.5:
                    out["top_speed"] = new_ts
                    notes.append(f"top_speed {old_ts:.1f}->{new_ts:.1f}cm/s")

        # 5. Update digital-twin physics model for Sim
        out["physics"] = fit_physics(out, stats)

    out["runs"] = int(profile.get("runs", 0)) + 1
    out["history"].append({k: stats[k] for k in (
        "duration_s", "real_fps", "delay_s", "corr", "left_yaw", "center_yaw", "right_yaw", "yaw_ratio", "est_laps"
    ) if k in stats})
    out["history"] = out["history"][-30:]
    return out, notes


def _scaled_physics(physics, tc):
    """Return a copy of `physics` whose steering angles are scaled to match `turn_circle = tc`."""
    if not physics:
        return None
    out = dict(physics)
    base = math.degrees(math.atan(2.0 * Sim.WHEELBASE / max(15.0, float(tc))))
    ld = float(out.get("left_steer_deg", base))
    rd = float(out.get("right_steer_deg", base))
    asym = float(np.clip(ld / max(rd, 1e-3), 0.65, 1.55))
    out["left_steer_deg"] = round(float(np.clip(base * math.sqrt(asym), 14.0, 34.0)), 1)
    out["right_steer_deg"] = round(float(np.clip(base / math.sqrt(asym), 14.0, 34.0)), 1)
    return out


def _eval_sim_candidate(args):
    cv2.setNumThreads(1)
    track, colors, physics, delay, top_speed, tc, max_s, min_s = args
    from fpv.controller import Controller
    from fpv.detector import LaneDetector
    from fpv.motion import Motion
    from fpv.sim import Track

    ms = math.degrees(math.atan(2.0 * Sim.WHEELBASE / tc))
    phys_tc = _scaled_physics(physics, tc)
    sim = Sim(track=Track(track, colors), delay=delay, top_speed=top_speed, max_steer=ms, physics=phys_tc)
    det = LaneDetector()
    ctl = Controller(max_speed=max_s, min_speed=min_s, max_steer=ms)
    mot = Motion(delay, top_speed=top_speed, max_steer=ms)
    min_gap = 99.0
    lats = []
    while sim.t < 60.0 and sim.laps < 1 and not sim.off_track:
        w, s = ctl.step(mot.correct(det.detect(sim.render()), sim.t))
        mot.sent(w, s, sim.t)
        sim.step(w, s)
        min_gap = min(min_gap, sim.edge_gap)
        lats.append(abs(sim.lateral))
    lpm = (60.0 / sim.t) if (sim.laps >= 1 and sim.t > 1.0) else 0.0
    return dict(tc=tc, max_speed=max_s, min_speed=min_s, off_track=sim.off_track, laps=sim.laps,
                time=round(sim.t, 1), laps_per_min=round(lpm, 2), min_edge_gap_cm=round(float(min_gap), 2),
                rms_lat=round(float(np.sqrt(np.mean(np.square(lats)))) if lats else 99.0, 2))


def optimize_in_sim(profile, workers=None, allow_faster=True):
    """Run a fast parallel Digital-Twin optimization on `profile['track']` using the learned `physics`."""
    track = profile.get("track", "board1")
    colors = profile.get("colors", "white")
    delay = float(profile["delay"])
    top_speed = float(profile["top_speed"])
    cur_tc = float(np.clip(float(profile["turn_circle"]), 30.0, 44.0))
    cur_max = float(profile["max_speed"])
    cur_min = float(profile["min_speed"])
    physics = profile.get("physics")
    workers = workers or min(6, os.cpu_count() or 4)

    # Keep a real corner-vs-straight speed span: only test faster speeds after a clean real run
    raw_cands = [
        (cur_tc, cur_max, cur_min),
        (cur_tc, max(cur_min + 10.0, cur_max - 15.0), cur_min),
        (cur_tc, cur_max, max(40.0, cur_min - 5.0)),
        (round(float(np.clip(cur_tc - 4.0, 30.0, 44.0)), 1), cur_max, cur_min),
        (round(float(np.clip(cur_tc + 3.0, 30.0, 44.0)), 1), cur_max, cur_min),
    ]
    if allow_faster:
        raw_cands.append((cur_tc, min(100.0, cur_max + 5.0), min(max(40.0, cur_max - 25.0), cur_min + 5.0)))
    seen, jobs = set(), []
    for tc, mx, mn in raw_cands:
        mn = min(mn, mx)
        key = (tc, mx, mn)
        if key not in seen:
            seen.add(key)
            jobs.append((track, colors, physics, delay, top_speed, tc, mx, mn))

    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(min(workers, len(jobs))) as pool:
            results = list(pool.map(_eval_sim_candidate, jobs))
    else:
        results = [_eval_sim_candidate(j) for j in jobs]

    clean = [r for r in results if not r["off_track"] and r["laps"] >= 1 and r["min_edge_gap_cm"] >= 0.8]
    if clean:
        key_fn = (lambda r: (r["laps_per_min"], r["min_edge_gap_cm"])) if allow_faster else (lambda r: (r["min_edge_gap_cm"], r["laps_per_min"]))
        best = max(clean, key=key_fn)
    else:
        ok = [r for r in results if not r["off_track"] and r["laps"] >= 1]
        best = max(ok, key=lambda r: r["min_edge_gap_cm"]) if ok else max(results, key=lambda r: (r["time"], r["min_edge_gap_cm"]))

    out = dict(profile)
    notes = []
    if not best["off_track"] and best["laps"] >= 1:
        for k, bk in (("turn_circle", "tc"), ("max_speed", "max_speed"), ("min_speed", "min_speed")):
            if float(out[k]) != float(best[bk]):
                notes.append(f"sim:{k} {out[k]}->{best[bk]}")
                out[k] = best[bk]
        if out.get("physics"):
            out["physics"] = _scaled_physics(out["physics"], out["turn_circle"])
    out["sim_result"] = dict(track=track, colors=colors, laps_per_min=best["laps_per_min"],
                             min_edge_gap_cm=best["min_edge_gap_cm"], off_track=best["off_track"])
    return out, best, notes


def learn_from_run(name, csv_path, video_path, active=None, profiles_dir=PROFILES_DIR,
                   real_duration=None, sim_tune=False, has_track_map=False, map_localized_crash=False):
    """Measure a completed run, update real car physics + profile, and optionally optimize in Sim."""
    prof = load_profile(name, profiles_dir)
    eff = dict(prof)
    if active:
        for k in PROFILE_KEYS:
            if k in active and active[k] is not None:
                eff[k] = active[k]
    stats = measure_run(csv_path, video_path, top_speed=float(eff["top_speed"]),
                        turn_circle=float(eff["turn_circle"]), real_duration=real_duration)
    updated, notes = update_profile(
        prof, stats, active=active, skip_crash_cut=bool(map_localized_crash), has_track_map=bool(has_track_map),
    )
    skipped = any(n.startswith("skipped") for n in notes)
    if sim_tune and not has_track_map and not skipped and updated.get("physics") is not None:
        peak_y = max(abs(stats.get("left_yaw") or 0.0), abs(stats.get("right_yaw") or 0.0))
        clean_real = stats.get("duration_s", 0.0) >= 45.0 and stats.get("est_laps", 0.0) >= 1.0 and peak_y < 45.0
        updated, best, sim_notes = optimize_in_sim(updated, allow_faster=clean_real)
        notes += sim_notes
        sim_txt = "OFF" if best["off_track"] else f"{best['laps_per_min']:.2f} laps/min"
        notes.append(f"sim({updated['track']}): {sim_txt} gap={best['min_edge_gap_cm']:+.1f}cm")
    save_profile(name, updated, profiles_dir)
    return updated, stats, notes


def format_summary(name, stats, notes):
    ly = f"{stats['left_yaw']:+.0f}" if stats.get("left_yaw") is not None else "?"
    cy = f"{stats['center_yaw']:+.1f}" if stats.get("center_yaw") is not None else "?"
    ry = f"{stats['right_yaw']:+.0f}" if stats.get("right_yaw") is not None else "?"
    yr = f"{stats['yaw_ratio']:.2f}x" if stats.get("yaw_ratio") is not None else "?"
    line1 = (f"[learn:{name}] {stats.get('duration_s', 0):.1f}s @ {stats.get('real_fps', 0):.1f}fps | "
             f"delay={stats.get('delay_s', 0):.2f}s (r={stats.get('corr', 0):.2f}) | "
             f"yaw L/C/R={ly}/{cy}/{ry} deg/s | motion_ratio={yr} | est_laps={stats.get('est_laps', 0):.2f}")
    line2 = f"[learn:{name}] updates: " + (", ".join(notes) if notes else "already calibrated")
    return line1 + "\n" + line2


def main():
    ap = argparse.ArgumentParser(description="Learn car physics from a recorded run and optimize in the simulator.")
    ap.add_argument("--profile", required=True, help="profile name, e.g. white or pink")
    ap.add_argument("--run", default=None, help="run prefix in out/, e.g. out/car_20261227_112651")
    ap.add_argument("--seconds", type=float, default=None, help="true wall-clock run duration (for legacy CSVs)")
    ap.add_argument("--sim-tune", action="store_true", help="optimize profile in the digital-twin simulator")
    ap.add_argument("--profiles-dir", default=PROFILES_DIR)
    a = ap.parse_args()
    if a.run:
        stem = a.run[:-4] if a.run.endswith(".csv") else a.run
        prof, stats, notes = learn_from_run(a.profile, stem + ".csv", stem + "_original.mp4",
                                            profiles_dir=a.profiles_dir, real_duration=a.seconds, sim_tune=a.sim_tune)
        print(format_summary(a.profile, stats, notes))
    elif a.sim_tune:
        prof = load_profile(a.profile, a.profiles_dir)
        prof, best, notes = optimize_in_sim(prof)
        save_profile(a.profile, prof, a.profiles_dir)
        print(f"[sim-tune:{a.profile}] best={best} | updates={notes}")
    else:
        prof = load_profile(a.profile, a.profiles_dir)
    print("profile:", {k: prof[k] for k in PROFILE_KEYS})
    if prof.get("physics"):
        print("physics:", prof["physics"])


if __name__ == "__main__":
    main()
