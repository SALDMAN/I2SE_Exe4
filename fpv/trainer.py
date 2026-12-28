"""Multi-lap digital-twin simulator trainer and real-video board-map bootstrapper.

  python -m fpv.trainer --profile white --episodes 20 --both-dirs
  python -m fpv.trainer --profile white --bootstrap-run out/car_20261228_003540
"""
import argparse
import csv
import math
import os
import time
import cv2
import numpy as np
from fpv.detector import LaneDetector
from fpv.governor import SpeedGovernor
from fpv.learner import PROFILES_DIR, load_profile
from fpv.motion import Motion
from fpv.sim import COLORS, Sim, Track, board_names
from fpv.track_map import BoardMap, TrackMapDriver, load_map, map_path, save_map
import run_sim


def _lpm_from_result(r):
    t = max(float(r["time"]), 1e-3)
    if r["laps"] > 0 and r["lap_times"]:
        # Fractional progress over full run duration for fair comparison
        return float((r["distance_cm"] / max(r["track_len_cm"], 1.0)) * (60.0 / t))
    return float((r["distance_cm"] / max(r["track_len_cm"], 1.0)) * (60.0 / t))


def train_board_map(
    name,
    episodes=15,
    track=None,
    colors=None,
    delay=None,
    top_speed=None,
    max_steer=None,
    max_speed=100.0,
    min_speed=45.0,
    physics=None,
    profiles_dir=PROFILES_DIR,
    both_dirs=True,
    reset_map=False,
    seed=0,
    target="middle",
    max_time=60.0,
    verbose=False,
):
    """Train a persistent bidirectional `BoardMap` over `episodes` digital-twin simulator runs."""
    prof = None
    prof_file = os.path.join(profiles_dir, f"{name}.json")
    if os.path.exists(prof_file):
        prof = load_profile(name, profiles_dir)

    if track is None:
        track = prof.get("track", "board2") if prof else "board2"
    if colors is None:
        colors = prof.get("colors", "white") if prof else "white"
    if delay is None:
        delay = float(prof["delay"]) if prof else 0.68
    if top_speed is None:
        top_speed = float(prof["top_speed"]) if prof else Sim.MAX_SPEED
    if max_steer is None and prof is not None and "turn_circle" in prof:
        max_steer = math.degrees(math.atan(2.0 * Sim.WHEELBASE / float(prof["turn_circle"])))
    if physics is None and prof is not None:
        physics = prof.get("physics")

    assumed_steer = 30.0 if max_steer is None else float(max_steer)
    turn_circle = (2.0 * Sim.WHEELBASE / math.tan(math.radians(assumed_steer))) if assumed_steer > 1.0 else 28.0
    target_yaw = float(prof.get("target_yaw", 36.0)) if prof else 36.0

    bm = None if reset_map else load_map(name, profiles_dir)
    drv = TrackMapDriver(
        board_map=bm, name=name, delay=float(delay), top_speed=float(top_speed),
        turn_circle=turn_circle, target_yaw=target_yaw, source="sim",
    )
    base_tr = Track(track, colors)
    n_pts = len(base_tr.center)
    # Candidate safe start positions (low curvature, like placing a car on a straight/gentle section)
    tang = base_tr.tangent
    ang = np.unwrap(np.arctan2(tang[:, 1], tang[:, 0]))
    ds_tr = max(0.1, float(base_tr.length) / n_pts)
    k_tr = np.abs(np.gradient(ang) / ds_tr)
    safe_starts = np.where(k_tr < 0.015)[0]
    if len(safe_starts) == 0:
        safe_starts = np.arange(n_pts)
    rng = np.random.default_rng(seed)

    ep_logs = []
    ep1_lpm = 0.0
    for ep in range(1, int(episodes) + 1):
        cold = drv.board_map is None
        reverse = False if cold else (bool(both_dirs) and (ep % 2 == 0))
        randomized = (not cold) and (ep % 5 in (3, 4)) and (ep < episodes - 1)
        ep_phys = dict(physics) if isinstance(physics, dict) else ({} if randomized else None)
        ep_delay = float(delay)
        start_idx = 0
        if randomized:
            ep_phys["speed_scale"] = float(ep_phys.get("speed_scale", 1.0)) * float(rng.uniform(0.90, 1.10))
            ep_delay = max(0.0, float(delay) + float(rng.uniform(-0.03, 0.03)))
            s_pick = int(rng.choice(safe_starts))
            start_idx = (n_pts - 1 - s_pick) if reverse else s_pick
        elif not cold and ep > 2 and ep < episodes - 1:
            s_pick = int(rng.choice(safe_starts))
            start_idx = (n_pts - 1 - s_pick) if reverse else s_pick

        # Cold start Lap 1 uses conservative speed so it maps the full loop cleanly before pushing speed
        ep_max_spd = min(float(max_speed), 72.0) if cold else float(max_speed)
        ep_min_spd = min(float(min_speed), 42.0) if cold else float(min_speed)

        r = run_sim.run(
            laps=100, max_time=float(max_time), record=False, show=False, seed=int(seed + ep),
            track=track, colors=colors, target=target,
            delay=ep_delay, assumed_delay=float(delay),
            top_speed=float(top_speed), assumed_top_speed=float(top_speed),
            max_steer=max_steer, assumed_steer=assumed_steer,
            physics=ep_phys, reverse=reverse, start_idx=start_idx, track_map=drv,
            max_speed=ep_max_spd, min_speed=ep_min_spd,
        )
        lpm = _lpm_from_result(r)
        if ep == 1:
            ep1_lpm = lpm
        ep_logs.append(dict(
            ep=ep, reverse=reverse, randomized=randomized, laps=r["laps"], lpm=round(lpm, 2),
            off_track=r["off_track"], min_gap_cm=round(r["min_edge_gap_cm"], 2),
            loc_conf=r["map_loc_conf"],
        ))
        if verbose:
            d_tag = "REV" if reverse else "FWD"
            r_tag = " rnd" if randomized else ""
            print(f"[train:{name}] ep {ep:2d}/{episodes} {d_tag}{r_tag}: {lpm:.2f} laps/min "
                  f"(laps={r['laps']}, off={r['off_track']}, gap={r['min_edge_gap_cm']:.2f}cm, loc={r['map_loc_conf']:.2f})",
                  flush=True)

    saved_path = None
    if drv.board_map is not None:
        saved_path = save_map(drv.board_map, profiles_dir)

    # Clean non-mutating validation runs on a cloned map
    def _validate(rev):
        if drv.board_map is None:
            return dict(laps=0, lpm=0.0, off_track=True, min_edge_gap_cm=-1.0, map_loc_conf=0.0)
        val_bm = BoardMap.from_dict(drv.board_map.to_dict())
        val_drv = TrackMapDriver(
            board_map=val_bm, name=name, delay=float(delay), top_speed=float(top_speed),
            turn_circle=turn_circle, target_yaw=target_yaw, source="val",
        )
        rv = run_sim.run(
            laps=100, max_time=float(max_time), record=False, show=False, seed=int(seed + 999),
            track=track, colors=colors, target=target,
            delay=float(delay), assumed_delay=float(delay),
            top_speed=float(top_speed), assumed_top_speed=float(top_speed),
            max_steer=max_steer, assumed_steer=assumed_steer,
            physics=physics, reverse=rev, start_idx=0, track_map=val_drv,
            max_speed=float(max_speed), min_speed=float(min_speed),
        )
        rv["lpm"] = round(_lpm_from_result(rv), 2)
        return rv

    val_fwd = _validate(False)
    val_rev = _validate(True) if both_dirs else None
    summary = dict(
        name=name,
        track=track,
        colors=colors,
        episodes=int(episodes),
        ep1_lpm=round(ep1_lpm, 2),
        val_lpm=val_fwd["lpm"],
        val_laps=val_fwd["laps"],
        val_off_track=val_fwd["off_track"],
        val_min_gap_cm=round(val_fwd["min_edge_gap_cm"], 2),
        val_loc_conf=val_fwd["map_loc_conf"],
        val_rev_lpm=None if val_rev is None else val_rev["lpm"],
        val_rev_laps=None if val_rev is None else val_rev["laps"],
        val_rev_off_track=None if val_rev is None else val_rev["off_track"],
        val_rev_loc_conf=None if val_rev is None else val_rev["map_loc_conf"],
        map_path=saved_path,
        history=ep_logs,
    )
    return drv.board_map, summary


def bootstrap_map_from_run(
    name,
    run_prefix,
    profiles_dir=PROFILES_DIR,
    delay=0.68,
    top_speed=20.0,
    turn_circle=28.0,
    target="middle",
    target_yaw=36.0,
    target_speed=13.5,
    reset_map=True,
):
    """Build or update `profiles/<name>_map.json` by replaying a clean recorded real-car run."""
    csv_path = f"{run_prefix}.csv" if not run_prefix.endswith(".csv") else run_prefix
    base = csv_path[:-4]
    vid_path = f"{base}_original.mp4"
    if not os.path.exists(csv_path) or not os.path.exists(vid_path):
        raise FileNotFoundError(f"Expected {csv_path} and {vid_path}")

    rows = []
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append((float(row["time"]), float(row["wheel"]), float(row["speed"])))
    if len(rows) < 40:
        raise ValueError(f"Recording {csv_path} has too few rows ({len(rows)})")

    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video {vid_path}")

    r_turn = max(8.0, float(turn_circle) / 2.0)
    ms = math.degrees(math.atan(2.0 * Sim.WHEELBASE / max(10.0, float(turn_circle))))
    det = LaneDetector(target)
    gov = SpeedGovernor(target_yaw_dps=target_yaw, delay=delay, target_speed_cms=target_speed, turn_radius=r_turn)
    motion = Motion(delay, top_speed=top_speed, max_steer=ms)
    bm = None if reset_map else load_map(name, profiles_dir)
    drv = TrackMapDriver(
        board_map=bm, name=name, delay=delay, top_speed=top_speed,
        turn_circle=turn_circle, target_yaw=target_yaw, source="real_bootstrap",
    )

    prev_t = None
    track_confs = []
    map_ms = []
    n_frames = 0
    for t, wheel, speed in rows:
        ok, frame = cap.read()
        if not ok:
            break
        n_frames += 1
        dt = 0.04 if prev_t is None else min(0.2, max(1e-3, t - prev_t))
        prev_t = t
        res = det.detect(frame)
        gov.update(frame, t)
        gov.record_command(wheel, speed, t)
        motion.sent(wheel, speed, t)
        motion.correct(res, t)

        if speed <= 5.0 and motion.v < 1.0:
            v_est = 0.0
            omega_dps = 0.0
        else:
            v_vis = max(gov.speed_cms, abs(math.radians(gov.omega_dps)) * r_turn)
            v_est = (0.65 * v_vis + 0.35 * motion.v) if (v_vis > 1.0 and speed > 10.0) else (v_vis if v_vis > 1.0 else (motion.v if speed > 10.0 else 0.0))
            omega_dps = gov.omega_dps
        fit_k = float(det.fit[2]) if det.fit is not None else None
        t0 = time.perf_counter()
        out = drv.step(res, dt, v_est=v_est, omega_dps=omega_dps, wheel=wheel, speed=speed, fit_k=fit_k)
        map_ms.append((time.perf_counter() - t0) * 1000.0)
        if out["learning_mode"] == "tracking":
            track_confs.append(out["loc_conf"])
    cap.release()

    drv.finish_run(off_track=False, source="real_bootstrap")
    saved = save_map(drv.board_map, profiles_dir) if drv.board_map is not None else None
    summary = dict(
        name=name,
        frames=n_frames,
        closed=drv.board_map is not None,
        lap_length_cm=None if drv.board_map is None else round(drv.board_map.lap_length_cm, 1),
        laps_learned=0 if drv.board_map is None else drv.board_map.laps_learned,
        loc_conf=round(float(np.mean(track_confs[-min(len(track_confs), 250):])), 3) if track_confs else 0.0,
        mean_map_ms=round(float(np.mean(map_ms)), 3) if map_ms else 0.0,
        map_path=saved,
    )
    return drv.board_map, summary


def main():
    ap = argparse.ArgumentParser(description="Train a bidirectional board map in Sim or bootstrap from real video.")
    ap.add_argument("--profile", required=True, help="profile/map name (saved to profiles/<name>_map.json)")
    ap.add_argument("--episodes", "--laps", dest="episodes", type=int, default=15)
    ap.add_argument("--track", choices=board_names(), default=None)
    ap.add_argument("--colors", choices=list(COLORS), default=None)
    ap.add_argument("--delay", type=float, default=None)
    ap.add_argument("--top-speed", type=float, default=None)
    ap.add_argument("--max-speed", type=float, default=100.0)
    ap.add_argument("--min-speed", type=float, default=45.0)
    ap.add_argument("--both-dirs", action="store_true", default=True)
    ap.add_argument("--one-dir", dest="both_dirs", action="store_false")
    ap.add_argument("--reset-map", action="store_true")
    ap.add_argument("--profiles-dir", default=PROFILES_DIR)
    ap.add_argument("--bootstrap-run", default=None, help="recording prefix (e.g. out/car_20261228_003540)")
    a = ap.parse_args()

    if a.bootstrap_run:
        p = load_profile(a.profile, a.profiles_dir)
        bm, s = bootstrap_map_from_run(
            a.profile, a.bootstrap_run, profiles_dir=a.profiles_dir,
            delay=float(a.delay if a.delay is not None else p["delay"]),
            top_speed=float(a.top_speed if a.top_speed is not None else p["top_speed"]),
            turn_circle=float(p["turn_circle"]),
            target_yaw=float(p.get("target_yaw", 36.0)),
            target_speed=float(p.get("target_speed", 13.5)) or 13.5,
            reset_map=a.reset_map,
        )
        print(s)
    else:
        bm, s = train_board_map(
            a.profile, episodes=a.episodes, track=a.track, colors=a.colors,
            delay=a.delay, top_speed=a.top_speed, max_speed=a.max_speed, min_speed=a.min_speed,
            profiles_dir=a.profiles_dir, both_dirs=a.both_dirs, reset_map=a.reset_map, verbose=True,
        )
        print({k: v for k, v in s.items() if k != "history"})


if __name__ == "__main__":
    main()
