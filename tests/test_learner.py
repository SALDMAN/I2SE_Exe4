import csv
import math
import cv2
import numpy as np
import pytest
from fpv.detector import F, H, W
from fpv.learner import (
    DEFAULT_PROFILE,
    learn_from_run,
    load_profile,
    measure_run,
    save_profile,
    update_profile,
)
from run_car import apply_profile, parser


def _make_synthetic_run(tmp_path, true_delay=0.40, trim_bias_deg_s=0.0, left_scale=1.0, right_scale=1.0, fps=25.0):
    """Render a textured background scrolling horizontally according to a known car delay & yaw curve."""
    rng = np.random.default_rng(42)
    pano_w = 2400
    pano = rng.integers(40, 220, (H, pano_w, 3), dtype=np.uint8)
    pano = cv2.GaussianBlur(pano, (9, 9), 0)

    n = int(12.0 * fps)
    times = np.arange(n) / fps
    wheels = 50.0 + 48.0 * np.sin(2 * np.pi * times / 3.0)
    speeds = np.full(n, 60.0)

    delay_frames = int(round(true_delay * fps))
    yaw_deg = 0.0
    csv_path = tmp_path / "run.csv"
    vid_path = tmp_path / "run_original.mp4"
    vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "frame", "wheel", "speed"])
        steer = 0.0
        for i in range(n):
            w.writerow([f"{times[i]:.4f}", i, f"{wheels[i]:.1f}", f"{speeds[i]:.1f}"])
            w_eff = wheels[max(0, i - delay_frames)]
            dt = 1.0 / fps
            steer += ((w_eff - 50.0) / 50.0 - steer) * min(1.0, dt / 0.12)
            scale = right_scale if steer >= 0 else left_scale
            omega = 35.0 * scale * steer + trim_bias_deg_s
            yaw_deg += omega * dt
            # Positive yaw shifts static background LEFT -> crop window shifts RIGHT
            x0 = int(round(pano_w / 2 - W / 2 + math.radians(yaw_deg) * F)) % (pano_w - W)
            vw.write(pano[:, x0:x0 + W])
    vw.release()
    return str(csv_path), str(vid_path)


def test_measure_run_recovers_delay_and_asymmetry(tmp_path):
    csv_path, vid_path = _make_synthetic_run(tmp_path, true_delay=0.44, trim_bias_deg_s=0.0,
                                             left_scale=1.6, right_scale=0.8)
    stats = measure_run(csv_path, vid_path, top_speed=28.0, turn_circle=38.0)
    assert stats["corr"] > 0.85
    assert stats["delay_s"] == pytest.approx(0.44, abs=0.08)
    assert stats["left_yaw"] < -35.0 and 15.0 < stats["right_yaw"] < 35.0


def test_update_profile_learns_delay_trim_and_left_balance():
    prof = dict(DEFAULT_PROFILE, delay=0.30, trim=4.0, steer_power=100, left_steer_power=90, top_speed=28.0)
    stats = dict(
        duration_s=20.0, real_fps=23.0, delay_s=0.60, corr=0.78,
        left_yaw=-42.0, n_left=40, center_yaw=-4.0, n_center=40, right_yaw=22.0, n_right=40,
        yaw_ratio=1.30, n_turn=80, est_laps=1.0,
    )
    updated, notes = update_profile(prof, stats)
    assert updated["delay"] > 0.45
    assert updated["trim"] > 4.0                           # pulled left -> trim increases
    assert updated["left_steer_power"] < 90                # left turned too hard -> reduce left_steer_power
    assert updated["top_speed"] > 28.0                     # turned faster than predicted -> higher effective top_speed
    assert updated["power"] == prof["power"]               # never touches motor power automatically
    assert len(notes) == 4


def test_update_profile_skips_short_or_noisy_run():
    prof = dict(DEFAULT_PROFILE, delay=0.50)
    updated, notes = update_profile(prof, dict(duration_s=2.5, corr=0.90, delay_s=0.10))
    assert updated["delay"] == 0.50 and "skipped" in notes[0]
    updated2, notes2 = update_profile(prof, dict(duration_s=20.0, corr=0.20, delay_s=0.10))
    assert updated2["delay"] == 0.50 and "skipped" in notes2[0]


def test_profile_cli_loads_saved_values_and_allows_overrides(tmp_path):
    save_profile("pink", dict(DEFAULT_PROFILE, delay=0.62, trim=5.0, left_steer_power=62, power=21), str(tmp_path))
    argv = ["--profile", "pink", "--profiles-dir", str(tmp_path), "--power", "22"]
    a = apply_profile(parser().parse_args(argv), argv=argv)
    assert a.delay == 0.62 and a.trim == 5.0 and a.left_steer_power == 62
    assert a.power == 22                                   # explicit CLI override wins


def test_learn_from_run_persists_profile_history(tmp_path):
    csv_path, vid_path = _make_synthetic_run(tmp_path, true_delay=0.36, left_scale=1.5, right_scale=0.8)
    prof, stats, _ = learn_from_run("testboard", csv_path, vid_path, profiles_dir=str(tmp_path))
    reloaded = load_profile("testboard", str(tmp_path))
    assert reloaded["runs"] == 1 and len(reloaded["history"]) == 1
    assert reloaded["left_steer_power"] < DEFAULT_PROFILE["left_steer_power"]
    assert reloaded["physics"] is not None and reloaded["physics"]["left_steer_deg"] > reloaded["physics"]["right_steer_deg"]
    assert stats["corr"] > 0.85


def test_overspeed_short_crash_steps_power_down():
    prof = dict(DEFAULT_PROFILE, min_power=16, power=22, delay=0.65)
    stats = dict(
        duration_s=4.7, real_fps=20.0, delay_s=0.72, corr=0.91,
        left_yaw=-75.0, n_left=20, center_yaw=0.0, n_center=20, right_yaw=97.0, n_right=20,
        yaw_ratio=2.05, n_turn=40, est_laps=0.01,
    )
    updated, notes = update_profile(prof, stats)
    assert updated["power"] == 21
    assert any("power 22->21" in n for n in notes)


def test_early_corner_crash_reduces_max_speed_then_power():
    prof = dict(DEFAULT_PROFILE, min_power=15, power=19, max_speed=100.0, min_speed=50.0, delay=0.70)
    crash = dict(
        duration_s=9.6, real_fps=25.0, delay_s=0.68, corr=0.82,
        left_yaw=None, n_left=0, center_yaw=0.0, n_center=40, right_yaw=25.0, n_right=40,
        yaw_ratio=0.95, n_turn=40, est_laps=0.22,
    )
    p1, n1 = update_profile(prof, crash)
    assert p1["max_speed"] == 85.0 and any("max_speed 100->85" in x for x in n1)
    p2, n2 = update_profile(p1, crash)
    assert p2["power"] == 18 and any("power 19->18" in x for x in n2)


def test_sim_uses_learned_asymmetric_physics_and_pink_s_board():
    from fpv.sim import Sim, Track
    phys = dict(delay=0.2, top_speed=25.0, left_steer_deg=30.0, right_steer_deg=18.0, trim_bias=50.0)
    s_left = Sim(track=Track("pink_s", "pink"), physics=phys)
    s_right = Sim(track=Track("pink_s", "pink"), physics=phys)
    y0_l, y0_r = s_left.yaw, s_right.yaw
    for _ in range(30):
        s_left.step(0, 60)
        s_right.step(100, 60)
    assert abs(s_left.yaw - y0_l) > 1.3 * abs(s_right.yaw - y0_r) > 0.1


def test_delay_converges_without_overlead_and_left_steer_caps_before_binding():
    prof = dict(DEFAULT_PROFILE, delay=0.70, steer_power=125, left_steer_power=78, top_speed=18.0)
    stats = dict(
        duration_s=45.0, real_fps=23.5, delay_s=0.70, corr=0.82,
        left_yaw=-14.0, n_left=40, center_yaw=0.0, n_center=40, right_yaw=20.0, n_right=40,
        yaw_ratio=0.72, n_turn=80, est_laps=1.1,
    )
    updated, _ = update_profile(prof, stats)
    assert updated["delay"] == pytest.approx(0.70, abs=0.01)      # no artificial +0.08 s over-lead
    assert updated["left_steer_power"] <= 80                      # never spirals into mechanical binding cliff
    assert updated["top_speed"] < 18.0                            # can calibrate down to real corner speed


def test_wifi_freeze_skips_update_without_poisoning_profile():
    prof = dict(DEFAULT_PROFILE, min_power=15, power=20, top_speed=27.7, left_steer_power=65)
    frozen = dict(
        duration_s=60.0, real_fps=15.9, max_dt=11.98, delay_s=0.72, corr=0.60,
        left_yaw=-44.0, n_left=100, center_yaw=0.6, n_center=100, right_yaw=0.2, n_right=100,
        yaw_ratio=0.50, n_turn=100, est_laps=1.54,
    )
    updated, notes = update_profile(prof, frozen, active={"min_power": 16})
    assert updated["top_speed"] == 27.7 and updated["left_steer_power"] == 65 and updated["min_power"] == 15
    assert any("wifi freeze" in n for n in notes)


def test_short_noisy_crash_does_not_corrupt_delay_or_stall_power():
    prof = dict(DEFAULT_PROFILE, min_power=15, power=18, delay=0.72, max_speed=80.0, min_speed=60.0)
    short_crash = dict(
        duration_s=5.3, real_fps=25.0, max_dt=0.09, delay_s=0.48, corr=0.48,
        left_yaw=-0.2, n_left=7, center_yaw=11.9, n_center=15, right_yaw=10.8, n_right=46,
        yaw_ratio=0.52, n_turn=40, est_laps=0.22,
    )
    updated, notes = update_profile(prof, short_crash)
    assert updated["delay"] == 0.72 and updated["power"] == 18
    assert any("skipped" in n for n in notes)


def test_scaled_physics_syncs_steer_angles_with_turn_circle():
    from fpv.learner import _scaled_physics
    phys = dict(delay=0.7, top_speed=16.0, left_steer_deg=26.0, right_steer_deg=22.0, trim_bias=50.0)
    scaled = _scaled_physics(phys, 34.0)
    assert scaled["left_steer_deg"] > 28.0 and scaled["right_steer_deg"] > 24.0
    assert scaled["left_steer_deg"] > scaled["right_steer_deg"]


def test_learn_from_run_with_track_map_skips_reactive_sim_tune_and_double_crash_penalty(tmp_path):
    save_profile(
        "mapboard",
        dict(DEFAULT_PROFILE, max_speed=95.0, min_speed=55.0, steer_expo=0.35, power=20, min_power=14),
        str(tmp_path),
    )
    csv_path, vid_path = _make_synthetic_run(tmp_path, true_delay=0.40, left_scale=1.5, right_scale=0.8)
    prof, stats, notes = learn_from_run(
        "mapboard", csv_path, vid_path, profiles_dir=str(tmp_path),
        sim_tune=True, has_track_map=True, map_localized_crash=True,
    )
    assert stats["corr"] > 0.85
    # Hardware calibration & digital-twin physics still updated (including steer_expo!)
    assert prof["physics"] is not None
    assert prof["physics"]["steer_expo"] == pytest.approx(0.35)
    assert prof["left_steer_power"] < DEFAULT_PROFILE["left_steer_power"]
    # Reactive sim_tune skipped & global early-crash max_speed cut skipped when TrackMap handled it
    assert prof["sim_result"] is None
    assert prof["max_speed"] == 95.0
    assert not any("sim(" in n for n in notes)


def test_update_profile_with_track_map_preserves_fast_race_power_and_top_speed():
    prof = dict(
        DEFAULT_PROFILE, min_power=14, power=22, top_speed=26.0,
        target_yaw=78.0, target_speed=24.0, max_speed=100.0, min_speed=65.0, delay=0.68,
    )
    fast_run = dict(
        duration_s=35.0, real_fps=25.0, delay_s=0.68, corr=0.88,
        left_yaw=-55.0, n_left=40, center_yaw=0.2, n_center=40, right_yaw=62.0, n_right=40,
        yaw_ratio=0.80, n_turn=80, est_laps=1.8,
    )
    updated, notes = update_profile(prof, fast_run, skip_crash_cut=True, has_track_map=True)
    # 62 deg/s is normal fast cornering when target_yaw=78 -> must NOT downgrade power!
    assert updated["power"] == 22
    # Must NOT crush top_speed below target_speed (which breaks Motion.correct() turn lead!)
    assert updated["top_speed"] >= 24.0
