"""Unit and integration tests for bidirectional BoardMap, 2N histogram localizer, and ILC."""
import math
import numpy as np
import pytest
from fpv.detector import LaneResult


def _synthetic_loop(length_cm=450.0, n_pts=900):
    """Build a realistic asymmetric closed loop with 4 distinct corners so CW and CCW are distinguishable."""
    s = np.linspace(0.0, length_cm, n_pts, endpoint=False)
    k = np.zeros(n_pts, dtype=np.float64)
    # 4 asymmetric corners along the 450 cm loop (sums to ~2*pi rad)
    corners = [
        (70.0, 26.0, +0.065),   # sharp right hairpin
        (165.0, 22.0, -0.045),  # left chicane
        (235.0, 28.0, +0.070),  # right hairpin
        (345.0, 32.0, +0.050),  # long sweeping right
    ]
    for c_s, w_s, amp in corners:
        d = ((s - c_s + length_cm / 2) % length_cm) - length_cm / 2
        k += amp * np.exp(-0.5 * (d / w_s) ** 2)
    # Scale so integral k ds == 2*pi (clean closed loop)
    ds = length_cm / n_pts
    k *= (2.0 * math.pi) / max(float(np.sum(k) * ds), 1e-6)

    def sample(s_pos, direction=1):
        """Return (k_near, bend_far, ground) at arc position `s_pos` going +1 (fwd) or -1 (rev)."""
        sgn = 1.0 if direction >= 0 else -1.0
        idx = int(round((s_pos % length_cm) / ds)) % n_pts
        k_near = float(sgn * k[idx])
        # Build 45 cm ground polyline ahead of car matching curvature k(s)
        g = np.zeros((45, 2), dtype=np.float64)
        x, z, ang = 0.0, 6.0, 0.0
        for step in range(45):
            g[step] = (x, z)
            ii = int(round(((s_pos + sgn * step) % length_cm) / ds)) % n_pts
            ang += float(sgn * k[ii]) * 1.0
            x += math.sin(ang)
            z += math.cos(ang)
        res = LaneResult(np.zeros((5, 2)), 0.0, 0.95, ground=g)
        return k_near, res

    return length_cm, k, sample


def test_save_and_load_map_roundtrip_and_corrupt_json_fallback(tmp_path):
    from fpv.track_map import MAP_BINS, BoardMap, load_map, save_map

    bm = BoardMap.empty("white")
    bm.lap_length_cm = 420.5
    bm.k_ref[:] = np.linspace(-0.04, 0.06, MAP_BINS)
    bm.fwd["pace"][10:20] = 0.35
    bm.rev["steer_ff"][40:50] = -8.5
    bm.laps_learned = 4
    bm.runs_learned = 2
    p = save_map(bm, profiles_dir=str(tmp_path))

    loaded = load_map("white", profiles_dir=str(tmp_path))
    assert loaded is not None
    assert loaded.lap_length_cm == pytest.approx(420.5)
    assert loaded.laps_learned == 4 and loaded.runs_learned == 2
    assert np.allclose(loaded.k_ref, bm.k_ref, atol=1e-5)
    assert np.allclose(loaded.fwd["pace"], bm.fwd["pace"], atol=1e-5)
    assert np.allclose(loaded.rev["steer_ff"], bm.rev["steer_ff"], atol=1e-5)

    # Review Focus #2: missing, empty, truncated, or wrong-version JSON must return None cleanly
    assert load_map("nonexistent", profiles_dir=str(tmp_path)) is None
    open(p, "w", encoding="utf-8").write("")
    assert load_map("white", profiles_dir=str(tmp_path)) is None
    open(p, "w", encoding="utf-8").write("{broken json")
    assert load_map("white", profiles_dir=str(tmp_path)) is None
    open(p, "w", encoding="utf-8").write('{"version": 99, "name": "white"}')
    assert load_map("white", profiles_dir=str(tmp_path)) is None


def test_cold_start_lap_closure_recovers_true_loop_length():
    from fpv.track_map import TrackMapDriver

    length_cm, _, sample = _synthetic_loop(450.0)
    drv = TrackMapDriver(board_map=None, name="synth", delay=0.68)
    v = 20.0
    dt = 0.04
    s_pos = 0.0
    closed = False
    for _ in range(int(1.45 * length_cm / (v * dt))):
        k_near, res = sample(s_pos, direction=1)
        omega_dps = math.degrees(k_near * v)
        out = drv.step(res, dt, v_est=v, omega_dps=omega_dps, wheel=50.0 + k_near * 350.0, speed=80.0, fit_k=k_near)
        if out["learning_mode"] == "tracking":
            closed = True
            break
        s_pos += v * dt
    assert closed and drv.board_map is not None
    assert abs(drv.board_map.lap_length_cm - length_cm) / length_cm < 0.08
    assert drv.board_map.laps_learned >= 1


def test_zero_speed_stationary_start_does_not_corrupt_or_close_lap():
    from fpv.track_map import TrackMapDriver

    _, _, sample = _synthetic_loop(450.0)
    k0, res0 = sample(0.0, direction=1)
    drv = TrackMapDriver(board_map=None, name="idle", delay=0.68)
    for _ in range(80):
        out = drv.step(res0, 0.04, v_est=0.0, omega_dps=0.0, wheel=50.0, speed=0.0, fit_k=k0)
        assert out["alpha"] == 0.0 and out["lap"] == 0 and out["learning_mode"] == "mapping"
        assert math.isfinite(out["steer_ff"]) and math.isfinite(out["loc_conf"])
    assert drv.board_map is None


def test_bidirectional_histogram_locks_cw_and_ccw_from_random_start_and_handles_speed_drift():
    from fpv.track_map import MAP_BINS, TrackMapDriver

    length_cm, _, sample = _synthetic_loop(450.0)
    # First build the map cleanly on Lap 1 (canonical fwd direction)
    builder = TrackMapDriver(board_map=None, name="bidir", delay=0.68)
    dt, v = 0.04, 20.0
    s_pos = 0.0
    for _ in range(int(1.45 * length_cm / (v * dt))):
        k_near, res = sample(s_pos, direction=1)
        out = builder.step(res, dt, v_est=v, omega_dps=math.degrees(k_near * v), fit_k=k_near)
        if out["learning_mode"] == "tracking":
            break
        s_pos += v * dt
    bm = builder.board_map
    assert bm is not None

    # Test locking FWD from mid-loop (s=190 cm) with +12% speed odometry drift
    drv_f = TrackMapDriver(board_map=bm, name="bidir", delay=0.68)
    s_pos = 190.0
    for _ in range(int(180.0 / (v * dt))):
        k_near, res = sample(s_pos, direction=1)
        out = drv_f.step(res, dt, v_est=v * 1.12, omega_dps=math.degrees(k_near * v), fit_k=k_near)
        s_pos = (s_pos + v * dt) % length_cm
    assert out["direction"] == "fwd" and out["loc_conf"] >= 0.75
    true_bin = int(round((s_pos / length_cm) * MAP_BINS)) % MAP_BINS
    bin_err = min((out["bin_idx"] - true_bin) % MAP_BINS, (true_bin - out["bin_idx"]) % MAP_BINS)
    assert bin_err <= 5

    # Test locking REV (opposite direction!) from s=310 cm with -12% speed odometry drift
    drv_r = TrackMapDriver(board_map=bm, name="bidir", delay=0.68)
    s_pos = 310.0
    for _ in range(int(180.0 / (v * dt))):
        k_near, res = sample(s_pos, direction=-1)
        out = drv_r.step(res, dt, v_est=v * 0.88, omega_dps=math.degrees(k_near * v), fit_k=k_near)
        s_pos = (s_pos - v * dt) % length_cm
    assert out["direction"] == "rev" and out["loc_conf"] >= 0.75


def test_kidnapped_car_drops_alpha_then_relocks_to_new_direction():
    from fpv.track_map import TrackMapDriver

    length_cm, _, sample = _synthetic_loop(450.0)
    builder = TrackMapDriver(board_map=None, name="kidnap", delay=0.68)
    dt, v = 0.04, 20.0
    s_pos = 0.0
    for _ in range(int(1.45 * length_cm / (v * dt))):
        k_near, res = sample(s_pos, direction=1)
        if builder.step(res, dt, v_est=v, omega_dps=math.degrees(k_near * v), fit_k=k_near)["learning_mode"] == "tracking":
            break
        s_pos += v * dt
    drv = TrackMapDriver(board_map=builder.board_map, name="kidnap", delay=0.68)

    # Lock going fwd
    s_pos = 40.0
    for _ in range(int(180.0 / (v * dt))):
        k_near, res = sample(s_pos, direction=1)
        out = drv.step(res, dt, v_est=v, omega_dps=math.degrees(k_near * v), fit_k=k_near)
        s_pos = (s_pos + v * dt) % length_cm
    assert out["direction"] == "fwd" and out["loc_conf"] >= 0.75

    # Kidnap: flip car around and move to s=300 cm going REV, AND hard vector s=200 cm going REV!
    for target_s in (300.0, 200.0):
        # Re-lock going fwd at s=40 cm
        drv.reset_episode()
        s_pos = 40.0
        for _ in range(int(180.0 / (v * dt))):
            k_near, res = sample(s_pos, direction=1)
            out = drv.step(res, dt, v_est=v, omega_dps=math.degrees(k_near * v), fit_k=k_near)
            s_pos = (s_pos + v * dt) % length_cm
        assert out["direction"] == "fwd" and out["loc_conf"] >= 0.75

        s_pos = target_s
        min_alpha = 1.0
        relock_cm = None
        dist = 0.0
        for _ in range(int(200.0 / (v * dt))):
            k_near, res = sample(s_pos, direction=-1)
            out = drv.step(res, dt, v_est=v, omega_dps=math.degrees(k_near * v), fit_k=k_near)
            dist += v * dt
            min_alpha = min(min_alpha, out["alpha"])
            if relock_cm is None and out["direction"] == "rev" and out["loc_conf"] >= 0.70:
                relock_cm = dist
            s_pos = (s_pos - v * dt) % length_cm
        assert min_alpha == 0.0
        assert relock_cm is not None and relock_cm < 150.0


def test_feedforward_pre_brakes_and_pre_steers_ahead_of_upcoming_hairpin():
    from fpv.track_map import MAP_BINS, BoardMap, TrackMapDriver

    bm = BoardMap.empty("hairpin")
    bm.lap_length_cm = 480.0   # 4.0 cm per bin
    bm.k_ref[:] = 0.0
    bm.k_ref[50:61] = 0.08     # sharp right hairpin at bins 50..60
    bm.fwd["pace"][:] = 0.95
    bm.fwd["pace"][50:61] = 0.15
    drv = TrackMapDriver(board_map=bm, name="hairpin", delay=0.68)

    # Lock sharply at bin 45 (v=25 cm/s -> steer lookahead ~19 cm = 5 bins -> hits bin 50!; brake ~26 cm = 6 bins -> hits 51!)
    drv._bel_fwd[:] = 0.0
    drv._bel_rev[:] = 0.0
    drv._bel_fwd[45] = 1.0
    res_st = LaneResult(np.zeros((5, 2)), 0.0, 0.95, ground=np.stack([np.zeros(40), np.arange(5.0, 45.0)], 1))
    out = drv.step(res_st, 0.04, v_est=25.0, omega_dps=0.0, wheel=50.0, speed=85.0, fit_k=0.0)
    assert out["alpha"] > 0.85
    assert out["pace_hint"] is not None and out["pace_hint"] < 0.30
    assert out["steer_ff"] > 5.0

    # When unlocalized (uniform belief), alpha == 0.0 and feedforward must be 0.0
    drv.reset_episode()
    out_u = drv.step(res_st, 0.04, v_est=25.0, omega_dps=0.0, wheel=50.0, speed=85.0, fit_k=0.0)
    assert out_u["alpha"] == 0.0 and out_u["steer_ff"] == 0.0


def test_ilc_speeds_up_clean_bins_slows_stressed_bins_and_shifts_steer_ff_causally():
    from fpv.track_map import MAP_BINS, BoardMap, TrackMapDriver

    bm = BoardMap.empty("ilc")
    bm.lap_length_cm = 480.0   # 4.0 cm/bin
    bm.fwd["pace"][:] = 0.60
    bm.fwd["steer_ff"][:] = 0.0
    drv = TrackMapDriver(board_map=bm, name="ilc", delay=0.68)
    # Populate a synthetic completed lap buffer: bins 0..39 super clean, bins 50..60 wide right error & saturated
    v = 20.0   # 0.68 s * 20 cm/s = 13.6 cm -> ~3 bins causal lead!
    for i in range(MAP_BINS):
        if 50 <= i <= 60:
            drv._lap_samples.append((i, "fwd", +0.35, 99.0, 70.0, 0.85, v, 25.0, 0.6, 0.06, 0.8, 0.02))
        else:
            drv._lap_samples.append((i, "fwd", 0.02, 52.0, 85.0, 0.95, v, 0.0, 3.5, 0.0, 0.0, 0.0))
    drv._last_dir = "fwd"
    drv.on_lap_complete(lap_time_s=24.0, source="sim")

    # Clean straight bins (10..30) sped up
    assert np.mean(bm.fwd["pace"][10:30]) > 0.63
    # Stressed corner & its braking approach window (44..58) slowed down
    assert np.mean(bm.fwd["pace"][44:58]) < 0.56
    # Causal pre-steer shifted earlier (~bin 47..56) turned positive (steer right earlier!)
    assert np.mean(bm.fwd["steer_ff"][47:56]) > 2.5


def test_crash_penalty_backs_off_approach_window_only():
    from fpv.track_map import BoardMap, TrackMapDriver

    bm = BoardMap.empty("crash")
    bm.lap_length_cm = 480.0   # 4.0 cm/bin -> 65 cm window ~= 16 bins
    bm.fwd["pace"][:] = 0.80
    drv = TrackMapDriver(board_map=bm, name="crash", delay=0.68)
    drv._last_locked_bin = 70
    drv._last_locked_dir = "fwd"
    drv._t_since_locked = 0.1
    assert drv.record_crash(source="sim", window_cm=65.0) is True
    assert bm.fwd["pace"][68] <= 0.68
    assert bm.fwd["pace"][62] < 0.72
    assert bm.fwd["pace"][20] == pytest.approx(0.80)


def test_run_sim_with_track_map_learns_lap1_and_localizes_lap2():
    from fpv.track_map import TrackMapDriver
    import run_sim

    drv = TrackMapDriver(board_map=None, name="pink_s_test", delay=0.30, top_speed=45.0)
    r = run_sim.run(
        laps=10, max_time=60.0, record=False, show=False,
        track="pink_s", colors="pink", delay=0.30, top_speed=45.0,
        max_speed=95.0, min_speed=45.0, track_map=drv,
    )
    assert r["off_track"] is False
    assert r["laps"] >= 2
    assert drv.board_map is not None
    assert drv.board_map.laps_learned >= 2
    assert r["map_loc_conf"] >= 0.70


def test_train_board_map_improves_laps_per_min_across_runs_and_persists(tmp_path):
    from fpv.track_map import TrackMapDriver, load_map
    from fpv.trainer import train_board_map
    import run_sim

    bm, summary = train_board_map(
        "simtest", episodes=6, track="pink_s", colors="pink",
        delay=0.68, top_speed=45.0, max_speed=100.0, min_speed=55.0,
        profiles_dir=str(tmp_path), both_dirs=False, seed=0,
    )
    assert bm is not None
    assert summary["val_off_track"] is False
    assert summary["val_lpm"] >= summary["ep1_lpm"] - 0.05
    reloaded = load_map("simtest", profiles_dir=str(tmp_path))
    assert reloaded is not None and reloaded.runs_learned >= 6

    drv = TrackMapDriver(board_map=reloaded, name="simtest", delay=0.68, top_speed=45.0)
    r = run_sim.run(
        laps=10, max_time=60.0, record=False, show=False,
        track="pink_s", colors="pink", delay=0.68, top_speed=45.0,
        max_speed=100.0, min_speed=55.0, track_map=drv,
    )
    assert r["off_track"] is False
    assert r["laps"] >= 2
    assert r["map_loc_conf"] >= 0.70


def test_load_map_rejects_malformed_nondict_nan_bool_and_wrong_length_arrays(tmp_path):
    import json
    from fpv.track_map import BoardMap, load_map, save_map

    bm = BoardMap.empty("schema")
    p = save_map(bm, profiles_dir=str(tmp_path))
    base = json.loads(open(p, encoding="utf-8").read())

    bad_cases = [
        {**base, "fwd": None},
        {**base, "rev": []},
        {**base, "version": True},
        {**base, "lap_length_cm": 0.0},
        {**base, "lap_length_cm": -10.0},
        {**base, "k_far_rev": [0.0] * 10},
        {**base, "fwd": {**base["fwd"], "steer_ff": [0.0] * 5}},
        {**base, "fwd": {**base["fwd"], "pace": [None] + base["fwd"]["pace"][1:]}},
        {**base, "k_ref": [float("nan")] + base["k_ref"][1:]},
    ]
    for case in bad_cases:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(case, f, allow_nan=True)
        assert load_map("schema", profiles_dir=str(tmp_path)) is None


def test_lap_length_adaptation_preserves_learned_k_far_rev():
    from fpv.track_map import MAP_BINS, BoardMap, TrackMapDriver

    bm = BoardMap.empty("revkeep")
    bm.lap_length_cm = 400.0
    bm.rev["visits"][:] = 3.0
    custom_rev = np.linspace(-0.8, 0.8, MAP_BINS)
    bm.k_far_rev[:] = custom_rev
    drv = TrackMapDriver(board_map=bm, name="revkeep", delay=0.68)
    # Force a clean lap wrap with +10% measured s_since_wrap (triggers lap_length_cm adaptation)
    drv._prev_bin = 110
    drv._last_dir = "fwd"
    drv._s_since_wrap = 440.0
    drv._bel_fwd[:] = 0.0
    drv._bel_rev[:] = 0.0
    drv._bel_fwd[1] = 1.0
    res_st = LaneResult(np.zeros((5, 2)), 0.0, 0.95, ground=np.stack([np.zeros(40), np.arange(5.0, 45.0)], 1))
    drv.step(res_st, 0.04, v_est=20.0, omega_dps=0.0, fit_k=0.0)
    assert bm.lap_length_cm > 405.0
    assert np.allclose(bm.k_far_rev, custom_rev)


def test_trainer_bootstrap_cli_honors_reset_map_flag(monkeypatch, tmp_path):
    from fpv import trainer

    called = {}

    def fake_bootstrap(name, run_prefix, **kw):
        called.update(kw)
        return None, {}

    monkeypatch.setattr(trainer, "bootstrap_map_from_run", fake_bootstrap)
    monkeypatch.setattr("sys.argv", ["trainer", "--profile", "white", "--profiles-dir", str(tmp_path), "--bootstrap-run", "out/fake"])
    trainer.main()
    assert called["reset_map"] is False


def test_phase_offset_camera_map_locks_reverse_direction_and_counts_unwrapped_laps():
    from fpv.track_map import TrackMapDriver

    length_cm, _, sample = _synthetic_loop(360.0)
    cam_lead_cm = 24.0   # camera sees curvature 24 cm (~8 bins) ahead of car yaw rate!
    dt, v = 0.04, 18.0

    # Build canonical map going FWD (+1) with 24 cm camera lookahead offset
    builder = TrackMapDriver(board_map=None, name="camlead", delay=0.65)
    s_pos = 0.0
    for _ in range(int(1.45 * length_cm / (v * dt))):
        k_cam, res_cam = sample(s_pos + cam_lead_cm, direction=1)
        k_car, _ = sample(s_pos, direction=1)
        out = builder.step(res_cam, dt, v_est=v, omega_dps=math.degrees(k_car * v), fit_k=k_cam)
        if out["learning_mode"] == "tracking":
            break
        s_pos += v * dt
    bm = builder.board_map
    assert bm is not None
    # Start rev pace low (0.50) so we can verify real within-run speedup across L1 -> L2!
    bm.rev["pace"][:] = 0.50

    # Now drive 2.3 laps in REVERSE (-1) from mid-loop (s=210 cm), still seeing 24 cm AHEAD in travel direction!
    drv = TrackMapDriver(board_map=bm, name="camlead", delay=0.65, source="real")
    s_pos = 210.0
    rev_hits = 0
    post_confs = []
    for step_i in range(int(2.35 * length_cm / (v * dt))):
        k_cam, res_cam = sample(s_pos - cam_lead_cm, direction=-1)
        k_car, _ = sample(s_pos, direction=-1)
        out = drv.step(res_cam, dt, v_est=v, omega_dps=math.degrees(k_car * v), wheel=55.0, speed=80.0, fit_k=k_cam)
        if step_i > 120:
            post_confs.append(out["loc_conf"])
            if out["direction"] == "rev":
                rev_hits += 1
        s_pos = (s_pos - v * dt) % length_cm

    assert rev_hits / max(1, len(post_confs)) >= 0.90
    assert float(np.mean(post_confs)) >= 0.70
    assert float(np.max(post_confs)) >= 0.85
    assert out["lap"] >= 2
    assert float(np.max(bm.rev["pace"])) >= 0.65
