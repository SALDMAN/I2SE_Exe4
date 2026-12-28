import csv
import threading
import time
import cv2
import numpy as np
import pytest
from fpv.car import RealCar
from fpv.controller import Controller
from fpv.live import DriveLoop, LatestFrame
from fpv.recorder import Recorder
from fpv.sim import Sim, Track

ROAD = Sim(track=Track("board1")).render()
BLANK = np.full((478, 848, 3), 200, np.uint8)


class FakeCamera:
    fps = 25.0

    def __init__(self, frame=ROAD, age=0.0):
        self.frame, self.age = frame, age

    def read(self):
        return (None if self.frame is None else self.frame.copy()), self.age


def make(camera=None, **kw):
    loop = DriveLoop(camera or FakeCamera(), RealCar(dry_run=True), Controller(max_speed=25, min_speed=15), **kw)
    loop.start(now=0.0)
    return loop


def throttle(loop):
    return loop.car.last_packet[10]


def test_drives_when_the_road_is_visible():
    loop = make()
    *_, speed, state = loop.tick(0.05)
    assert state == "driving" and speed > 0 and throttle(loop) > 0x80


def test_sends_nothing_but_stop_before_start():
    loop = make()
    loop.stop()
    assert loop.tick(0.05)[-1] == "stopped" and throttle(loop) == 0x80


def test_stops_when_video_freezes():
    loop = make()
    loop.tick(0.05)
    loop.camera.age = 0.49
    assert loop.tick(0.1)[-1] == "driving"
    loop.camera.age = 0.51
    *_, speed, state = loop.tick(0.15)
    assert state == "no_video" and speed == 0 and throttle(loop) == 0x80


def test_stops_when_no_video_ever_arrives():
    loop = make(FakeCamera(None, float("inf")))
    assert loop.tick(0.05)[-1] == "no_video" and throttle(loop) == 0x80


def test_stops_within_a_second_when_the_lane_is_lost_and_continues_when_it_returns():
    loop = make()
    loop.tick(0.05)
    loop.camera.frame = BLANK
    for t in np.arange(0.1, 1.05, 0.05):
        loop.tick(t)
    *_, speed, state = loop.tick(1.06)
    assert state == "lane_lost" and speed == 0 and throttle(loop) == 0x80
    loop.camera.frame = ROAD
    assert loop.tick(1.1)[-1] == "driving" and throttle(loop) > 0x80


def test_stops_after_the_race_time():
    loop = make()
    loop.start(now=0.0, duration=60)
    assert loop.tick(59.9)[-1] != "stopped"
    assert loop.tick(60.1)[-1] == "stopped" and throttle(loop) == 0x80


def test_stop_packet():
    p = RealCar(dry_run=True).send(50, 0)
    assert p[9] == p[10] == 0x80 and p[14] == p[9] ^ p[10] ^ p[11]


def test_max_steer_limits_the_wheel():
    class HardRight:
        def step(self, res):
            return 100.0, 20.0
    loop = DriveLoop(FakeCamera(), RealCar(dry_run=True), HardRight(), max_steer=20)
    loop.start(now=0.0)
    assert loop.tick(0.05)[2] == 70


def test_records_one_row_per_new_frame(tmp_path):
    loop = make(recorder=Recorder(str(tmp_path), "run", 25, (848, 478)))
    for i in range(25):
        loop.tick(i * 0.04)
    loop.close()
    assert len(list(csv.reader(open(tmp_path / "run.csv")))) == 26
    for name in ("run_original.mp4", "run_overlay.mp4"):
        assert cv2.VideoCapture(str(tmp_path / name)).get(cv2.CAP_PROP_FRAME_COUNT) == 25


def test_car_survives_a_lost_network():
    class DeadSocket:
        def sendto(self, *a):
            raise OSError("network is unreachable")
        def close(self):
            pass
    car = RealCar(dry_run=True)
    car.dry_run, car.sock = False, DeadSocket()
    car.send(50, 20)
    assert not car.connected


class FreezingSource:
    """Gives three frames, then read() never returns: this is how a dead Wi-Fi stream behaves."""
    def __init__(self):
        self.n, self.release_me = 0, threading.Event()

    def get(self, _):
        return 25.0

    def read(self):
        self.n += 1
        if self.n > 3:
            self.release_me.wait(5)
            return False, None
        return True, ROAD

    def release(self):
        self.release_me.set()


def test_camera_reports_age_when_the_stream_freezes():
    cam = LatestFrame(FreezingSource())
    time.sleep(0.8)
    frame, age = cam.read()
    assert frame is not None and age > 0.5
    cam.close()


def test_missing_camera_gives_a_clear_error():
    with pytest.raises(SystemExit, match="Wi-Fi"):
        LatestFrame("no_such_video.mp4")


def test_bad_limits_are_refused_on_the_command_line():
    from run_car import parser
    for bad in (["--max-steer", "80"], ["--max-speed", "101"], ["--max-speed", "x"]):
        with pytest.raises(SystemExit):
            parser().parse_args(bad)


def test_the_motion_estimate_hears_everything_that_is_sent():
    from fpv.motion import Motion
    loop = make(motion=Motion(0.3))
    for t in np.arange(0.05, 2, 0.05):
        loop.tick(t)
    assert loop.motion.moved(2)[1] > 0.5
    loop.camera.age = 1.0                                # video freezes: the car is told to stop
    for t in np.arange(2, 5, 0.05):
        loop.tick(t)
    assert loop.motion.moved(5)[1] < 0.1


def test_steers_from_where_the_car_is_now():
    from fpv.motion import Motion
    seen = []

    class Spy(Controller):
        def step(self, res):
            seen.append(res)
            return super().step(res)
    loop = DriveLoop(FakeCamera(), RealCar(dry_run=True), Spy(max_speed=80, min_speed=50), motion=Motion(0.3))
    loop.start(now=0.0)
    for t in np.arange(0.05, 2, 0.05):
        loop.tick(t)
    assert seen[-1].ground[0, 1] < seen[0].ground[0, 1] - 3


def test_power_changes_what_full_speed_means(tmp_path):
    from run_car import build, parser
    assert RealCar(power=16).send(50, 100)[10] == 0x90
    assert RealCar(power=48).send(50, 100)[10] == 0xB0
    video = Recorder(str(tmp_path), "in", 25, (848, 478))
    for _ in range(50):
        video.write(ROAD, ROAD, 50, 0)
    video.close()
    loop = build(parser().parse_args(["--url", str(tmp_path / "in_original.mp4"), "--out", str(tmp_path),
                                      "--power", "40", "--delay", "0.25", "--top-speed", "20"]))
    loop.close()
    loop.camera.close()
    assert loop.car.dry_run and loop.car.power == 40 and (loop.motion.delay, loop.motion.top_speed) == (0.25, 20)


def test_unsafe_power_and_delay_are_refused():
    from run_car import parser
    for bad in (["--power", "128"], ["--power", "0"], ["--power", "-5"], ["--delay", "-1"], ["--delay", "nan"],
                ["--delay", "2"], ["--top-speed", "0"], ["--top-speed", "nan"]):
        with pytest.raises(SystemExit):
            parser().parse_args(bad)


def test_steer_power_changes_how_far_the_wheels_turn(tmp_path):
    from run_car import parser
    assert [RealCar().send(w, 0)[9] for w in (0, 50, 100)] == [0x40, 0x80, 0xC0]              # as before
    assert [RealCar(steer_power=127).send(w, 0)[9] for w in (0, 50, 100)] == [0x01, 0x80, 0xFF]
    assert parser().parse_args(["--steer-power", "100"]).steer_power == 100
    for bad in ("0", "128", "x"):
        with pytest.raises(SystemExit):
            parser().parse_args(["--steer-power", bad])


def test_the_program_knows_how_sharply_the_car_turns():
    from run_car import parser, steer_angle
    angle = lambda *a: steer_angle(parser().parse_args(list(a)))
    assert angle("--turn-circle", "54") == pytest.approx(18.4, abs=0.1)          # what Yair's video shows
    assert angle() == pytest.approx(18.4, abs=0.5)                               # so that is what we expect without a measurement
    assert angle("--steer-power", "127") <= 30
    with pytest.raises(SystemExit):
        parser().parse_args(["--turn-circle", "0"])


def test_weaker_steering_gets_more_wheel():
    from tests.test_controller import res
    assert Controller(max_steer=20).step(res(0.1))[0] > Controller().step(res(0.1))[0] > 50


def test_default_top_speed_scales_with_power():
    from run_car import parser, top_speed
    ts = lambda *a: top_speed(parser().parse_args(list(a)))
    assert ts() == pytest.approx(15.0)
    assert ts("--power", "32") == pytest.approx(30.0)
    assert ts("--power", "32", "--top-speed", "45") == pytest.approx(45.0)


def test_min_power_linearizes_above_deadband_and_keeps_stop():
    car = RealCar(power=26, min_power=16)
    assert car.send(50, 0)[10] == 0x80
    assert car.send(50, 50)[10] == 0x80 + 21
    assert car.send(50, 100)[10] == 0x80 + 26
    with pytest.raises(ValueError):
        RealCar(power=20, min_power=20)


def test_trim_shifts_steering_centre_and_full_lock():
    from run_car import parser
    assert RealCar(trim=4.0).send(50, 0)[9] > 0x80 > RealCar(trim=-4.0).send(50, 0)[9]
    assert RealCar(steer_power=100, trim=4.0).send(100, 0)[9] > RealCar(steer_power=100, trim=0.0).send(100, 0)[9]
    assert parser().parse_args(["--trim", "3.5", "--min-power", "15"]).min_power == 15
    with pytest.raises(SystemExit):
        parser().parse_args(["--trim", "25"])


def test_left_steer_power_balances_asymmetric_steering():
    from run_car import parser
    car = RealCar(steer_power=100, left_steer_power=60, trim=5.0)
    center = 0x80 + 10
    assert car.send(50, 0)[9] == center
    assert car.send(100, 0)[9] == center + 100
    assert car.send(0, 0)[9] == center - 60
    assert parser().parse_args(["--left-steer-power", "65"]).left_steer_power == 65
    with pytest.raises(ValueError):
        RealCar(steer_power=100, left_steer_power=128)


def test_adaptive_frame_saving_skips_frames_on_straight_and_keeps_driving():
    from fpv.motion import Motion
    straight = Sim(track=Track("pink")).render()
    loop = DriveLoop(FakeCamera(straight), RealCar(dry_run=True), Controller(max_speed=80, min_speed=80),
                     motion=Motion(0.5, top_speed=16.0), max_skip=4)
    loop.start(now=0.0)
    for i in range(40):
        *_, speed, state = loop.tick(i * 0.04)
        assert state == "driving" and speed > 0
    assert loop.frames_total == 40
    assert loop.frames_saved >= 20 and loop.frames_processed <= 20
    assert loop.saved_pct >= 50.0

    # Right before a sharp bend (board1 start, far-horizon bend active), adaptive saving wakes to 100% rate
    corner_loop = DriveLoop(FakeCamera(ROAD), RealCar(dry_run=True), Controller(max_speed=80, min_speed=80),
                            motion=Motion(0.5, top_speed=16.0), max_skip=4)
    corner_loop.start(now=0.0)
    for i in range(10):
        assert corner_loop.tick(i * 0.04)[-1] == "driving"
    assert corner_loop.frames_saved == 0 and corner_loop.frames_processed == 10


def test_steer_expo_softens_center_without_losing_full_lock():
    from run_car import parser
    lin = RealCar(steer_power=70, left_steer_power=66, trim=2.0, steer_expo=0.0)
    exp = RealCar(steer_power=70, left_steer_power=66, trim=2.0, steer_expo=0.45)
    # Center, full left, and full right must stay identical
    for w in (0.0, 50.0, 100.0):
        assert exp.send(w, 0)[9] == lin.send(w, 0)[9]
    # Small straight-line corrections (50 +/- 15) must be noticeably gentler with expo
    center = lin.send(50.0, 0)[9]
    assert abs(exp.send(65.0, 0)[9] - center) < abs(lin.send(65.0, 0)[9] - center) - 4
    assert abs(exp.send(35.0, 0)[9] - center) < abs(lin.send(35.0, 0)[9] - center) - 4
    assert parser().parse_args(["--steer-expo", "0.45"]).steer_expo == 0.45


def test_drive_loop_uses_track_map_and_handles_midrun_lane_lost_without_corrupting_recovery():
    from fpv.motion import Motion
    from fpv.track_map import BoardMap, TrackMapDriver

    bm = BoardMap.empty("live_test")
    bm.lap_length_cm = 480.0
    bm.k_ref[:] = 0.0
    bm.k_far_ref[:] = 0.0
    bm.k_ref[50:65] = 0.08
    bm.fwd["pace"][:] = 0.90
    bm.fwd["pace"][44:65] = 0.25
    bm.fwd["steer_ff"][46:65] = 14.0

    drv = TrackMapDriver(board_map=bm, name="live_test", delay=0.30, top_speed=20.0)
    drv._bel_fwd[:] = 0.0
    drv._bel_rev[:] = 0.0
    drv._bel_fwd[45] = 1.0
    drv._last_locked_bin = 45
    drv._last_locked_dir = "fwd"
    drv._t_since_locked = 0.0

    straight = Sim(track=Track("pink")).render()
    base = DriveLoop(FakeCamera(straight), RealCar(dry_run=True), Controller(max_speed=80, min_speed=40),
                     motion=Motion(0.30, top_speed=20.0))
    mapped = DriveLoop(FakeCamera(straight), RealCar(dry_run=True), Controller(max_speed=80, min_speed=40),
                       motion=Motion(0.30, top_speed=20.0), track_map=drv)
    base.start(now=0.0)
    mapped.start(now=0.0)
    # Drive several frames so motion.v spins up above 1 cm/s and feedforward engages
    for i in range(1, 18):
        t = i * 0.04
        _, _, w_base, _, _ = base.tick(t)
        _, _, w_map, _, st = mapped.tick(t)
        assert st == "driving"
    assert mapped.map_out is not None and mapped.map_out["alpha"] > 0.6
    assert w_map > w_base + 5.0

    # Trigger mid-run lane_lost: crash penalty must fire ONCE (not repeatedly on every lane_lost tick)
    bin_before = drv._last_locked_bin
    pace_before = float(bm.fwd["pace"][bin_before])
    mapped.camera.frame = BLANK
    t_now = 18 * 0.04
    for _ in range(30):
        t_now += 0.04
        *_, st = mapped.tick(t_now)
    assert st == "lane_lost"
    pace_after_1 = float(bm.fwd["pace"][bin_before])
    assert pace_after_1 < pace_before - 0.10
    # More lane_lost ticks must NOT double-penalize the same event
    for _ in range(10):
        t_now += 0.04
        mapped.tick(t_now)
    assert float(bm.fwd["pace"][bin_before]) == pytest.approx(pace_after_1)

    # Road returns -> recovers cleanly to driving
    mapped.camera.frame = straight
    assert mapped.tick(t_now + 0.04)[-1] == "driving"


def test_dry_run_never_saves_track_map_to_disk(tmp_path):
    from fpv.track_map import map_path
    from run_car import finalize_run_learning, parser

    a = parser().parse_args(["--profile", "white", "--profiles-dir", str(tmp_path), "--no-map", "--reset-map"])
    assert a.no_map is True and a.reset_map is True

    # Simulate a dry-run (go=False) with an active TrackMapDriver that has a built BoardMap
    from fpv.track_map import BoardMap, TrackMapDriver
    a_dry = parser().parse_args(["--profile", "drytest", "--profiles-dir", str(tmp_path)])
    assert a_dry.go is False
    drv = TrackMapDriver(board_map=BoardMap.empty("drytest"), name="drytest")
    loop = DriveLoop(FakeCamera(), RealCar(dry_run=True), Controller(), track_map=drv)
    finalize_run_learning(a_dry, loop, csv_path=None, orig_path=None)
    assert not (tmp_path / "drytest_map.json").exists()
    assert not (map_path("drytest", str(tmp_path)) and (tmp_path / "drytest_map.json").exists())


def test_midrun_lane_lost_recovery_allows_later_abort_crash_and_clean_q_stop(tmp_path):
    from fpv.motion import Motion
    from fpv.track_map import BoardMap, TrackMapDriver, load_map
    from run_car import finalize_run_learning, parser

    # Case A: Recover from localized lane_lost at bin 20, later press x (abort_crash) at bin 80 -> BOTH penalized!
    bm = BoardMap.empty("recov_a")
    bm.lap_length_cm = 480.0
    bm.fwd["pace"][:] = 0.85
    drv = TrackMapDriver(board_map=bm, name="recov_a", delay=0.30, top_speed=20.0)
    drv._last_locked_bin = 20
    drv._last_locked_dir = "fwd"
    drv._t_since_locked = 0.0
    straight = Sim(track=Track("pink")).render()
    loop = DriveLoop(FakeCamera(straight), RealCar(dry_run=True), Controller(max_speed=80, min_speed=40),
                     motion=Motion(0.30, top_speed=20.0), track_map=drv)
    loop.start(now=0.0)
    loop.tick(0.04)
    loop.camera.frame = BLANK
    t = 0.04
    for _ in range(30):
        t += 0.04
        loop.tick(t)
    assert loop.state == "lane_lost"
    assert bm.fwd["pace"][20] < 0.75
    # Recover cleanly, move lock to bin 80, then operator presses x (abort_crash)
    loop.camera.frame = straight
    t += 0.04
    assert loop.tick(t)[-1] == "driving"
    drv._last_locked_bin = 80
    drv._last_locked_dir = "fwd"
    drv._t_since_locked = 0.0
    loop.abort_crash()
    a_go = parser().parse_args(["--go", "--profile", "recov_a", "--profiles-dir", str(tmp_path)])
    finalize_run_learning(a_go, loop, csv_path=None, orig_path=None)
    saved = load_map("recov_a", str(tmp_path))
    assert saved is not None and saved.fwd["pace"][80] < 0.75

    # Case B: Early UNLOCALIZED lane_lost, later recover & lock at clean bin 50, then clean q stop -> bin 50 untouched!
    bm2 = BoardMap.empty("recov_b")
    bm2.lap_length_cm = 480.0
    bm2.fwd["pace"][:] = 0.85
    drv2 = TrackMapDriver(board_map=bm2, name="recov_b", delay=0.30, top_speed=20.0)
    loop2 = DriveLoop(FakeCamera(straight), RealCar(dry_run=True), Controller(max_speed=80, min_speed=40),
                      motion=Motion(0.30, top_speed=20.0), track_map=drv2)
    loop2.start(now=0.0)
    loop2.tick(0.04)
    loop2.camera.frame = BLANK
    t = 0.04
    for _ in range(30):
        t += 0.04
        loop2.tick(t)
    assert loop2.state == "lane_lost"
    # Recover, lock cleanly at bin 50, then operator presses q (clean stop -> no abort_crash)
    loop2.camera.frame = straight
    t += 0.04
    assert loop2.tick(t)[-1] == "driving"
    drv2._last_locked_bin = 50
    drv2._last_locked_dir = "fwd"
    drv2._t_since_locked = 0.0
    a_go2 = parser().parse_args(["--go", "--profile", "recov_b", "--profiles-dir", str(tmp_path)])
    finalize_run_learning(a_go2, loop2, csv_path=None, orig_path=None)
    saved2 = load_map("recov_b", str(tmp_path))
    assert saved2 is not None and saved2.fwd["pace"][50] >= 0.84


def test_stationary_throttle_zero_ignores_visual_shake_in_drive_loop():
    from fpv.governor import SpeedGovernor
    from fpv.motion import Motion
    from fpv.track_map import BoardMap, TrackMapDriver

    bm = BoardMap.empty("shake")
    drv = TrackMapDriver(board_map=bm, name="shake", delay=0.30, top_speed=20.0)
    gov = SpeedGovernor(target_yaw_dps=34.0, delay=0.30, target_speed_cms=13.0)
    gov.speed_cms = 12.0   # simulated camera shake / hand wave while parked!

    class ZeroSpeedCtl:
        def step(self, res, **_):
            return 50.0, 0.0

    loop = DriveLoop(FakeCamera(ROAD), RealCar(dry_run=True), ZeroSpeedCtl(),
                     motion=Motion(0.30, top_speed=20.0), governor=gov, track_map=drv)
    loop.start(now=0.0)
    for i in range(1, 20):
        gov.speed_cms = 12.0
        loop.tick(i * 0.04)
    assert drv._s_cum == 0.0


def test_go_and_run_sim_profile_do_not_overwrite_map_without_save_flag(tmp_path):
    from fpv.track_map import BoardMap, load_map, save_map
    import go
    import run_sim

    bm = BoardMap.empty("realwhite")
    bm.lap_length_cm = 366.2
    save_map(bm, profiles_dir=str(tmp_path))
    # Verify go.py CLI helper recognizes --save-map defaulting to False
    _, save_flag = go._pop_flag(["--profile", "realwhite"], "--save-map", False, False)
    assert save_flag is False
    # Verify run_sim.py parser supports --save-map defaulting to False
    ap = run_sim.build_parser()
    assert ap.parse_args(["--profile", "realwhite"]).save_map is False
    assert ap.parse_args(["--profile", "realwhite", "--save-map"]).save_map is True
    assert load_map("realwhite", str(tmp_path)).lap_length_cm == pytest.approx(366.2)


def test_open_capture_uses_single_thread_and_low_delay_ffmpeg_options_for_rtsp(monkeypatch):
    import os
    from fpv.live import _open_capture

    calls = []

    class FakeCap:
        def __init__(self, ok=True):
            self._ok = ok
        def isOpened(self):
            return self._ok
        def set(self, *_):
            return True
        def release(self):
            pass

    def fake_vc(*args):
        calls.append((args, os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS", "")))
        # Fail first probe to verify fallback still keeps nobuffer+low_delay+single thread
        return FakeCap(ok=len(calls) >= 2)

    monkeypatch.setattr(cv2, "VideoCapture", fake_vc)
    cap = _open_capture("rtsp://172.16.11.1/live/ch00_1")
    assert cap.isOpened()
    assert len(calls) == 2
    first_args, first_opts = calls[0]
    assert first_args[1] == cv2.CAP_FFMPEG
    assert first_args[2] == [cv2.CAP_PROP_N_THREADS, 1]
    for tok in ("fflags;nobuffer", "flags;low_delay", "max_delay;0", "reorder_queue_size;0"):
        assert tok in first_opts


def test_latest_frame_drains_stale_buffered_packets_on_live_stream():
    class BurstyLiveCap:
        def __init__(self):
            self.n = 0
            self.released = False
        def isOpened(self):
            return True
        def get(self, _):
            return 25.0
        def set(self, *_):
            return True
        def grab(self):
            self.n += 1
            if self.n >= 4:
                time.sleep(0.015)   # simulates real network wait for live frame #4
            return True
        def retrieve(self):
            fr = np.full((64, 64, 3), min(255, self.n), np.uint8)
            return True, fr
        def release(self):
            self.released = True

    cap = BurstyLiveCap()
    cam = LatestFrame(cap, is_live_stream=True)
    try:
        t0 = time.monotonic()
        while cam.frame is None and time.monotonic() - t0 < 1.0:
            time.sleep(0.005)
        assert cam.frame is not None
        assert cam.frames_drained >= 2
        assert int(cam.frame[0, 0, 0]) >= 4
    finally:
        cam.close()
