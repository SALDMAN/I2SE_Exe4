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
