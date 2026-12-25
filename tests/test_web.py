import json
import threading
import urllib.error
import urllib.request
import pytest
from fpv.car import RealCar
from fpv.controller import Controller
from fpv.live import DriveLoop
from run_web import App
from tests.test_live import FakeCamera


class Camera(FakeCamera):
    ended = False

    def wait(self):
        threading.Event().wait(0.02)

    def close(self):
        pass


@pytest.fixture
def app():
    a = App(DriveLoop(Camera(), RealCar(dry_run=True), Controller(max_speed=25, min_speed=15)), port=0, host="127.0.0.1")
    a.run_in_background()
    yield a
    a.close()


def call(app, path, data=None, headers=None):
    req = urllib.request.Request(f"http://127.0.0.1:{app.port}{path}", data=data, headers=headers or {})
    with urllib.request.urlopen(req, timeout=5) as r:
        return r.status, r.read()


def status(app):
    return json.loads(call(app, "/status")[1])


def wait_for(app, state):
    for _ in range(100):
        if status(app)["state"] == state:
            return True
        threading.Event().wait(0.03)
    return False


def test_page_has_the_controls(app):
    page = call(app, "/")[1].decode()
    assert "Start" in page and "Stop" in page and "/stream.mjpg" in page


def test_start_twice_runs_one_loop_and_stop_stops(app):
    before = threading.active_count()
    assert status(app)["state"] == "stopped"
    call(app, "/start", b"")
    call(app, "/start", b"")
    assert wait_for(app, "driving")
    assert threading.active_count() <= before + 1             # at most the request being served
    call(app, "/stop", b"")
    assert status(app)["state"] == "stopped" and app.loop.car.last_packet[10] == 0x80


def test_speed_limit_is_checked(app):
    assert call(app, "/speed", b"max=40")[0] == 200
    assert app.loop.controller.max_speed == 40
    for bad in (b"max=500", b"max=-1", b"max=fast", b"max=nan", b""):
        with pytest.raises(urllib.error.HTTPError) as e:
            call(app, "/speed", bad)
        assert e.value.code == 400
    assert app.loop.controller.max_speed == 40


def test_slow_limit_never_exceeds_the_top_limit(app):
    call(app, "/speed", b"max=10")
    assert app.loop.controller.min_speed <= 10


def test_other_websites_cannot_start_the_car(app):
    with pytest.raises(urllib.error.HTTPError) as e:
        call(app, "/start", b"", {"Origin": "http://evil.example"})
    assert e.value.code == 403 and status(app)["state"] == "stopped"


def test_unknown_page(app):
    with pytest.raises(urllib.error.HTTPError) as e:
        call(app, "/nothing")
    assert e.value.code == 404


def test_video_stream_sends_pictures(app):
    with urllib.request.urlopen(f"http://127.0.0.1:{app.port}/stream.mjpg", timeout=5) as r:
        assert "multipart/x-mixed-replace" in r.headers["Content-Type"]
        assert b"\xff\xd8" in r.read(4000)


def test_bend_speed_comes_back_after_the_slider_was_at_zero(app):
    call(app, "/speed", b"max=0")
    call(app, "/speed", b"max=40")
    assert app.loop.controller.min_speed == 15


def test_addresses_for_the_phone_leave_out_the_cars_network():
    from run_web import phone_addresses
    assert phone_addresses(["127.0.0.1", "172.16.11.5", "192.168.137.1", "172.20.10.2", "192.168.137.1"]) == \
        ["172.20.10.2", "192.168.137.1"]
