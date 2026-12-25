"""Phone page for the car: live picture, Start, Stop and a speed limit.  The computer does all the steering.

  python run_web.py                         # DRY RUN, nothing is sent to the car
  python run_web.py --go                    # Start really drives the car
  python run_web.py --url Ex4_FPV/5.mp4     # try it on a recorded video

The car accepts only one device on its Wi-Fi: this computer.  So connect the phone to the computer, not to the car:
with a USB cable (phone: USB tethering / personal hotspot) or through the computer's own hotspot.  Then open the
printed address on the phone.  Anyone on that network can press the buttons.
"""
import json
import socket
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2
from fpv.car import CAR_IP
from run_car import build, parser

PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>RC car</title><style>
*{box-sizing:border-box}body{margin:0;padding:12px;background:#14171c;color:#f2f4f7;font:18px system-ui,sans-serif;
max-width:720px;margin:auto}img{width:100%;aspect-ratio:848/478;background:#000;border-radius:8px;display:block}
#s{font-size:22px;font-weight:600;margin:14px 0}#s span{display:block;height:27px;font-weight:400;color:#b9c0ca;font-size:18px}
button{width:100%;border:0;border-radius:10px;color:#fff;font:600 24px system-ui,sans-serif;touch-action:manipulation}
#stop{background:#c62828;height:110px;font-size:34px;margin-bottom:12px}#start{background:#1b7a3d;height:64px}
button:focus-visible,input:focus-visible{outline:3px solid #fff;outline-offset:2px}button:active{filter:brightness(.8)}
label{display:block;margin:20px 0 6px}input{width:100%;height:40px;accent-color:#6ab0ff}</style></head><body>
<img src="/stream.mjpg" alt="Live picture from the car">
<p id="s" role="status">Connecting...<span></span></p>
<button id="stop">Stop</button><button id="start">Start</button>
<label for="m">Top speed: <b id="v"></b></label><input id="m" type="range" min="0" max="100" step="5">
<script>
const $=i=>document.getElementById(i),text={stopped:"Stopped",driving:"Driving",no_video:"No video, car stopped",
lane_lost:"Road not seen, car stopped"};let touched=false;
const post=(p,b)=>fetch(p,{method:"POST",body:b||""}).then(r=>{if(!r.ok)throw 0;return poll()}).catch(lost);
const lost=()=>{$("s").innerHTML="No connection to the computer<span></span>"};
async function poll(){try{const r=await(await fetch("/status")).json();
$("s").innerHTML=text[r.state]+(r.live?"":" (practice)")+" <span>Wheel "+r.wheel+"% &middot; Speed "+r.speed+"%</span>";
if(!touched){$("m").value=r.max;$("v").textContent=r.max+"%"}}catch(e){lost()}}
$("stop").onclick=()=>post("/stop");$("start").onclick=()=>post("/start");
$("m").oninput=e=>{touched=true;$("v").textContent=e.target.value+"%"};
$("m").onchange=e=>{post("/speed","max="+e.target.value);touched=false};
setInterval(poll,500);poll();</script></body></html>"""


class App:
    def __init__(self, loop, port=8000, host="0.0.0.0", duration=60.0):
        self.loop, self.duration, self.open = loop, duration, True
        self.min_speed = loop.controller.min_speed
        app = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                app.get(self)

            def do_POST(self):
                app.post(self)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer((host, port), Handler)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.driver = threading.Thread(target=self._drive, daemon=True)

    def run_in_background(self):
        self.driver.start()
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def _drive(self):
        """The only thread that drives; Start and Stop just switch it on and off."""
        try:
            while self.open and not self.loop.camera.ended:
                self.loop.camera.wait()
                self.loop.tick()
        finally:
            self.loop.stop()                    # also when something above failed

    def close(self):
        self.open = False
        self.server.shutdown()
        self.server.server_close()
        self.driver.join(2)
        self.loop.close()
        self.loop.camera.close()

    # ---- requests -------------------------------------------------------
    @staticmethod
    def reply(h, code, body=b"", kind="text/plain"):
        h.send_response(code)
        h.send_header("Content-Type", kind)
        h.send_header("Content-Length", str(len(body)))
        h.send_header("Cache-Control", "no-store")
        h.end_headers()
        h.wfile.write(body)

    def get(self, h):
        if h.path == "/":
            self.reply(h, 200, PAGE.encode(), "text/html; charset=utf-8")
        elif h.path == "/status":
            c = self.loop
            self.reply(h, 200, json.dumps(dict(state=c.state, wheel=round(c.wheel), speed=round(c.speed),
                                               max=round(c.controller.max_speed), live=not c.car.dry_run)).encode(),
                       "application/json")
        elif h.path == "/stream.mjpg":
            self.stream(h)
        else:
            self.reply(h, 404)

    def stream(self, h):
        h.send_response(200)
        h.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        h.end_headers()
        sent = None
        try:
            while self.open:
                img = self.loop.overlay
                if img is None or img is sent:
                    threading.Event().wait(0.02)
                    continue
                sent = img
                jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
                h.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpg) + jpg + b"\r\n")
        except OSError:
            pass                                # the phone left; the car keeps its own safety stops

    def post(self, h):
        origin = h.headers.get("Origin")
        if origin and urllib.parse.urlparse(origin).netloc != h.headers.get("Host"):
            return self.reply(h, 403)           # a page from another site tried to press a button
        body = h.rfile.read(min(int(h.headers.get("Content-Length") or 0), 100)).decode("ascii", "replace")
        if h.path == "/start":
            if not self.loop.running:
                self.loop.start(duration=self.duration)
        elif h.path == "/stop":
            self.loop.stop()
        elif h.path == "/speed":
            try:
                v = float(urllib.parse.parse_qs(body)["max"][0])
            except (KeyError, ValueError):
                return self.reply(h, 400)
            if not 0 <= v <= 100:
                return self.reply(h, 400)
            c = self.loop.controller
            c.max_speed, c.min_speed = v, min(self.min_speed, v)
        else:
            return self.reply(h, 404)
        self.reply(h, 200)


def my_addresses():
    """This computer's addresses on all its networks (no data is sent)."""
    found = []
    try:
        found += socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        pass
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 9))
            found.append(s.getsockname()[0])
        except OSError:
            pass
    return found


def phone_addresses(found):
    """The phone cannot use the car's network or this computer's internal address."""
    return sorted({a for a in found if not a.startswith(("127.", CAR_IP.rsplit(".", 1)[0] + "."))})


def main():
    ap = parser()
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    app = App(build(a), a.port, duration=a.time)
    print(f"open on this computer:  http://localhost:{app.port}    (Ctrl+C to quit)")
    for address in phone_addresses(my_addresses()):
        print(f"open on the phone:      http://{address}:{app.port}")
    app.run_in_background()
    try:
        while app.driver.is_alive():
            app.driver.join(0.5)
        print("the camera stopped sending")
    except KeyboardInterrupt:
        pass
    finally:
        app.close()
        print("stopped")


if __name__ == "__main__":
    main()
