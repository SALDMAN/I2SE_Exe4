"""CarInterface for the real car (Phase 2 plug-in), built from naomital-my-car-control/beginner_car_control.py.

Maps our Wheel/Speed (0-100 %) to the car's UDP packet.  SAFE BY DEFAULT: nothing is sent
unless you pass dry_run=False.  Defaults (IP, port, RTSP URL, packet layout) come from that repo and
are NOT verified on our hardware yet.

    car = RealCar(dry_run=True)          # prints/builds packets only
    car.send(wheel=55, speed=20)         # 50 = straight, no reverse
    car.stop()
"""
import argparse
import socket
import time

CAR_IP = "172.16.11.1"
CONTROL_PORT = 23458
RTSP_URL = "rtsp://172.16.11.1/live/ch00_1"

BASE_PACKET = bytearray.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEER_OFF, THROTTLE_OFF, CHECK_OFF, CHECK_IN = 9, 10, 14, (9, 10, 11)

CENTER = 0x80
STEER_POWER = 64                       # full left or right = this many steps from the centre, 1-127; right increases the byte
THROTTLE_STOP = 0x80
POWER = 16                             # speed 100 % = this many steps above stop, 1-127. Very slow on the real car.


def power_steps(text):
    v = int(text)
    if not 1 <= v <= 127:
        raise argparse.ArgumentTypeError("must be a whole number between 1 and 127")
    return v


def wheel_to_byte(wheel, steer_power=STEER_POWER, trim=0.0, left_steer_power=None, steer_expo=0.0):
    wheel = min(100.0, max(0.0, wheel))
    delta = wheel - 50.0
    sp = steer_power if (delta >= 0 or left_steer_power is None) else left_steer_power
    center = CENTER + steer_power * trim / 50.0
    x = delta / 50.0
    if steer_expo > 0.0:
        x = (1.0 - steer_expo) * x + steer_expo * x * abs(x)
    return min(255, max(1, int(round(center + sp * x))))


def speed_to_byte(speed, power=POWER, min_power=0):
    speed = min(100.0, max(0.0, speed))          # no reverse
    if speed == 0.0:
        return THROTTLE_STOP
    return int(round(THROTTLE_STOP + min_power + (power - min_power) * speed / 100.0))


def build_packet(steering, throttle):
    p = BASE_PACKET[:]
    p[STEER_OFF], p[THROTTLE_OFF] = steering, throttle
    c = 0
    for o in CHECK_IN:
        c ^= p[o]
    p[CHECK_OFF] = c
    return p


class RealCar:
    def __init__(self, dry_run=True, power=POWER, steer_power=STEER_POWER, min_power=0, trim=0.0,
                 left_steer_power=None, turn_boost=0.0, steer_expo=0.0, ip=CAR_IP, port=CONTROL_PORT):
        if not (1 <= power <= 127 and 1 <= steer_power <= 127):   # more would not fit in the byte
            raise ValueError("power and steer power must be between 1 and 127")
        if left_steer_power is not None and not (1 <= left_steer_power <= 127):
            raise ValueError("left_steer_power must be between 1 and 127")
        if not (0 <= min_power < power):
            raise ValueError("min_power must be at least 0 and less than power")
        if not -20.0 <= trim <= 20.0:
            raise ValueError("trim must be between -20 and 20")
        if not 0.0 <= steer_expo <= 0.8:
            raise ValueError("steer_expo must be between 0.0 and 0.8")
        self.dry_run, self.power, self.min_power = dry_run, power, min_power
        self.steer_power, self.left_steer_power, self.trim, self.addr = steer_power, left_steer_power, trim, (ip, port)
        self.turn_boost = max(0.0, float(turn_boost))
        self.steer_expo = float(steer_expo)
        self.sock = None if dry_run else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.last_packet, self.connected = None, True
        self._throttle_err = 0.0

    def _throttle_byte(self, speed, step_offset=0.0, wheel=50.0):
        """Fractional sigma-delta PWM over UDP packets: smooth sub-step throttle between integer ESC steps."""
        speed = min(100.0, max(0.0, speed))
        if speed == 0.0:
            self._throttle_err = 0.0
            return THROTTLE_STOP
        wheel = min(100.0, max(0.0, wheel))
        # Fade turn_boost out when SpeedGovernor is braking (step_offset < 0) so turns don't fight emergency braking
        tb_scale = max(0.0, min(1.0, 1.0 + step_offset))
        drag_comp = self.turn_boost * tb_scale * abs(wheel - 50.0) / 50.0
        raw = self.min_power + (self.power - self.min_power) * speed / 100.0 + drag_comp + step_offset
        raw = min(127.0, max(1.0, raw))
        val = raw + self._throttle_err
        steps = int(round(val))
        steps = min(127, max(1, steps))
        self._throttle_err = max(-0.5, min(0.5, val - steps))
        return THROTTLE_STOP + steps

    def send(self, wheel, speed, step_offset=0.0):
        self.last_packet = build_packet(wheel_to_byte(wheel, self.steer_power, self.trim, self.left_steer_power, self.steer_expo),
                                        self._throttle_byte(speed, step_offset, wheel))
        if not self.dry_run:
            try:
                self.sock.sendto(bytes(self.last_packet), self.addr)
                self.connected = True
            except OSError as e:                 # Wi-Fi dropped: keep trying, the next packet may get through
                if self.connected:
                    print("cannot reach the car:", e)
                self.connected = False
        return self.last_packet

    def stop(self):
        for _ in range(10):                      # repeated: UDP may drop packets
            self.send(50, 0)
            if not self.dry_run:
                time.sleep(0.05)

    def close(self):
        self.stop()
        if self.sock:
            self.sock.close()


def main():
    """Checks before the car drives itself:  python -m fpv.car --go --wheel 80 --speed 0 --seconds 2"""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("--go", action="store_true", help="really send; without it only the bytes are printed")
    ap.add_argument("--wheel", type=float, default=50, help="0 left, 50 straight, 100 right")
    ap.add_argument("--speed", type=float, default=0)
    ap.add_argument("--seconds", type=float, default=2)
    ap.add_argument("--power", type=power_steps, default=POWER, help="motor strength at speed 100, 1-127")
    ap.add_argument("--min-power", type=int, default=0, help="motor deadband steps just below moving, 0..(power-1)")
    ap.add_argument("--steer-power", type=power_steps, default=STEER_POWER, help="how far wheel 0 and 100 turn, 1-127")
    ap.add_argument("--left-steer-power", type=power_steps, default=None, help="steps for wheel 0 if left turns stronger than right, 1-127")
    ap.add_argument("--trim", type=float, default=0.0, help="steering centre offset in wheel %% (+ right, - left), -20..20")
    a = ap.parse_args()
    car = RealCar(dry_run=not a.go, power=a.power, steer_power=a.steer_power, min_power=a.min_power,
                  trim=a.trim, left_steer_power=a.left_steer_power)
    print("sending" if a.go else "DRY RUN", car.send(a.wheel, 0).hex(" "))
    end = time.monotonic() + min(a.seconds, 5)
    try:
        while time.monotonic() < end:
            car.send(a.wheel, a.speed)
            time.sleep(0.05)
    finally:
        car.close()
        print("stopped")


if __name__ == "__main__":
    main()
