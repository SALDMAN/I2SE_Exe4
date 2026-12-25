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


def wheel_to_byte(wheel, steer_power=STEER_POWER):
    wheel = min(100.0, max(0.0, wheel))
    return int(round(CENTER + steer_power * (wheel - 50.0) / 50.0))


def speed_to_byte(speed, power=POWER):
    speed = min(100.0, max(0.0, speed))          # no reverse
    return int(round(THROTTLE_STOP + power * speed / 100.0))


def build_packet(steering, throttle):
    p = BASE_PACKET[:]
    p[STEER_OFF], p[THROTTLE_OFF] = steering, throttle
    c = 0
    for o in CHECK_IN:
        c ^= p[o]
    p[CHECK_OFF] = c
    return p


class RealCar:
    def __init__(self, dry_run=True, power=POWER, steer_power=STEER_POWER, ip=CAR_IP, port=CONTROL_PORT):
        if not (1 <= power <= 127 and 1 <= steer_power <= 127):   # more would not fit in the byte
            raise ValueError("power and steer power must be between 1 and 127")
        self.dry_run, self.power, self.steer_power, self.addr = dry_run, power, steer_power, (ip, port)
        self.sock = None if dry_run else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.last_packet, self.connected = None, True

    def send(self, wheel, speed):
        self.last_packet = build_packet(wheel_to_byte(wheel, self.steer_power), speed_to_byte(speed, self.power))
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
    ap.add_argument("--steer-power", type=power_steps, default=STEER_POWER, help="how far wheel 0 and 100 turn, 1-127")
    a = ap.parse_args()
    car = RealCar(dry_run=not a.go, power=a.power, steer_power=a.steer_power)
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
