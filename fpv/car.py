"""CarInterface for the real car (Phase 2 plug-in), built from naomital-my-car-control/beginner_car_control.py.

Maps our Wheel/Speed (0-100 %) to the car's UDP packet.  SAFE BY DEFAULT: nothing is sent
unless you pass dry_run=False.  Defaults (IP, port, RTSP URL, packet layout) come from that repo and
are NOT verified on our hardware yet.

    car = RealCar(dry_run=True)          # prints/builds packets only
    car.send(wheel=55, speed=20)         # 50 = straight, no reverse
    car.stop()
"""
import socket
import time

CAR_IP = "172.16.11.1"
CONTROL_PORT = 23458
RTSP_URL = "rtsp://172.16.11.1/live/ch00_1"

BASE_PACKET = bytearray.fromhex("ca 47 d5 00 00 00 00 00 66 80 80 80 00 00 80 99")
STEER_OFF, THROTTLE_OFF, CHECK_OFF, CHECK_IN = 9, 10, 14, (9, 10, 11)

CENTER = 0x80
STEER_MIN, STEER_MAX = 0x40, 0xC0      # a/left decreases the byte, d/right increases it
THROTTLE_STOP = 0x80
THROTTLE_MAX = 0x90                    # speed 100 % -> this byte. The repo's "gentle" value is 0x8A; raise slowly.


def wheel_to_byte(wheel):
    wheel = min(100.0, max(0.0, wheel))
    return int(round(STEER_MIN + (STEER_MAX - STEER_MIN) * wheel / 100.0))


def speed_to_byte(speed, throttle_max=THROTTLE_MAX):
    speed = min(100.0, max(0.0, speed))          # no reverse
    return int(round(THROTTLE_STOP + (throttle_max - THROTTLE_STOP) * speed / 100.0))


def build_packet(steering, throttle):
    p = BASE_PACKET[:]
    p[STEER_OFF], p[THROTTLE_OFF] = steering, throttle
    c = 0
    for o in CHECK_IN:
        c ^= p[o]
    p[CHECK_OFF] = c
    return p


class RealCar:
    def __init__(self, dry_run=True, throttle_max=THROTTLE_MAX, ip=CAR_IP, port=CONTROL_PORT):
        self.dry_run, self.throttle_max, self.addr = dry_run, throttle_max, (ip, port)
        self.sock = None if dry_run else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.last_packet, self.connected = None, True

    def send(self, wheel, speed):
        self.last_packet = build_packet(wheel_to_byte(wheel), speed_to_byte(speed, self.throttle_max))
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
