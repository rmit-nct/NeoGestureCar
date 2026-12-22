"""Fake car: test Car mode without the Arduino.

It behaves like the car firmware v2 from the proposal:
  * accepts one ASCII character per command: F, B, L, R, S (others ignored)
  * stops the motors when no command arrives for ``--watchdog-ms`` (300 ms)

It listens on TCP so it works on Linux, macOS and Windows. Start it, then run
Car mode with ``CAR_PORT=socket://127.0.0.1:7777``:

    python scripts/fake_car.py
    python main.py --port socket://127.0.0.1:7777

A window shows the car driving around (top view) and the terminal logs every
command change. ``--no-gui`` keeps only the terminal log. ``--no-watchdog``
emulates the original firmware, which keeps running its last command.
"""

from __future__ import annotations

import argparse
from collections import deque
from math import cos, radians, sin
import socket
from time import monotonic, strftime

VALID = {"F": "FORWARD", "B": "BACKWARD", "L": "LEFT", "R": "RIGHT", "S": "STOP"}


class FakeCar:
    """Firmware logic and a simple top-view motion model (no I/O)."""

    def __init__(self, watchdog_seconds: float | None = 0.3, speed: float = 120.0,
                 turn_rate: float = 120.0, size: int = 600, log=print):
        self.watchdog = watchdog_seconds
        self.speed, self.turn_rate, self.size = speed, turn_rate, size
        self.log = log
        self.command = "S"
        self.last_rx: float | None = None
        self.last_step: float | None = None
        self.received = 0
        self.ignored = 0
        self.watchdog_trips = 0
        self.x = self.y = size / 2
        self.heading = -90.0  # degrees; -90 points up on screen
        self.trail: deque[tuple[int, int]] = deque(maxlen=400)
        self._rx_times: deque[float] = deque()
        self._reported = self.command

    def feed(self, data: bytes, now: float) -> None:
        for char in data.decode("ascii", "replace"):
            # Like firmware/NeoCar: "Forward" acts on F, the rest is skipped.
            if char in "\r\n " or char.islower():
                continue
            if char not in VALID:
                self.ignored += 1
                continue
            self.received += 1
            self.last_rx = now
            self._rx_times.append(now)
            if char != self.command:
                self.log(f"{strftime('%H:%M:%S')}  {self.command} -> {char}  ({VALID[char]})")
                self.command = char

    def take_reply(self) -> bytes:
        """The line the firmware prints when its action changed, if any."""
        if self.command == self._reported:
            return b""
        self._reported = self.command
        return VALID[self.command].title().encode() + b"\r\n"

    def rx_rate(self, now: float) -> float:
        while self._rx_times and now - self._rx_times[0] > 1.0:
            self._rx_times.popleft()
        return float(len(self._rx_times))

    def step(self, now: float) -> None:
        if (self.watchdog is not None and self.command != "S" and self.last_rx is not None
                and now - self.last_rx > self.watchdog):
            self.watchdog_trips += 1
            self.log(f"{strftime('%H:%M:%S')}  WATCHDOG: no command for "
                     f"{(now - self.last_rx) * 1000:.0f} ms -> STOP")
            self.command = "S"
        dt = 0.0 if self.last_step is None else min(now - self.last_step, 0.1)
        self.last_step = now
        if self.command in "FB":
            sign = 1 if self.command == "F" else -1
            self.x += sign * self.speed * dt * cos(radians(self.heading))
            self.y += sign * self.speed * dt * sin(radians(self.heading))
            self.x %= self.size
            self.y %= self.size
        elif self.command in "LR":
            self.heading += (-1 if self.command == "L" else 1) * self.turn_rate * dt
        point = (int(self.x), int(self.y))
        if not self.trail or self.trail[-1] != point:
            self.trail.append(point)


class FakeCarServer:
    """Accepts one TCP client at a time, like the Bluetooth module."""

    def __init__(self, car: FakeCar, host: str = "127.0.0.1", port: int = 7777):
        self.car = car
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind((host, port))
        self.listener.listen(1)
        self.listener.setblocking(False)
        self.address = self.listener.getsockname()
        self.client: socket.socket | None = None

    @property
    def connected(self) -> bool:
        return self.client is not None

    def poll(self, now: float) -> None:
        if self.client is None:
            try:
                self.client, peer = self.listener.accept()
                self.client.setblocking(False)
                self.car.log(f"{strftime('%H:%M:%S')}  client connected from {peer[0]}:{peer[1]}")
            except BlockingIOError:
                pass
        if self.client is not None:
            try:
                data = self.client.recv(4096)
            except BlockingIOError:
                data = None
            except OSError:
                data = b""
            if data == b"":
                self.car.log(f"{strftime('%H:%M:%S')}  client disconnected")
                self.client.close()
                self.client = None
            elif data:
                self.car.feed(data, now)
        self.car.step(now)
        reply = self.car.take_reply()
        if reply and self.client is not None:
            try:
                self.client.send(reply)
            except OSError:
                pass  # the next recv notices a closed client

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
        self.listener.close()


def draw(car: FakeCar, server: FakeCarServer, now: float):
    import cv2
    import numpy as np

    s = car.size
    img = np.full((s + 90, s, 3), 245, np.uint8)
    for v in range(0, s, 50):
        cv2.line(img, (v, 90), (v, s + 90), (225, 225, 225), 1)
        cv2.line(img, (0, v + 90), (s, v + 90), (225, 225, 225), 1)
    for a, b in zip(list(car.trail), list(car.trail)[1:]):
        if abs(a[0] - b[0]) < 50 and abs(a[1] - b[1]) < 50:  # skip wrap-around jumps
            cv2.line(img, (a[0], a[1] + 90), (b[0], b[1] + 90), (200, 170, 120), 2)
    # Car body: rotated rectangle plus a nose marker.
    box = cv2.boxPoints(((car.x, car.y + 90), (44, 28), car.heading))
    moving = car.command != "S"
    cv2.fillPoly(img, [box.astype(np.int32)], (60, 150, 60) if moving else (70, 70, 200))
    nose = (int(car.x + 26 * cos(radians(car.heading))), int(car.y + 90 + 26 * sin(radians(car.heading))))
    cv2.circle(img, nose, 6, (30, 30, 30), -1)

    cv2.rectangle(img, (0, 0), (s, 90), (40, 40, 40), -1)
    link = "client connected" if server.connected else f"waiting on {server.address[0]}:{server.address[1]}"
    cv2.putText(img, f"FAKE CAR  |  {link}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .55,
                (120, 220, 120) if server.connected else (120, 180, 240), 1, cv2.LINE_AA)
    cv2.putText(img, f"{car.command}  {VALID[car.command]}", (12, 64), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (255, 255, 255), 2, cv2.LINE_AA)
    wd = "off" if car.watchdog is None else f"{car.watchdog * 1000:.0f} ms, trips {car.watchdog_trips}"
    cv2.putText(img, f"{car.rx_rate(now):.0f} cmd/s   rx {car.received}   watchdog {wd}",
                (250, 64), cv2.FONT_HERSHEY_SIMPLEX, .45, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(img, "C: center car   Q/Esc: quit", (s - 210, 84), cv2.FONT_HERSHEY_SIMPLEX, .4,
                (160, 160, 160), 1, cv2.LINE_AA)
    return img


def main() -> int:
    parser = argparse.ArgumentParser(description="Fake NEO car for testing Car mode without hardware")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7777)
    parser.add_argument("--watchdog-ms", type=float, default=300)
    parser.add_argument("--no-watchdog", action="store_true", help="Behave like the original firmware")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    car = FakeCar(None if args.no_watchdog else args.watchdog_ms / 1000)
    server = FakeCarServer(car, args.host, args.port)
    print(f"Fake car listening. Use CAR_PORT=socket://{args.host}:{server.address[1]}")
    window = "NEO fake car"
    try:
        if args.no_gui:
            import time
            while True:
                server.poll(monotonic())
                time.sleep(0.01)
        import cv2
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        while True:
            now = monotonic()
            server.poll(now)
            cv2.imshow(window, draw(car, server, now))
            key = cv2.waitKey(15) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                car.x = car.y = car.size / 2
                car.trail.clear()
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass
    finally:
        server.close()
        if not args.no_gui:
            import cv2
            cv2.destroyAllWindows()
    print(f"Fake car stopped. Received {car.received} commands, watchdog trips {car.watchdog_trips}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
