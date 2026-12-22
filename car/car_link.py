"""Send car commands over a serial link (USB, HC-05 Bluetooth, or a fake car).

The HC-08 module is not a serial port: see ``car/ble_link.py``.

``CAR_PORT`` accepts anything ``serial.serial_for_url`` understands:

* ``/dev/ttyACM0``, ``/dev/ttyUSB0`` (Linux, USB cable), ``COM5`` (Windows),
  ``/dev/rfcomm0`` (Linux, HC-05 bound with rfcomm)
* ``socket://127.0.0.1:7777`` for the fake car simulator (scripts/fake_car.py)
* ``loop://`` for tests

Opening a Bluetooth port can block for seconds, so connecting happens in a
background thread. Writes happen in the camera loop: if that loop freezes, no
more commands are sent and the car's own watchdog stops the motors.
"""

from __future__ import annotations

import threading
from time import monotonic
from typing import Callable


class DryRunLink:
    """Pretends to send: prints every command change instead."""

    def __init__(self, printer: Callable[[str], None] = print):
        self.printer = printer
        self.sent: list[str] = []
        self._last: str | None = None

    reply = ""

    @property
    def status(self) -> str:
        return "DRY RUN (no car)"

    @property
    def connected(self) -> bool:
        return True

    def write(self, command: str) -> bool:
        self.sent.append(command)
        if command != self._last:
            self.printer(f"[dry run] -> {command.strip()}")
            self._last = command
        return True

    def close(self) -> None:
        pass


class CarReplies:
    """Collects the lines the car sends back."""

    # Last line, e.g. "Forward"; empty if the car never replies.
    reply = ""
    _incoming = b""

    def _reset_replies(self) -> None:
        self.reply, self._incoming = "", b""

    def _receive(self, data: bytes) -> None:
        *lines, rest = (self._incoming + data).split(b"\n")
        self._incoming = rest[-64:]  # never grows if the car sends no newlines
        for line in lines:
            text = "".join(c for c in line.decode("ascii", "ignore") if c.isprintable()).strip()
            if text:
                self.reply = text[:24]


class SerialLink(CarReplies):
    def __init__(self, port: str, baudrate: int = 9600, *,
                 reconnect_seconds: float = 1.0, write_timeout: float = 0.05,
                 opener: Callable | None = None):
        if not port:
            raise ValueError("CAR_PORT is empty")
        self.port = port
        self.baudrate = baudrate
        self.reconnect_seconds = reconnect_seconds
        self.write_timeout = write_timeout
        self._opener = opener or self._default_opener
        self._serial = None
        self._error = "connecting..."
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self._wake = threading.Event()
        self._thread = threading.Thread(target=self._connect_loop, name="car-link", daemon=True)
        self._thread.start()

    def _default_opener(self):
        import serial  # pyserial
        return serial.serial_for_url(self.port, baudrate=self.baudrate, timeout=0,
                                     write_timeout=self.write_timeout)

    def _connect_loop(self) -> None:
        while not self._closed.is_set():
            with self._lock:
                need = self._serial is None
            if need:
                try:
                    handle = self._opener()
                except Exception as exc:  # port missing, refused, pairing failed...
                    with self._lock:
                        self._error = f"{type(exc).__name__}: {exc}"
                else:
                    with self._lock:
                        if self._closed.is_set():
                            handle.close()
                            return
                        self._serial, self._error = handle, ""
                        self._reset_replies()
            self._wake.wait(self.reconnect_seconds)
            self._wake.clear()

    @property
    def connected(self) -> bool:
        with self._lock:
            return self._serial is not None

    @property
    def status(self) -> str:
        with self._lock:
            if self._serial is not None:
                return f"CONNECTED {self.port}"
            return f"DISCONNECTED {self.port} ({self._error})"

    def write(self, command: str) -> bool:
        with self._lock:
            handle = self._serial
        if handle is None:
            return False
        try:
            handle.write(command.encode("ascii"))
            if getattr(handle, "in_waiting", 0):
                self._receive(handle.read(256))  # timeout=0: only what is there
            return True
        except Exception as exc:
            with self._lock:
                if self._serial is handle:
                    self._serial = None
                    self._error = f"{type(exc).__name__}: {exc}"
            try:
                handle.close()
            except Exception:
                pass
            self._wake.set()
            return False

    def close(self) -> None:
        self._closed.set()
        self._wake.set()
        with self._lock:
            handle, self._serial = self._serial, None
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass


class CommandSender:
    """Send a changed command at once, and repeat it every ``interval`` seconds.

    Repeating keeps the car's watchdog fed (the proposal asks for ~20 Hz,
    while the firmware stops after ~300 ms of silence).
    """

    def __init__(self, link, interval_seconds: float = 0.05):
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.link = link
        self.interval = interval_seconds
        self.last_command: str | None = None
        self.last_sent_at: float | None = None
        self.sent_count = 0
        self.failed_count = 0

    def send(self, command: str, now: float | None = None) -> bool:
        now = monotonic() if now is None else now
        due = (command != self.last_command or self.last_sent_at is None
               or now - self.last_sent_at >= self.interval)
        if not due:
            return False
        if self.link.write(command):
            self.last_command, self.last_sent_at = command, now
            self.sent_count += 1
            return True
        self.failed_count += 1
        # Not sent: make sure the next frame tries again.
        self.last_command = self.last_sent_at = None
        return False
