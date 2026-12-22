"""Send car commands to an HC-08 Bluetooth Low Energy module.

Unlike the older HC-05, an HC-08 never becomes a serial port on the laptop and
needs no pairing. Everything written to its characteristic FFE1 comes out of its
TXD pin, and what the Arduino prints comes back as notifications.

Bluetooth runs in a background thread. Commands still come from the camera loop
only: if that loop freezes, nothing more is sent and the car's watchdog stops it.
"""

from __future__ import annotations

import asyncio
import threading

from car.car_link import CarReplies

# Factory setting of the HC-08 (AT+TUUID).
DATA_UUID = "0000ffe1-0000-1000-8000-00805f9b34fb"


class BleLink(CarReplies):
    def __init__(self, target: str, *, reconnect_seconds: float = 1.0,
                 scan_seconds: float = 5.0, ble=None):
        """``target`` is the name or the Bluetooth address of the module."""
        if not target:
            raise ValueError("CAR_PORT needs a name or address, e.g. ble://HC-08")
        if ble is None:
            import bleak as ble
        self._ble = ble
        self.target = target
        self.reconnect_seconds = reconnect_seconds
        self.scan_seconds = scan_seconds
        self.connected = False
        self._device = ""
        self._error = "searching..."
        # Only the newest command matters, so there is no queue.
        self._pending: str | None = None
        self._closing = False
        self._wake = asyncio.Event()
        self._loop = asyncio.new_event_loop()
        self._task = self._loop.create_task(self._run())
        self._thread = threading.Thread(target=self._run_loop, name="car-ble", daemon=True)
        self._thread.start()

    @property
    def status(self) -> str:
        if self.connected:
            return f"CONNECTED {self._device}"
        return f"DISCONNECTED {self.target} ({self._error})"

    def write(self, command: str) -> bool:
        if not self.connected or self._closing:
            return False
        self._pending = command
        self._loop.call_soon_threadsafe(self._wake.set)
        return True

    def close(self) -> None:
        """Send the last command, then disconnect."""
        if self._closing:
            return
        self._closing = True
        self._loop.call_soon_threadsafe(self._stop)
        self._thread.join(timeout=3)

    def _stop(self) -> None:
        if self.connected:
            self._wake.set()
        else:
            self._task.cancel()

    def _run_loop(self) -> None:
        try:
            self._loop.run_until_complete(self._task)
        except asyncio.CancelledError:
            pass
        finally:
            # bleak keeps a task of its own running.
            leftovers = asyncio.all_tasks(self._loop)
            for task in leftovers:
                task.cancel()
            if leftovers:
                self._loop.run_until_complete(asyncio.gather(*leftovers, return_exceptions=True))
            self._loop.close()

    async def _run(self) -> None:
        while True:
            try:
                await self._session()
            except Exception as exc:  # Bluetooth off, connection lost...
                self._error = str(exc) or type(exc).__name__
            if self._closing:
                return
            await asyncio.sleep(self.reconnect_seconds)

    def _is_target(self, device, advertisement=None) -> bool:
        names = (device.address, device.name, advertisement and advertisement.local_name)
        return self.target.lower() in [name.strip().lower() for name in names if name]

    async def _find(self):
        # A module the system is already connected to (e.g. from the Bluetooth
        # settings) no longer advertises, so a scan would never find it.
        adapter = await self._ble.BleakAdapter.get()
        for device in await adapter.get_connected_devices():
            if self._is_target(device):
                return device
        return await self._ble.BleakScanner.find_device_by_filter(
            self._is_target, timeout=self.scan_seconds)

    async def _session(self) -> None:
        """Find the module, connect, and send commands until the link ends."""
        device = await self._find()
        if device is None:
            raise ConnectionError("not found")
        async with self._ble.BleakClient(
                device, disconnected_callback=lambda _: self._wake.set()) as client:
            data = client.services.get_characteristic(DATA_UUID)
            if data is None:
                raise ConnectionError("no FFE1 characteristic, not an HC-08?")
            self._reset_replies()
            await client.start_notify(data, lambda _, received: self._receive(bytes(received)))
            # A command from before the link dropped must not move the car now.
            self._pending = None
            self._device = f"{device.name or self.target} ({device.address})"
            self.connected = True
            try:
                await self._send_commands(client, data)
            finally:
                self.connected = False

    async def _send_commands(self, client, data) -> None:
        while True:
            if not client.is_connected:
                raise ConnectionError("connection lost")
            command, self._pending = self._pending, None
            if command is not None:
                await client.write_gatt_char(data, command.encode("ascii"), response=False)
            elif self._closing:
                return
            else:
                await self._wake.wait()
                self._wake.clear()
