import asyncio
import time
import unittest
from types import SimpleNamespace

from car.ble_link import DATA_UUID, BleLink
from car.car_link import CommandSender
from scripts.fake_car import FakeCar
from tests.test_car_link import wait_until

ADDRESS = "AA:BB:CC:DD:EE:FF"


class FakeBle:
    """Stands in for the ``bleak`` module: one HC-08 wired to a fake car."""

    def __init__(self, name="HC-08"):
        self.device = SimpleNamespace(name=name, address=ADDRESS)
        self.in_range = True
        self.system_connected = False
        self.write_seconds = 0.0
        self.written = []
        self.client = None
        self.car = FakeCar(log=lambda _: None)
        ble = self

        class BleakAdapter:
            @classmethod
            async def get(cls):
                return cls()

            async def get_connected_devices(self):
                return [ble.device] if ble.system_connected else []

        class BleakScanner:
            @staticmethod
            async def find_device_by_filter(matches, timeout):
                advertisement = SimpleNamespace(local_name=ble.device.name)
                # A connected module does not advertise.
                if ble.in_range and not ble.system_connected and matches(ble.device, advertisement):
                    return ble.device
                await asyncio.sleep(timeout)
                return None

        class BleakClient:
            def __init__(self, device, disconnected_callback):
                self.is_connected = False
                self.on_disconnect = disconnected_callback
                self.services = SimpleNamespace(
                    get_characteristic=lambda uuid: uuid if uuid == DATA_UUID else None)

            async def __aenter__(self):
                self.is_connected, self.loop, ble.client = True, asyncio.get_running_loop(), self
                return self

            async def __aexit__(self, *_):
                self.is_connected = False

            async def start_notify(self, characteristic, callback):
                self.notify = callback

            async def write_gatt_char(self, characteristic, data, response):
                await asyncio.sleep(ble.write_seconds)
                ble.written.append(bytes(data))
                before = ble.car.command
                ble.car.feed(data, time.monotonic())
                if ble.car.command != before:  # like the Arduino, in two packets
                    self.notify(characteristic, bytearray(b"Car "))
                    self.notify(characteristic, bytearray(ble.car.command.encode() + b"\r\n"))

        self.BleakAdapter, self.BleakScanner, self.BleakClient = BleakAdapter, BleakScanner, BleakClient

    def drop(self):
        def lost():
            self.client.is_connected = False
            self.client.on_disconnect(self.client)
        self.client.loop.call_soon_threadsafe(lost)


class BleLinkTests(unittest.TestCase):
    def open(self, target="HC-08", ble=None, connected=True):
        self.ble = ble or FakeBle()
        link = BleLink(target, reconnect_seconds=.02, scan_seconds=.05, ble=self.ble)
        self.addCleanup(link.close)
        if connected:
            self.assertTrue(wait_until(lambda: link.connected))
        return link

    def test_commands_reach_the_car_and_its_reply_comes_back(self):
        link = self.open()
        sender = CommandSender(link, .05)
        for command in "FLRBS":
            self.assertTrue(sender.send(command))
            self.assertTrue(wait_until(lambda: link.reply == f"Car {command}"), command)
            self.assertEqual(self.ble.car.command, command)

    def test_found_by_name_or_address_in_any_case(self):
        for target in ("hc-08", ADDRESS.lower()):
            self.assertIn(ADDRESS, self.open(target).status)

    def test_uses_a_module_the_system_is_already_connected_to(self):
        ble = FakeBle()
        ble.system_connected = True
        link = self.open(ble=ble)
        link.write("F")
        self.assertTrue(wait_until(lambda: ble.car.command == "F"))

    def test_never_connects_to_another_device(self):
        for system_connected in (False, True):
            ble = FakeBle(name="HC-08 of another car")
            ble.system_connected = system_connected
            link = self.open(ble=ble, connected=False)
            self.assertTrue(wait_until(lambda: "not found" in link.status))
            self.assertFalse(link.write("F"))
            self.assertIsNone(ble.client)

    def test_slow_radio_sends_the_newest_command_not_a_backlog(self):
        link = self.open()
        self.ble.write_seconds = .1
        link.write("F")
        time.sleep(.03)  # F is on its way
        for command in "LRBLRBS":
            link.write(command)
        self.assertTrue(wait_until(lambda: len(self.ble.written) == 2))
        self.assertEqual(self.ble.written, [b"F", b"S"])

    def test_reconnects_without_repeating_the_old_command(self):
        link = self.open()
        link.write("F")
        self.assertTrue(wait_until(lambda: self.ble.written == [b"F"]))
        self.ble.in_range = False
        self.ble.drop()
        self.assertTrue(wait_until(lambda: not link.connected))
        self.assertFalse(link.write("F"))
        self.ble.in_range = True
        self.assertTrue(wait_until(lambda: link.connected))
        time.sleep(.05)
        self.assertEqual(self.ble.written, [b"F"])
        link.write("S")
        self.assertTrue(wait_until(lambda: self.ble.written == [b"F", b"S"]))

    def test_closing_sends_the_final_stop(self):
        link = self.open()
        self.ble.write_seconds = .05
        link.write("F")
        link.write("S")
        link.close()
        self.assertEqual(self.ble.written[-1], b"S")
        self.assertFalse(self.ble.client.is_connected)
        self.assertFalse(link.write("F"))

    def test_closing_while_searching_does_not_wait_for_the_search(self):
        ble = FakeBle()
        ble.in_range = False
        link = BleLink("HC-08", scan_seconds=30, ble=ble)
        time.sleep(.05)
        start = time.monotonic()
        link.close()
        self.assertLess(time.monotonic() - start, 1)
        self.assertFalse(link._thread.is_alive())


if __name__ == "__main__":
    unittest.main()
