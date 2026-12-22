import time
import unittest

from car.car_controller import CarCommand
from car.car_link import CommandSender, DryRunLink, SerialLink
from scripts.fake_car import FakeCar, FakeCarServer


def wait_until(predicate, timeout=3.0, step=None):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if step:
            step()
        if predicate():
            return True
        time.sleep(0.01)
    return False


class CommandSenderTests(unittest.TestCase):
    def test_changes_are_sent_at_once_and_repeats_are_throttled(self):
        link = DryRunLink(printer=lambda _: None)
        sender = CommandSender(link, interval_seconds=.05)
        t = 0.0
        for _ in range(30):  # 1 s at 30 fps
            sender.send("F", t)
            t += 1 / 30
        self.assertGreaterEqual(link.sent.count("F"), 15)  # ~20 Hz keep-alive
        self.assertLessEqual(link.sent.count("F"), 21)
        sender.send("S", t)
        self.assertEqual(link.sent[-1], "S")

    def test_failed_write_is_retried_next_frame(self):
        class Flaky:
            def __init__(self):
                self.ok, self.sent = False, []

            def write(self, c):
                if self.ok:
                    self.sent.append(c)
                return self.ok

        link = Flaky()
        sender = CommandSender(link, .05)
        self.assertFalse(sender.send("F", 0))
        link.ok = True
        self.assertTrue(sender.send("F", .001))
        self.assertEqual(link.sent, ["F"])


class BluetoothDataTests(unittest.TestCase):
    def test_letter_and_word_data(self):
        self.assertEqual([c.bluetooth_data() for c in CarCommand], ["F", "B", "L", "R", "S"])
        self.assertEqual([c.bluetooth_data("word") for c in CarCommand],
                         ["Forward\n", "Backward\n", "Left\n", "Right\n", "Stop\n"])
        # The cases in firmware/TEST_RC/TEST_RC.ino.
        self.assertEqual({c.name: c.bluetooth_data("abcd") for c in CarCommand},
                         {"FORWARD": "A", "BACKWARD": "C", "LEFT": "D", "RIGHT": "B", "STOP": "S"})
        with self.assertRaises(ValueError):
            CarCommand.STOP.bluetooth_data("json")

    def test_words_have_one_capital_so_letter_firmware_reads_them(self):
        for command in CarCommand:
            capitals = [c for c in command.bluetooth_data("word") if c.isupper()]
            self.assertEqual(capitals, [command.value])


class SerialLinkTests(unittest.TestCase):
    def test_loopback_bytes(self):
        link = SerialLink("loop://")
        try:
            self.assertTrue(wait_until(lambda: link.connected))
            handle = link._serial
            # Keep what was written: write() drains incoming bytes otherwise.
            written = []
            original = handle.write
            handle.write = lambda data: (written.append(data), original(data))[1]
            for c in "FBLRS":
                self.assertTrue(link.write(c))
            self.assertEqual(b"".join(written), b"FBLRS")
        finally:
            link.close()

    def test_missing_port_reports_disconnected_and_does_not_block(self):
        link = SerialLink("socket://127.0.0.1:1", reconnect_seconds=.05)
        try:
            self.assertFalse(link.write("F"))
            self.assertTrue(wait_until(lambda: "DISCONNECTED" in link.status and "connecting" not in link.status))
        finally:
            link.close()


class FakeCarEndToEndTests(unittest.TestCase):
    """CommandSender -> SerialLink(socket://) -> FakeCarServer, like the real app."""

    def setUp(self):
        self.car = FakeCar(watchdog_seconds=.3, log=lambda _: None)
        self.server = FakeCarServer(self.car, port=0)
        port = self.server.address[1]
        self.link = SerialLink(f"socket://127.0.0.1:{port}", reconnect_seconds=.05)
        self.sender = CommandSender(self.link, .05)

    def tearDown(self):
        self.link.close()
        self.server.close()

    def poll(self):
        self.server.poll(time.monotonic())

    def test_commands_reach_the_car_and_watchdog_stops_it(self):
        self.assertTrue(wait_until(lambda: self.link.connected and self.server.connected, step=self.poll))
        for command in "FLRB":
            self.sender.send(command)
            self.assertTrue(wait_until(lambda: self.car.command == command, step=self.poll), command)
        # Keep-alive keeps the car moving.
        end = time.monotonic() + .5
        while time.monotonic() < end:
            self.sender.send("B")
            self.poll()
            time.sleep(.01)
        self.assertEqual(self.car.command, "B")
        self.assertEqual(self.car.watchdog_trips, 0)
        # Silence (app frozen / link dropped): the firmware stops the motors.
        self.assertTrue(wait_until(lambda: self.car.command == "S", timeout=1, step=self.poll))
        self.assertEqual(self.car.watchdog_trips, 1)

    def test_both_formats_are_understood_and_the_car_replies(self):
        self.assertTrue(wait_until(lambda: self.link.connected and self.server.connected, step=self.poll))
        for command_format in ("letter", "word"):
            for name in ("FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP"):
                command = CarCommand[name]

                def step():
                    self.sender.send(command.bluetooth_data(command_format))
                    self.poll()

                with self.subTest(format=command_format, command=name):
                    self.assertTrue(wait_until(lambda: self.link.reply == command.label, step=step))
                    self.assertEqual(self.car.command, command.value)
        self.assertEqual(self.car.ignored, 0)

    def test_fake_car_ignores_unknown_bytes(self):
        car = FakeCar(log=lambda _: None)
        car.feed(b"F\r\nX9S", 0.0)
        self.assertEqual(car.command, "S")
        self.assertEqual(car.received, 2)
        self.assertEqual(car.ignored, 2)

    def test_without_watchdog_car_keeps_last_command(self):
        car = FakeCar(watchdog_seconds=None, log=lambda _: None)
        car.feed(b"F", 0.0)
        car.step(0.0)
        car.step(5.0)
        self.assertEqual(car.command, "F")


if __name__ == "__main__":
    unittest.main()
