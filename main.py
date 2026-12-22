"""NEO Car Gesture: drive the club car with hand gestures.

Camera -> HandTracker -> GestureClassifier (car gestures only)
       -> CarController (gesture -> F/B/L/R/S or Forward/Backward/...) -> CommandSender -> serial link

Without hardware, start the fake car first:
    python scripts/fake_car.py
    python main.py --port socket://127.0.0.1:7777
Or print commands only:
    python main.py --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
from dotenv import load_dotenv

from car.ble_link import BleLink
from car.car_controller import (
    CAR_GESTURES, CarCommand, CarController, CarSettings, gesture_label,
)
from car.car_link import CommandSender, DryRunLink, SerialLink
from ui.car_overlay import draw_hand, render_car_panel
from vision.camera import LatestFrameCamera
from vision.gesture_classifier import GestureClassifier
from vision.hand_tracker import HandTracker

WINDOW_NAME = "NEO Car Gesture - press Q to quit"


def _ms(name: str, default: float) -> float:
    return float(os.getenv(name, str(default))) / 1000.0


def _open_camera(index: int):
    if sys.platform.startswith("win"):
        return cv2.VideoCapture(index, cv2.CAP_DSHOW)
    return cv2.VideoCapture(index)


def _window_scale(cli_value: float | None) -> float:
    """Initial window size as a multiple of the camera frame (clamped to 0.5-4)."""
    try:
        value = float(cli_value if cli_value is not None else os.getenv("CAR_WINDOW_SCALE", "1.5"))
    except ValueError:
        value = 1.5
    return min(max(value, 0.5), 4.0)


def read_gesture(hands, classifiers, now, image_width):
    """Return ``(gesture, name)`` of the driving hand.

    ``gesture`` is ``None`` when no hand may drive. ``classifiers`` holds one
    classifier per followed hand, so the gesture of the hand that takes over is
    already known. A new hand gets a new one: smoothing never mixes two hands.
    """
    followed = [hand for hand in (hands.driver, hands.runner_up) if hand is not None]
    for gone in classifiers.keys() - {hand.id for hand in followed}:
        del classifiers[gone]
    gesture, name = None, "waiting for the driver's hand" if hands.count else "no hand"
    for hand in followed:
        if hand.id not in classifiers:
            classifiers[hand.id] = GestureClassifier(enabled_gestures=CAR_GESTURES, min_stable_frames=2)
        try:
            found = classifiers[hand.id].classify(hand.landmarks, now, image_width).gesture
        except ValueError:
            found = None
        if hand is hands.driver:
            gesture, name = found, gesture_label(found) if found is not None else "invalid landmarks"
            if hands.count > 1:
                name += f" (nearest of {hands.count})"
    return gesture, name


def main() -> int:
    parser = argparse.ArgumentParser(description="Drive the NEO car with hand gestures")
    parser.add_argument("--port", help="Override CAR_PORT, e.g. ble://HC-08, /dev/ttyACM0, COM5, socket://127.0.0.1:7777")
    parser.add_argument("--dry-run", action="store_true", help="Print commands instead of sending them")
    parser.add_argument("--scale", type=float, help="Window size multiplier, overrides CAR_WINDOW_SCALE (default 1.5)")
    args = parser.parse_args()
    load_dotenv()

    port = (args.port or os.getenv("CAR_PORT", "")).strip()
    baudrate = int(os.getenv("CAR_BAUDRATE", "9600"))
    command_format = os.getenv("CAR_COMMAND_FORMAT", "letter").strip().lower()
    stop_data = CarCommand.STOP.bluetooth_data(command_format)  # also checks the setting
    settings = CarSettings(
        arm_hold_seconds=_ms("CAR_ARM_HOLD_MS", 1000),
        command_confirm_seconds=_ms("CAR_COMMAND_CONFIRM_MS", 60),
        unknown_grace_seconds=_ms("CAR_UNKNOWN_GRACE_MS", 150),
        disarm_after_lost_seconds=_ms("CAR_DISARM_AFTER_LOST_MS", 3000),
    )
    controller = CarController(settings)
    classifiers = {}

    if args.dry_run or not port:
        if not args.dry_run:
            print("CAR_PORT is not set: running in dry-run mode (commands are printed).")
        link = DryRunLink()
    elif port.lower().startswith("ble://"):
        link = BleLink(port[len("ble://"):])
    else:
        link = SerialLink(port, baudrate)
    sender = CommandSender(link, _ms("CAR_SEND_INTERVAL_MS", 50))

    capture = _open_camera(int(os.getenv("CAMERA_INDEX", "0")))
    if not capture.isOpened():
        print("Could not open the webcam. Close other camera apps or change CAMERA_INDEX in .env.")
        link.close()
        return 1
    tracker = HandTracker()
    capture = LatestFrameCamera(capture)
    print(f"NEO Car Gesture started. Link: {link.status}")
    print("Hold FIST to arm | FIST + THUMB up: forward, down: reverse, left/right: turn | "
          "OPEN PALM stop | Space: emergency stop | Q/Esc: quit")

    window_scale = _window_scale(args.scale)
    window_sized = False
    fps, previous = 0.0, None
    last_logged = None
    try:
        # Resizable window that keeps the aspect ratio: drag or maximize it to make it bigger.
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO | cv2.WINDOW_GUI_NORMAL)
        while True:
            ok, frame = capture.read()
            if not ok:
                print("The webcam opened but no frame could be read.")
                return 1
            frame = cv2.flip(frame, 1)
            now = time.monotonic()
            hands = tracker.process(frame, now)
            if previous is not None and now > previous:
                fps = .9 * fps + .1 / (now - previous) if fps else 1 / (now - previous)
            previous = now

            # Several hands: only the nearest one drives (green), others are grey.
            gesture, gesture_name = read_gesture(hands, classifiers, now, frame.shape[1])
            for landmarks in hands.others:
                draw_hand(frame, landmarks, (130, 130, 130))
            if hands.runner_up is not None:
                draw_hand(frame, hands.runner_up.landmarks, (130, 130, 130))
            if hands.driver is not None:
                draw_hand(frame, hands.driver.landmarks, (0, 255, 0))

            command = controller.update(gesture, now)
            sender.send(command.bluetooth_data(command_format), now)
            if command is not last_logged:
                print(f"{time.strftime('%H:%M:%S')}  {gesture_name:>17} -> {command.value} ({command.label})"
                      f"  [{'armed' if controller.armed else 'disarmed'}]")
                last_logged = command

            display = render_car_panel(
                frame, gesture_name=gesture_name, command=command, armed=controller.armed,
                status=controller.status, arm_progress=controller.arm_progress,
                link_status=link.status + (f"   |   Car: {link.reply}" if link.reply else ""),
                link_ok=link.connected, sent_count=sender.sent_count, fps=fps,
            )
            cv2.imshow(WINDOW_NAME, display)
            if not window_sized:
                cv2.resizeWindow(WINDOW_NAME, round(display.shape[1] * window_scale),
                                 round(display.shape[0] * window_scale))
                window_sized = True
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                controller.disarm("DISARMED: emergency stop (Space)")
                sender.send(stop_data, now)
                print("Emergency stop: disarmed.")
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        # Leave the car stopped, even if the firmware has no watchdog yet.
        for _ in range(3):
            link.write(stop_data)
            time.sleep(0.02)
        link.close()
        capture.release()
        cv2.destroyAllWindows()
    print(f"NEO Car Gesture stopped. Commands sent: {sender.sent_count}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
