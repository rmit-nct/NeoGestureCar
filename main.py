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

from backend.camera import LatestFrameCamera
from backend.car_controller import (
    CAR_GESTURES, CarCommand, CarController, CarSettings, gesture_label,
)
from backend.car_link import CommandSender, DryRunLink, SerialLink
from backend.gesture_classifier import GestureClassifier
from backend.hand_selector import HandSelector
from backend.hand_tracker import HandTracker
from ui.car_overlay import render_car_panel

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


def read_gesture(hands, selector, classifier, now, image_width):
    """Gesture of the nearest hand. Return ``(gesture, name, chosen index)``.

    ``gesture`` is ``None`` when no hand is in view.
    """
    chosen, new_hand = selector.select(hands)
    if chosen is None:
        classifier.reset()
        return None, "no hand", None
    if new_hand:
        classifier.reset()  # its smoothing still holds the previous hand
    try:
        result = classifier.classify(hands[chosen], now, image_width)
        gesture, name = result.gesture, gesture_label(result.gesture)
    except ValueError:
        classifier.reset()
        gesture, name = None, "invalid landmarks"
    if len(hands) > 1:
        name += f" (nearest of {len(hands)})"
    return gesture, name, chosen


def main() -> int:
    parser = argparse.ArgumentParser(description="Drive the NEO car with hand gestures")
    parser.add_argument("--port", help="Override CAR_PORT, e.g. /dev/rfcomm0, COM5, socket://127.0.0.1:7777")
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
    selector = HandSelector()
    classifier = GestureClassifier(enabled_gestures=CAR_GESTURES, min_stable_frames=2)

    if args.dry_run or not port:
        if not args.dry_run:
            print("CAR_PORT is not set: running in dry-run mode (commands are printed).")
        link = DryRunLink()
    else:
        link = SerialLink(port, baudrate)
    sender = CommandSender(link, _ms("CAR_SEND_INTERVAL_MS", 50))

    capture = _open_camera(int(os.getenv("CAMERA_INDEX", "0")))
    if not capture.isOpened():
        print("Could not open the webcam. Close other camera apps or change CAMERA_INDEX in .env.")
        link.close()
        return 1
    tracker = HandTracker(
        max_hands=2,
        detection_con=float(os.getenv("MIN_HAND_DETECTION_CONFIDENCE", "0.60")),
        track_con=float(os.getenv("MIN_TRACKING_CONFIDENCE", "0.60")),
        delegate=os.getenv("HAND_DELEGATE", "auto").strip().lower(),
    )
    if tracker.detector is None:
        print("Could not initialize MediaPipe HandLandmarker.")
        capture.release()
        link.close()
        return 1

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
            tracker.process_frame(frame)
            hands = tracker.get_landmarks(frame, draw=False)
            now = time.monotonic()
            if previous is not None and now > previous:
                fps = .9 * fps + .1 / (now - previous) if fps else 1 / (now - previous)
            previous = now

            # Several hands: only the nearest one drives (green), others are grey.
            gesture, gesture_name, chosen = read_gesture(hands, selector, classifier, now, frame.shape[1])
            for i, hand in enumerate(hands):
                tracker._draw_landmarks(frame, hand, (0, 255, 0) if i == chosen else (130, 130, 130))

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
                engine=tracker.delegate,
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
        tracker.detector.close()
    print(f"NEO Car Gesture stopped. Commands sent: {sender.sent_count}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
