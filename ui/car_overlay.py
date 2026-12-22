"""Car status panel: link, armed state, current command and gesture."""

import cv2
import numpy as np

from car.car_controller import CarCommand

HELP = ("FIST hold: arm/disarm | THUMB up: forward, down: reverse, "
        "left/right: turn | PALM: stop")


_HAND_LINES = (
    (0, 1), (1, 2), (2, 3), (3, 4),  # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # index
    (5, 9), (9, 10), (10, 11), (11, 12),  # middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # little finger
    (0, 17),  # wrist
)


def draw_hand(frame, hand, color):
    """Draw the landmarks a hand has: all 21, or only those of its palm."""
    points = {i: (int(x), int(y)) for i, x, y, _ in hand}
    for point in points.values():
        cv2.circle(frame, point, 5, color, -1)
    for a, b in _HAND_LINES:
        if a in points and b in points:
            cv2.line(frame, points[a], points[b], color, 2)


def _text(img, value, x, y, scale=.5, color=(230, 235, 240), thickness=1, max_width=None):
    # Shrink long lines to fit small webcam frames instead of clipping them.
    while (max_width and scale > .3 and
           cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] > max_width):
        scale -= .02
    cv2.putText(img, value, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def render_car_panel(frame, *, gesture_name: str, command: CarCommand, armed: bool,
                     status: str, arm_progress: float, link_status: str, link_ok: bool,
                     sent_count: int, fps: float):
    height, width = frame.shape[:2]
    header = 132
    canvas = np.zeros((height + header, width, 3), np.uint8)
    canvas[:header] = (32, 32, 32)
    canvas[header:] = frame
    room = width - 20

    # Row 1: armed badge, fist-hold progress, current command.
    cv2.rectangle(canvas, (10, 10), (130, 44), (40, 160, 40) if armed else (60, 60, 190), -1)
    _text(canvas, "ARMED" if armed else "DISARMED", 18, 34, .55, (255, 255, 255), 2)
    if arm_progress > 0:
        cv2.rectangle(canvas, (10, 47), (130, 51), (80, 80, 80), -1)
        cv2.rectangle(canvas, (10, 47), (10 + int(120 * arm_progress), 51), (0, 200, 255), -1)
    moving = command is not CarCommand.STOP
    _text(canvas, f"{command.value}  {command.label.upper()}", 145, 39, .95,
          (120, 230, 120) if moving else (230, 230, 230), 2, max_width=width - 155)

    # Rows 2-5: link, gesture/status, counters, help.
    _text(canvas, f"Link: {link_status}", 10, 70, .48,
          (120, 220, 120) if link_ok else (80, 140, 255), max_width=room)
    _text(canvas, f"Gesture: {gesture_name}   |   {status}", 10, 92, .5, max_width=room)
    _text(canvas, f"Sent {sent_count}   FPS {fps:.0f}   Space: emergency stop   Q/Esc: quit",
          10, 110, .42, (170, 170, 170), max_width=room)
    _text(canvas, HELP, 10, 126, .4, (150, 150, 150), max_width=room)

    # Green border while the car is allowed to move.
    if armed:
        cv2.rectangle(canvas, (0, header), (width - 1, height + header - 1), (40, 160, 40), 3)
    return canvas
