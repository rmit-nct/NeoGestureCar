import json
import unittest
from math import cos, radians, sin
from pathlib import Path

from backend.car_controller import CAR_GESTURES, CarCommand, CarController, CarSettings
from backend.gesture_classifier import Gesture, GestureClassifier
from tests.test_gesture_classifier import (
    copy_hand, fist_hand, pinch_hand, point_hand, two_finger_hand,
)

F, B, L, R, S = (CarCommand.FORWARD, CarCommand.BACKWARD, CarCommand.LEFT,
                 CarCommand.RIGHT, CarCommand.STOP)


class CarControllerTests(unittest.TestCase):
    def setUp(self):
        self.car = CarController()
        self.t = 0.0

    def hold(self, gesture, seconds=.5, fps=30):
        commands = []
        for _ in range(max(1, round(seconds * fps))):
            commands.append(self.car.update(gesture, self.t))
            self.t += 1 / fps
        return commands

    def arm(self):
        self.hold(Gesture.FIST, 1.1)
        self.assertTrue(self.car.armed)
        self.hold(Gesture.OPEN_PALM, .2)

    def test_disarmed_car_never_moves(self):
        for gesture in (Gesture.THUMBS_UP, Gesture.THUMBS_DOWN, Gesture.THUMBS_LEFT, Gesture.THUMBS_RIGHT):
            self.assertEqual(set(self.hold(gesture)), {S})
        self.assertFalse(self.car.armed)

    def test_gesture_to_command_mapping_when_armed(self):
        self.arm()
        for gesture, expected in ((Gesture.THUMBS_UP, F), (Gesture.THUMBS_DOWN, B),
                                  (Gesture.THUMBS_LEFT, L), (Gesture.THUMBS_RIGHT, R)):
            with self.subTest(gesture=gesture):
                self.assertEqual(self.hold(gesture)[-1], expected)
                self.assertEqual(self.hold(Gesture.OPEN_PALM, .1)[-1], S)

    def test_open_palm_and_other_poses_stop_immediately(self):
        self.arm()
        self.hold(Gesture.THUMBS_UP)
        for gesture in (Gesture.OPEN_PALM, Gesture.TWO_FINGER, Gesture.SCROLL_UP,
                        Gesture.POINT, Gesture.PINCH):
            with self.subTest(gesture=gesture):
                self.hold(Gesture.THUMBS_UP)
                self.assertEqual(self.car.update(gesture, self.t), S)
                self.t += 1 / 30

    def test_movement_needs_confirmation_but_stop_does_not(self):
        self.arm()
        self.assertEqual(self.hold(Gesture.THUMBS_UP, 1 / 30)[-1], S)  # one frame is not enough
        self.assertEqual(self.hold(Gesture.THUMBS_UP, .2)[-1], F)
        self.assertEqual(self.car.update(None, self.t), S)

    def test_hand_lost_stops_then_disarms(self):
        self.arm()
        self.hold(Gesture.THUMBS_UP)
        self.assertEqual(self.hold(None, .1)[-1], S)
        self.assertTrue(self.car.armed)
        self.hold(None, 3.1)
        self.assertFalse(self.car.armed)

    def test_fist_toggles_once_per_hold(self):
        self.hold(Gesture.FIST, 3.5)  # holding much longer must not toggle again
        self.assertTrue(self.car.armed)
        self.hold(Gesture.OPEN_PALM, .2)
        self.hold(Gesture.FIST, 1.1)
        self.assertFalse(self.car.armed)

    def test_short_fist_does_not_toggle(self):
        self.hold(Gesture.FIST, .5)
        self.hold(Gesture.OPEN_PALM, .2)
        self.hold(Gesture.FIST, .5)
        self.assertFalse(self.car.armed)

    def test_fist_flicker_does_not_restart_or_retrigger(self):
        for _ in range(4):  # 0.3 s fist + one unknown frame, repeated
            self.hold(Gesture.FIST, .3)
            self.hold(Gesture.NONE, 1 / 30)
        self.assertTrue(self.car.armed)
        self.hold(Gesture.FIST, 2)
        self.assertTrue(self.car.armed)

    def test_short_unknown_keeps_moving_long_unknown_stops(self):
        self.arm()
        self.hold(Gesture.THUMBS_UP)
        self.assertEqual(self.hold(Gesture.NONE, .1)[-1], F)
        self.assertEqual(self.hold(Gesture.NONE, .2)[-1], S)

    def test_direction_change_stops_before_turning(self):
        self.arm()
        self.hold(Gesture.THUMBS_UP)
        self.assertEqual(self.car.update(Gesture.THUMBS_RIGHT, self.t), S)
        self.t += 1 / 30
        self.assertEqual(self.hold(Gesture.THUMBS_RIGHT, .2)[-1], R)

    def test_disarm_while_moving_stops(self):
        self.arm()
        self.hold(Gesture.THUMBS_UP)
        self.assertEqual(self.car.update(Gesture.FIST, self.t), S)
        self.t += 1 / 30
        self.hold(Gesture.FIST, 1.1)
        self.assertFalse(self.car.armed)
        self.hold(Gesture.OPEN_PALM, .2)
        self.assertEqual(set(self.hold(Gesture.THUMBS_UP)), {S})

    def test_invalid_settings(self):
        with self.assertRaises(ValueError):
            CarSettings(arm_hold_seconds=0)
        with self.assertRaises(ValueError):
            CarSettings(command_confirm_seconds=-1)


REAL = json.loads((Path(__file__).parent / "fixtures/real_hands.json").read_text())


def real_hand(name, turn=0, mirror=False):
    """A real hand, optionally mirrored, then turned clockwise on screen."""
    c, s = cos(radians(turn)), sin(radians(turn))
    hand = []
    for i, x, y, z in REAL[name]:
        x, y = (320 - x if mirror else x - 320), y - 320
        hand.append([i, 320 + x * c - y * s, 320 + x * s + y * c, z])
    return hand


def thumb(direction, name="thumb_up_far", mirror=False):
    turn = {"up": 0, "right": 90, "down": 180, "left": 270}[direction]
    return real_hand(name, turn + (180 if name == "thumb_down" else 0), mirror)


class CarPipelineTests(unittest.TestCase):
    """Hands through the real classifier, as in the camera loop."""

    def drive(self, hand, seconds, fps=30):
        commands = []
        for _ in range(round(seconds * fps)):
            gesture = self.classifier.classify(hand, self.t, 640).gesture if hand is not None else None
            commands.append(self.car.update(gesture, self.t))
            self.t += 1 / fps
        return commands

    def setUp(self):
        self.classifier = GestureClassifier(enabled_gestures=CAR_GESTURES, min_stable_frames=2)  # as in main.py
        self.car = CarController()
        self.t = 0.0

    def arm(self):
        self.drive(real_hand("fist"), 1.4)
        self.assertTrue(self.car.armed)

    def test_full_drive_sequence(self):
        for fps in (15, 30, 60):
            with self.subTest(fps=fps):
                self.setUp()
                self.assertEqual(set(self.drive(thumb("up"), 2, fps)), {S})  # disarmed
                self.assertFalse(self.car.armed)
                self.drive(real_hand("fist"), 1.4, fps)
                self.assertTrue(self.car.armed)
                # Straight from the arming fist, and directly between directions.
                for direction, expected in (("up", F), ("left", L), ("down", B), ("right", R), ("up", F)):
                    self.assertEqual(self.drive(thumb(direction), .6, fps)[-1], expected)
                self.assertEqual(self.drive(copy_hand(), .3, fps)[-1], S)
                self.assertEqual(self.drive(thumb("down"), .6, fps)[-1], B)
                self.assertEqual(self.drive(None, .1, fps)[-1], S)

    def test_every_direction_with_real_hands(self):
        for name in ("thumb_up_close", "thumb_up_far", "thumb_down"):
            for mirror in (False, True):
                for direction, expected in (("up", F), ("down", B), ("left", L), ("right", R)):
                    with self.subTest(hand=name, mirror=mirror, direction=direction):
                        self.setUp()
                        self.arm()
                        commands = self.drive(thumb(direction, name, mirror), 1.5)
                        self.assertEqual(commands[-1], expected)
                        self.assertLessEqual(set(commands), {S, expected})
                        self.assertTrue(self.car.armed)

    def test_diagonal_thumb_does_not_move_the_car(self):
        self.arm()
        # The thumb in this photo leans ~18 degrees right of vertical.
        self.assertEqual(set(self.drive(real_hand("thumb_up_far", 27), 1)), {S})

    def test_direction_in_use_is_kept_slightly_past_the_lane_edge(self):
        upright = -18  # cancels the lean of the thumb in this photo
        self.arm()
        self.assertEqual(set(self.drive(real_hand("thumb_up_far", upright + 46), .6)), {S})
        self.assertEqual(self.drive(real_hand("thumb_up_far", upright), .6)[-1], F)
        self.assertEqual(set(self.drive(real_hand("thumb_up_far", upright + 46), .6)), {F})
        self.assertEqual(self.drive(real_hand("thumb_up_far", upright + 65), .6)[-1], R)

    def test_single_misread_frames_do_not_interrupt_driving(self):
        self.arm()
        self.drive(thumb("up"), .6)
        for _ in range(10):
            self.assertEqual(set(self.drive(point_hand(), 1 / 30) + self.drive(thumb("up"), .1)), {F})

    def test_one_misread_direction_frame_never_moves_the_car(self):
        self.arm()
        for _ in range(10):
            commands = self.drive(copy_hand(), .1) + self.drive(thumb("left"), 1 / 30)
            self.assertEqual(set(commands), {S})

    def test_fist_at_any_angle_arms_and_never_moves(self):
        for mirror in (False, True):
            for turn in range(0, 360, 15):
                with self.subTest(mirror=mirror, turn=turn):
                    self.setUp()
                    self.assertEqual(set(self.drive(real_hand("fist", turn, mirror), 2)), {S})
                    self.assertTrue(self.car.armed)

    def test_tucking_the_thumb_stops_and_a_short_fist_keeps_armed(self):
        self.arm()
        self.assertEqual(self.drive(thumb("up"), .6)[-1], F)
        self.assertEqual(self.drive(real_hand("fist"), .5)[-1], S)
        self.assertTrue(self.car.armed)
        self.assertEqual(self.drive(thumb("up"), .6)[-1], F)
        self.drive(real_hand("fist"), 1.4)
        self.assertFalse(self.car.armed)

    def test_disabled_gestures_cannot_arm_move_or_keep_driving(self):
        for hand in (point_hand(), pinch_hand(), real_hand("victory"), real_hand("pointing"),
                     *(two_finger_hand(d) for d in ((0, -1), (0, 1), (-1, 0), (1, 0)))):
            self.setUp()
            seen = {self.classifier.classify(hand, i / 30, 640).gesture for i in range(45)}
            self.assertEqual(seen, {Gesture.NONE})
            self.setUp()
            self.drive(hand, 2)
            self.assertFalse(self.car.armed)
            self.arm()
            self.assertEqual(set(self.drive(hand, 1)), {S})
            self.assertEqual(self.drive(thumb("up"), .6)[-1], F)
            # Stops within the unknown-pose grace period.
            self.assertEqual(set(self.drive(hand, .5)[6:]), {S})
            self.assertTrue(self.car.armed)


if __name__ == "__main__":
    unittest.main()
