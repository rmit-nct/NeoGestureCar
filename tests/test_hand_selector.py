import unittest

from backend.car_controller import CAR_GESTURES, CarCommand, CarController
from backend.gesture_classifier import GestureClassifier
from backend.hand_selector import HandSelector, palm_center, palm_size
from main import read_gesture
from tests.test_car_controller import real_hand, thumb
from tests.test_gesture_classifier import copy_hand, fist_hand

F, L, S = CarCommand.FORWARD, CarCommand.LEFT, CarCommand.STOP


NEAR, FAR = 100, 60  # palm size in pixels: nearer hands look bigger


def placed(hand, palm=NEAR, x=320, y=320):
    """Resize a hand to a palm size in pixels and move its palm to (x, y)."""
    cx, cy = palm_center(hand)
    k = palm / palm_size(hand)
    return [[i, x + (px - cx) * k, y + (py - cy) * k, z] for i, px, py, z in hand]


class HandSelectorTests(unittest.TestCase):
    def test_nearest_hand_wins_whatever_the_order(self):
        near, far = placed(thumb("up"), NEAR, 200), placed(real_hand("fist"), FAR, 480)
        self.assertEqual(HandSelector().select([near, far]), (0, False))
        self.assertEqual(HandSelector().select([far, near]), (1, False))

    def test_fist_and_open_hand_at_the_same_distance_have_the_same_size(self):
        self.assertAlmostEqual(palm_size(fist_hand()), palm_size(copy_hand()))

    def test_follows_its_hand_while_the_list_order_changes(self):
        selector = HandSelector()
        for frame in range(30):
            a = placed(thumb("up"), NEAR, 150 + 8 * frame, 300)
            b = placed(real_hand("fist"), 90, 500, 300)
            hands = [a, b] if frame % 2 else [b, a]
            self.assertEqual(selector.select(hands), (hands.index(a), False))

    def test_another_hand_takes_over_only_when_clearly_nearer(self):
        selector = HandSelector()
        a = placed(thumb("up"), NEAR, 180)
        selector.select([a, placed(real_hand("fist"), 70, 460)])
        for palm in (100, 110, 120):  # similar distance: keep the driver
            self.assertEqual(selector.select([a, placed(real_hand("fist"), palm, 460)]), (0, False))
        self.assertEqual(selector.select([a, placed(real_hand("fist"), 130, 460)]), (1, True))

    def test_when_the_driving_hand_leaves_the_other_one_drives(self):
        selector = HandSelector()
        a, b = placed(thumb("up"), NEAR, 180), placed(real_hand("fist"), 70, 460)
        selector.select([a, b])
        self.assertEqual(selector.select([b]), (0, True))
        self.assertEqual(selector.select([]), (None, False))
        self.assertEqual(selector.select([a]), (0, False))


class TwoHandDrivingTests(unittest.TestCase):
    """Nearest-hand selection + real classifier + controller, as in main.py."""

    def setUp(self):
        self.selector = HandSelector()
        self.classifier = GestureClassifier(enabled_gestures=CAR_GESTURES, min_stable_frames=2)
        self.car = CarController()
        self.t = 0.0

    def drive(self, hands, seconds=.6, swap=True, fps=30):
        commands = []
        for frame in range(round(seconds * fps)):
            listed = hands[::-1] if swap and frame % 2 else hands
            gesture, _, _ = read_gesture(listed, self.selector, self.classifier, self.t, 640)
            commands.append(self.car.update(gesture, self.t))
            self.t += 1 / fps
        return commands

    def driver(self, direction="up"):
        return placed(thumb(direction), NEAR, 220, 330)

    def test_far_hand_does_not_disturb_the_driver(self):
        self.drive([placed(real_hand("fist"), NEAR, 220, 330), placed(copy_hand(), FAR, 500, 200)], 1.4)
        self.assertTrue(self.car.armed)
        for far in (placed(thumb("left"), FAR, 500, 200), placed(real_hand("fist"), FAR, 500, 200),
                    placed(copy_hand(), FAR, 500, 200), placed(thumb("down"), FAR, 500, 200)):
            commands = self.drive([self.driver(), far], 2)
            self.assertEqual(commands[-1], F)
            # Once moving, the other hand never interrupts it.
            self.assertEqual(set(commands[commands.index(F):]), {F})
            self.assertTrue(self.car.armed)

    def test_far_fist_cannot_arm_or_disarm(self):
        far_fist = placed(real_hand("fist"), FAR, 500, 200)
        self.drive([placed(copy_hand(), NEAR, 220, 330), far_fist], 2)
        self.assertFalse(self.car.armed)

    def test_driver_turns_while_another_hand_is_in_view(self):
        far = placed(copy_hand(), FAR, 500, 200)
        self.drive([placed(real_hand("fist"), NEAR, 220, 330), far], 1.4)
        for direction, expected in (("up", F), ("left", L), ("up", F)):
            self.assertEqual(self.drive([self.driver(direction), far])[-1], expected)

    def test_a_nearer_open_palm_takes_over_and_stops_the_car(self):
        self.drive([placed(real_hand("fist"), NEAR, 220, 330)], 1.4)
        self.assertEqual(self.drive([self.driver()])[-1], F)
        commands = self.drive([self.driver(), placed(copy_hand(), 140, 500, 250)], .3)
        self.assertEqual(commands[-1], S)


if __name__ == "__main__":
    unittest.main()
