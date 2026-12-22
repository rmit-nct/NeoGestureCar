import unittest
from math import hypot

from car.car_controller import CarCommand, CarController
from vision.gesture_classifier import Gesture
from vision.hand_selector import HandSelector, palm_center, palm_size
from vision.hand_tracker import HandTracker, Palm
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
    def setUp(self):
        self.selector = HandSelector()
        self.t = 0.0

    def step(self, hands, seconds=1 / 30):
        """One frame, as the tracker does it."""
        self.t += seconds
        chosen = self.selector.select(hands, self.t)
        if chosen is not None:
            self.selector.follow(hands[chosen], self.t)
        return chosen

    def test_nearest_hand_wins_whatever_the_order(self):
        near, far = placed(thumb("up"), NEAR, 200), placed(real_hand("fist"), FAR, 480)
        self.assertEqual(HandSelector().select([near, far], 0), 0)
        self.assertEqual(HandSelector().select([far, near], 0), 1)

    def test_fist_and_open_hand_at_the_same_distance_have_the_same_size(self):
        self.assertAlmostEqual(palm_size(fist_hand()), palm_size(copy_hand()))

    def test_follows_its_hand_while_the_list_order_changes(self):
        for frame in range(30):
            a = placed(thumb("up"), NEAR, 150 + 8 * frame, 300)
            b = placed(real_hand("fist"), 90, 500, 300)
            hands = [a, b] if frame % 2 else [b, a]
            self.assertEqual(self.step(hands), hands.index(a))

    def test_another_hand_takes_over_only_when_clearly_nearer(self):
        a = placed(thumb("up"), NEAR, 180)
        self.step([a, placed(real_hand("fist"), 70, 460)])
        for palm in (100, 105, 110):  # similar distance: keep the driver
            self.assertEqual(self.step([a, placed(real_hand("fist"), palm, 460)]), 0)
        self.assertEqual(self.step([a, placed(real_hand("fist"), 115, 460)]), 1)
        self.assertEqual(self.step([a, placed(real_hand("fist"), 95, 460)]), 1)  # no turning back yet

    def test_when_the_driver_leaves_the_nearest_of_the_rest_drives_after_a_wait(self):
        beside = placed(thumb("left"), 60, 420)  # right next to the driver, but farthest
        nearer = placed(thumb("down"), 70, 100)
        self.step([placed(thumb("up"), NEAR, 320), beside, nearer])
        self.assertEqual(self.step([beside, nearer]), None)
        self.assertEqual(self.step([beside, nearer], .4), None)
        self.assertEqual(self.step([beside, nearer], .1), 1)

    def test_a_driver_missed_for_a_few_frames_keeps_control(self):
        a, b = placed(thumb("up"), NEAR, 180), placed(real_hand("fist"), 70, 460)
        self.step([a, b])
        for hands in ([b], [], [b]):
            self.assertEqual(self.step(hands), None)
        self.assertEqual(self.step([b, a]), 1)

    def test_a_hand_as_near_as_the_lost_driver_need_not_wait(self):
        self.step([placed(thumb("up"), NEAR, 100)])
        self.assertEqual(self.step([placed(thumb("up"), 95, 500)]), 0)


class FakeModels:
    """The frame is the list of hands in view; ``not_hands`` fool the palm search."""

    not_hands = ()

    def __init__(self):
        self.landmark_runs = 0

    def find_palms(self, frame, region=None):
        # Like the real network, report palms smaller than their landmarks do.
        return [Palm(placed([hand[i] for i in (0, 5, 9, 13, 17, 1, 2)], .8 * palm_size(hand), *palm_center(hand)),
                     (0, 0, 0, 0))
                for hand in (*frame, *self.not_hands)]

    def _full(self, hands, near, reach):
        self.landmark_runs += 1
        x, y = palm_center(near)
        for hand in hands:
            hx, hy = palm_center(hand)
            if hypot(hx - x, hy - y) <= reach:
                return hand
        return None

    def read_palm(self, frame, palm):
        return self._full(frame, palm.hand, 1)

    def read_again(self, frame, hand):
        return self._full(frame, hand, palm_size(hand) / 2)


class Frame(list):
    shape = (480, 640, 3)


class SeveralHandsDrivingTests(unittest.TestCase):
    """Real tracker logic, classifier and controller, as in main.py."""

    def setUp(self):
        self.models = FakeModels()
        self.tracker = HandTracker(models=self.models)
        self.classifiers = {}
        self.car = CarController()
        self.t = 0.0

    def drive(self, hands, seconds=.6, fps=30):
        commands = []
        for frame in range(round(seconds * fps)):
            listed = Frame(hands[::-1] if frame % 2 else hands)
            tracked = self.tracker.process(listed, self.t)
            self.gesture, _ = read_gesture(tracked, self.classifiers, self.t, 640)
            commands.append(self.car.update(self.gesture, self.t))
            self.t += 1 / fps
        return commands

    def arm(self, others=()):
        self.drive([placed(real_hand("fist"), NEAR, 220, 330), *others], 1.4)
        self.assertTrue(self.car.armed)

    def driver(self, direction="up"):
        return placed(thumb(direction), NEAR, 220, 330)

    def test_far_hand_does_not_disturb_the_driver(self):
        self.arm([placed(copy_hand(), FAR, 500, 200)])
        for far in (placed(thumb("left"), FAR, 500, 200), placed(real_hand("fist"), FAR, 500, 200),
                    placed(copy_hand(), FAR, 500, 200), placed(thumb("down"), FAR, 500, 200)):
            commands = self.drive([self.driver(), far], 2)
            self.assertEqual(commands[-1], F)
            # Once moving, the other hand never interrupts it.
            self.assertEqual(set(commands[commands.index(F):]), {F})
            self.assertTrue(self.car.armed)

    def test_more_than_two_hands_cost_no_extra_time(self):
        others = [placed(hand, FAR, x, y) for hand, x, y in (
            (thumb("left"), 420, 330), (real_hand("fist"), 560, 330), (copy_hand(), 500, 120),
            (thumb("down"), 60, 80), (thumb("left"), 330, 80), (real_hand("fist"), 60, 420))]
        self.arm(others)
        self.drive([self.driver(), *others])
        self.models.landmark_runs = 0
        self.assertEqual(set(self.drive([self.driver(), *others], 1)), {F})
        self.assertLessEqual(self.models.landmark_runs, 60)  # two per frame

    def test_gesture_is_known_at_once_when_the_other_hand_gets_nearer(self):
        self.arm([placed(thumb("left"), 70, 460, 330)])
        self.drive([placed(thumb("up"), 100, 180, 330), placed(thumb("left"), 70, 460, 330)], .2)
        there = range(70, 101, 3)
        for size in (*there, *reversed(there), *there):  # one hand comes, the other leaves
            up, left = 170 - size, size
            self.drive([placed(thumb("up"), up, 180, 330), placed(thumb("left"), left, 460, 330)], 1 / 30)
            if left >= 1.13 * up:
                self.assertIs(self.gesture, Gesture.THUMBS_LEFT)
            elif up >= 1.13 * left:
                self.assertIs(self.gesture, Gesture.THUMBS_UP)

    def test_nearest_hand_arriving_last_takes_over(self):
        far = [placed(copy_hand(), 40, 80 * i, 100) for i in range(1, 7)]
        self.drive(far)
        self.arm(far)

    def test_something_that_is_not_a_hand_never_drives(self):
        self.models.not_hands = (placed(copy_hand(), 200, 480, 200),)
        self.arm()
        self.assertEqual(self.drive([self.driver()])[-1], F)

    def test_a_bystander_does_not_drive_while_the_driver_is_missed(self):
        self.arm()
        self.drive([self.driver()])
        far = placed(thumb("left"), FAR, 500, 200)
        self.assertEqual(set(self.drive([far], .4)), {S})
        self.assertEqual(self.drive([self.driver(), far], .3)[-1], F)

    def test_far_fist_cannot_arm_or_disarm(self):
        far_fist = placed(real_hand("fist"), FAR, 500, 200)
        self.drive([placed(copy_hand(), NEAR, 220, 330), far_fist], 2)
        self.assertFalse(self.car.armed)

    def test_driver_turns_while_another_hand_is_in_view(self):
        far = placed(copy_hand(), FAR, 500, 200)
        self.arm([far])
        for direction, expected in (("up", F), ("left", L), ("up", F)):
            self.assertEqual(self.drive([self.driver(direction), far])[-1], expected)

    def test_a_nearer_open_palm_takes_over_and_stops_the_car(self):
        self.arm()
        self.assertEqual(self.drive([self.driver()])[-1], F)
        commands = self.drive([self.driver(), placed(copy_hand(), 140, 500, 250)], .3)
        self.assertEqual(commands[-1], S)


if __name__ == "__main__":
    unittest.main()
