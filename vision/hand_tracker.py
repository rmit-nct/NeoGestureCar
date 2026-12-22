"""Find every hand in the picture, but analyse only those that matter for driving.

Uses the two networks inside MediaPipe's ``hand_landmarker.task``, run directly
with OpenCV:

* the palm network finds all palms in one pass, however many there are;
* the landmark network finds the 21 points of one hand.

MediaPipe's own pipeline runs the landmark network on every hand, stops looking
for new hands once it follows ``num_hands`` of them, and keeps the most certain
ones rather than the nearest. Here only the driving hand and the one most likely to
take over are analysed, so more hands cost no time and none can hide the nearest.
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from math import atan2, cos, hypot, pi, sin
from pathlib import Path

import cv2
import numpy as np

from vision.hand_selector import HandSelector, palm_center, palm_size

MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"

# Hand landmarks reported by the palm network, in its own order.
_PALM_LANDMARKS = (0, 5, 9, 13, 17, 1, 2)
# Landmarks that frame a hand for the next picture (fingertips move too much).
_FRAME_LANDMARKS = (0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18)


@dataclass(frozen=True)
class Palm:
    """A detected palm: 7 landmarks ``[id, x, y, 0]`` and its box, in pixels."""

    hand: list
    box: tuple[float, float, float, float]  # left, top, right, bottom


@dataclass(frozen=True)
class Hand:
    """21 landmarks ``[id, x, y, z]``: x, y in pixels, z as a fraction of the image width."""

    # Stays the same while the hand is followed from frame to frame.
    id: int
    landmarks: list


@dataclass(frozen=True)
class TrackedHands:
    # None when no hand may drive.
    driver: Hand | None = None
    # The hand most likely to drive next.
    runner_up: Hand | None = None
    # Every other hand in view, palm landmarks only.
    others: list = field(default_factory=list)

    @property
    def count(self) -> int:
        return (self.driver is not None) + (self.runner_up is not None) + len(self.others)


def _palm_anchors() -> np.ndarray:
    """Centers of the 2016 cells the palm network reports on (0-1)."""
    layers = []
    for cells, per_cell in ((24, 2), (12, 6)):
        y, x = np.mgrid[:cells, :cells]
        centers = (np.stack([x, y], axis=-1).reshape(-1, 2) + 0.5) / cells
        layers.append(np.repeat(centers, per_cell, axis=0))
    return np.concatenate(layers).astype(np.float32)


def _rotation(wrist, middle) -> float:
    """Angle that turns the hand upright."""
    return pi / 2 - atan2(wrist[1] - middle[1], middle[0] - wrist[0])


class HandModels:
    """The two networks, with MediaPipe's pre- and post-processing."""

    _PALM_INPUT = 192
    _LANDMARK_INPUT = 224
    # Low on purpose: a palm only drives after the landmark network confirms it.
    _PALM_SCORE = 0.35
    _HAND_SCORE = 0.5
    _SAME_PALM_OVERLAP = 0.3

    def __init__(self, model_path: Path = MODEL_PATH):
        with zipfile.ZipFile(model_path) as bundle:
            self._palm_net, self._landmark_net = (
                cv2.dnn.readNetFromTFLite(np.frombuffer(bundle.read(name), np.uint8))
                for name in ("hand_detector.tflite", "hand_landmarks_detector.tflite")
            )
        self._anchors = _palm_anchors()
        # The first run is the slowest; do it before the car can be driven.
        blank = np.zeros((480, 640, 3), np.uint8)
        self.find_palms(blank)
        self._read(blank, 320, 240, 200, 0)

    def find_palms(self, frame, region=None) -> list[Palm]:
        """All palms in the frame, or in ``region`` (left, top, right, bottom)."""
        left, top, right, bottom = region or (0, 0, frame.shape[1], frame.shape[0])
        view = frame[top:bottom, left:right]
        height, width = view.shape[:2]
        size = self._PALM_INPUT
        scale = size / max(height, width)
        new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
        pad_x, pad_y = (size - new_width) // 2, (size - new_height) // 2
        canvas = np.zeros((size, size, 3), np.uint8)
        canvas[pad_y:pad_y + new_height, pad_x:pad_x + new_width] = cv2.resize(
            view, (new_width, new_height),
            interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self._palm_net.setInput(cv2.dnn.blobFromImage(canvas, 1 / 255, swapRB=True))
        raw, scores = self._palm_net.forward(["Identity", "Identity_1"])

        scores = 1 / (1 + np.exp(-np.clip(scores.reshape(-1), -100, 100)))
        keep = np.flatnonzero(scores >= self._PALM_SCORE)
        keep = keep[np.argsort(-scores[keep])]
        scores, raw, anchors = scores[keep], raw.reshape(-1, 18)[keep], self._anchors[keep]
        # Per palm: box corners, then the 7 landmarks.
        points = np.empty((len(keep), 9, 2), np.float32)
        centers, halves = raw[:, :2] / size + anchors, raw[:, 2:4] / (2 * size)
        points[:, 0], points[:, 1] = centers - halves, centers + halves
        points[:, 2:] = raw[:, 4:].reshape(-1, 7, 2) / size + anchors[:, None]

        palms = []
        while len(points):
            # Average all reports of the same palm, weighted by score.
            overlap = np.clip(np.minimum(points[:, 1], points[0, 1])
                              - np.maximum(points[:, 0], points[0, 0]), 0, None).prod(axis=1)
            area = (points[:, 1] - points[:, 0]).prod(axis=1)
            same = overlap > self._SAME_PALM_OVERLAP * (area + area[0] - overlap)
            same[0] = True
            merged = np.average(points[same], axis=0, weights=scores[same])
            merged = (merged * size - (pad_x, pad_y)) / scale + (left, top)
            palms.append(Palm(
                [[i, float(x), float(y), 0.0] for i, (x, y) in zip(_PALM_LANDMARKS, merged[2:])],
                tuple(float(v) for v in merged[:2].reshape(-1)),
            ))
            points, scores = points[~same], scores[~same]
        return palms

    def read_palm(self, frame, palm: Palm):
        """21 landmarks of a detected palm, or None if it is not a hand."""
        left, top, right, bottom = palm.box
        points = {p[0]: p[1:3] for p in palm.hand}
        angle = _rotation(points[0], points[9])
        # The box covers the palm: move half its height towards the fingers.
        shift = 0.5 * (bottom - top)
        return self._read(frame, (left + right) / 2 + shift * sin(angle),
                          (top + bottom) / 2 - shift * cos(angle),
                          2.6 * max(right - left, bottom - top), angle)

    def read_again(self, frame, hand):
        """Landmarks of a hand seen in the previous frame, or None if it is gone."""
        points = np.array([hand[i][1:3] for i in _FRAME_LANDMARKS])
        wrist, index, middle, ring = (np.array(hand[i][1:3]) for i in (0, 5, 9, 13))
        angle = _rotation(wrist, ((index + ring) / 2 + middle) / 2)
        turn = np.array([[cos(angle), -sin(angle)], [sin(angle), cos(angle)]])
        upright = points @ turn
        low, high = upright.min(axis=0), upright.max(axis=0)
        x, y = turn @ ((low + high) / 2)
        width, height = high - low
        shift = 0.1 * height
        return self._read(frame, x + shift * sin(angle), y - shift * cos(angle),
                          2.0 * max(width, height), angle)

    def _read(self, frame, x, y, side, angle):
        """Run the landmark network on a rotated square of the frame."""
        size = self._LANDMARK_INPUT
        c, s = cos(angle) * side / size, sin(angle) * side / size
        half = size / 2
        to_frame = np.array([[c, -s, x - half * c + half * s],
                             [s, c, y - half * s - half * c]])
        crop = cv2.warpAffine(frame, to_frame, (size, size),
                              flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_REPLICATE)
        self._landmark_net.setInput(cv2.dnn.blobFromImage(crop, 1 / 255, swapRB=True))
        landmarks, score = self._landmark_net.forward(["Identity", "Identity_1"])
        if score.item() < self._HAND_SCORE:
            return None
        landmarks = landmarks.reshape(21, 3)
        xy = landmarks[:, :2] @ to_frame[:, :2].T + to_frame[:, 2]
        z = landmarks[:, 2] / (0.4 * size) * side / frame.shape[1]
        return [[i, float(px), float(py), float(pz)] for i, ((px, py), pz) in enumerate(zip(xy, z))]


def _same_hand(a, b) -> bool:
    (ax, ay), (bx, by) = palm_center(a), palm_center(b)
    return hypot(ax - bx, ay - by) < 0.6 * max(palm_size(a), palm_size(b))


class HandTracker:
    """Follow the driving hand and the runner-up, and find all others.

    The palm network reports palms up to 30% smaller than the landmark network,
    depending on the pose. The runner-up therefore gets landmarks too: the two
    hands are compared fairly, and its gesture is already known when it takes over.
    """

    # When the driver is lost, search a square this many palms wide around it.
    # Zooming in finds poses that are too hard to see in the whole picture.
    _SEARCH_WIDTH = 3.0
    # A palm of this size compared to the driver's may soon be the nearer hand.
    _RUNNER_UP_SIZE = 0.55

    def __init__(self, models=None, selector: HandSelector | None = None):
        self._models = models or HandModels()
        self._selector = selector or HandSelector()
        self._followed: list[Hand] = []  # driver first, then the runner-up
        self._palms: list[Palm] = []
        self._palms_are_new = False
        self._next_id = 0

    def process(self, frame, now: float) -> TrackedHands:
        hands = self._follow(frame)
        palms = self._search(frame, hands, now)

        # Give the biggest remaining palm landmarks if it may drive soon.
        if hands and palms:
            biggest = max(palms, key=lambda palm: palm_size(palm.hand))
            rival = min(palm_size(hand.landmarks) for hand in hands)
            if palm_size(biggest.hand) >= (rival if len(hands) > 1 else self._RUNNER_UP_SIZE * rival):
                self._promote(frame, biggest, hands, palms)

        while True:
            chosen = self._selector.select(
                [hand.landmarks for hand in hands] + [palm.hand for palm in palms], now)
            if chosen is None or chosen < len(hands):
                break
            # Compare again, now with exact landmarks (or without this palm).
            self._promote(frame, palms[chosen - len(hands)], hands, palms)

        driver = None
        if chosen is not None:
            driver = hands.pop(chosen)
            self._selector.follow(driver.landmarks, now)
        hands.sort(key=lambda hand: palm_size(hand.landmarks), reverse=True)
        runner_up = hands[0] if hands else None
        self._followed = [hand for hand in (driver, runner_up) if hand is not None]
        return TrackedHands(driver, runner_up,
                            [hand.landmarks for hand in hands[1:]] + [palm.hand for palm in palms])

    def _follow(self, frame) -> list[Hand]:
        """Landmarks of the hands followed in the previous frame."""
        hands = []
        for old in self._followed:
            landmarks = self._models.read_again(frame, old.landmarks)
            if landmarks is None or any(_same_hand(landmarks, hand.landmarks) for hand in hands):
                continue
            if self._selector.is_same(landmarks, palm_center(old.landmarks), palm_size(old.landmarks)):
                hands.append(Hand(old.id, landmarks))
            else:  # slipped onto another hand
                hands.append(self._new_hand(landmarks))
        return hands

    def _search(self, frame, hands, now) -> list[Palm]:
        """Palms of the hands that are not being followed."""
        found = []
        if not hands:
            region = self._search_region(frame, now)
            if region is not None:
                found += self._models.find_palms(frame, region)
        # With two hands to follow, look for more in every second frame only:
        # that keeps the time per frame the same.
        self._palms_are_new = len(hands) < 2 or not self._palms_are_new
        if self._palms_are_new:
            self._palms = self._models.find_palms(frame)
        palms = []
        for palm in found + self._palms:
            if not any(_same_hand(palm.hand, other) for other in
                       [hand.landmarks for hand in hands] + [other.hand for other in palms]):
                palms.append(palm)
        return palms

    def _promote(self, frame, palm, hands, palms) -> None:
        """Move a palm to ``hands`` with its landmarks; drop it if it is no hand."""
        palms.remove(palm)
        landmarks = self._models.read_palm(frame, palm)
        if landmarks is not None and not any(_same_hand(landmarks, hand.landmarks) for hand in hands):
            hands.append(self._new_hand(landmarks))

    def _new_hand(self, landmarks) -> Hand:
        self._next_id += 1
        return Hand(self._next_id, landmarks)

    def _search_region(self, frame, now):
        last = self._selector.last_seen(now)
        if last is None:
            return None
        (x, y), size = last
        half = self._SEARCH_WIDTH * size / 2
        height, width = frame.shape[:2]
        left, right = max(0, int(x - half)), min(width, int(x + half))
        top, bottom = max(0, int(y - half)), min(height, int(y + half))
        return (left, top, right, bottom) if right > left and bottom > top else None
