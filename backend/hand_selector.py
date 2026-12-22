"""Pick the one hand that drives the car when several are in view.

The nearest hand looks biggest, so it wins. Palm size (wrist to middle knuckle,
index to little-finger knuckle) is used rather than the whole hand, so making a
fist or opening the hand does not change which hand counts as nearer.

MediaPipe lists hands in no fixed order, so the chosen hand is followed by its
position from frame to frame. Control only moves to another hand when that hand
is clearly nearer, which stops two hands of similar size from taking turns.
"""

from __future__ import annotations

from math import hypot

# Landmarks that do not move when the fingers bend.
_PALM_POINTS = (0, 5, 9, 13, 17)


def palm_size(hand) -> float:
    points = {int(p[0]): (float(p[1]), float(p[2])) for p in hand}

    def distance(a, b):
        return hypot(points[a][0] - points[b][0], points[a][1] - points[b][1])

    return max(distance(0, 9), distance(5, 17))


def palm_center(hand) -> tuple[float, float]:
    points = [p for p in hand if int(p[0]) in _PALM_POINTS]
    return (sum(float(p[1]) for p in points) / len(points),
            sum(float(p[2]) for p in points) / len(points))


class HandSelector:
    def __init__(self, switch_ratio: float = 1.25, follow_distance: float = 1.5):
        # Another hand takes over only when its palm is this much bigger.
        self.switch_ratio = switch_ratio
        # The chosen hand may move this many palm sizes between frames.
        self.follow_distance = follow_distance
        self.reset()

    def reset(self) -> None:
        self._center: tuple[float, float] | None = None
        self._size = 0.0

    def select(self, hands) -> tuple[int | None, bool]:
        """Return ``(index of the driving hand, whether it is a new hand)``.

        A new hand means the gesture classifier must start over, because its
        smoothing still holds the previous hand.
        """
        if not hands:
            self.reset()
            return None, False
        sizes = [palm_size(hand) for hand in hands]
        centers = [palm_center(hand) for hand in hands]
        nearest = max(range(len(hands)), key=sizes.__getitem__)

        followed = None
        if self._center is not None:
            gaps = [hypot(x - self._center[0], y - self._center[1]) for x, y in centers]
            closest = min(range(len(hands)), key=gaps.__getitem__)
            if gaps[closest] <= self.follow_distance * max(self._size, sizes[closest]):
                followed = closest

        if followed is None:
            chosen = nearest
        elif nearest != followed and sizes[nearest] >= self.switch_ratio * sizes[followed]:
            chosen = nearest
        else:
            chosen = followed
        new_hand = self._center is not None and chosen != followed
        self._center, self._size = centers[chosen], sizes[chosen]
        return chosen, new_hand
