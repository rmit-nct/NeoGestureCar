"""Pick the one hand that drives the car when several are in view.

The nearest hand looks biggest, so it wins. Palm size (wrist to middle knuckle,
index to little-finger knuckle) is used rather than the whole hand, so making a
fist or opening the hand does not change which hand counts as nearer.

Hands are listed in no fixed order, so the driving hand is followed by its
position from frame to frame. Control only moves to another hand when that hand
is clearly nearer, which stops two hands of similar size from taking turns.

When the driving hand disappears, a clearly farther hand has to wait before it
may drive: the driver is often only missed for a few frames, and a bystander's
gesture must not move the car in the meantime.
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
    def __init__(self, switch_ratio: float = 1.12, lost_ratio: float = 1.25,
                 follow_distance: float = 1.5, handover_seconds: float = 0.5):
        # Another hand takes over when its palm is this much bigger.
        self.switch_ratio = switch_ratio
        # A palm this much smaller than the driver's was is a farther hand.
        self.lost_ratio = lost_ratio
        # The driving hand may move this many palm sizes between frames.
        self.follow_distance = follow_distance
        # A clearly farther hand waits this long after the driver disappears.
        self.handover_seconds = handover_seconds
        self._center: tuple[float, float] | None = None
        self._size = 0.0
        self._seen = 0.0

    def follow(self, hand, now: float) -> None:
        """Remember the hand that drives in this frame."""
        self._center, self._size, self._seen = palm_center(hand), palm_size(hand), now

    def last_seen(self, now: float) -> tuple[tuple[float, float], float] | None:
        """Palm center and size of the driving hand, unless it is long gone."""
        if self._center is None or now - self._seen > self.handover_seconds:
            return None
        return self._center, self._size

    def is_same(self, hand, center, size) -> bool:
        """Can ``hand`` be the one that had this palm center and size a frame ago?"""
        x, y = palm_center(hand)
        new_size = palm_size(hand)
        # A palm that suddenly looks much smaller is another, farther hand.
        return (hypot(x - center[0], y - center[1]) <= self.follow_distance * max(size, new_size)
                and new_size * self.lost_ratio >= size)

    def select(self, hands, now: float) -> int | None:
        """Index of the hand that may drive, or None."""
        if not hands:
            return None
        sizes = [palm_size(hand) for hand in hands]
        nearest = max(range(len(hands)), key=sizes.__getitem__)
        last = self.last_seen(now)
        if last is None:
            return nearest

        (last_x, last_y), last_size = last
        gaps = [hypot(x - last_x, y - last_y) for x, y in map(palm_center, hands)]
        closest = min(range(len(hands)), key=gaps.__getitem__)
        if self.is_same(hands[closest], *last):
            return nearest if sizes[nearest] >= self.switch_ratio * sizes[closest] else closest
        return nearest if sizes[nearest] * self.lost_ratio >= last_size else None
