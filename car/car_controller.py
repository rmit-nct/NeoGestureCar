"""Car mode: turn recognized hand gestures into drive commands.

The car firmware (and the phone RC app it already works with) understands one
ASCII character per command: F (forward), B (backward), L (left), R (right) and
S (stop). This module only decides *which* character should be sent now; the
transport lives in ``car.car_link``.

Safety rules from the NEO Car Gesture proposal:

* The car only moves while ARMED. Holding a fist (thumb tucked in) toggles armed/disarmed once;
  the fist must be released before it can toggle again.
* Open palm, an unknown pose or no hand mean STOP. With several hands in view,
  only the nearest one counts (``vision.hand_selector``).
* Stopping is immediate. Starting or changing direction must be confirmed for
  a short time so a single misread frame cannot move the car.
* If the hand stays out of view for a while, the car disarms itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import isfinite

from vision.gesture_classifier import Gesture


class CarCommand(str, Enum):
    FORWARD = "F"
    BACKWARD = "B"
    LEFT = "L"
    RIGHT = "R"
    STOP = "S"

    @property
    def label(self) -> str:
        return self.name.title()

    def bluetooth_data(self, command_format: str = "letter") -> str:
        """What is sent to the car: ``F`` ("letter") or ``Forward\\n`` ("word").

        Words keep the command letter as their only capital, so firmware that
        looks for F/B/L/R/S understands both. "abcd" is for firmware/TEST_RC,
        where B means right, not backward: the setting must match the firmware.
        """
        if command_format == "letter":
            return self.value
        if command_format == "word":
            return self.label + "\n"
        if command_format == "abcd":
            return _ABCD[self]
        raise ValueError("CAR_COMMAND_FORMAT must be letter, word or abcd")


# The arrow buttons of the phone app, as read by firmware/TEST_RC.
_ABCD = {
    CarCommand.FORWARD: "A",
    CarCommand.RIGHT: "B",
    CarCommand.BACKWARD: "C",
    CarCommand.LEFT: "D",
    CarCommand.STOP: "S",
}


# Every movement is a closed hand with the thumb sticking out; the thumb points
# where the car goes. The preview is mirrored, so left/right are the user's own.
GESTURE_TO_COMMAND = {
    Gesture.THUMBS_UP: CarCommand.FORWARD,
    Gesture.THUMBS_DOWN: CarCommand.BACKWARD,
    Gesture.THUMBS_LEFT: CarCommand.LEFT,
    Gesture.THUMBS_RIGHT: CarCommand.RIGHT,
}

# The only gestures this project recognizes. Everything else from HandNav
# (two fingers, point, pinch/zoom, click) is disabled in the classifier and
# shows up as "none".
CAR_GESTURES = frozenset({Gesture.FIST, Gesture.OPEN_PALM, *GESTURE_TO_COMMAND})

GESTURE_LABELS = {
    Gesture.NONE: "Unknown",
    Gesture.THUMBS_UP: "Thumb Up",
    Gesture.THUMBS_DOWN: "Thumb Down",
    Gesture.THUMBS_LEFT: "Thumb Left",
    Gesture.THUMBS_RIGHT: "Thumb Right",
}


def gesture_label(gesture: Gesture) -> str:
    return GESTURE_LABELS.get(gesture, gesture.display_name)


@dataclass(frozen=True)
class CarSettings:
    # Hold a fist this long to toggle armed/disarmed.
    arm_hold_seconds: float = 1.0
    # A new movement command must be seen this long before it is sent.
    command_confirm_seconds: float = 0.06
    # Brief unrecognized frames keep the current movement for this long.
    unknown_grace_seconds: float = 0.15
    # Disarm automatically after the hand has been missing this long.
    disarm_after_lost_seconds: float = 3.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and non-negative")
        if self.arm_hold_seconds <= 0:
            raise ValueError("arm_hold_seconds must be positive")


class CarController:
    def __init__(self, settings: CarSettings | None = None):
        self.settings = settings or CarSettings()
        self.armed = False
        self.command = CarCommand.STOP
        self.arm_progress = 0.0
        self.status = "DISARMED: hold fist to arm"
        self._pending: CarCommand | None = None
        self._pending_since: float | None = None
        self._unknown_since: float | None = None
        self._fist_since: float | None = None
        self._fist_latched = False
        self._fist_unknown_since: float | None = None
        self._lost_since: float | None = None

    def disarm(self, reason: str = "DISARMED: hold fist to arm") -> CarCommand:
        self.armed = False
        self._stop()
        self.status = reason
        return self.command

    def _stop(self) -> None:
        self.command = CarCommand.STOP
        self._pending = self._pending_since = None
        self._unknown_since = None

    def update(self, gesture: Gesture | None, timestamp: float) -> CarCommand:
        """Return the command to send now.

        ``gesture`` is ``None`` when no hand is in view.
        """
        if not isfinite(timestamp):
            raise ValueError("timestamp must be finite")
        now = timestamp

        if gesture is None:
            self._stop()
            self._fist_since = None
            self._fist_latched = False
            self._fist_unknown_since = None
            self.arm_progress = 0.0
            if self._lost_since is None:
                self._lost_since = now
            if self.armed and now - self._lost_since >= self.settings.disarm_after_lost_seconds:
                return self.disarm("DISARMED: hand lost, hold fist to arm")
            self.status = "NO HAND: stop" + (" (armed)" if self.armed else "")
            return self.command
        self._lost_since = None

        if self._handle_fist(gesture, now):
            return self.command

        if not self.armed:
            self._stop()
            self.status = "DISARMED: hold fist to arm"
            return self.command

        if gesture is Gesture.NONE and self.command is not CarCommand.STOP:
            # Keep moving through a short misread, then stop.
            if self._unknown_since is None:
                self._unknown_since = now
            if now - self._unknown_since < self.settings.unknown_grace_seconds:
                return self.command
        if gesture is not Gesture.NONE:
            self._unknown_since = None

        desired = GESTURE_TO_COMMAND.get(gesture, CarCommand.STOP)
        if desired is CarCommand.STOP:
            self._stop()
            self.status = "ARMED: stop" if gesture is Gesture.OPEN_PALM else "ARMED: unknown pose, stop"
            return self.command
        if desired is self.command:
            self._pending = self._pending_since = None
            self.status = f"ARMED: {desired.label}"
            return self.command

        # Direction change: stop first, then confirm the new pose.
        if self._pending is not desired:
            self._pending, self._pending_since = desired, now
        self.command = CarCommand.STOP
        if now - self._pending_since >= self.settings.command_confirm_seconds:
            self.command = desired
            self._pending = self._pending_since = None
            self.status = f"ARMED: {desired.label}"
        else:
            self.status = f"ARMED: confirming {desired.label}"
        return self.command

    def _handle_fist(self, gesture: Gesture, now: float) -> bool:
        """Track the arm/disarm fist. Return True while the fist owns control."""
        if gesture is Gesture.FIST:
            self._stop()
            self._fist_unknown_since = None
            if self._fist_latched:
                self.arm_progress = 1.0
                self.status = ("ARMED" if self.armed else "DISARMED") + ": release fist"
                return True
            if self._fist_since is None:
                self._fist_since = now
            held = now - self._fist_since
            self.arm_progress = min(1.0, held / self.settings.arm_hold_seconds)
            if held >= self.settings.arm_hold_seconds:
                self.armed = not self.armed
                self._fist_latched = True
                self.status = ("ARMED" if self.armed else "DISARMED") + ": release fist"
            else:
                self.status = "Hold fist to " + ("disarm" if self.armed else "arm")
            return True
        fist_active = self._fist_since is not None or self._fist_latched
        if gesture is Gesture.NONE and fist_active:
            # A short flicker neither releases nor restarts the fist; a longer
            # unknown pose counts as a release.
            if self._fist_unknown_since is None:
                self._fist_unknown_since = now
            if now - self._fist_unknown_since < self.settings.unknown_grace_seconds:
                self._stop()
                return True
        self._fist_since = None
        self._fist_latched = False
        self._fist_unknown_since = None
        self.arm_progress = 0.0
        return False
