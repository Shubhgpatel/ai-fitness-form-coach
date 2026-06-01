"""Rep counting via state machine. SRS F-05 / FR-05.1 - FR-05.4.

Hysteresis (FR-05.3) is enforced because each state's exit threshold is offset
from the prior state's entry threshold (see config.yaml rep_counter section).
"""

from enum import Enum

import numpy as np


class SquatState(str, Enum):
    STANDING = "STANDING"
    DESCENDING = "DESCENDING"
    BOTTOM = "BOTTOM"
    ASCENDING = "ASCENDING"


class PushUpState(str, Enum):
    UP = "UP"
    DESCENDING = "DESCENDING"
    DOWN = "DOWN"
    ASCENDING = "ASCENDING"


class RepCounter:
    """Single class handling both squat and push-up FSMs."""

    def __init__(self, exercise: str, cfg: dict):
        if exercise not in ("squat", "pushup"):
            raise ValueError(f"unknown exercise: {exercise}")
        self.exercise = exercise
        self.cfg = cfg["rep_counter"][exercise]
        self.reps = 0
        self.deepest_angle = None
        self.state = SquatState.STANDING if exercise == "squat" else PushUpState.UP

    def reset(self) -> None:
        self.reps = 0
        self.deepest_angle = None
        self.state = SquatState.STANDING if self.exercise == "squat" else PushUpState.UP

    def update(self, angle) -> bool:
        """Feed a new primary angle (knee for squat, elbow for push-up).
        Returns True iff a rep was completed on this frame."""
        if angle is None or (isinstance(angle, float) and np.isnan(angle)):
            return False
        if self.exercise == "squat":
            return self._update_squat(float(angle))
        return self._update_pushup(float(angle))

    def _update_squat(self, angle: float) -> bool:
        c = self.cfg
        if self.state == SquatState.STANDING:
            if angle < c["descending_max"]:
                self.state = SquatState.DESCENDING
                self.deepest_angle = angle
        elif self.state == SquatState.DESCENDING:
            self.deepest_angle = min(self.deepest_angle if self.deepest_angle is not None else angle, angle)
            if angle < c["bottom_max"]:
                self.state = SquatState.BOTTOM
        elif self.state == SquatState.BOTTOM:
            self.deepest_angle = min(self.deepest_angle if self.deepest_angle is not None else angle, angle)
            if angle > c["ascending_min"]:
                self.state = SquatState.ASCENDING
        elif self.state == SquatState.ASCENDING:
            if angle > c["standing_again_min"]:
                self.state = SquatState.STANDING
                self.reps += 1
                self.deepest_angle = None
                return True
        return False

    def _update_pushup(self, angle: float) -> bool:
        c = self.cfg
        if self.state == PushUpState.UP:
            if angle < c["descending_max"]:
                self.state = PushUpState.DESCENDING
                self.deepest_angle = angle
        elif self.state == PushUpState.DESCENDING:
            self.deepest_angle = min(self.deepest_angle if self.deepest_angle is not None else angle, angle)
            if angle < c["down_max"]:
                self.state = PushUpState.DOWN
        elif self.state == PushUpState.DOWN:
            self.deepest_angle = min(self.deepest_angle if self.deepest_angle is not None else angle, angle)
            if angle > c["ascending_min"]:
                self.state = PushUpState.ASCENDING
        elif self.state == PushUpState.ASCENDING:
            if angle > c["up_again_min"]:
                self.state = PushUpState.UP
                self.reps += 1
                self.deepest_angle = None
                return True
        return False

    def state_name(self) -> str:
        return self.state.value
