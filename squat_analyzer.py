"""Squat form analysis. SRS F-03 / FR-03.1 - FR-03.4."""

from dataclasses import dataclass

import numpy as np

from angle_calculator import calculate_angle
from pose_detector import LM


@dataclass
class Violation:
    code: str
    message_key: str
    severity: str  # "bad" | "warn"


class SquatAnalyzer:
    """Stateless per-frame rule engine for squat form."""

    def __init__(self, cfg: dict, visibility_threshold: float):
        self.cfg = cfg["squat"]
        self.vis_thresh = visibility_threshold

    def _pick_side(self, landmarks) -> str:
        left = np.mean([
            landmarks[LM.LEFT_HIP].visibility,
            landmarks[LM.LEFT_KNEE].visibility,
            landmarks[LM.LEFT_ANKLE].visibility,
        ])
        right = np.mean([
            landmarks[LM.RIGHT_HIP].visibility,
            landmarks[LM.RIGHT_KNEE].visibility,
            landmarks[LM.RIGHT_ANKLE].visibility,
        ])
        return "left" if left >= right else "right"

    def analyze(self, landmarks):
        if landmarks is None:
            return {}, []
        side = self._pick_side(landmarks)
        if side == "left":
            shoulder, hip, knee, ankle, foot = (
                LM.LEFT_SHOULDER, LM.LEFT_HIP, LM.LEFT_KNEE, LM.LEFT_ANKLE, LM.LEFT_FOOT_INDEX
            )
        else:
            shoulder, hip, knee, ankle, foot = (
                LM.RIGHT_SHOULDER, LM.RIGHT_HIP, LM.RIGHT_KNEE, LM.RIGHT_ANKLE, LM.RIGHT_FOOT_INDEX
            )

        required = [shoulder, hip, knee, ankle]
        if not all(landmarks[i].visibility >= self.vis_thresh for i in required):
            return {"side": side}, []

        knee_angle = calculate_angle(
            landmarks[hip].xy(), landmarks[knee].xy(), landmarks[ankle].xy()
        )
        back_angle = calculate_angle(
            landmarks[shoulder].xy(), landmarks[hip].xy(), landmarks[knee].xy()
        )

        angles = {
            "side": side,
            "knee": knee_angle,
            "back": back_angle,
            "_landmark_indices": {
                "shoulder": shoulder, "hip": hip, "knee": knee,
                "ankle": ankle, "foot": foot,
            },
        }
        violations = []

        # Back rounding - only meaningful while user is below standing height.
        if not np.isnan(back_angle) and not np.isnan(knee_angle):
            if knee_angle < 160 and back_angle < self.cfg["back"]["min_angle"]:
                violations.append(Violation("back_round", "back_round", "bad"))

        # Depth - flagged near the bottom of the rep.
        if not np.isnan(knee_angle):
            if 90 < knee_angle < 120:
                violations.append(Violation("shallow_depth", "shallow_depth_squat", "warn"))

        # Knee cave + overshoot.
        if landmarks[foot].visibility >= self.vis_thresh:
            hip_xy = landmarks[hip].xy()
            ankle_xy = landmarks[ankle].xy()
            knee_xy = landmarks[knee].xy()
            axis = ankle_xy - hip_xy
            axis_len = float(np.linalg.norm(axis))
            if axis_len > 1e-6:
                t = np.dot(knee_xy - hip_xy, axis) / (axis_len ** 2)
                projection = hip_xy + t * axis
                deviation = float(np.linalg.norm(knee_xy - projection))
                angles["knee_cave_dev"] = deviation
                leg_len = float(np.linalg.norm(landmarks[knee].xy() - landmarks[ankle].xy()))
                tol = float(np.tan(np.radians(self.cfg["knee_cave"]["max_deviation_deg"])) * leg_len)
                if deviation > tol:
                    violations.append(Violation("knee_cave", "knee_cave", "warn"))

            # Knee overshoot past toe (image-plane x-projection).
            knee_x = landmarks[knee].x
            toe_x = landmarks[foot].x
            ankle_x = landmarks[ankle].x
            foot_len = abs(toe_x - ankle_x)
            if foot_len > 1e-6:
                overshoot = (knee_x - toe_x) if toe_x > ankle_x else (toe_x - knee_x)
                ratio = overshoot / foot_len
                angles["toe_overshoot_ratio"] = float(ratio)
                if ratio > self.cfg["knee_overshoot"]["max_past_toe_ratio"]:
                    violations.append(Violation("knee_overshoot", "knee_overshoot", "warn"))

        return angles, violations

    @staticmethod
    def primary_angle_key() -> str:
        return "knee"
