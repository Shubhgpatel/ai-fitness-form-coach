"""Push-up form analysis. SRS F-04 / FR-04.1 - FR-04.4."""

import numpy as np

from angle_calculator import calculate_angle
from pose_detector import LM
from squat_analyzer import Violation


class PushUpAnalyzer:
    """Stateless per-frame rule engine for push-up form."""

    def __init__(self, cfg: dict, visibility_threshold: float):
        self.cfg = cfg["pushup"]
        self.vis_thresh = visibility_threshold

    def _pick_side(self, landmarks) -> str:
        """FR-04.3 - prefer the more visible side for bilateral angles."""
        left = np.mean([
            landmarks[LM.LEFT_SHOULDER].visibility,
            landmarks[LM.LEFT_ELBOW].visibility,
            landmarks[LM.LEFT_WRIST].visibility,
            landmarks[LM.LEFT_HIP].visibility,
            landmarks[LM.LEFT_ANKLE].visibility,
        ])
        right = np.mean([
            landmarks[LM.RIGHT_SHOULDER].visibility,
            landmarks[LM.RIGHT_ELBOW].visibility,
            landmarks[LM.RIGHT_WRIST].visibility,
            landmarks[LM.RIGHT_HIP].visibility,
            landmarks[LM.RIGHT_ANKLE].visibility,
        ])
        return "left" if left >= right else "right"

    def analyze(self, landmarks):
        if landmarks is None:
            return {}, []
        side = self._pick_side(landmarks)
        if side == "left":
            shoulder, elbow, wrist, hip, ankle = (
                LM.LEFT_SHOULDER, LM.LEFT_ELBOW, LM.LEFT_WRIST, LM.LEFT_HIP, LM.LEFT_ANKLE
            )
        else:
            shoulder, elbow, wrist, hip, ankle = (
                LM.RIGHT_SHOULDER, LM.RIGHT_ELBOW, LM.RIGHT_WRIST, LM.RIGHT_HIP, LM.RIGHT_ANKLE
            )

        required = [shoulder, elbow, wrist, hip, ankle]
        if not all(landmarks[i].visibility >= self.vis_thresh for i in required):
            return {"side": side}, []

        elbow_angle = calculate_angle(
            landmarks[shoulder].xy(), landmarks[elbow].xy(), landmarks[wrist].xy()
        )
        body_angle = calculate_angle(
            landmarks[shoulder].xy(), landmarks[hip].xy(), landmarks[ankle].xy()
        )
        shoulder_angle = calculate_angle(
            landmarks[elbow].xy(), landmarks[shoulder].xy(), landmarks[hip].xy()
        )

        angles = {
            "side": side,
            "elbow": elbow_angle,
            "body": body_angle,
            "shoulder": shoulder_angle,
            "_landmark_indices": {
                "shoulder": shoulder, "elbow": elbow, "wrist": wrist,
                "hip": hip, "ankle": ankle,
            },
        }
        violations = []

        # Body alignment (FR-04.2) - only when elbows ~extended (plank position).
        if not np.isnan(body_angle) and not np.isnan(elbow_angle):
            if elbow_angle > 140 and body_angle < self.cfg["body"]["min_angle"]:
                violations.append(Violation("hip_sag", "hip_sag", "bad"))
            if elbow_angle > 140 and body_angle > self.cfg["body"]["max_angle"]:
                violations.append(Violation("body_pike", "body_pike", "bad"))

        # Insufficient depth + extension.
        if not np.isnan(elbow_angle):
            if 90 < elbow_angle < 120:
                violations.append(Violation("shallow_depth", "shallow_depth_pushup", "warn"))
            if 140 < elbow_angle < self.cfg["elbow"]["extension_min"]:
                violations.append(Violation("no_extension", "no_extension", "warn"))

        # Optional shoulder flare (FR-04.4).
        if self.cfg["shoulder_flare"]["enabled"] and not np.isnan(shoulder_angle):
            lo = self.cfg["shoulder_flare"]["min_angle"]
            hi = self.cfg["shoulder_flare"]["max_angle"]
            if shoulder_angle < lo or shoulder_angle > hi:
                violations.append(Violation("shoulder_flare", "shoulder_flare", "warn"))

        return angles, violations

    @staticmethod
    def primary_angle_key() -> str:
        return "elbow"
