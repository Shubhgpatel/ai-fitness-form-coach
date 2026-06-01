"""MediaPipe BlazePose wrapper. SRS F-01 / FR-01.1 - FR-01.5."""

from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np


@dataclass
class Landmark:
    """Single body keypoint in normalized image coordinates."""
    x: float
    y: float
    z: float
    visibility: float

    def visible(self, threshold: float) -> bool:
        return self.visibility >= threshold

    def xy(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=np.float32)

    def xyz(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float32)


class PoseDetector:
    """Detects 33 BlazePose landmarks per frame."""

    def __init__(
        self,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
        model_complexity: int = 1,
        visibility_threshold: float = 0.5,
    ):
        self._mp_pose = mp.solutions.pose
        self._pose = self._mp_pose.Pose(
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=model_complexity,
            enable_segmentation=False,
            smooth_landmarks=True,
        )
        self.visibility_threshold = visibility_threshold
        self.connections = self._mp_pose.POSE_CONNECTIONS

    def process(self, frame_bgr: np.ndarray):
        """Run pose inference on a BGR frame. Returns list[Landmark] or None."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = self._pose.process(rgb)
        if not results.pose_landmarks:
            return None
        return [
            Landmark(lm.x, lm.y, lm.z, lm.visibility)
            for lm in results.pose_landmarks.landmark
        ]

    def all_visible(self, landmarks, indices) -> bool:
        return all(landmarks[i].visible(self.visibility_threshold) for i in indices)

    def close(self) -> None:
        self._pose.close()


# MediaPipe BlazePose landmark indices (SRS Section 9.1).
class LM:
    NOSE = 0
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_ELBOW = 13
    RIGHT_ELBOW = 14
    LEFT_WRIST = 15
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28
    LEFT_FOOT_INDEX = 31
    RIGHT_FOOT_INDEX = 32
