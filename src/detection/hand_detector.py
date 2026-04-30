"""MediaPipe based hand detector."""

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import mediapipe as mp

from config.settings import (
    MAX_NUM_HANDS,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
)


@dataclass
class DetectedHand:
    """Landmarks and handedness label for a detected hand."""

    landmarks: List[Tuple[float, float, float]]
    handedness: str


class HandDetector:
    """Wrapper around MediaPipe Hands model."""

    def __init__(self) -> None:
        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "Installed MediaPipe build does not include Hands API. "
                "Install compatible version: pip install mediapipe==0.10.9"
            )
        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=MAX_NUM_HANDS,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )
        self._drawer = mp.solutions.drawing_utils

    def detect(self, frame_bgr) -> List[DetectedHand]:
        """Detect hands in a BGR frame and return structured results."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._hands.process(frame_rgb)
        detected_hands: List[DetectedHand] = []

        if not results.multi_hand_landmarks:
            return detected_hands

        for index, hand_landmarks in enumerate(results.multi_hand_landmarks):
            handedness = "Unknown"
            if results.multi_handedness and index < len(results.multi_handedness):
                handedness = results.multi_handedness[index].classification[0].label

            landmarks = [
                (landmark.x, landmark.y, landmark.z)
                for landmark in hand_landmarks.landmark
            ]
            detected_hands.append(DetectedHand(landmarks=landmarks, handedness=handedness))

            self._drawer.draw_landmarks(
                frame_bgr, hand_landmarks, self._mp_hands.HAND_CONNECTIONS
            )

        return detected_hands

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._hands.close()
