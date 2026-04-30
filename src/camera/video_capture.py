"""Webcam capture utilities."""

import cv2

from config.settings import CAMERA_FALLBACK_INDEXES, CAMERA_INDEX, FRAME_HEIGHT, FRAME_WIDTH


def create_capture() -> cv2.VideoCapture:
    """Initialize camera with fallback indexes for reliability on Windows."""
    candidate_indexes = [CAMERA_INDEX, *CAMERA_FALLBACK_INDEXES]
    for index in candidate_indexes:
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            continue

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        ok, _ = cap.read()
        if ok:
            return cap
        cap.release()

    # Return a closed capture; caller will raise a clear error message.
    return cv2.VideoCapture()
