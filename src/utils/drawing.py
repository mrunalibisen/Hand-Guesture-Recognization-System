"""Frame drawing helpers."""

import cv2


def draw_status(frame, text: str, y: int = 30) -> None:
    """Draw status text at fixed position."""
    cv2.putText(
        frame,
        text,
        (10, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
