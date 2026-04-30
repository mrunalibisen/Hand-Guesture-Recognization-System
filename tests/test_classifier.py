"""Basic tests for gesture classifier."""

from gestures.classifier import classify_gesture


def test_invalid_landmarks_returns_unknown():
    assert classify_gesture([]) == "UNKNOWN"
