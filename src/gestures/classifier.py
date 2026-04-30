"""Gesture classification from hand landmarks."""

from typing import List, Tuple

# Landmark indices (MediaPipe Hand)
# 0: Wrist
# 4: Thumb tip,  3: Thumb IP,   2: Thumb MCP
# 8: Index tip,  7: Index DIP,  6: Index PIP,  5: Index MCP
# 12: Middle tip,11: Middle DIP,10: Middle PIP, 9: Middle MCP
# 16: Ring tip,  15: Ring DIP,  14: Ring PIP,  13: Ring MCP
# 20: Pinky tip, 19: Pinky DIP, 18: Pinky PIP, 17: Pinky MCP

THUMB_TIP  = 4;  THUMB_IP   = 3;  THUMB_MCP  = 2
INDEX_TIP  = 8;  INDEX_PIP  = 6
MIDDLE_TIP = 12; MIDDLE_PIP = 10
RING_TIP   = 16; RING_PIP   = 14
PINKY_TIP  = 20; PINKY_PIP  = 18
WRIST      = 0;  MIDDLE_MCP = 9


def _finger_up(lm, tip: int, pip: int) -> bool:
    """Return True if finger tip is above its PIP joint (y-axis, image coords)."""
    return lm[tip][1] < lm[pip][1]


def _thumb_up(lm) -> bool:
    """Return True if thumb tip is to the left of thumb IP (mirrored feed)."""
    return lm[THUMB_TIP][0] < lm[THUMB_IP][0]


def _distance(lm, a: int, b: int) -> float:
    """Euclidean distance between two landmarks."""
    dx = lm[a][0] - lm[b][0]
    dy = lm[a][1] - lm[b][1]
    return (dx * dx + dy * dy) ** 0.5


def _hand_scale(lm) -> float:
    """Approximate hand size = wrist to middle MCP distance."""
    return max(_distance(lm, WRIST, MIDDLE_MCP), 1e-6)


def classify_gesture(landmarks: List[Tuple[float, float]]) -> str:
    """
    Classify hand gesture from 21 MediaPipe landmarks.

    Args:
        landmarks: List of 21 (x, y) normalized landmark coords.

    Returns:
        Gesture name string. One of:
        'OPEN_HAND', 'FIST', 'POINTING', 'PEACE', 'THUMBS_UP',
        'THUMBS_DOWN', 'OK', 'ROCK', 'CALL_ME', 'THREE',
        'FOUR', 'PINCH', 'NONE'
    """
    if not landmarks or len(landmarks) < 21:
        return "NONE"

    lm = landmarks
    scale = _hand_scale(lm)

    # Which fingers are extended
    thumb  = _thumb_up(lm)
    index  = _finger_up(lm, INDEX_TIP,  INDEX_PIP)
    middle = _finger_up(lm, MIDDLE_TIP, MIDDLE_PIP)
    ring   = _finger_up(lm, RING_TIP,   RING_PIP)
    pinky  = _finger_up(lm, PINKY_TIP,  PINKY_PIP)

    fingers_up = [index, middle, ring, pinky]
    count = sum(fingers_up)

    # Pinch: thumb tip close to index tip
    pinch_dist = _distance(lm, THUMB_TIP, INDEX_TIP)
    pinch = pinch_dist < 0.1 * scale

    # ── Gestures ────────────────────────────────────────────

    # OPEN HAND: all 5 extended
    if thumb and index and middle and ring and pinky:
        return "OPEN_HAND"

    # FIST: no fingers extended
    if not any([thumb, index, middle, ring, pinky]):
        return "FIST"

    # THUMBS_UP: only thumb up, others curled, thumb pointing up (low y)
    if thumb and not index and not middle and not ring and not pinky:
        if lm[THUMB_TIP][1] < lm[WRIST][1]:
            return "THUMBS_UP"
        else:
            return "THUMBS_DOWN"

    # POINTING: only index extended
    if index and not middle and not ring and not pinky:
        return "POINTING"

    # PEACE / VICTORY: index + middle only
    if index and middle and not ring and not pinky:
        return "PEACE"

    # OK: pinch + middle/ring/pinky up
    if pinch and middle and ring and pinky:
        return "OK"

    # ROCK / HORNS: index + pinky, middle + ring down
    if index and pinky and not middle and not ring:
        return "ROCK"

    # CALL_ME (Shaka): thumb + pinky only
    if thumb and pinky and not index and not middle and not ring:
        return "CALL_ME"

    # THREE: index + middle + ring
    if index and middle and ring and not pinky:
        return "THREE"

    # FOUR: all except thumb
    if index and middle and ring and pinky and not thumb:
        return "FOUR"

    # PINCH: thumb and index close, rest curled
    if pinch and not middle and not ring and not pinky:
        return "PINCH"

    return "NONE"