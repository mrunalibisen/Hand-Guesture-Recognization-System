"""Maps gestures to actions."""


class GestureExecutor:
    """Simple action mapper for demo purposes."""
    GESTURE_TO_ALPHABET = {
        "PINCH": "A",
        "OPEN_PALM": "B",
        "FIST": "C",
    }

    def execute(self, gesture: str, handedness: str) -> str:
        if gesture == "PINCH":
            return f"{handedness}: Select"
        if gesture == "OPEN_PALM":
            return f"{handedness}: Navigate"
        if gesture == "FIST":
            return f"{handedness}: Pause"
        return f"{handedness}: No action"

    def gesture_to_alphabet(self, gesture: str) -> str:
        """Return alphabet label for the detected gesture."""
        return self.GESTURE_TO_ALPHABET.get(gesture, "-")
