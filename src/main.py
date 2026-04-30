"""Application entry point."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import string
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from actions.executor import GestureExecutor
from camera.video_capture import create_capture
from detection.hand_detector import HandDetector
from gestures.classifier import classify_gesture


def _is_finger_up(landmarks, tip_idx: int, pip_idx: int) -> bool:
    """Return True if finger tip is above its PIP joint."""
    return landmarks[tip_idx][1] < landmarks[pip_idx][1]

def _pixel_point(landmarks, idx: int, frame_shape) -> Tuple[int, int]:
    h, w = frame_shape[:2]
    return (int(landmarks[idx][0] * w), int(landmarks[idx][1] * h))


def _build_letter_templates(size: int = 64) -> dict:
    """Build synthetic A-Z templates for quick matching."""
    templates = {}
    for letter in string.ascii_uppercase:
        img = np.zeros((size, size), dtype=np.uint8)
        cv2.putText(
            img,
            letter,
            (6, size - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.0,
            255,
            3,
            cv2.LINE_AA,
        )
        _, img = cv2.threshold(img, 10, 255, cv2.THRESH_BINARY)
        templates[letter] = img
    return templates


def _recognize_letter(canvas: np.ndarray, templates: dict) -> str:
    """Recognize closest alphabet from drawn canvas using template error."""
    points = cv2.findNonZero(canvas)
    if points is None:
        return ""

    x, y, w, h = cv2.boundingRect(points)
    roi = canvas[y : y + h, x : x + w]
    if roi.size == 0:
        return ""

    roi = cv2.resize(roi, (64, 64), interpolation=cv2.INTER_AREA)
    _, roi = cv2.threshold(roi, 10, 255, cv2.THRESH_BINARY)

    best_letter = ""
    best_error = float("inf")
    roi_float = roi.astype(np.float32)
    for letter, template in templates.items():
        err = float(np.mean((roi_float - template.astype(np.float32)) ** 2))
        if err < best_error:
            best_error = err
            best_letter = letter
    return best_letter


def _smooth_point(
    prev_point: Optional[Tuple[int, int]],
    new_point: Tuple[int, int],
    alpha: float = 0.35,
) -> Tuple[int, int]:
    """Apply exponential smoothing to reduce jitter."""
    if prev_point is None:
        return new_point
    x = int((1 - alpha) * prev_point[0] + alpha * new_point[0])
    y = int((1 - alpha) * prev_point[1] + alpha * new_point[1])
    return (x, y)


def run() -> None:
    """Run hand gesture recognition loop."""
    capture = create_capture()
    if not capture.isOpened():
        raise RuntimeError(
            "Could not open camera. Close Zoom/Meet/Teams, allow Windows camera "
            "permission, then update CAMERA_INDEX/CAMERA_FALLBACK_INDEXES in "
            "config/settings.py."
        )

    detector = HandDetector()
    executor = GestureExecutor()
    typed_text = ""
    max_text_length = 40
    templates = _build_letter_templates()

    # ── Slides ──────────────────────────────────────────────
    slides = [None]
    current_slide = 0

    prev_points: dict = {}
    smoothed_points: dict = {}
    is_eraser = False
    color_name = "WHITE"
    current_color = (255, 255, 255)
    palette_colors = [
        ("RED", (0, 0, 255)),
        ("GREEN", (0, 255, 0)),
        ("BLUE", (255, 0, 0)),
        ("YELLOW", (0, 255, 255)),
        ("WHITE", (255, 255, 255)),
        ("CYAN", (255, 255, 0)),
        ("MAGENTA", (255, 0, 255)),
        ("ORANGE", (0, 165, 255)),
        ("PURPLE", (128, 0, 128)),
    ]
    key_to_color = {
        "1": palette_colors[0],
        "2": palette_colors[1],
        "3": palette_colors[2],
        "4": palette_colors[3],
        "5": palette_colors[4],
    }
    recording = False
    writer = None
    window_name = "Hand Gesture Recognition"
    selected_color = palette_colors[4]  # default WHITE
    selected_tile_name = "WHITE"
    palette_items = [
        *palette_colors,
        ("ERASER", None),
    ]
    palette_last_rects = []
    last_palette_select_ts = 0.0
    palette_select_cooldown_s = 0.45
    pinch_hold_frames = 3
    pinch_frames_by_hand: dict = {}

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window_name, 1280, 720)
    cv2.createTrackbar("Brush", window_name, 7, 50, lambda _: None)
    cv2.createTrackbar("Eraser", window_name, 20, 100, lambda _: None)
    cv2.createTrackbar("Opacity", window_name, 70, 100, lambda _: None)

    def _compute_palette_rects(frame_shape):
        h, w = frame_shape[:2]
        palette_w = max(165, int(w * 0.2))
        margin = 12
        gap = 10
        swatch_h = 38
        swatch_w = (palette_w - gap) // 2
        x_left1 = w - palette_w - margin
        x_left2 = x_left1 + swatch_w
        x_right1 = x_left2 + gap
        x_right2 = x_right1 + swatch_w
        y = margin
        rects = []
        for idx, (name, bgr) in enumerate(palette_items):
            col = idx % 2
            if col == 0 and idx != 0:
                y = y + swatch_h + gap
            y1 = y
            y2 = min(h - margin, y1 + swatch_h)
            if col == 0:
                rects.append((name, bgr, (x_left1, y1, x_left2, y2)))
            else:
                rects.append((name, bgr, (x_right1, y1, x_right2, y2)))
            if y + swatch_h > h - margin:
                break
        return rects

    def _draw_palette(frame: np.ndarray) -> None:
        nonlocal palette_last_rects, selected_color, selected_tile_name
        palette_last_rects = _compute_palette_rects(frame.shape)

        if palette_last_rects:
            x1_min = min(rect[0] for _, _, rect in palette_last_rects)
            y1_min = min(rect[1] for _, _, rect in palette_last_rects)
            x2_max = max(rect[2] for _, _, rect in palette_last_rects)
            y2_max = max(rect[3] for _, _, rect in palette_last_rects)

            panel_pad = 12
            title_h = 26
            panel_x1 = max(0, x1_min - panel_pad)
            panel_y1 = max(0, y1_min - panel_pad - title_h)
            panel_x2 = min(frame.shape[1] - 1, x2_max + panel_pad)
            panel_y2 = min(frame.shape[0] - 1, y2_max + panel_pad)

            cv2.rectangle(
                frame,
                (panel_x1 + 3, panel_y1 + 3),
                (panel_x2 + 3, panel_y2 + 3),
                (0, 0, 0),
                -1,
            )
            cv2.rectangle(
                frame,
                (panel_x1, panel_y1),
                (panel_x2, panel_y2),
                (18, 18, 18),
                -1,
            )
            cv2.rectangle(frame, (panel_x1, panel_y1), (panel_x2, panel_y2), (90, 90, 90), 1)
            cv2.putText(
                frame,
                "PALETTE",
                (panel_x1 + 8, panel_y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                "Pinch to select",
                (panel_x1 + 8, panel_y1 + 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (185, 185, 185),
                1,
                cv2.LINE_AA,
            )

            chip_center = (panel_x2 - 22, panel_y1 + 22)
            chip_color = (25, 25, 25) if selected_tile_name == "ERASER" else selected_color[1]
            cv2.circle(frame, chip_center, 14, (220, 220, 220), -1)
            cv2.circle(frame, chip_center, 12, chip_color, -1)
            cv2.circle(frame, chip_center, 14, (45, 45, 45), 1)

        for name, bgr, (x1, y1, x2, y2) in palette_last_rects:
            is_selected = name == selected_tile_name
            cv2.rectangle(frame, (x1, y1), (x2, y2), (55, 55, 55), -1)
            if bgr is not None:
                cv2.rectangle(frame, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), bgr, -1)
            else:
                cv2.rectangle(frame, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), (35, 35, 35), -1)
                cv2.line(frame, (x1 + 10, y1 + 9), (x2 - 10, y2 - 9), (210, 210, 210), 2)
                cv2.line(frame, (x1 + 10, y2 - 9), (x2 - 10, y1 + 9), (110, 110, 110), 2)

            border = (245, 245, 245) if name != "WHITE" else (10, 10, 10)
            if name == "ERASER":
                border = (185, 185, 185)
            cv2.rectangle(frame, (x1, y1), (x2, y2), border, 1)
            if is_selected:
                cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (255, 255, 255), 2)
                cv2.circle(frame, (x2 - 9, y1 + 9), 4, (0, 0, 0), -1)
                cv2.circle(frame, (x2 - 9, y1 + 9), 2, (255, 255, 255), -1)

            label_color = (30, 30, 30) if name in {"WHITE", "YELLOW", "CYAN"} else (240, 240, 240)
            if name == "ERASER":
                label_color = (220, 220, 220)
            cv2.putText(
                frame,
                name[:3],
                (x1 + 6, y2 - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                label_color,
                1,
                cv2.LINE_AA,
            )

    def _on_mouse(event, x, y, flags, param) -> None:
        nonlocal color_name, current_color, is_eraser, selected_color, selected_tile_name
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for name, bgr, (x1, y1, x2, y2) in palette_last_rects:
            if x1 <= x <= x2 and y1 <= y <= y2:
                selected_tile_name = name
                if name == "ERASER":
                    is_eraser = True
                elif bgr is not None:
                    selected_color = (name, bgr)
                    color_name, current_color = name, bgr
                    is_eraser = False
                break

    cv2.setMouseCallback(window_name, _on_mouse)

    def _maybe_select_color_by_gesture(hand, hand_key: str, frame_shape) -> None:
        nonlocal color_name, current_color, is_eraser, selected_color, selected_tile_name, last_palette_select_ts

        thumb = _pixel_point(hand.landmarks, 4, frame_shape)
        index = _pixel_point(hand.landmarks, 8, frame_shape)
        wrist = _pixel_point(hand.landmarks, 0, frame_shape)
        palm = _pixel_point(hand.landmarks, 9, frame_shape)

        pinch_dist = float(np.hypot(thumb[0] - index[0], thumb[1] - index[1]))
        hand_scale = float(np.hypot(wrist[0] - palm[0], wrist[1] - palm[1]))
        pinch_thresh = max(22.0, 0.38 * hand_scale)
        pinch = pinch_dist <= pinch_thresh

        if pinch:
            pinch_frames_by_hand[hand_key] = pinch_frames_by_hand.get(hand_key, 0) + 1
        else:
            pinch_frames_by_hand[hand_key] = 0
            return

        if pinch_frames_by_hand[hand_key] < pinch_hold_frames:
            return

        now = time.time()
        if now - last_palette_select_ts < palette_select_cooldown_s:
            return

        x, y = index
        for name, bgr, (x1, y1, x2, y2) in palette_last_rects:
            if x1 <= x <= x2 and y1 <= y <= y2:
                selected_tile_name = name
                if name == "ERASER":
                    is_eraser = True
                elif bgr is not None:
                    selected_color = (name, bgr)
                    color_name, current_color = name, bgr
                    is_eraser = False
                last_palette_select_ts = now
                pinch_frames_by_hand[hand_key] = 0
                break

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(
                    "Camera opened but frame read failed. Try another camera index "
                    "in config/settings.py."
                )

            frame = cv2.flip(frame, 1)

            # ── Slides: init current slide canvas ───────────────
            if slides[current_slide] is None or slides[current_slide].shape[:2] != frame.shape[:2]:
                slides[current_slide] = np.zeros_like(frame)
            draw_canvas = slides[current_slide]

            brush_size = max(1, cv2.getTrackbarPos("Brush", window_name))
            eraser_size = max(1, cv2.getTrackbarPos("Eraser", window_name))
            opacity = cv2.getTrackbarPos("Opacity", window_name) / 100.0

            hands = detector.detect(frame)
            any_drawing = False

            active_hand_ids: set = set()
            for hand_idx, hand in enumerate(hands):
                gesture = classify_gesture(hand.landmarks)
                action_label = executor.execute(gesture, hand.handedness)
                alphabet = executor.gesture_to_alphabet(gesture)
                hand_id = f"{hand.handedness}-{hand_idx}"
                active_hand_ids.add(hand_id)

                index_up = _is_finger_up(hand.landmarks, 8, 6)
                middle_up = _is_finger_up(hand.landmarks, 12, 10)
                draw_mode = index_up and not middle_up
                eraser_mode = is_eraser or (index_up and middle_up)

                _maybe_select_color_by_gesture(hand, hand_id, frame.shape)

                if draw_mode or eraser_mode:
                    any_drawing = True
                    h, w = frame.shape[:2]
                    x = int(hand.landmarks[8][0] * w)
                    y = int(hand.landmarks[8][1] * h)
                    raw_point = (x, y)
                    smoothed_point = _smooth_point(
                        smoothed_points.get(hand_id), raw_point, alpha=0.35
                    )
                    smoothed_points[hand_id] = smoothed_point
                    point = smoothed_point
                    cv2.circle(frame, point, 8, (0, 255, 255), -1)
                    prev_point = prev_points.get(hand_id)
                    if prev_point is not None:
                        distance = np.hypot(
                            point[0] - prev_point[0], point[1] - prev_point[1]
                        )
                        stroke_size = eraser_size if eraser_mode else brush_size
                        stroke_color = (0, 0, 0) if eraser_mode else current_color
                        if distance > 30:
                            steps = int(distance // 12)
                            for step in range(1, steps + 1):
                                t = step / (steps + 1)
                                ix = int(prev_point[0] + t * (point[0] - prev_point[0]))
                                iy = int(prev_point[1] + t * (point[1] - prev_point[1]))
                                cv2.line(
                                    draw_canvas,
                                    prev_point,
                                    (ix, iy),
                                    stroke_color,
                                    stroke_size,
                                )
                                prev_point = (ix, iy)
                        cv2.line(draw_canvas, prev_point, point, stroke_color, stroke_size)
                    prev_points[hand_id] = point
                else:
                    prev_points[hand_id] = None
                    smoothed_points[hand_id] = None

            if not hands:
                prev_points.clear()
                smoothed_points.clear()
            else:
                for hand_id in list(prev_points.keys()):
                    if hand_id not in active_hand_ids:
                        prev_points.pop(hand_id, None)
                        smoothed_points.pop(hand_id, None)

            frame = cv2.addWeighted(frame, 1.0, draw_canvas, opacity, 0)
            _draw_palette(frame)

            # ── Slide indicator (bottom left) ────────────────────
            slide_text = f"Slide {current_slide + 1}/{len(slides)}"
            cv2.putText(
                frame, slide_text,
                (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, (0, 255, 255), 2, cv2.LINE_AA
            )

            # ── Recording indicator ──────────────────────────────
            if recording:
                cv2.circle(frame, (frame.shape[1] - 20, 20), 8, (0, 0, 255), -1)
                cv2.putText(frame, "REC", (frame.shape[1] - 55, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
                if writer is not None:
                    writer.write(frame)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            # Color keys
            if key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5")):
                color_name, current_color = key_to_color[chr(key)]
                selected_color = (color_name, current_color)
                selected_tile_name = color_name
                is_eraser = False
                continue

            # Eraser toggle
            if key == ord("e"):
                is_eraser = not is_eraser
                selected_tile_name = "ERASER" if is_eraser else selected_color[0]
                continue

            # Screenshot
            if key == ord("p"):
                filename = f"screenshot_slide{current_slide + 1}_{int(time.time())}.png"
                cv2.imwrite(filename, frame)
                print(f"Screenshot saved: {filename}")
                continue

            # Save drawing
            if key == ord("d"):
                filename = f"drawing_slide{current_slide + 1}_{int(time.time())}.png"
                cv2.imwrite(filename, draw_canvas)
                print(f"Drawing saved: {filename}")
                continue

            # Video recording
            if key == ord("v"):
                if recording:
                    recording = False
                    if writer is not None:
                        writer.release()
                        writer = None
                        print("Recording stopped.")
                else:
                    h, w = frame.shape[:2]
                    fps = capture.get(cv2.CAP_PROP_FPS)
                    if fps <= 0:
                        fps = 20.0
                    filename = f"recording_{int(time.time())}.avi"
                    fourcc = cv2.VideoWriter_fourcc(*"XVID")
                    writer = cv2.VideoWriter(filename, fourcc, fps, (w, h))
                    recording = writer.isOpened()
                    if recording:
                        print(f"Recording started: {filename}")
                continue

            # ── Slide controls ───────────────────────────────────
            # N = next slide (new)
            if key == ord("n"):
                slides.append(None)
                current_slide = len(slides) - 1
                prev_points.clear()
                smoothed_points.clear()
                print(f"New slide: {current_slide + 1}")
                continue

            # Right arrow = next existing slide
            if key == 83:  # right arrow
                if current_slide < len(slides) - 1:
                    current_slide += 1
                    prev_points.clear()
                    smoothed_points.clear()
                continue

            # B or Left arrow = previous slide
            if key == ord("b") or key == 81:  # left arrow
                if current_slide > 0:
                    current_slide -= 1
                    prev_points.clear()
                    smoothed_points.clear()
                continue

            # Delete current slide
            if key == ord("x") and len(slides) > 1:
                slides.pop(current_slide)
                current_slide = min(current_slide, len(slides) - 1)
                prev_points.clear()
                smoothed_points.clear()
                print(f"Slide deleted. Now on slide {current_slide + 1}")
                continue

            # Recognize letter
            if key == ord("r"):
                draw_gray = cv2.cvtColor(draw_canvas, cv2.COLOR_BGR2GRAY)
                letter = _recognize_letter(draw_gray, templates)
                if letter:
                    typed_text += letter
                    typed_text = typed_text[:max_text_length]
                draw_canvas[:] = 0
                prev_points.clear()
                smoothed_points.clear()
                continue

            # Clear current slide
            if key == ord("c"):
                typed_text = ""
                draw_canvas[:] = 0
                prev_points.clear()
                smoothed_points.clear()
                continue

            if key == ord(" "):
                typed_text += " "
                typed_text = typed_text[:max_text_length]
                continue

            if key in (8, 127):
                typed_text = typed_text[:-1]

    finally:
        if writer is not None:
            writer.release()
        detector.close()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run()