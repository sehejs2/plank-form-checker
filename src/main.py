"""Entry point: captures webcam frames, runs pose detection + plank
analysis on each one, and renders a live skeleton + feedback overlay.

Run from the project root: python src/main.py
Press 'q' or close the window to quit.
"""

import cv2

from pose_detector import PoseDetector
from exercise_analyzer import (
    PlankAnalyzer,
    STATUS_NO_PERSON,
    STATUS_GOOD_FORM,
    STATUS_HIPS_SAGGING,
    STATUS_HIPS_TOO_HIGH,
)

WINDOW_NAME = "Plank Form Checker"
CAMERA_INDEX = 0

# BGR colors (OpenCV convention) per status, used for both the status
# text and a border so feedback is readable at a glance.
_STATUS_COLORS = {
    STATUS_GOOD_FORM: (0, 200, 0),           # green
    STATUS_HIPS_SAGGING: (0, 0, 255),        # red
    STATUS_HIPS_TOO_HIGH: (0, 0, 255),       # red
}

_STATUS_MESSAGES = {
    STATUS_GOOD_FORM: "Good form",
    STATUS_HIPS_SAGGING: "Hips sagging - lift your hips",
    STATUS_HIPS_TOO_HIGH: "Hips too high - lower your hips",
}

_FORM_MESSAGE_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FORM_MESSAGE_SCALE = 1.4
_FORM_MESSAGE_THICKNESS = 3
_BOTTOM_BANNER_HEIGHT = 90


def draw_overlay(frame, result):
    """Draw the form-status banner (bottom, large), an angle/timer
    readout (top-left, small), and a quit hint (top-right) directly
    onto frame in place. Nothing is drawn for the no-person case beyond
    the quit hint, so an empty frame stays uncluttered."""
    height, width = frame.shape[:2]

    cv2.putText(frame, "Press Q to quit", (width - 190, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (200, 200, 200), 1)

    status = result["status"]
    if status == STATUS_NO_PERSON:
        return

    color = _STATUS_COLORS[status]
    message = _STATUS_MESSAGES[status]

    angle_text = f"Hip angle: {result['hip_angle']:.1f} deg ({result['side']})"
    cv2.putText(frame, angle_text, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1)
    timer_text = f"Good form held: {result['good_form_seconds']:.1f}s"
    cv2.putText(frame, timer_text, (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1)

    # Large solid banner across the bottom so the form message reads at a glance.
    banner_top = height - _BOTTOM_BANNER_HEIGHT
    cv2.rectangle(frame, (0, banner_top), (width, height), (0, 0, 0), thickness=-1)

    (text_width, text_height), _ = cv2.getTextSize(
        message, _FORM_MESSAGE_FONT, _FORM_MESSAGE_SCALE, _FORM_MESSAGE_THICKNESS)
    text_x = max((width - text_width) // 2, 10)
    text_y = banner_top + (_BOTTOM_BANNER_HEIGHT + text_height) // 2
    cv2.putText(frame, message, (text_x, text_y), _FORM_MESSAGE_FONT,
                _FORM_MESSAGE_SCALE, color, _FORM_MESSAGE_THICKNESS)

    # Color-coded border as a peripheral-vision cue.
    cv2.rectangle(frame, (0, 0), (width - 1, height - 1), color, thickness=4)


def main():
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            "Could not open webcam. On macOS, check System Settings > Privacy & "
            "Security > Camera and ensure Terminal/your IDE is allowed access."
        )

    detector = PoseDetector()
    analyzer = PlankAnalyzer()
    cv2.namedWindow(WINDOW_NAME)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame from webcam; stopping.")
                break

            frame = cv2.flip(frame, 1)  # mirror so movement matches what you see

            results, landmarks = detector.process(frame)
            detector.draw_landmarks(frame, results)

            analysis = analyzer.analyze(landmarks)
            draw_overlay(frame, analysis)

            cv2.imshow(WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
            # Quit if the user closed the window via its titlebar/close button.
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
