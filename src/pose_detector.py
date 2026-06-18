"""Wraps MediaPipe Pose: turns a raw BGR frame into the landmarks needed
for exercise analysis, plus the raw result for skeleton drawing.

Uses MediaPipe's newer Tasks API (mediapipe.tasks.python.vision) rather
than the legacy mp.solutions.pose API: current MediaPipe builds for
this platform/Python version no longer ship mp.solutions at all, so
PoseLandmarker is the only option going forward.
"""

import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# The Tasks API needs a model bundle on disk; it's not bundled with the
# pip package, so we download it once on first run and cache it here.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_MODEL_PATH = _PROJECT_ROOT / "models" / "pose_landmarker_lite.task"
_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
)

# Standard 33-point MediaPipe Pose landmark indices, stable across API
# versions. https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker
_SIDE_LANDMARK_INDICES = {
    "left": {"shoulder": 11, "hip": 23, "knee": 25, "ankle": 27},
    "right": {"shoulder": 12, "hip": 24, "knee": 26, "ankle": 28},
}

# Bone connections for drawing the full skeleton (all 33 landmarks),
# matching vision.PoseLandmarksConnections.POSE_LANDMARKS.
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10), (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (17, 19), (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
]

DEFAULT_MIN_VISIBILITY = 0.5


def _ensure_model_downloaded():
    if _MODEL_PATH.exists():
        return
    _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading pose landmarker model to {_MODEL_PATH} (one-time, ~6MB)...")
    urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)


class PoseDetector:
    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5,
                 min_visibility=DEFAULT_MIN_VISIBILITY):
        _ensure_model_downloaded()

        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(_MODEL_PATH)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self.min_visibility = min_visibility
        self._start_time = time.perf_counter()

    def process(self, frame_bgr):
        """Run pose detection on a BGR frame.

        Returns (result, landmarks) where:
          - result is the raw PoseLandmarkerResult (for drawing), or
            None if nothing was detected.
          - landmarks is a dict like {"left": {...}, "right": {...}} with
            pixel-coordinate (x, y) points for shoulder/hip/knee/ankle on
            each side, or None for a side whose joints aren't visible
            enough to trust.
        """
        height, width = frame_bgr.shape[:2]
        frame_rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])  # BGR -> RGB
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        timestamp_ms = int((time.perf_counter() - self._start_time) * 1000)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.pose_landmarks:
            return None, {"left": None, "right": None}

        all_landmarks = result.pose_landmarks[0]  # first (only) detected person
        landmarks = {
            side: self._extract_side(all_landmarks, indices, width, height)
            for side, indices in _SIDE_LANDMARK_INDICES.items()
        }
        return result, landmarks

    def _extract_side(self, all_landmarks, indices, width, height):
        points = {}
        for joint_name, idx in indices.items():
            lm = all_landmarks[idx]
            if lm.visibility < self.min_visibility:
                return None  # missing/low-confidence joint invalidates this whole side
            points[joint_name] = (lm.x * width, lm.y * height)
        return points

    def draw_landmarks(self, frame_bgr, result):
        """Draw the full pose skeleton onto frame_bgr in place."""
        if result is None or not result.pose_landmarks:
            return

        height, width = frame_bgr.shape[:2]
        landmarks = result.pose_landmarks[0]
        points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]

        for start_idx, end_idx in POSE_CONNECTIONS:
            cv2.line(frame_bgr, points[start_idx], points[end_idx], (0, 255, 0), 2)
        for point in points:
            cv2.circle(frame_bgr, point, 4, (0, 140, 255), -1)

    def close(self):
        self._landmarker.close()
