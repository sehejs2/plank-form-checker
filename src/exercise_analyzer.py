"""Plank-specific form analysis.

Thresholds live in exercises/plank.json (not hardcoded here) so new
exercises can be added later by dropping in another config + analyzer
without touching this scoring logic's shape.
"""

import json
import time
from pathlib import Path

from utils import calculate_angle, vertical_offset

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "exercises" / "plank.json"

# Status constants returned by PlankAnalyzer.analyze(). main.py maps
# these to overlay colors.
STATUS_NO_PERSON = "NO_PERSON"
STATUS_GOOD_FORM = "GOOD FORM"
STATUS_HIPS_SAGGING = "HIPS SAGGING"
STATUS_HIPS_TOO_HIGH = "HIPS TOO HIGH"

# Direction is ambiguous right at the line - small wobble shouldn't flip
# the verdict between "sagging" and "too high" every other frame.
_DIRECTION_DEADZONE_PX = 5


class PlankAnalyzer:
    def __init__(self, config_path=None):
        config_path = config_path or _DEFAULT_CONFIG_PATH
        with open(config_path) as f:
            config = json.load(f)

        self.good_form_min = config["hip_angle"]["good_form_min"]
        self.good_form_max = config["hip_angle"]["good_form_max"]

        self._good_form_streak_start = None  # time.time() when current streak began, or None
        self._held_good_form_seconds = 0.0  # most recently completed/ongoing streak duration

    def analyze(self, landmarks):
        """landmarks: the dict returned by PoseDetector.process(), i.e.
        {"left": {...} or None, "right": {...} or None}.

        Returns a dict: {status, hip_angle, good_form_seconds, side}.
        """
        side_name, side = self._pick_best_side(landmarks)

        if side is None:
            self._reset_streak()
            return {
                "status": STATUS_NO_PERSON,
                "hip_angle": None,
                "good_form_seconds": self._held_good_form_seconds,
                "side": None,
            }

        hip_angle = calculate_angle(side["shoulder"], side["hip"], side["knee"])
        if hip_angle is None:
            self._reset_streak()
            return {
                "status": STATUS_NO_PERSON,
                "hip_angle": None,
                "good_form_seconds": self._held_good_form_seconds,
                "side": None,
            }

        if self.good_form_min <= hip_angle <= self.good_form_max:
            status = STATUS_GOOD_FORM
        else:
            offset = vertical_offset(side["hip"], side["shoulder"], side["ankle"])
            if offset > _DIRECTION_DEADZONE_PX:
                status = STATUS_HIPS_SAGGING  # hip sits below the shoulder-ankle line
            else:
                status = STATUS_HIPS_TOO_HIGH  # hip sits above the shoulder-ankle line

        self._update_streak(status)

        return {
            "status": status,
            "hip_angle": hip_angle,
            "good_form_seconds": self._held_good_form_seconds,
            "side": side_name,
        }

    @staticmethod
    def _pick_best_side(landmarks):
        """Prefer whichever side MediaPipe actually saw; if both are
        visible (person facing the camera at an angle), either works
        equally well for a side-on plank, so just take the left."""
        if landmarks.get("left") is not None:
            return "left", landmarks["left"]
        if landmarks.get("right") is not None:
            return "right", landmarks["right"]
        return None, None

    def _update_streak(self, status):
        now = time.time()
        if status == STATUS_GOOD_FORM:
            if self._good_form_streak_start is None:
                self._good_form_streak_start = now
            self._held_good_form_seconds = now - self._good_form_streak_start
        else:
            self._reset_streak()

    def _reset_streak(self):
        self._good_form_streak_start = None
        self._held_good_form_seconds = 0.0
