# Plank Form Checker

A computer vision exercise form checker. Uses your laptop's webcam to
detect when you're in a plank position and gives real-time visual
feedback — overlaid directly on the video feed — on whether your hips
are sagging, too high, or in good form, plus a running timer for how
long you've held good form.

Built with OpenCV (webcam capture + display), MediaPipe Pose (body
landmark detection), and NumPy (angle math). Currently supports the
plank; the project is structured so other exercises can be added later
without touching the core analysis pipeline (see `exercises/plank.json`
and `src/exercise_analyzer.py`).

## Setup

From the project root:

```bash
python3 -m venv venv
source venv/bin/activate        # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python src/main.py
```

The first run downloads the MediaPipe pose landmarker model
(`models/pose_landmarker_lite.task`, ~6MB) and caches it locally, so it
needs an internet connection once.

A window will open showing your webcam feed with the pose skeleton and
a color-coded status overlay (green = good form, red = a form issue,
gray = no person detected). Press `q` to quit — this releases the
camera and closes the window cleanly.

**macOS note:** the first time you run this, macOS will prompt for
camera access for Terminal (or whichever app/IDE launched the Python
process). Approve it in the prompt, or under System Settings > Privacy
& Security > Camera if you missed it.

## Project structure

```
src/
  main.py              # webcam loop, drawing, overlay rendering
  pose_detector.py      # MediaPipe Pose wrapper -> landmarks
  exercise_analyzer.py  # plank form scoring logic
  utils.py              # calculate_angle() and other geometry helpers
exercises/
  plank.json             # tunable angle thresholds for the plank
requirements.txt
```
