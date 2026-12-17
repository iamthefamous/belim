"""Regenerate the golden test's reference files in reference/.

The frame, test_frame_480.png, is scikit-image's `astronaut` sample (NASA photo, public domain)
resized to 480x480 and centred on a 640x480 dark-grey canvas. The landmarks come from MediaPipe
0.10.21's own BlazePose (Full) pipeline, so the Rust port can be checked against them. Landmarks
are normalised [x, y, z, visibility]; x * 640 and y * 480 give pixels.

- reference_landmarks.json: static image mode, a detector pass.
- reference_landmarks_tracking.json: MediaPipe's own tracking pass. In video mode, with landmark
  smoothing off, the same frame is processed twice; the second time MediaPipe skips the detector
  and crops the region it built from the first result's landmarks 33 and 34. The file holds that
  region as `roi` (MediaPipe's normalised rect: x_center, y_center, width, height, rotation) and
  the second result as `landmarks`.

The script runs offline. With these versions it reproduces all three files exactly; `--no-deps`
skips MediaPipe's pins and dependencies that its pose solution does not use (numpy<2, jax,
sentencepiece, sounddevice):

    python3.12 -m venv .ref
    .ref/bin/pip install --no-deps "mediapipe==0.10.21"
    .ref/bin/pip install "numpy==2.5.5" "protobuf==4.25.9" absl-py attrs flatbuffers matplotlib \\
        "opencv-python==5.0.0.93" "scikit-image==0.26.0"
    .ref/bin/python tools/make_reference.py
"""
import json

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.python.solution_base import SolutionBase
from mediapipe.python.solutions import pose as mp_pose
from skimage import data


class TrackingPose(SolutionBase):
    """`mp.solutions.pose.Pose(static_image_mode=False, smooth_landmarks=False)` that also reports
    the region the next frame will be cropped to."""

    def __init__(self):
        super().__init__(
            binary_graph_path=mp_pose._BINARYPB_FILE_PATH,
            side_inputs={
                "model_complexity": 1,
                "smooth_landmarks": False,
                "enable_segmentation": False,
                "smooth_segmentation": True,
                "use_prev_landmarks": True,
            },
            calculator_params={
                "posedetectioncpu__TensorsToDetectionsCalculator.min_score_thresh": 0.5,
                "poselandmarkbyroicpu__tensorstoposelandmarksandsegmentation__ThresholdingCalculator.threshold": 0.5,
            },
            outputs=["pose_landmarks", "pose_rect_from_landmarks"])


def landmarks(result):
    return [[p.x, p.y, p.z, p.visibility] for p in result.pose_landmarks.landmark]


W, H = 640, 480
person = cv2.resize(data.astronaut(), (H, H))          # RGB
frame = np.full((H, W, 3), 40, dtype=np.uint8)
x0 = (W - H) // 2
frame[:, x0:x0 + H] = person
cv2.imwrite("reference/test_frame_480.png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1)
detected = landmarks(pose.process(frame))
json.dump(detected, open("reference/reference_landmarks.json", "w"))

video = TrackingPose()
first = video.process({"image": frame})
assert np.allclose(landmarks(first), detected, atol=1e-5), "the first frame should be a detector pass"
rect = first.pose_rect_from_landmarks
roi = {k: getattr(rect, k) for k in ("x_center", "y_center", "width", "height", "rotation")}
tracked = {"roi": roi, "landmarks": landmarks(video.process({"image": frame}))}
json.dump(tracked, open("reference/reference_landmarks_tracking.json", "w"))
print("wrote reference/test_frame_480.png, reference_landmarks.json, reference_landmarks_tracking.json")
