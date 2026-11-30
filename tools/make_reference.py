"""Regenerate reference/test_frame_480.png and reference/reference_landmarks.json.

The frame is scikit-image's `astronaut` sample (NASA photo, public domain) resized to 480x480
and centred on a 640x480 dark-grey canvas. The landmarks come from MediaPipe 0.10.21's own
BlazePose (Full) pipeline, so the Rust port can be checked against them.

    python3.12 -m venv .ref && .ref/bin/pip install "mediapipe==0.10.21" opencv-python-headless scikit-image
    .ref/bin/python tools/make_reference.py
"""
import json

import cv2
import mediapipe as mp
import numpy as np
from skimage import data

W, H = 640, 480
person = cv2.resize(data.astronaut(), (H, H))          # RGB
frame = np.full((H, W, 3), 40, dtype=np.uint8)
x0 = (W - H) // 2
frame[:, x0:x0 + H] = person
cv2.imwrite("reference/test_frame_480.png", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1)
res = pose.process(frame)
lm = [[p.x, p.y, p.z, p.visibility] for p in res.pose_landmarks.landmark]
json.dump(lm, open("reference/reference_landmarks.json", "w"))
print("33 landmarks, normalised [x, y, z, visibility]; x*640 and y*480 give pixels")
