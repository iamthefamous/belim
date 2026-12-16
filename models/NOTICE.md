# Model notice

`pose_detection.onnx` and `pose_landmark_full.onnx` are format conversions of Google's
MediaPipe BlazePose models (`pose_detection.tflite`, `pose_landmark_full.tflite`) taken from the
`mediapipe==0.10.21` Python wheel. MediaPipe is licensed under the Apache License 2.0.

Changes made: sparse detector weights densified (no numeric change), converted from TFLite to
ONNX opset 13 with tf2onnx 1.17.0, and the landmark model's segmentation and heatmap outputs
removed. See `tools/convert_models.sh`.

| File | Input | Outputs kept |
| --- | --- | --- |
| pose_detection.onnx (11.9 MB) | `input_1` [1, 224, 224, 3] NHWC float32, range [-1, 1] | `Identity` [1, 2254, 12] box + keypoint regressors; `Identity_1` [1, 2254, 1] score logits |
| pose_landmark_full.onnx (12.5 MB) | `input_1` [1, 256, 256, 3] NHWC float32, range [0, 1] | `Identity` [1, 195] = 39 x (x, y, z, visibility logit, presence logit) in crop pixels; `Identity_1` [1, 1] pose-present score (already 0..1); `Identity_4` [1, 117] = 39 x 3 world coordinates in metres |

Operators used: detector = Add, Clip, Concat, Conv, DepthToSpace, Pad, Reshape, Resize, Transpose;
landmark = Add, Clip, Conv, MaxPool, Pad, Reshape, Sigmoid, Transpose.

Checked against the original TFLite models with ONNX Runtime on random input: detector max
abs diff 3.5e-4, landmarks max abs diff 4.6e-3 (crop pixels), pose score diff 2e-15.

## Optional: posture YOLO

`posture_yolo.onnx` is not in this repository. It is our posture detector from `ml/yolo`
(YOLO11n fine-tuned with Ultralytics), made with `python export.py` there. Models trained with
Ultralytics are AGPL-3.0, so the file is git-ignored and never shipped with the MIT or Apache-2.0
code. Belim runs without it; when the file is present, its score is combined with the rules'.

| File | Input | Output |
| --- | --- | --- |
| posture_yolo.onnx (10.1 MB) | `images` [1, 3, 480, 640] NCHW float32, RGB in [0, 1], letterboxed with grey 114 | `output0` [1, 8, 6300]: per candidate box cx, cy, w, h, then sigmoid scores for forward_head, good, head_down, side_lean |
