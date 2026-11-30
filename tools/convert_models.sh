#!/usr/bin/env bash
# Rebuild models/pose_detection.onnx and models/pose_landmark_full.onnx from MediaPipe's own
# BlazePose .tflite files. Run from the kit root on macOS, Linux, WSL or Git Bash.
# Needs Python 3.12. Uses two virtual environments because TensorFlow's protobuf
# version breaks MediaPipe 0.10.21 when both are installed together.
set -euo pipefail

PY=${PY:-python3.12}
WORK=${WORK:-.convert}
mkdir -p "$WORK" models

# 1. MediaPipe 0.10.21 still ships the BlazePose .tflite files inside the wheel.
#    (0.10.30+ removed mp.solutions and no longer bundles them.)
$PY -m venv "$WORK/mp"
"$WORK/mp/bin/python" -m pip install -q "mediapipe==0.10.21"
MP_DIR=$("$WORK/mp/bin/python" -c "import mediapipe, os; print(os.path.dirname(mediapipe.__file__))")
cp "$MP_DIR/modules/pose_detection/pose_detection.tflite" "$WORK/"
cp "$MP_DIR/modules/pose_landmark/pose_landmark_full.tflite" "$WORK/"

# 2. Conversion environment.
$PY -m venv "$WORK/conv"
"$WORK/conv/bin/python" -m pip install -q "tensorflow-cpu==2.21.0" "tf2onnx==1.17.0" "onnx==1.22.0" onnxruntime numpy
export TF_CPP_MIN_LOG_LEVEL=3

# 3. The detector stores weights as sparse tensors + DENSIFY ops, which tf2onnx cannot read.
#    densify_tflite.py replaces them with dense constants (verified: max output diff 0.0).
"$WORK/conv/bin/python" tools/densify_tflite.py "$WORK/pose_detection.tflite" "$WORK/pose_detection_dense.tflite"

# 4. Convert to ONNX (opset 13). Input stays NHWC float32.
"$WORK/conv/bin/python" -m tf2onnx.convert --tflite "$WORK/pose_detection_dense.tflite" \
    --output models/pose_detection.onnx --opset 13
"$WORK/conv/bin/python" -m tf2onnx.convert --tflite "$WORK/pose_landmark_full.tflite" \
    --output "$WORK/pose_landmark_full_all.onnx" --opset 13

# 5. Keep only the outputs the app needs (drops segmentation + heatmap branches).
WORK="$WORK" "$WORK/conv/bin/python" - <<'PYEOF'
import os, onnx.utils
onnx.utils.extract_model(os.path.join(os.environ["WORK"], "pose_landmark_full_all.onnx"), "models/pose_landmark_full.onnx",
                         ["input_1"], ["Identity", "Identity_1", "Identity_4"])
print("pruned landmark model written")
PYEOF

echo "Done. Models in ./models"
