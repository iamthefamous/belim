"""Export the trained posture YOLO to ONNX for Belim, as models/posture_yolo.onnx.

The input is 640x480, so a 4:3 webcam frame fills it without padding, as in Ultralytics'
predict, which the test-set results come from. The file is AGPL-3.0 like the code that trained
it, so it is git-ignored; Belim uses it only when it is there.
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
TARGET = HERE.parents[1] / "models" / "posture_yolo.onnx"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--weights", default=str(HERE / "runs" / "posture" / "weights" / "best.pt"))
    args = parser.parse_args()

    # Opset 13 like the BlazePose models. Simplifying would need onnxslim, and tract optimises
    # the graph itself when it loads it.
    onnx = YOLO(args.weights).export(format="onnx", imgsz=[480, 640], opset=13, simplify=False, dynamic=False)
    shutil.move(onnx, TARGET)
    print(f"Saved {TARGET}")


if __name__ == "__main__":
    main()
