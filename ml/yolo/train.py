"""Train YOLO on the Roboflow export, then evaluate the best weights on its test split.

All training settings, including augmentation, are saved to runs/posture/args.yaml.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

RUNS_DIR = Path(__file__).resolve().parent / "runs"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", help="data.yaml of the Roboflow export (YOLOv11 format)")
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, patience=30, device="cpu",
                project=str(RUNS_DIR), name="posture", exist_ok=True)

    best = YOLO(RUNS_DIR / "posture" / "weights" / "best.pt")
    metrics = best.val(data=args.data, split="test", device="cpu",
                       project=str(RUNS_DIR), name="posture-test", exist_ok=True)
    print(f"Test mAP50 {metrics.box.map50:.3f}  mAP50-95 {metrics.box.map:.3f}")
    for i, name in best.names.items():
        if i in metrics.box.ap_class_index:
            p, r, ap50, ap = metrics.box.class_result(list(metrics.box.ap_class_index).index(i))
            print(f"  {name:13s} P {p:.3f}  R {r:.3f}  mAP50 {ap50:.3f}  mAP50-95 {ap:.3f}")


if __name__ == "__main__":
    main()
