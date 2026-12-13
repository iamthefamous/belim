"""Build a YOLO-format dataset from captured photos, with boxes pre-filled for review in Roboflow.

The posture class comes from the folder the photo was captured into. A COCO-pretrained YOLO
supplies the boxes: the largest person gets the posture class, and each cell phone gets `phone`.
Splits are by whole session, so near-identical frames never end up in both train and test.
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

from classes import CLASSES, POSTURES

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COCO_PERSON = 0
COCO_CELL_PHONE = 67


def yolo_line(class_id, xywhn):
    x, y, w, h = (float(v) for v in xywhn)
    return f"{class_id} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"


def label_lines(result, posture):
    boxes = result.boxes
    lines = []
    persons = [i for i, c in enumerate(boxes.cls.tolist()) if int(c) == COCO_PERSON]
    if persons:
        largest = max(persons, key=lambda i: float(boxes.xywh[i][2] * boxes.xywh[i][3]))
        lines.append(yolo_line(CLASSES.index(posture), boxes.xywhn[largest]))
    for i, c in enumerate(boxes.cls.tolist()):
        if int(c) == COCO_CELL_PHONE:
            lines.append(yolo_line(CLASSES.index("phone"), boxes.xywhn[i]))
    return lines, bool(persons)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--valid", nargs="+", required=True, help="sessions for the valid split")
    parser.add_argument("--test", nargs="+", required=True, help="sessions for the test split")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    webcam_dir = DATA_DIR / "webcam"
    out_dir = DATA_DIR / "webcam-yolo"
    sessions = sorted(p.name for p in webcam_dir.iterdir() if p.is_dir())
    unknown = set(args.valid + args.test) - set(sessions)
    if unknown:
        raise SystemExit(f"No captured sessions named {sorted(unknown)}; found {sessions}")
    if out_dir.exists():
        shutil.rmtree(out_dir)

    model = YOLO("yolo11n.pt")
    counts, missing_person = {}, []
    for session in sessions:
        split = "valid" if session in args.valid else "test" if session in args.test else "train"
        (out_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / split / "labels").mkdir(parents=True, exist_ok=True)
        for posture in POSTURES:
            for image in sorted((webcam_dir / session / posture).glob("*.jpg")):
                result = model(image, conf=args.conf, verbose=False)[0]
                lines, has_person = label_lines(result, posture)
                if not has_person:
                    missing_person.append(image.name)
                shutil.copy2(image, out_dir / split / "images" / image.name)
                (out_dir / split / "labels" / f"{image.stem}.txt").write_text("\n".join(lines) + "\n")
                counts[split] = counts.get(split, 0) + 1

    (out_dir / "data.yaml").write_text(
        "train: train/images\nval: valid/images\ntest: test/images\n"
        f"nc: {len(CLASSES)}\nnames: {CLASSES}\n"
    )
    archive = shutil.make_archive(str(out_dir), "zip", out_dir)
    print(f"Images per split: {counts}")
    print(f"No person found, draw the box in Roboflow: {missing_person or 'none'}")
    print(f"Upload this to Roboflow: {archive}")


if __name__ == "__main__":
    main()
