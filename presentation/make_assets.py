"""Build the images and numbers the slide deck uses, from the Roboflow export and the trained model.

Run with the ml/.venv Python after ml/yolo/train.py. Writes presentation/assets/ (images + data.json).
"""

import csv
import json
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "ml" / "data" / "roboflow-posture-yolo"
RUN = ROOT / "ml" / "yolo" / "runs" / "posture"
OUT = Path(__file__).resolve().parent / "assets"
POSTURES = ["good", "forward_head", "head_down", "side_lean"]
CLASS_COLORS = {  # hex, shared with build_deck.js
    "good": "0F7C78", "forward_head": "E4572E", "head_down": "D99A2B", "side_lean": "3A7CA5", "phone": "8E4585",
}
PREDICT_CONF = 0.25


def bgr(hex_color):
    return tuple(int(hex_color[i:i + 2], 16) for i in (4, 2, 0))


def find_image(split, prefix):
    return next(p for p in sorted((DATA / split / "images").glob(f"{prefix}*")))


def read_labels(image, names):
    h, w = cv2.imread(str(image)).shape[:2]
    boxes = []
    for line in (image.parent.parent / "labels" / f"{image.stem}.txt").read_text().splitlines():
        if line.strip():
            c, x, y, bw, bh = line.split()
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            boxes.append((names[int(c)], None, (x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2)))
    return boxes


def draw(image, boxes, out_name, size=(800, 600)):
    img = cv2.imread(str(image))
    scale = max(img.shape[1] / 640, 1)
    for name, conf, (x1, y1, x2, y2) in boxes:
        color = bgr(CLASS_COLORS[name])
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, color, int(3 * scale))
        text = name if conf is None else f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, 2)
        ty = max(p1[1], th + 8)
        cv2.rectangle(img, (p1[0], ty - th - 8), (p1[0] + tw + 8, ty), color, -1)
        cv2.putText(img, text, (p1[0] + 4, ty - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.9 * scale, (255, 255, 255), 2)
    cv2.imwrite(str(OUT / out_name), cv2.resize(img, size, interpolation=cv2.INTER_AREA))
    return out_name


def predictions(model, image):
    r = model(image, conf=PREDICT_CONF, verbose=False)[0]
    return [(r.names[int(c)], float(p), tuple(float(v) for v in b))
            for c, p, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]


def top_posture(boxes):
    postures = [b for b in boxes if b[0] in POSTURES]
    return max(postures, key=lambda b: b[1] or 1)[0] if postures else "missed"


def training_curve():
    with open(RUN / "results.csv") as f:
        rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(f)]
    return {
        "epoch": [int(float(r["epoch"])) for r in rows],
        "val_map50": [round(float(r["metrics/mAP50(B)"]), 3) for r in rows],
        "train_box_loss": [round(float(r["train/box_loss"]), 3) for r in rows],
        "minutes": round(float(rows[-1]["time"]) / 60, 1),
    }


def main():
    OUT.mkdir(exist_ok=True)
    names = yaml.safe_load((DATA / "data.yaml").read_text())["names"]
    model = YOLO(RUN / "weights" / "best.pt")
    args = yaml.safe_load((RUN / "args.yaml").read_text())

    class_examples = {}
    for p in POSTURES:
        cv2.imwrite(str(OUT / f"class_{p}.jpg"), cv2.resize(cv2.imread(str(find_image("train", f"s1_{p}_"))), (480, 360)))
        class_examples[p] = f"class_{p}.jpg"
    sessions = {}
    for s, split in [("s1", "train"), ("s2", "train"), ("s3", "train"), ("s4", "valid"), ("s5", "test")]:
        image = find_image(split, f"{s}_good_")
        cv2.imwrite(str(OUT / f"session_{s}.jpg"), cv2.resize(cv2.imread(str(image)), (400, 300)))
        sessions[s] = f"session_{s}.jpg"
    annotation = find_image("train", "s3_head_down_171040")
    annotation_example = draw(annotation, read_labels(annotation, names), "annotation_example.jpg")

    test_images = sorted((DATA / "test" / "images").glob("*.jpg"))
    per_image, failures = [], []
    for image in test_images:
        truth = top_posture(read_labels(image, names))
        pred_boxes = predictions(model, image)
        pred = top_posture(pred_boxes)
        per_image.append({"image": image.name, "truth": truth, "pred": pred,
                          "phone_true": any(b[0] == "phone" for b in read_labels(image, names)),
                          "phone_pred": any(b[0] == "phone" for b in pred_boxes)})
        if pred != truth:
            failures.append((image, truth, pred, pred_boxes))
    correct = [i for i, p in zip(test_images, per_image) if p["truth"] == p["pred"]]
    hero = next((i for i, p in zip(test_images, per_image) if p["truth"] == p["pred"] and p["truth"] != "good"),
                correct[0] if correct else test_images[0])
    hero_image = draw(hero, predictions(model, hero), "hero_prediction.jpg", size=(960, 720))
    failure_examples = []
    seen_pairs = set()
    for image, truth, pred, boxes in failures:
        if (truth, pred) not in seen_pairs and len(failure_examples) < 2:
            seen_pairs.add((truth, pred))
            failure_examples.append({"file": draw(image, boxes, f"failure_{len(failure_examples)}.jpg"),
                                     "truth": truth, "pred": pred})

    metrics = model.val(data=str(DATA / "data.yaml"), split="test", conf=0.001, device="cpu", verbose=False,
                        plots=False, project=str(OUT / "_val"), name="test", exist_ok=True)
    per_class = {}
    for i, name in metrics.names.items():
        if i in metrics.box.ap_class_index:
            p, r, ap50, ap = metrics.box.class_result(list(metrics.box.ap_class_index).index(i))
            per_class[name] = {"precision": round(p, 3), "recall": round(r, 3),
                               "map50": round(ap50, 3), "map50_95": round(ap, 3)}

    data = {
        "class_colors": CLASS_COLORS,
        "class_examples": class_examples,
        "sessions": sessions,
        "annotation_example": annotation_example,
        "hero_image": hero_image,
        "failure_examples": failure_examples,
        "split_counts": {s: len(list((DATA / s / "images").glob("*.jpg"))) for s in ["train", "valid", "test"]},
        "test": {
            "map50": round(float(metrics.box.map50), 3), "map50_95": round(float(metrics.box.map), 3),
            "precision": round(float(metrics.box.mp), 3), "recall": round(float(metrics.box.mr), 3),
            "per_class": per_class,
            "posture_correct": sum(p["truth"] == p["pred"] for p in per_image), "posture_total": len(per_image),
            "phone_found": sum(p["phone_true"] and p["phone_pred"] for p in per_image),
            "phone_total": sum(p["phone_true"] for p in per_image),
            "inference_ms": round(metrics.speed["inference"], 1),
            "per_image": per_image,
        },
        "training": {**training_curve(), "model": Path(args["model"]).stem, "imgsz": args["imgsz"],
                     "epochs_limit": args["epochs"], "patience": args["patience"], "batch": args["batch"],
                     "augmentation": {k: args[k] for k in ["mosaic", "hsv_h", "hsv_s", "hsv_v", "translate",
                                                           "scale", "fliplr", "close_mosaic"]}},
    }
    (OUT / "data.json").write_text(json.dumps(data, indent=2))
    print(json.dumps({k: data["test"][k] for k in ["map50", "map50_95", "precision", "recall", "posture_correct",
                                                    "posture_total", "phone_found", "phone_total"]}))


if __name__ == "__main__":
    main()
