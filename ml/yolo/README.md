# YOLO posture detection

Part of the final project, together with the Belim app: YOLO object detection on a real problem,
and the model Belim's posture classifier is compared with. Classes: `good`, `forward_head`,
`head_down` and `side_lean`, matching `belim-core`'s `Label`, with `leaning_in` folded into
`forward_head`.

This folder uses Ultralytics YOLO, which is AGPL-3.0, so the code here is AGPL-3.0. The Belim app
does not load YOLO and stays MIT or Apache-2.0.

## Reproduce

Run from `ml/yolo/` with the `ml/.venv` environment (Python 3.12, see `requirements.txt`).

1. `python capture.py s6 --target 100 --hold 10`: webcam photos, keys 1-4 pick the posture. It
   pauses after every 10 photos so you can change position before the next hold. Repeat per session
   (s1 to s5 were taken with `--target 8` and no holds; s6 has no `head_down`).
2. `python prelabel.py --valid s4 --test s5`: builds `ml/data/webcam-yolo.zip` with boxes from a
   COCO-pretrained YOLO (the largest person gets the posture class). Splits are by session, so
   near-identical frames never land in both train and test.
3. Upload the zip to Roboflow, check and fix every box, generate a version, export as YOLOv11.
   Version 1 also had a `phone` class; version 2 drops it with Modify Classes.
4. `python train.py <export>/data.yaml`: trains on CPU, then evaluates `best.pt` on the test split.
   Settings, including augmentation, are in `runs/posture/args.yaml`.
5. `python demo.py --source 0`: webcam demo with ByteTrack and bad-posture timers.
6. Slides: from `presentation/`, run `../ml/.venv/bin/python make_assets.py` (numbers and images from
   `best.pt`), then `npm install` and `NODE_PATH=node_modules node build_deck.js <pptx skill>/scripts/apply_theme.js`.
