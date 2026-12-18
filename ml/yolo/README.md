# YOLO posture detection

Part of the final project, together with the Belim app: YOLO object detection on a real problem,
and Belim's second opinion on posture. Classes: `good`, `forward_head`, `head_down` and
`side_lean`, matching `belim-core`'s `Label`, with `leaning_in` folded into `forward_head`.

This folder uses Ultralytics YOLO, which is AGPL-3.0, so the code here and the models it trains are
AGPL-3.0. Belim's code stays MIT or Apache-2.0: it runs the exported model only if
`models/posture_yolo.onnx` is there, and that file is git-ignored.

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
6. `python export.py`: exports `best.pt` to `models/posture_yolo.onnx` (640x480 input) for Belim,
   which then combines its score with the rules' (see `ml/README.md`, Posture score).
7. Slides: from `presentation/`, run `../ml/.venv/bin/python make_assets.py` (numbers and images from
   `best.pt`). The deck is `pitch/index.html`; to rebuild `belim.pptx` from it, run `npm install` and
   `CHROME=<chrome or chromium binary> NODE_PATH=node_modules node build_deck.js` (needs `pdftoppm`).
