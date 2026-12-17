# Belim

Belim is a small, native desktop tray app that uses your webcam to give **posture reminders** and
**break reminders**. It compares your sitting posture with your own calibrated baseline, and nudges
you when slouching, leaning in, looking down or leaning sideways has lasted a while. It also reminds
you to take a break after long sitting stretches.

- Native Rust app for Windows, macOS and Linux. No browser engine, no web server.
- Offline and private: no network code, and camera frames never leave memory.
- CPU only. Pose estimation uses Google's MediaPipe BlazePose models (Apache-2.0), run with
  [tract](https://github.com/sonos/tract).
- Optional second opinion: when the posture YOLO from `ml/yolo` is exported to
  `models/posture_yolo.onnx`, its score is combined with the rules' into one posture score.

Belim is a posture reminder, not a medical device. It does not diagnose anything.

> Status: in development (university computer vision final project).

## Repository layout

- `crates/belim-core`: vision pipeline, posture features, classification and timing logic.
- `crates/belim`: the desktop app and CLI.
- `models/`: BlazePose models converted to ONNX, and the optional posture YOLO if exported (see
  `models/NOTICE.md`).
- `ml/`: machine learning notes, and the posture YOLO project in `ml/yolo`.
- `reference/`: the test frame and MediaPipe reference landmarks for the golden test.
- `tools/`: offline scripts that reproduce the model conversion and reference files.

## License

Code: MIT or Apache-2.0, at your option. Models: Apache-2.0 (MediaPipe), see `models/NOTICE.md`.
`ml/yolo` and the posture YOLO model it exports are AGPL-3.0 (Ultralytics) and are not part of the
app's build.
