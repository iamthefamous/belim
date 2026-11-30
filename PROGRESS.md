# Belim: progress log

Last updated: 2026-11-30.

Belim is a native Rust tray app that gives posture and break reminders from the webcam. It runs
MediaPipe BlazePose (ONNX, through tract) on the CPU, fully offline. This file tracks progress
against the build plan's milestones M1 to M8.

## Milestone status

| Milestone | Status |
| --- | --- |
| M1 Inference spike | Done |
| M2 Vision core | Code written and unit-tested; golden test and `image`/`bench` CLI not done yet |
| M3 Features, calibration, classifier, temporal logic | Logic done with tests; `camera --print` not done yet |
| M4 Tray app | Tray, menu, notifications, config and single instance work; camera and pipeline not connected yet |
| M5 Sitting timer and break reminders | Timer logic written; not wired into the app; guided stretch not started |
| M6 Data and model loop (`record`, `eval`, `preview`, `ml/`) | Not started |
| M7 Packaging, CI, README | Not started (README is a short placeholder) |
| M8 Measurement report | Not started |

## Done so far

### M1 inference spike
- tract-onnx 0.23.11 loads, optimises and runs both models, including the detector's `Resize`
  op, so the `ort` fallback is not needed for correctness.
- Output shapes match the spec: detector `[1, 2254, 12]` and `[1, 2254, 1]`; landmarks
  `[1, 195]`, `[1, 1]` and `[1, 117]`.
- On the test frame with a naive centre crop: best detection score 0.806, pose-present 0.940.
- Spike code: `crates/belim-core/examples/spike.rs`.

### belim-core (vision and logic, no OS dependencies)
- `anchors.rs`: SSD anchors (2254), checked against MediaPipe's `SsdAnchorsCalculator`.
- `detector.rs`: letterboxed input, XYWH decode, weighted NMS (IoU 0.3), letterbox removal.
- `roi.rs`: rotated ROI from alignment points (side = 2.5 r, rotation to 90°).
- `imgproc.rs`: rotated bilinear warp matching MediaPipe's OpenCV converter, YUYV to RGB
  conversion, integer downscale.
- `landmarks.rs`: 256 px crop, landmark decode, projection to frame pixels, world-landmark rotation.
- `pipeline.rs`: detect, then landmarks, then tracking from auxiliary landmarks 33/34. It re-runs
  the detector when the ROI centre leaves the frame or the ROI side changes by more than 40%.
- `smoothing.rs`: One Euro filter (switchable).
- `inference.rs`: one tract plan per model with a reused input tensor (no unsafe code).
- `features.rs`: all section 10 features plus `head_pitch_ears` for face-only mode; visibility
  gating (full, face-only, uncertain); mirror-safe angles.
- `calibration.rs`: median, 1.4826 x MAD with per-feature floors, at least 30 frames, drift
  monitor (more than 25% for 2 minutes).
- `classifier.rs`: rule classifier with priority order and sensitivity factors; face-only rules.
- `temporal.rs`: sliding window, Unknown above 50% uncertain, Good / BadPending / Alerting with
  0.7 / 0.3 hysteresis. The alert delay counts from the bad-posture onset, plus a cooldown and
  Away after 5 s.
- `session.rs`: sitting timer, away for 3 min resets it, break due, snooze.
- `clock.rs`: `Clock` trait with a system clock and a fake clock.

### belim (desktop app)
- Tray icon drawn in code (green, amber, red, grey, and a hollow ring when paused) with the full
  menu from section 15: status line, Calibrate, Pause 30 min / 1 h, Resume, Take a break now,
  Start guided stretch, Snooze, Sensitivity and Break interval submenus, Open settings file,
  Open data folder, Start at login, About, Quit.
- Notifications through notify-rust (Windows app id and macOS bundle id are set).
- `config.toml` in the platform config dir (Linux: `~/.config/belim/config.toml`). It is created
  with defaults; a missing, mistyped or out-of-range value falls back to its default with a warning.
- Single-instance lock (`std::fs::File::try_lock`, no extra crate). Start at login through
  `auto-launch`.
- Worker thread with a command/event channel. For now it only handles pause and resume and
  reports "waiting for camera".

### Repository
- Public GitHub repo: <https://github.com/iamthefamous/belim> (first commit `13e97f1`).
- Licence: MIT or Apache-2.0. The models are Apache-2.0 (see `models/NOTICE.md`).
- `PROMPT.md` (the local build brief) and the starter-kit zip are git-ignored.

## Tests

- `cargo test --workspace --lib --bins`: 31 passed (27 core, 4 app config), 0 failed. None of
  these tests load the models.
- `cargo clippy --workspace --all-targets -D warnings`: the core crate is clean. The app has 3
  dead-code warnings for items the camera worker will use (`Config::temporal`,
  `Config::breaks`, `Dirs::baseline_file`, the Good/Pending/Alert indicators).
- Golden test (`tests/golden.rs`): not written yet.

## Measurements so far

Measured on an Intel Core i5-1235U, Ubuntu 26.04, `powersave` governor, one thread, release build.

| Model | tract 0.23.11 | ONNX Runtime (Python, 1 thread, same machine) |
| --- | --- | --- |
| Model load and optimise | detector 204 ms, landmarks 137 ms | n/a |
| Detector (224 px) | 62.5 ms | 23.7 ms |
| Landmarks (256 px) | 52.8 ms | 13.4 ms |

At 5 fps with tracking (landmarks only), tract uses about 26% of one core. That is over the 10%
CPU target and the 30 ms latency target. Not investigated yet. Options are profiling tract per
op, or using `ort` for inference (a native library per OS).

RAM, binary size and CPU in the tray app: not measured yet.

## VERIFY results (MediaPipe v0.10.21 sources)

- Anchors, decode order (XYWH, `reverse_output_order: true`), scales of 224, score clipping,
  min score 0.5, weighted NMS at IoU 0.3, ROI rotation formula and the 1.25 scale: match the prompt.
- Detector input: MediaPipe letterboxes with an affine warp (bilinear, black border, value -1
  after normalisation), not a resize then centre. Implemented as the warp.
- Landmark crop border: MediaPipe's default is replicate (edge pixels), not zero. Implemented
  as replicate.
- Crop pixel convention: output pixel u maps to `corner + (u / 256) * edge`, as in OpenCV
  `warpPerspective`; the prompt's `(u + 0.5) / 256` would be about 0.5 px off.
- MediaPipe also refines landmarks with the heatmap output (`RefineLandmarksFromHeatmap`,
  kernel 7). The kit's pruned model drops the heatmap, so Belim skips that step. Its effect will
  show in the golden test.
- tract 0.23 API differences from the prompt: `into_runnable()` returns
  `Arc<TypedRunnableModel>`; tensor access is `to_plain_array_view` / `try_as_plain_ram`.

## Deviations from the prompt

- The app is named Belim (constant `belim_core::APP_NAME`). The crates are `belim-core` and
  `belim`, and the binary is `belim` (not `posture-guard`).
- Linux tray: tray-icon's KSNI backend with a winit 0.30 event loop. tao and libappindicator
  need GTK development headers, which this machine does not have. KSNI works with GNOME's
  AppIndicator extension.
- The repo is the project root (no `posture-guard/` subfolder). `platform` is one file rather
  than a folder per OS.
- `Pose` keeps all 39 model landmarks, so records can include them as the prompt asks.

## Next steps

1. Connect the camera (`nokhwa`, YUYV 640x480) and the pipeline to the worker: real tray status,
   calibration flow, posture alerts, break reminders, pause that releases the camera, retry when
   the camera is busy.
2. Golden test on `reference/test_frame_480.png` (mean error of landmarks 0 to 12 at most 4 px,
   max at most 8 px; a second pass using the tracking ROI). Add the `image` and `bench`
   subcommands.
3. Decide on inference speed: profile tract, or switch to `ort`.
4. `camera --print`, `cameras`, `preview` (minifb), `record`, `eval`; the `ml/` Python workspace;
   `LearnedClassifier`; the parity test.
5. CI (GitHub Actions, 3 OSes), packaging (cargo-packager), full README, `docs/measurements.md`.

## Open questions for the owner

- When to first run the models (the camera connection in step 1 runs them).
- Whether to add a real settings or status window. It needs an OpenGL-based UI library (egui
  with glow), which the build plan says to check first.
- Publishing to crates.io (`belim` and `belim-core` are free) needs the owner's crates.io token.
