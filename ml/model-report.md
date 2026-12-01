---
title: "Belim vision model: options report"
subtitle: "What we can change in the image processing pipeline, how, why, and what each change gives"
date: "1 December 2026"
geometry: margin=2.3cm
fontsize: 11pt
mainfont: "DejaVu Serif"
sansfont: "DejaVu Sans"
monofont: "DejaVu Sans Mono"
colorlinks: true
toc: true
toc-depth: 2
numbersections: true
header-includes:
  - \usepackage{booktabs}
  - \usepackage{tocloft}
  - \setlength{\cftsecnumwidth}{2.2em}
  - \renewcommand{\arraystretch}{1.25}
  - \setlength{\parskip}{0.5em}
---

\newpage

# Summary

Belim turns webcam frames into posture and break reminders. It uses a pretrained pose model
(MediaPipe BlazePose) and a set of hand-written rules that compare each frame with the user's own
calibrated posture. The pipeline works end to end, but two things are missing: it is too slow for
the project's CPU target, and its accuracy has never been measured.

The recommended order of work is:

| # | Change | What it gives | Effort (estimate) |
|:-:|:-------------------|:----------------------------------|:----------|
| 1 | Build the evaluation tools (`record`, `eval`, golden test) | Numbers for every later decision; nothing can be compared without them | 3 to 4 days |
| 2 | Use the calibrated spread in the rules | Thresholds that fit each user, with no new model | 1 day |
| 3 | Switch inference to ONNX Runtime | About 7% of one core instead of 26%, which meets the 10% target | 2 to 3 days |
| 4 | Train a small learned classifier | Likely better accuracy than fixed rules, and a clear experiment for the report | 4 to 6 days |
| 5 | Restore heatmap refinement, or try the lite model | Better landmarks, or more speed | 2 days each |

Sections 4 to 9 describe each option in the same form: what it is, how to do it, why, what it
gives, and its cost or risk. Section 10 lists what should not be done.

Every number marked *measured* comes from this project's own runs. Every other figure is an
expectation that must be measured before it is relied on.

# What we have today

## The pipeline

| Step | What it does |
|:-----------------|:-------------------------------------------------------|
| Capture | 640 x 480 frame, processed at 5 frames per second (1 per second when the user is away) |
| Pose detector | BlazePose detector, 224 px input, 2254 anchors, weighted non-maximum suppression. Only runs when no person is being tracked |
| Region of interest | Rotated square around the person, computed from two alignment points |
| Landmark model | BlazePose "full", 256 px crop, 39 landmarks in 2D plus 3D world coordinates |
| Smoothing | One Euro filter on every landmark |
| Features | 9 ratios and angles (neck ratio, head pitch, face scale, shoulder tilt, and others) |
| Calibration | Median and robust spread (1.4826 x MAD) of each feature over 10 s of good posture |
| Rule classifier | Compares each feature with the calibrated median using fixed thresholds; one label per frame |
| Temporal filter | 30 s sliding window with hysteresis (0.7 to enter, 0.3 to leave), 45 s alert delay, 10 min cooldown |

Both models run on the CPU through the `tract` library, in Rust, with no network access.

## Measurements so far

*Measured* on an Intel Core i5-1235U, Ubuntu 26.04, power-save governor, one thread, release
build (30 November 2026).

| Step | tract 0.23.11 | ONNX Runtime (Python, same machine) |
|:------------------------|:------------------|:------------------|
| Detector, 224 px | 62.5 ms | 23.7 ms |
| Landmarks, 256 px | 52.8 ms | 13.4 ms |
| Model load | 204 ms + 137 ms | not measured |

- At 5 frames per second with tracking, inference takes about 26% of one core.
- The ONNX conversion matches the original TFLite models: the largest difference is 3.5e-4 for
  the detector and 4.6e-3 crop pixels for the landmarks.

## Known gaps

1. **Speed.** 26% of a core is far above the 10% target, and 52.8 ms per frame is above the 30 ms
   latency target.
2. **No accuracy numbers.** There is no labelled posture data, no golden test against the
   MediaPipe reference landmarks, and so no precision, recall or confusion matrix.
3. **The rules ignore the calibrated spread.** Calibration computes how much each feature varies
   for this user, but the classifier only uses the median and the same fixed thresholds for
   everyone.
4. **A front camera cannot see depth well.** "Head forward" is inferred from the neck looking
   shorter in the image, which other movements can also cause.
5. **Heatmap refinement is missing.** The converted landmark model had its heatmap output
   removed, so one accuracy step of the original MediaPipe pipeline is skipped.
6. **Only one person.** The detector keeps the single best detection. A second person in the
   frame can take over the tracking.

# How to read the options

Each option below answers five questions.

- **What:** the change, in one or two sentences.
- **How:** the concrete steps in this code base.
- **Why:** the problem it solves.
- **Gives:** the result to expect, and whether that is measured or an expectation.
- **Cost and risk:** effort, new dependencies, and what could go wrong.

# Speed

## Switch inference to ONNX Runtime

- **What:** run the two ONNX models with ONNX Runtime (through the `ort` Rust crate) instead of
  `tract`.
- **How:** the inference code is already isolated in one file (`inference.rs`) with one plan per
  model and a reused input tensor. Replace that file's implementation, keep its interface, and
  ship the ONNX Runtime library with the app on each operating system.
- **Why:** on this machine ONNX Runtime is 2.6 times faster on the detector and 3.9 times faster
  on the landmark model (*measured*, in Python with one thread).
- **Gives:** the landmark model would take about 13.4 ms per frame. At 5 frames per second that
  is 67 ms of work per second, or about 7% of one core, against 26% today. This meets both the
  10% CPU target and the 30 ms latency target. The figure is calculated from the Python
  measurement and must be confirmed from Rust.
- **Cost and risk:** ONNX Runtime is a native library of tens of megabytes that has to be
  packaged for Windows, macOS and Linux. The app stops being a pure Rust build. The build plan
  already names this as the allowed fallback.

## Use the BlazePose "lite" landmark model

- **What:** replace the "full" landmark model with the smaller "lite" variant from the same
  MediaPipe release.
- **How:** convert `pose_landmark_lite.tflite` with the existing `tools/convert_models.sh`. The
  input and output layout is the same, so no pipeline code changes.
- **Why:** posture features only need the nose, eyes, ears and shoulders, which are large and
  easy to see. They may not need the accuracy of the full model.
- **Gives:** a faster landmark step, with some loss of landmark accuracy. Both the speed gain and
  the accuracy loss are expectations; the evaluation tools in section 7 would measure them.
- **Cost and risk:** low effort. The risk is noisier shoulder landmarks, which feed most
  features. This can be combined with ONNX Runtime.

## Quantise the models

- **What:** convert the model weights from 32-bit floats to 8-bit integers.
- **How:** static quantisation with ONNX Runtime's tools, using a few hundred webcam frames as
  calibration data.
- **Why:** integer arithmetic is faster on CPUs and makes the model files about four times
  smaller.
- **Gives:** an expected further speed-up and smaller downloads (the two models are 24.4 MB
  together today).
- **Cost and risk:** medium effort. Landmark regression models often lose accuracy when
  quantised, and `tract` supports fewer quantised operators. Only worth trying after ONNX Runtime
  is in place and accuracy can be measured.

## Process fewer frames

- **What:** lower the frame rate when posture is stable.
- **How:** the app already drops to 1 frame per second when the user is away. The same idea can
  apply when posture has been "good" for a while: process 2 frames per second, and return to 5
  when a frame looks bad.
- **Why:** posture changes over seconds, not milliseconds, and the alert delay is 45 s.
- **Gives:** CPU use falls in proportion to the frame rate, so 2 frames per second would cost
  about 40% of today's figure. This needs no new dependency.
- **Cost and risk:** low effort. The temporal filter counts frames in a 30 s window, so its
  fractions must stay meaningful at the lower rate. The preview in the window would look choppier.

# Landmark accuracy

## Golden test against MediaPipe

- **What:** an automated test that compares Belim's landmarks with MediaPipe's own output on the
  same image.
- **How:** the reference image and landmarks are already in `reference/`. The test runs the
  pipeline on the image and checks the mean and maximum pixel error of landmarks 0 to 12.
- **Why:** the pipeline re-implements MediaPipe's pre- and post-processing by hand. Without this
  test, a small mistake in the crop or the decoding would go unnoticed.
- **Gives:** a pass or fail guard for every later change, with planned limits of 4 px mean error
  and 8 px maximum.
- **Cost and risk:** half a day. No risk.

## Restore heatmap refinement

- **What:** bring back the landmark model's heatmap output and MediaPipe's refinement step, which
  moves each landmark towards the peak of its heatmap.
- **How:** convert the model again without removing the heatmap output, then implement
  `RefineLandmarksFromHeatmap` (kernel size 7) after landmark decoding.
- **Why:** MediaPipe uses this step, so Belim's landmarks currently differ from the reference.
- **Gives:** landmarks closer to MediaPipe's. The size of the improvement is unknown until the
  golden test exists.
- **Cost and risk:** about two days. The extra output makes inference slightly slower.

## Tune the smoothing

- **What:** choose the One Euro filter parameters from data instead of defaults.
- **How:** record landmark tracks while sitting still and while moving, then pick the minimum
  cutoff and beta that minimise jitter at rest without adding lag in motion.
- **Why:** the current values (minimum cutoff 1 Hz, beta 5) were not tuned for a 5 frames per
  second stream.
- **Gives:** steadier features, so fewer frames flip between labels near a threshold.
- **Cost and risk:** one day. Low risk, but the gain may be small because the temporal filter
  already absorbs most jitter.

# The posture decision

## Use the calibrated spread in the rules

- **What:** judge each feature by how many "spreads" it is away from the user's baseline, instead
  of a fixed percentage.
- **How:** calibration already stores the robust spread $s$ of every feature. Replace a rule such
  as "neck ratio below 85% of baseline" with a z-score:

    $$z = \frac{x - b}{s}, \qquad \text{bad if } |z| > k$$

    where $b$ is the baseline median and $k$ depends on the sensitivity setting.
- **Why:** people differ. Someone who naturally moves a lot gets false alerts from a fixed
  threshold, and someone who sits very still can slouch without crossing it.
- **Gives:** thresholds that adapt to each user and each camera position, using data the app
  already collects. No new model and no extra CPU.
- **Cost and risk:** one day. The spread comes from only 10 s of sitting still, so it can be too
  small; the existing per-feature floors protect against that and may need retuning.

## Train a small learned classifier

- **What:** replace or support the rules with a small model trained on labelled feature vectors.
- **How:**
    1. Record sessions with the planned `record` command: the 9 features, the baseline and a
       label for each posture (good, head forward, leaning in, head down, side lean).
    2. Train in Python in the `ml/` folder. Start with logistic regression and gradient-boosted
       trees; try a two-layer neural network only if they fall short.
    3. Use baseline-relative inputs (the difference or ratio to the calibrated median), so the
       model works for a new person.
    4. Export to ONNX as `posture_classifier.onnx`. The config file already has a switch for a
       learned classifier.
- **Why:** rules look at one feature at a time. A model can combine them, for example a shorter
  neck together with a larger face means leaning in, not slouching.
- **Gives:** an expected gain in per-frame accuracy, and a real experiment for the project
  report: rules against a learned model on the same test set.
- **Cost and risk:** four to six days, most of it collecting data. The main risk is overfitting
  to one person. Split the data by person, not by frame, and report results on people the model
  has not seen.

## A temporal model

- **What:** classify a short window of frames instead of single frames.
- **How:** feed the last 5 to 10 s of features into a one-dimensional convolutional network or a
  small recurrent network.
- **Why:** a slouch develops gradually, and a single frame cannot distinguish reaching for a cup
  from a lasting posture.
- **Gives:** possibly fewer false alerts. The existing 30 s window with hysteresis already
  handles most of this, so the extra gain may be small.
- **Cost and risk:** high. It needs much more labelled data and is harder to explain. Not
  recommended before the simple classifier has been evaluated.

## Use depth for "head forward"

- **What:** use the landmark model's 3D world coordinates to measure how far the ears are in
  front of the shoulders.
- **How:** the feature `world_forward_head` is already computed (mean ear depth minus mean
  shoulder depth, in metres) but is not used in any rule. Evaluate it against labelled data, then
  add it to the rules or the learned classifier.
- **Why:** forward head posture is a movement towards the camera, which a 2D image shows only
  indirectly.
- **Gives:** a direct measure of the most common bad posture, if the depth estimate proves
  reliable.
- **Cost and risk:** low effort to evaluate. Depth from a single camera is the least accurate
  output of the model, so it may be too noisy to use alone.

## Head pose from face landmarks

- **What:** estimate the head's pitch, yaw and roll angles from a dense face landmark model.
- **How:** add MediaPipe Face Mesh (468 points), and solve for the head rotation from a set of
  face points with a perspective-n-point solver.
- **Why:** the current head pitch is a ratio of nose and ear heights, which also changes when the
  user turns their head.
- **Gives:** true head angles in degrees, and a cleaner "looking down" signal.
- **Cost and risk:** a third model to run on every frame, which works against the CPU target.
  Only worth considering after the speed problem is solved.

# Evaluation and data

Nothing above can be compared without measurements, so this work comes first.

## Recording and evaluation tools

- **What:** two commands: `record` saves features and labels from a live session, and `eval`
  replays a recording through a classifier and prints the scores.
- **How:** recordings hold only numbers (features, landmarks, labels and timestamps). Camera
  frames are never written to disk, which keeps the app's privacy promise.
- **Why:** it makes every change in this report testable and repeatable.
- **Gives:** the project's first accuracy numbers.
- **Cost and risk:** three to four days. No risk.

## What to measure

| Level | Metric | Why it matters |
|:-----------|:------------------------------|:------------------------------------|
| Landmarks | Mean and maximum pixel error against MediaPipe | Checks the pipeline itself |
| Frame | Precision, recall and F1 per posture; confusion matrix | Compares rules with a learned model |
| Alert | False alerts per hour; missed slouch episodes; delay until the alert | What the user actually experiences |
| System | CPU use, memory, time per frame | The project's performance targets |

Alert-level metrics matter most. A classifier with good per-frame accuracy can still annoy the
user if its mistakes cluster together and trigger alerts.

## A small dataset protocol

- At least 5 people, each recording 2 sessions on different days.
- Per session: calibration, then each posture held for 30 s, repeated 3 times, in random order.
- Vary the conditions: daylight and lamp light, a laptop camera and an external camera, with and
  without glasses.
- Split by person for training and testing, so that test results reflect new users.

# Robustness

| Problem | What | How | Gives |
|:-----------|:-----------------|:------------------------------|:------------------|
| Second person in view | Keep tracking the user | Prefer the detection closest to the previous region of interest, or the largest one | No takeover by a passer-by |
| Poor lighting | Detect unusable frames | Check mean brightness and landmark visibility; show "too dark" instead of a wrong label | Honest status instead of false alerts |
| Camera moved | Already handled | The drift monitor suggests recalibrating after 2 minutes at more than 25% change | Baseline stays valid |
| Shoulders out of view | Already handled | Face-only mode uses two face features | Still works on a close camera |
| Leaning during calibration | Already handled | Calibration is refused when the shoulders or head are tilted | A trustworthy baseline |

# New capabilities from the same model

These use landmarks the pipeline already produces, so they add little or no CPU cost.

- **Distance to the screen.** The face size feature already tracks how close the user sits. A
  separate "too close to the screen" reminder would address eye strain rather than posture.
- **Guided stretches.** The landmark model also returns elbows, wrists and hips. A stretch can be
  checked ("raise both arms", "tilt your head to the left") and counted when done correctly. The
  menu entry exists, but the feature is not built.
- **Break detection.** Being away for 3 minutes already counts as a break. Standing up could be
  detected as well, from the shoulders rising in the frame.
- **Trends.** Per-minute summaries of time in each posture would show when in the day posture
  gets worse. The configuration already has an opt-in switch for these logs.

# Alternative pose models

| Model | Landmarks | Licence | Fit for Belim |
|:-------------|:-------------|:-----------|:----------------------------------------|
| BlazePose full (current) | 33 body + 6 auxiliary, 2D and 3D | Apache-2.0 | Works today; has ears, eyes and tracking built in |
| BlazePose lite | Same | Apache-2.0 | Drop-in replacement; expected faster, less accurate |
| BlazePose heavy | Same | Apache-2.0 | More accurate, but slower; wrong direction for the CPU target |
| MoveNet Lightning | 17 body points, 2D only | Apache-2.0 | Has nose, eyes, ears and shoulders, so the 2D features would work. No 3D output, and the pre- and post-processing would need rewriting |
| YOLO pose models | 17 body points, 2D only | AGPL-3.0 for the common implementation | The licence conflicts with this project's MIT or Apache-2.0 licence |
| Face Mesh | 468 face points | Apache-2.0 | An addition for head angles, not a replacement |

Staying with BlazePose is the recommendation. The pipeline around it is already written and
checked against MediaPipe's source, and the measured problem is the inference library, not the
model. Speed and accuracy figures for the alternatives were not measured in this project and
should be measured before any switch.

# What not to do

- **No cloud inference.** Sending frames to a server would break the offline and privacy
  guarantees that the product is built on.
- **No GPU requirement.** The app must run on an ordinary laptop CPU.
- **No recording of images for training.** Features and labels are enough for the classifier, and
  keep the dataset free of personal images.
- **No medical claims.** The model estimates sitting posture from a webcam. It does not diagnose
  anything, and accuracy numbers should be reported as agreement with labelled postures, not as
  health outcomes.
- **No larger models before measuring.** A heavier model costs CPU on every frame for a gain
  nobody has measured.

\newpage

# Recommended plan

| Step | Work | Result |
|:-:|:------------------------------|:------------------------------------------|
| 1 | Golden test, `record` and `eval` | Landmark error and the first accuracy numbers for the current rules |
| 2 | Collect the dataset | Labelled sessions from at least 5 people |
| 3 | Spread-based rules | Measured against the fixed rules on the same data |
| 4 | ONNX Runtime | CPU use measured against the 10% target |
| 5 | Learned classifier | Rules against model, tested on unseen people |
| 6 | Heatmap refinement or lite model | Chosen by what steps 1 to 5 show: more accuracy, or more speed |

Steps 1 and 2 turn every later step into a measured comparison, which is also what a project
report needs: a baseline, a change, and the difference between them.
