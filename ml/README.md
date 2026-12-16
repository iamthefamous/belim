# Belim: machine learning notes

This file covers only the vision and machine learning side of Belim: the models, the maths
between a camera frame and a posture label, and the measurements taken so far. The code for
everything here is in `crates/belim-core`.

Posture is judged by rules on top of a pretrained pose model and, when it has been exported, by
the posture YOLO trained in `ml/yolo`; their scores are combined (see Posture score). `ml/.venv`
and `ml/data/` are git-ignored.

## Pipeline

```
frame (640x480 RGB, 5 fps)
  -> pose detector (224 px)        only when there is no tracked person
  -> rotated square ROI
  -> landmark model (256 px crop)  39 landmarks, 2D + world
  -> One Euro smoothing
  -> 9 posture features
  -> rule score vs. the user's baseline        0 to 1
  -> posture score: rules + posture YOLO       YOLO optional, whole frame, every 2 s; one label per frame
  -> temporal filter                           Good / BadPending / Alerting / Away / Unknown
```

After the first detection the detector is skipped: the next ROI comes from the landmark model's
own auxiliary landmarks 33 and 34. The detector runs again when the ROI centre leaves the frame or
the ROI side changes by more than 40% between frames.

## Models

Both are Google's MediaPipe BlazePose models (Apache-2.0), taken from the `mediapipe==0.10.21`
wheel and converted from TFLite to ONNX opset 13. Inference runs on the CPU with
[tract](https://github.com/sonos/tract) 0.23. See `models/NOTICE.md` and
`tools/convert_models.sh`.

| Model | Input | Output used |
| --- | --- | --- |
| `pose_detection.onnx` (11.9 MB) | 224x224x3, range [-1, 1] | 2254 anchors x (12 box and keypoint regressors, 1 score logit) |
| `pose_landmark_full.onnx` (12.5 MB) | 256x256x3, range [0, 1] | 39 x (x, y, z, visibility logit, presence logit), pose-present score, 39 x 3 world coordinates in metres |

The landmark model's segmentation and heatmap outputs were removed in the conversion, so
MediaPipe's heatmap refinement step (`RefineLandmarksFromHeatmap`) is not applied.

The optional posture YOLO (`posture_yolo.onnx`, AGPL-3.0, git-ignored) is the YOLO11n model
fine-tuned in `ml/yolo` and exported by `ml/yolo/export.py`. It sees the whole frame, letterboxed
to 640x480, and has one class per posture. On the test session it names the right posture in 16
of 32 photos but tells good from bad posture in 28 of 32, so Belim uses it for the score and lets
the rules name the posture.

## Formulas

### Detector

- Input: the frame is letterboxed into 224x224 with an affine warp (bilinear, black border).
- Anchors: 2254 SSD anchors, the same as MediaPipe's `SsdAnchorsCalculator`.
- Box decode per anchor $(a_x, a_y)$, with raw outputs $(r_x, r_y, r_w, r_h)$ and scale 224:

$$x = a_x + \frac{r_x}{224}, \qquad y = a_y + \frac{r_y}{224}, \qquad w = \frac{r_w}{224}, \qquad h = \frac{r_h}{224}$$

- Score: $\sigma(\text{logit})$ with the logit clipped first; detections under 0.5 are dropped.
- Weighted non-maximum suppression at IoU 0.3: overlapping boxes are averaged, weighted by score.

### Region of interest

From two alignment points, centre $c$ and scale point $p$ (detector keypoints 0 and 1, or
auxiliary landmarks 33 and 34 when tracking):

$$r = \lVert p - c \rVert, \qquad \text{side} = 2r \times 1.25$$

$$\theta = \operatorname{wrap}_{[-\pi,\pi)}\left(\frac{\pi}{2} - \operatorname{atan2}\big(-(p_y - c_y),\ p_x - c_x\big)\right)$$

The rotation brings the body axis upright in the crop. A crop coordinate $(n_x, n_y)$ in
$[-0.5, 0.5]$ maps back to the frame as:

$$x = c_x + \text{side}\,(n_x\cos\theta - n_y\sin\theta), \qquad y = c_y + \text{side}\,(n_x\sin\theta + n_y\cos\theta)$$

The crop is sampled bilinearly with replicated edge pixels, and crop pixel $u$ maps to
`corner + (u / 256) * edge`, as in OpenCV `warpPerspective`.

### Smoothing

One Euro filter (Casiez et al., CHI 2012) on the x and y of each landmark:

$$\alpha(f_c) = \frac{1}{1 + \dfrac{1}{2\pi f_c\,\Delta t}}, \qquad f_c = f_{\min} + \beta\,\lvert\dot{x}\rvert$$

$$\hat{x}_t = \alpha\,x_t + (1 - \alpha)\,\hat{x}_{t-1}$$

Parameters: $f_{\min} = 1$ Hz, $\beta = 5$, derivative cutoff 1 Hz. Speed is measured in ROI
sides per second, so the parameters do not depend on the camera resolution.

### Posture features

Computed from the 2D landmarks in frame pixels. $S$ is the shoulder width (distance between the
two shoulders). A landmark counts as visible at visibility 0.5 or more.

| Feature | Formula | Meaning |
| --- | --- | --- |
| `neck_ratio` | (shoulder_mid.y − ear_mid.y) / S | Drops when slouching or pushing the head forward |
| `head_pitch` | (nose.y − ear_mid.y) / S | Rises when looking down |
| `face_scale` | \|eye_l − eye_r\| / S | Rises when leaning toward the screen |
| `face_size_abs` | \|eye_l − eye_r\| / frame width | Distance to the screen |
| `shoulder_tilt_deg` | angle of the shoulder line from horizontal | Sideways lean |
| `head_roll_deg` | angle of the eye line from horizontal | Head tilt |
| `lateral_offset` | (nose.x − shoulder_mid.x) / S | Sideways shift of the head |
| `head_pitch_ears` | (nose.y − ear_mid.y) / ear distance | Head pitch when shoulders are hidden |
| `world_forward_head` | mean ear z − mean shoulder z, world metres | Experimental, for evaluation only |

All features are ratios or angles, so they do not depend on resolution. Angles are folded into
(−90°, 90°], so a mirrored frame gives the same value.

Each frame gets a mode from what is visible:

| Mode | Condition | Features trusted |
| --- | --- | --- |
| Full | nose, both eyes, at least one ear, both shoulders | all |
| Face only | face and an ear, but not both shoulders | `face_size_abs`, `head_pitch_ears` |
| Uncertain | anything less | none |

### Calibration

The user sits well for 10 s (after a 3 s delay). Only Full-mode frames are kept, and at least 30
are needed. Per feature:

$$b = \operatorname{median}(x), \qquad \text{spread} = \max\big(1.4826 \cdot \operatorname{median}(\lvert x - b\rvert),\ \text{floor}\big)$$

1.4826 × MAD estimates the standard deviation for normal data and is not thrown off by a few
outlier frames. The floor keeps a very still calibration from giving a spread near zero.

Drift: if the shoulder width or face size stays more than 25% away from the baseline for 2
minutes, the app suggests calibrating again (the camera or chair has moved).

### Rule classifier

Each frame is compared with the baseline $b$. $k$ is the sensitivity factor: Low 1.5, Medium 1.0,
High 0.7. The first matching rule wins.

| Order | Label | Rule (Full mode) | Default threshold $t$ |
| --- | --- | --- | --- |
| 1 | Forward head | `neck_ratio` < b · (1 − t·k) | 0.15 |
| 2 | Leaning in | `face_scale` > b · (1 + t·k) | 0.15 |
| 3 | Head down | `head_pitch` − b > t·k | 0.12 |
| 4 | Side lean | \|`lateral_offset` − b\| > t·k | 0.20 |
| 4 | Side lean | \|`shoulder_tilt_deg` − b\| > t·k | 8° |
| 5 | Good | none of the above | |

In Face-only mode only two rules apply: Leaning in on `face_size_abs` (same threshold), and Head
down on `head_pitch_ears` with threshold 0.12 × 2.5 × k. The 2.5 is there because ear distance is
roughly 0.4 × shoulder width.

### Posture score

Each rule gives a ratio $r$: how far the frame has moved from the baseline towards that posture,
divided by the rule's threshold from the table above. The rule fires when $r > 1$. The rules'
score follows the largest ratio:

$$s_\text{rules} = \operatorname{clamp}\big(1 - \tfrac{1}{2} \max r,\ 0,\ 1\big)$$

so it is 1 at the baseline, 0.5 where a rule fires and 0 at twice the threshold. The posture
YOLO's score is the good class's share of its four class scores, each the highest over all
candidate boxes:

$$s_\text{YOLO} = \frac{p_\text{good}}{p_\text{forward head} + p_\text{good} + p_\text{head down} + p_\text{side lean}}$$

The posture score mixes them with the weight $w$ (`posture.yolo_weight` in the config, default
0.5):

$$s = (1 - w)\, s_\text{rules} + w\, s_\text{YOLO}$$

Below 0.5 the frame is bad. The rules name the bad posture when one of them fires, because they
know the user's baseline and tell leaning in from head forward; otherwise YOLO's highest bad class
names it. If one model cannot judge the frame (the features are unreliable, or every YOLO class
is below 0.25), the other decides alone. Without the YOLO file, or with $w = 0$, the labels are
exactly the rule classifier's. YOLO runs every 2 s and the frames in between reuse its last
score. The window shows the score, 0 to 100, on the camera picture.

### Temporal filter

Per-frame labels are noisy, so alerts come from a 30 s sliding window.

| Rule | Value |
| --- | --- |
| A bad episode starts when the bad fraction of the window reaches | 0.7 |
| It ends when the bad fraction falls below (hysteresis) | 0.3 |
| Notification after bad posture has lasted, counted from its onset | 45 s |
| Good fraction must hold to clear an alert for | 10 s |
| Minimum time between two notifications | 600 s |
| State is Unknown when uncertain frames exceed | 50% of the window |
| State is Away when there has been no pose for | 5 s |

## Benchmarks

Measured on 2026-11-30 on an Intel Core i5-1235U, Ubuntu 26.04, `powersave` governor, one thread,
release build.

| Step | tract 0.23.11 | ONNX Runtime (Python, 1 thread, same machine) |
| --- | --- | --- |
| Model load and optimise | detector 204 ms, landmarks 137 ms | not measured |
| Detector, 224 px | 62.5 ms | 23.7 ms |
| Landmarks, 256 px | 52.8 ms | 13.4 ms |

At 5 fps with tracking (landmark model only), inference uses about 26% of one core. That misses
the project targets of 10% CPU and 30 ms latency; tract is about 2.6 to 3.9 times slower than
ONNX Runtime here.

ONNX conversion check against the original TFLite models (ONNX Runtime, random input):

| Output | Max absolute difference |
| --- | --- |
| Detector | 3.5e-4 |
| Landmarks (crop pixels) | 4.6e-3 |
| Pose-present score | 2e-15 |

On the test frame `reference/test_frame_480.png` with a plain centre crop, the best detection
score is 0.806 and the pose-present score is 0.940.

Posture YOLO, measured on 2026-12-15 on the same laptop and settings: load and optimise 161 ms,
one 640x480 frame 136 ms. Run every 2 s, that is about 7% of one core. Given the same pixels, its
good-posture share matches PyTorch's to within 2e-6 on all 32 test photos.

### Not measured yet

- Landmark accuracy against the MediaPipe reference (`reference/reference_landmarks.json`). The
  planned golden test allows a mean error of 4 px and a maximum of 8 px on landmarks 0 to 12.
- Accuracy of the rules and of the combined posture score. Only the posture YOLO alone has been
  measured (in `ml/yolo`).
- Memory use, and CPU use of the whole app.

## Planned

- `record` and `eval` commands to collect labelled feature rows and score a classifier on them.
- A small learned classifier trained here on the 9 features, exported to ONNX
  (`posture_classifier.onnx`) and compared with the rules.
