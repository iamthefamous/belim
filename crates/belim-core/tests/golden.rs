//! Golden test: detector and landmarks on `reference/test_frame_480.png` against MediaPipe
//! 0.10.21's own BlazePose Full landmarks for that frame (`tools/make_reference.py`).
//!
//! Each pass has its own reference: the detector pass is compared with MediaPipe's static-image
//! result, and the tracking pass with MediaPipe's own tracking pass (video mode, second frame).
//! The frame is a half-length portrait, so the full-body ROI is about 950 px square and reaches
//! far below the frame; one crop pixel is almost 4 frame pixels. The tracking ROI that MediaPipe
//! builds from landmarks 33 and 34 then depends on which heatmap cell those points fall in, and
//! landmark 33 sits on a cell boundary because the crop is centred on it. Rounding-level
//! differences between Belim and MediaPipe move that ROI by several pixels, so the tracking pass
//! is checked on the ROI MediaPipe tracked to, which the reference records. Belim's own tracking
//! pass runs as well: it must skip the detector, and its errors are printed for comparison.
//!
//! Run with `cargo test --test golden -- --nocapture` to see the per-landmark errors.

use belim_core::landmarks::{Landmarker, MIN_POSE_PRESENCE};
use belim_core::pipeline::{LANDMARK_FILE, Pipeline, PipelineConfig};
use belim_core::roi::Roi;
use belim_core::types::{LANDMARK_NAMES, Pose, RgbFrame, lm};
use std::path::{Path, PathBuf};

const WIDTH: f32 = 640.0;
const HEIGHT: f32 = 480.0;
/// Face and shoulders, the landmarks posture is judged on.
const CHECKED: usize = 13;
const MAX_MEAN_PX: f32 = 4.0;
const MAX_PX: f32 = 8.0;
const MAX_SHOULDER_PX: f32 = 6.0;

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn test_frame() -> RgbFrame {
    let img = image::open(repo().join("reference/test_frame_480.png"))
        .expect("reference frame")
        .to_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    assert_eq!((w as f32, h as f32), (WIDTH, HEIGHT));
    RgbFrame::from_rgb(w, h, img.into_raw())
}

fn read_reference(file: &str) -> serde_json::Value {
    let text = std::fs::read_to_string(repo().join("reference").join(file)).expect(file);
    serde_json::from_str(&text).expect(file)
}

/// Normalised [x, y, z, visibility] rows in frame pixels.
fn pixels(rows: &serde_json::Value) -> Vec<[f32; 2]> {
    let rows: Vec<Vec<f32>> = serde_json::from_value(rows.clone()).expect("landmark rows");
    rows.iter().map(|r| [r[0] * WIDTH, r[1] * HEIGHT]).collect()
}

/// MediaPipe's tracking pass: the region it cropped, and the landmarks it found there.
fn tracking_reference() -> (Roi, Vec<[f32; 2]>) {
    let tracked = read_reference("reference_landmarks_tracking.json");
    let rect = |key: &str| tracked["roi"][key].as_f64().expect(key) as f32;
    let roi = Roi {
        cx: rect("x_center") * WIDTH,
        cy: rect("y_center") * HEIGHT,
        side: rect("width") * WIDTH,
        rotation: rect("rotation"),
    };
    (roi, pixels(&tracked["landmarks"]))
}

struct Errors {
    mean: f32,
    max: f32,
    shoulders: f32,
}

/// Print every landmark's error and summarise landmarks 0 to 12.
fn compare(pass: &str, pose: &Pose, reference: &[[f32; 2]]) -> Errors {
    println!("\n{pass}");
    println!(
        "{:>3}  {:<17} {:>15} {:>15} {:>7}",
        "#", "name", "belim (x, y)", "mediapipe", "error"
    );
    let mut errors = Vec::new();
    for (i, (r, name)) in reference.iter().zip(LANDMARK_NAMES).enumerate() {
        let p = pose.point(i);
        let e = (p.x - r[0]).hypot(p.y - r[1]);
        println!(
            "{i:>3}  {name:<17} {:>7.1},{:>7.1} {:>7.1},{:>7.1} {e:>7.2}",
            p.x, p.y, r[0], r[1]
        );
        errors.push(e);
    }
    let checked = &errors[..CHECKED];
    let result = Errors {
        mean: checked.iter().sum::<f32>() / CHECKED as f32,
        max: checked.iter().copied().fold(0.0, f32::max),
        shoulders: errors[lm::LEFT_SHOULDER].max(errors[lm::RIGHT_SHOULDER]),
    };
    println!(
        "landmarks 0-12: mean {:.2} px, max {:.2} px; shoulders {:.2} and {:.2} px",
        result.mean,
        result.max,
        errors[lm::LEFT_SHOULDER],
        errors[lm::RIGHT_SHOULDER]
    );
    result
}

#[test]
fn landmarks_match_mediapipe() {
    let models = repo().join("models");
    let cfg = PipelineConfig {
        tracking: true,
        smoothing: None,
        ..PipelineConfig::default()
    };
    let mut pipeline = Pipeline::load(&models, cfg).expect("pose models");
    let frame = test_frame();
    let detected = pixels(&read_reference("reference_landmarks.json"));
    let (tracking_roi, tracked) = tracking_reference();

    let first = pipeline
        .process(&frame, 0.0)
        .expect("first pass")
        .expect("a person in the first pass")
        .clone();
    assert!(pipeline.timings().detector_ms.is_some());
    let own_roi = pipeline.roi().expect("a tracking ROI after the first pass");
    let own_second = pipeline
        .process(&frame, 0.2)
        .expect("Belim's own second pass")
        .expect("a person in Belim's own second pass")
        .clone();
    assert!(
        pipeline.timings().detector_ms.is_none(),
        "Belim's own second pass tracks without the detector"
    );

    let mut landmarker = Landmarker::load(&models.join(LANDMARK_FILE)).expect("landmark model");
    let mut second = Pose::default();
    let score = landmarker
        .run(&frame, &tracking_roi, &mut second)
        .expect("second pass");
    assert!(score >= MIN_POSE_PRESENCE, "a person in the second pass");

    // Every pass is printed before anything is asserted.
    let passes = [
        (
            "first pass (detector ROI)",
            compare("first pass (detector ROI)", &first, &detected),
        ),
        (
            "second pass (MediaPipe's tracking ROI)",
            compare("second pass (MediaPipe's tracking ROI)", &second, &tracked),
        ),
    ];
    println!("\nBelim's own tracking ROI {own_roi:?}\nMediaPipe's tracking ROI {tracking_roi:?}");
    compare(
        "Belim's own second pass (its own tracking ROI)",
        &own_second,
        &tracked,
    );
    for (pass, e) in passes {
        assert!(e.mean <= MAX_MEAN_PX, "{pass}: mean error {:.2} px", e.mean);
        assert!(e.max <= MAX_PX, "{pass}: max error {:.2} px", e.max);
        assert!(
            e.shoulders <= MAX_SHOULDER_PX,
            "{pass}: shoulder error {:.2} px",
            e.shoulders
        );
    }
}
