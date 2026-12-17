//! The `belim` command line, run as a program. The camera commands are not run: they need a
//! webcam.

use serde_json::{Value, json};
use std::path::{Path, PathBuf};
use std::process::Command;

struct Run {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

impl Run {
    fn json(&self) -> Value {
        serde_json::from_str(&self.stdout)
            .unwrap_or_else(|e| panic!("stdout is not JSON ({e}):\n{}", self.stdout))
    }

    fn assert_no_panic(&self) {
        assert!(
            !self.stderr.contains("panicked"),
            "the program panicked:\n{}",
            self.stderr
        );
    }
}

fn scratch() -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("cli");
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Runs with a home of its own, empty unless the test fills it, so the user's own settings and
/// saved good posture do not matter.
fn belim_in(home: &str, args: &[&str]) -> Run {
    let home = scratch().join(home);
    let out = Command::new(env!("CARGO_BIN_EXE_belim"))
        .args(args)
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", home.join("config"))
        .env("XDG_DATA_HOME", home.join("data"))
        .env_remove("RUST_LOG")
        .env_remove("RUST_BACKTRACE")
        .output()
        .expect("run belim");
    let run = Run {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    };
    run.assert_no_panic();
    run
}

fn belim(args: &[&str]) -> Run {
    belim_in("home", args)
}

fn reference_frame() -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/test_frame_480.png");
    path.to_str().expect("a UTF-8 path").to_string()
}

fn blank_picture(name: &str, width: u32, height: u32) -> String {
    let path = scratch().join(name);
    image::RgbImage::from_pixel(width, height, image::Rgb([40, 40, 40]))
        .save(&path)
        .unwrap();
    path.to_str().expect("a UTF-8 path").to_string()
}

#[test]
fn help_lists_the_subcommands_and_the_hidden_flag() {
    let run = belim(&["--help"]);
    assert_eq!(run.code, Some(0));
    for word in ["image", "bench", "cameras", "camera", "--hidden"] {
        assert!(run.stdout.contains(word), "{word} missing:\n{}", run.stdout);
    }
}

#[test]
fn hidden_is_accepted_when_there_is_no_subcommand() {
    let run = belim(&["--hidden", "--version"]);
    assert_eq!(run.code, Some(0));
    assert!(run.stdout.starts_with("belim "), "{}", run.stdout);
}

#[test]
fn hidden_with_a_subcommand_is_a_usage_error() {
    for args in [
        &["--hidden", "image", "x.png"][..],
        &["--hidden", "bench", "x.png"],
        &["--hidden", "cameras"],
    ] {
        let run = belim(args);
        assert_eq!(run.code, Some(2), "{args:?}");
        assert!(run.stderr.contains("cannot be used with"), "{}", run.stderr);
    }
}

#[test]
fn bench_help_shows_300_as_the_default_number_of_frames() {
    let run = belim(&["bench", "--help"]);
    assert_eq!(run.code, Some(0));
    assert!(run.stdout.contains("[default: 300]"), "{}", run.stdout);
}

#[test]
fn missing_or_malformed_arguments_are_usage_errors() {
    let frame = reference_frame();
    for args in [
        &["image"][..],
        &["bench"],
        &["frobnicate"],
        &["bench", &frame, "--iters", "abc"],
        &["bench", &frame, "--iters", "-1"],
    ] {
        let run = belim(args);
        assert_eq!(run.code, Some(2), "{args:?}: {}", run.stderr);
        assert!(run.stdout.is_empty());
    }
}

#[test]
fn image_json_on_the_reference_frame_has_the_landmarks_and_features() {
    let run = belim(&["image", "--json", &reference_frame()]);
    assert_eq!(run.code, Some(0), "{}", run.stderr);
    let report = run.json();
    assert_eq!(report["width"], 640);
    assert_eq!(report["height"], 480);
    assert!(report["detection_score"].as_f64().unwrap() > 0.5);
    assert!(report["pose_score"].as_f64().unwrap() > 0.5);
    let landmarks = report["landmarks"].as_array().expect("landmarks");
    assert_eq!(landmarks.len(), 33);
    for (i, l) in landmarks.iter().enumerate() {
        assert_eq!(l["index"], i);
        assert!(!l["name"].as_str().unwrap().is_empty());
        for key in ["x", "y", "z", "visibility", "presence"] {
            assert!(l[key].as_f64().unwrap().is_finite(), "landmark {i} {key}");
        }
    }
    assert_eq!(landmarks[0]["name"], "nose");
    for shoulder in [&landmarks[11], &landmarks[12]] {
        assert!((0.0..640.0).contains(&shoulder["x"].as_f64().unwrap()));
        assert!((0.0..480.0).contains(&shoulder["y"].as_f64().unwrap()));
    }
    let features = report["features"].as_object().expect("features");
    assert_eq!(features["mode"], "full");
    for key in [
        "neck_ratio",
        "head_pitch",
        "face_scale",
        "shoulder_width_px",
    ] {
        assert!(features[key].as_f64().unwrap().is_finite(), "{key}");
    }
}

#[test]
fn image_json_without_a_saved_good_posture_has_no_score() {
    let report = belim(&["image", "--json", &reference_frame()]).json();
    assert_eq!(report["label"], "uncertain");
    assert!(report["score"].is_null());
    assert!(report["score_from"].is_null());
    assert!(report["baseline"].is_null());
}

#[test]
fn image_without_json_prints_tables() {
    let run = belim(&["image", &reference_frame()]);
    assert_eq!(run.code, Some(0), "{}", run.stderr);
    for text in [
        "Person found",
        "Landmarks",
        "left_shoulder",
        "Features (mode: full)",
        "Label:",
    ] {
        assert!(run.stdout.contains(text), "{text} missing:\n{}", run.stdout);
    }
}

#[test]
fn image_of_a_missing_file_is_an_error_naming_the_file() {
    let run = belim(&["image", "/nonexistent/frame.png"]);
    assert_eq!(run.code, Some(1));
    assert!(
        run.stderr.contains("reading /nonexistent/frame.png"),
        "{}",
        run.stderr
    );
    assert!(run.stdout.is_empty());
}

#[test]
fn image_of_a_file_that_is_not_a_picture_is_an_error() {
    let path = scratch().join("not-a-picture.png");
    std::fs::write(&path, "plain text").unwrap();
    let run = belim(&["image", path.to_str().unwrap()]);
    assert_eq!(run.code, Some(1));
    assert!(run.stderr.contains("not-a-picture.png"), "{}", run.stderr);
}

#[test]
fn image_of_a_truncated_picture_is_an_error_naming_the_file() {
    let whole = std::fs::read(reference_frame()).unwrap();
    for (name, kept) in [("cut-in-half.png", whole.len() / 2), ("signature.png", 8)] {
        let path = scratch().join(name);
        std::fs::write(&path, &whole[..kept]).unwrap();
        let run = belim(&["image", path.to_str().unwrap()]);
        assert_eq!(run.code, Some(1), "{name}");
        assert!(run.stderr.contains(name), "{name}: {}", run.stderr);
        assert!(run.stdout.is_empty(), "{name}: {}", run.stdout);
    }
}

#[test]
fn image_of_a_picture_that_claims_to_be_enormous_is_refused_without_decoding_it() {
    let mut jpeg = Vec::new();
    image::RgbImage::from_pixel(16, 16, image::Rgb([120, 130, 140]))
        .write_to(
            &mut std::io::Cursor::new(&mut jpeg),
            image::ImageFormat::Jpeg,
        )
        .unwrap();
    let mut at = 2;
    while jpeg[at + 1] != 0xC0 {
        at += 2 + usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
    }
    jpeg[at + 5..at + 9].copy_from_slice(&[0xFF; 4]);
    let path = scratch().join("claims-65535-square.jpg");
    std::fs::write(&path, jpeg).unwrap();
    for args in [
        ["image", path.to_str().unwrap()],
        ["bench", path.to_str().unwrap()],
    ] {
        let run = belim(&args);
        assert_eq!(run.code, Some(1), "{args:?}");
        assert!(
            run.stderr.contains("claims-65535-square.jpg"),
            "{}",
            run.stderr
        );
        assert!(run.stderr.contains("limit"), "{}", run.stderr);
    }
}

#[test]
fn image_of_a_picture_without_a_person_finds_nobody() {
    for (name, w, h) in [("blank-64.png", 64, 64), ("blank-1.png", 1, 1)] {
        let file = blank_picture(name, w, h);
        let report = belim(&["image", "--json", &file]).json();
        assert_eq!(report["width"], w, "{name}");
        assert!(report["detection_score"].is_null(), "{name}");
        assert!(report["pose_score"].is_null(), "{name}");
        assert_eq!(report["landmarks"].as_array().unwrap().len(), 0, "{name}");
        assert!(report["features"].is_null(), "{name}");
        assert_eq!(report["label"], "away", "{name}");
        let text = belim(&["image", &file]);
        assert_eq!(text.code, Some(0), "{name}");
        assert!(text.stdout.contains("Nobody found"), "{}", text.stdout);
    }
}

#[test]
fn bench_of_zero_frames_is_refused() {
    let run = belim(&["bench", &reference_frame(), "--iters", "0"]);
    assert_eq!(run.code, Some(1));
    assert!(
        run.stderr.contains("--iters must be at least 1"),
        "{}",
        run.stderr
    );
}

#[test]
fn bench_of_one_frame_reports_finite_numbers() {
    let run = belim(&["bench", &reference_frame(), "--iters", "1"]);
    assert_eq!(run.code, Some(0), "{}", run.stderr);
    assert!(
        run.stdout
            .contains("1 frames after 3 warm-up frames, tracking off")
    );
    assert!(
        run.stdout.contains("| Total per frame | 1 |"),
        "{}",
        run.stdout
    );
    let throughput = run
        .stdout
        .lines()
        .find_map(|l| l.strip_prefix("Throughput: "))
        .expect("a throughput line");
    let per_second: f64 = throughput
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    assert!(per_second.is_finite() && per_second > 0.0, "{throughput}");
    assert!(!run.stdout.contains("NaN"), "{}", run.stdout);
}

#[test]
fn bench_with_tracking_does_not_time_the_detector() {
    let run = belim(&["bench", &reference_frame(), "--iters", "2", "--track"]);
    assert_eq!(run.code, Some(0), "{}", run.stderr);
    assert!(run.stdout.contains("tracking on"));
    assert!(
        run.stdout.contains("skipped while tracking"),
        "{}",
        run.stdout
    );
    assert!(
        run.stdout.contains("| Landmarks (256 px) | 2 |"),
        "{}",
        run.stdout
    );
}

#[test]
fn bench_of_a_picture_without_a_person_is_an_error() {
    let run = belim(&[
        "bench",
        &blank_picture("bench-blank.png", 64, 64),
        "--iters",
        "1",
    ]);
    assert_eq!(run.code, Some(1));
    assert!(run.stderr.contains("nobody found"), "{}", run.stderr);
}

#[test]
fn bench_of_a_missing_file_is_an_error() {
    let run = belim(&["bench", "/nonexistent/frame.png", "--iters", "1"]);
    assert_eq!(run.code, Some(1));
    assert!(
        run.stderr.contains("reading /nonexistent/frame.png"),
        "{}",
        run.stderr
    );
}

/// Saves `features` as the good posture in the home `home`, and `config` as its settings.
fn save_good_posture(home: &str, features: &Value, config: &str) {
    let home = scratch().join(home);
    let baseline = json!({
        "camera": "",
        "width": 640,
        "height": 480,
        "saved_at": 0,
        "baseline": { "median": features, "spread": vec![0.01; 9], "frames": 10 },
    });
    let data = home.join("data/belim");
    std::fs::create_dir_all(&data).unwrap();
    std::fs::write(data.join("baseline.json"), baseline.to_string()).unwrap();
    let settings = home.join("config/belim");
    std::fs::create_dir_all(&settings).unwrap();
    std::fs::write(settings.join("config.toml"), config).unwrap();
}

#[test]
fn image_compares_the_frame_with_the_saved_good_posture() {
    let frame = reference_frame();
    let features = belim_in("empty-home", &["image", "--json", &frame]).json()["features"].clone();
    save_good_posture("same-posture", &features, "[posture]\nyolo_weight = 0\n");
    let report = belim_in("same-posture", &["image", "--json", &frame]).json();
    assert_eq!(report["label"], "good");
    assert!(report["score"].as_f64().unwrap() > 0.99);
    assert_eq!(report["score_from"], "rules");
    assert!(
        report["baseline"]
            .as_str()
            .unwrap()
            .ends_with("baseline.json")
    );
    let text = belim_in("same-posture", &["image", &frame]);
    assert!(
        text.stdout.contains("compared with the good posture in"),
        "{}",
        text.stdout
    );
}

#[test]
fn image_names_the_posture_that_differs_from_the_saved_one() {
    let frame = reference_frame();
    let mut features =
        belim_in("empty-home", &["image", "--json", &frame]).json()["features"].clone();
    let neck = features["neck_ratio"].as_f64().unwrap();
    features["neck_ratio"] = json!(neck * 2.0);
    save_good_posture("slouching", &features, "[posture]\nyolo_weight = 0\n");
    let report = belim_in("slouching", &["image", "--json", &frame]).json();
    assert_eq!(report["label"], "forward_head");
    assert!(report["score"].as_f64().unwrap() < 0.5);
}

#[test]
fn image_with_yolo_still_scores_the_frame_and_says_where_the_score_came_from() {
    let frame = reference_frame();
    let features = belim_in("empty-home", &["image", "--json", &frame]).json()["features"].clone();
    save_good_posture("with-yolo", &features, "[posture]\nyolo_weight = 0.5\n");
    let report = belim_in("with-yolo", &["image", "--json", &frame]).json();
    let score = report["score"].as_f64().expect("a score");
    assert!((0.0..=1.0).contains(&score), "{score}");
    let from = report["score_from"].as_str().unwrap();
    assert!(from == "rules" || from == "rules + YOLO", "{from}");
}
