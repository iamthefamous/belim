//! Command-line tools: run the pipeline on an image, time it, list cameras, and watch the
//! camera without the tray or the window.

use crate::camera;
use crate::config::{Config, Dirs};
use crate::worker::{self, FrameReport, Score, SharedPreview, Status, WorkerEvent};
use anyhow::{Context, Result, bail};
use belim_core::classifier::{Label, RuleClassifier};
use belim_core::features::{self, FEATURE_NAMES, Features};
use belim_core::pipeline::{Pipeline, PipelineConfig};
use belim_core::types::{LANDMARK_NAMES, Pose, RgbFrame};
use clap::Subcommand;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::{Duration, Instant};

#[derive(Subcommand)]
pub enum Command {
    /// Run the pose pipeline on one image and print the landmarks, features and posture label.
    Image {
        file: PathBuf,
        /// Print JSON instead of tables.
        #[arg(long)]
        json: bool,
    },
    /// Time the pose pipeline on one image and report memory use.
    Bench {
        file: PathBuf,
        #[arg(long, default_value_t = 300)]
        iters: usize,
        /// Keep the tracked region between frames, so the detector runs only once.
        #[arg(long)]
        track: bool,
    },
    /// List the cameras and the formats they offer.
    Cameras,
    /// Watch the camera without the tray or the window. Ctrl-C stops it.
    Camera {
        /// Camera to use instead of the one in the settings.
        #[arg(long)]
        index: Option<u32>,
        /// Print the posture state once per second.
        #[arg(long)]
        print: bool,
    },
}

pub fn run(command: Command) -> Result<()> {
    match command {
        Command::Image { file, json } => image(&file, json),
        Command::Bench { file, iters, track } => bench(&file, iters, track),
        Command::Cameras => cameras(),
        Command::Camera { index, print } => watch(index, print),
    }
}

/// Largest picture side that is decoded, pixels.
const MAX_IMAGE_SIDE: u32 = 8192;
/// Most memory one picture may take while it is decoded. Without a cap, a small crafted file
/// can claim gigabytes.
const MAX_IMAGE_ALLOC: u64 = 256 * 1024 * 1024;

/// Decode a picture file, refusing one larger than [`MAX_IMAGE_SIDE`] or [`MAX_IMAGE_ALLOC`]
/// before its pixels are allocated.
pub fn open_image(file: &Path) -> Result<image::DynamicImage> {
    let decode = || -> Result<image::DynamicImage> {
        let mut reader = image::ImageReader::open(file)?.with_guessed_format()?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(MAX_IMAGE_SIDE);
        limits.max_image_height = Some(MAX_IMAGE_SIDE);
        limits.max_alloc = Some(MAX_IMAGE_ALLOC);
        reader.limits(limits);
        Ok(reader.decode()?)
    };
    decode().with_context(|| format!("reading {}", file.display()))
}

/// A picture file as an RGB frame, decoded by [`open_image`].
pub fn read_frame(file: &Path) -> Result<RgbFrame> {
    let img = open_image(file)?.into_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Ok(RgbFrame::from_rgb(w, h, img.into_raw()))
}

fn load_pipeline(models_dir: &Path, cfg: PipelineConfig) -> Result<Pipeline> {
    Pipeline::load(models_dir, cfg)
        .with_context(|| format!("loading the pose models from {}", models_dir.display()))
}

/// "rules", "YOLO" or "rules + YOLO".
fn score_source(score: &Score) -> &'static str {
    match (score.from_rules, score.from_yolo) {
        (true, true) => "rules + YOLO",
        (true, false) => "rules",
        _ => "YOLO",
    }
}

#[derive(Serialize)]
struct LandmarkReport {
    index: usize,
    name: &'static str,
    x: f32,
    y: f32,
    z: f32,
    visibility: f32,
    presence: f32,
}

#[derive(Serialize)]
struct ImageReport {
    file: PathBuf,
    width: usize,
    height: usize,
    detection_score: Option<f32>,
    pose_score: Option<f32>,
    /// Frame pixels; `z` is on the same scale as `x`.
    landmarks: Vec<LandmarkReport>,
    features: Option<Features>,
    label: Label,
    /// Posture score from 0 to 1; below 0.5 is bad posture.
    score: Option<f32>,
    score_from: Option<&'static str>,
    /// The saved good posture the label is based on.
    baseline: Option<PathBuf>,
}

fn landmarks(pose: Option<&Pose>) -> Vec<LandmarkReport> {
    let Some(pose) = pose else {
        return Vec::new();
    };
    LANDMARK_NAMES
        .iter()
        .zip(&pose.landmarks)
        .enumerate()
        .map(|(index, (&name, l))| LandmarkReport {
            index,
            name,
            x: l.x,
            y: l.y,
            z: l.z,
            visibility: l.visibility,
            presence: l.presence,
        })
        .collect()
}

fn image(file: &Path, json: bool) -> Result<()> {
    let dirs = Dirs::locate()?;
    let cfg = Config::load(&dirs.config_file)?;
    let frame = read_frame(file)?;
    let mut pipeline = load_pipeline(
        &dirs.models_dir,
        PipelineConfig {
            smoothing: None,
            ..PipelineConfig::default()
        },
    )?;
    let pose = pipeline.process(&frame, 0.0)?.cloned();
    let features = pose
        .as_ref()
        .map(|p| features::compute(p, frame.width as f32));

    let baseline_file = dirs.baseline_file();
    let saved = worker::load_baseline(&baseline_file);
    let baseline = saved.as_ref().map(|s| &s.baseline);
    let yolo = match (&features, baseline) {
        (Some(_), Some(_)) => worker::load_yolo(&dirs.models_dir, cfg.posture.yolo_weight)
            .and_then(|mut y| y.judge(&frame).ok().flatten()),
        _ => None,
    };
    let classifier = RuleClassifier::new(cfg.posture.thresholds, cfg.posture.sensitivity);
    let (label, score) = worker::judge(
        features.as_ref(),
        baseline,
        &classifier,
        yolo,
        cfg.posture.yolo_weight,
    );

    let report = ImageReport {
        file: file.to_path_buf(),
        width: frame.width,
        height: frame.height,
        detection_score: pipeline.last_detection().map(|d| d.score),
        pose_score: pose.as_ref().map(|p| p.score),
        landmarks: landmarks(pose.as_ref()),
        features,
        label,
        score: score.map(|s| s.value),
        score_from: score.as_ref().map(score_source),
        baseline: saved.is_some().then_some(baseline_file),
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print_image_report(&report);
    }
    Ok(())
}

fn print_image_report(r: &ImageReport) {
    println!("{}: {}x{}", r.file.display(), r.width, r.height);
    match (r.detection_score, r.pose_score) {
        (Some(det), Some(pose)) => {
            println!("Person found: detection score {det:.3}, pose score {pose:.3}")
        }
        (Some(det), None) => {
            println!("Detection score {det:.3}, but the landmark model saw no pose")
        }
        (None, _) => println!("Nobody found"),
    }
    if !r.landmarks.is_empty() {
        println!("\nLandmarks (frame pixels; z on the x scale)");
        println!(
            "{:>3}  {:<17} {:>8} {:>8} {:>8} {:>6}",
            "#", "name", "x", "y", "z", "vis"
        );
        for l in &r.landmarks {
            println!(
                "{:>3}  {:<17} {:>8.1} {:>8.1} {:>8.1} {:>6.2}",
                l.index, l.name, l.x, l.y, l.z, l.visibility
            );
        }
    }
    if let Some(f) = &r.features {
        println!("\nFeatures (mode: {})", f.mode.as_str());
        for (name, v) in FEATURE_NAMES.iter().zip(f.to_array()) {
            println!("  {name:<20} {v:>9.4}");
        }
        println!("  {:<20} {:>9.1}", "shoulder_width_px", f.shoulder_width_px);
    }
    println!();
    let label = r.label.as_str();
    match (&r.baseline, r.score, &r.features) {
        (_, _, None) => println!("Label: {label}"),
        (None, _, Some(_)) => {
            println!("Label: {label} (no baseline: set your good posture in the app first)")
        }
        (Some(file), Some(score), Some(_)) => println!(
            "Label: {label} · posture score {:.0} ({}), compared with the good posture in {}",
            score * 100.0,
            r.score_from.unwrap_or("rules"),
            file.display()
        ),
        (Some(_), None, Some(f)) => println!(
            "Label: {label} (too little of the face and shoulders is visible: mode {})",
            f.mode.as_str()
        ),
    }
}

/// Frames run before timing starts, so one-off allocations are not counted.
const WARMUP_FRAMES: usize = 3;

/// Mean, median, 95th percentile and maximum of `ms`.
fn summary(ms: &mut [f32]) -> Option<[f32; 4]> {
    if ms.is_empty() {
        return None;
    }
    ms.sort_by(f32::total_cmp);
    let rank = |q: f32| ms[((q * ms.len() as f32).ceil() as usize).clamp(1, ms.len()) - 1];
    let mean = ms.iter().sum::<f32>() / ms.len() as f32;
    Some([mean, rank(0.5), rank(0.95), ms[ms.len() - 1]])
}

fn rss_mb() -> Option<f64> {
    memory_stats::memory_stats().map(|m| m.physical_mem as f64 / (1024.0 * 1024.0))
}

/// Peak resident memory of this process so far, where the OS keeps it.
#[cfg(target_os = "linux")]
fn peak_rss_mb() -> Option<f64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let kb: f64 = status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))?
        .trim()
        .trim_end_matches("kB")
        .trim()
        .parse()
        .ok()?;
    Some(kb / 1024.0)
}

#[cfg(not(target_os = "linux"))]
fn peak_rss_mb() -> Option<f64> {
    None
}

#[cfg(target_os = "linux")]
fn cpu_name() -> Option<String> {
    let info = std::fs::read_to_string("/proc/cpuinfo").ok()?;
    let line = info.lines().find(|l| l.starts_with("model name"))?;
    Some(line.split_once(':')?.1.trim().to_string())
}

#[cfg(not(target_os = "linux"))]
fn cpu_name() -> Option<String> {
    None
}

fn bench(file: &Path, iters: usize, track: bool) -> Result<()> {
    if iters == 0 {
        bail!("--iters must be at least 1");
    }
    let dirs = Dirs::locate()?;
    let frame = read_frame(file)?;
    let rss_before = rss_mb();
    let start = Instant::now();
    let mut pipeline = load_pipeline(
        &dirs.models_dir,
        PipelineConfig {
            tracking: track,
            ..PipelineConfig::default()
        },
    )?;
    let load_ms = start.elapsed().as_secs_f64() * 1e3;
    let rss_loaded = rss_mb();

    let mut t = 0.0;
    let mut step = |pipeline: &mut Pipeline| -> Result<(bool, f32)> {
        if !track {
            pipeline.reset_tracking();
        }
        t += 0.2;
        let start = Instant::now();
        let found = pipeline.process(&frame, t)?.is_some();
        Ok((found, start.elapsed().as_secs_f32() * 1e3))
    };
    for _ in 0..WARMUP_FRAMES {
        if !step(&mut pipeline)?.0 {
            bail!(
                "nobody found in {}: the benchmark needs a picture of a person",
                file.display()
            );
        }
    }
    let (mut detector, mut landmarks, mut total) = (Vec::new(), Vec::new(), Vec::new());
    let mut lost = 0;
    let mut rss_max = rss_loaded.unwrap_or(0.0);
    for _ in 0..iters {
        let (found, ms) = step(&mut pipeline)?;
        let timings = pipeline.timings();
        detector.extend(timings.detector_ms);
        if found {
            landmarks.push(timings.landmarks_ms);
        } else {
            lost += 1;
        }
        total.push(ms);
        rss_max = rss_max.max(rss_mb().unwrap_or(0.0));
    }

    let build = if cfg!(debug_assertions) {
        "debug build (use --release for real numbers)"
    } else {
        "release build"
    };
    println!(
        "{} bench: {} ({}x{}), {iters} frames after {WARMUP_FRAMES} warm-up frames, tracking {}",
        belim_core::APP_NAME,
        file.display(),
        frame.width,
        frame.height,
        if track { "on" } else { "off" },
    );
    println!(
        "{build}, one thread, {}",
        cpu_name().unwrap_or_else(|| std::env::consts::ARCH.to_string())
    );
    println!("\nModel load and optimise: {load_ms:.0} ms (detector and landmarks)\n");
    println!("| Stage | Frames | Mean ms | p50 ms | p95 ms | Max ms |");
    println!("| --- | ---: | ---: | ---: | ---: | ---: |");
    for (name, ms) in [
        ("Detector (224 px)", &mut detector),
        ("Landmarks (256 px)", &mut landmarks),
        ("Total per frame", &mut total),
    ] {
        match summary(ms) {
            Some([mean, p50, p95, max]) => println!(
                "| {name} | {} | {mean:.1} | {p50:.1} | {p95:.1} | {max:.1} |",
                ms.len()
            ),
            None => println!("| {name} | 0 | skipped while tracking | | | |"),
        }
    }
    if lost > 0 {
        println!("\nThe person was lost in {lost} frames.");
    }
    let mean_total = total.iter().sum::<f32>() / total.len() as f32;
    println!("\nThroughput: {:.1} frames/s on one core", 1e3 / mean_total);
    let mb = |v: Option<f64>| v.map_or_else(|| "n/a".to_string(), |v| format!("{v:.1} MB"));
    println!(
        "Resident memory: {} before loading, {} with the models loaded, {} peak{}",
        mb(rss_before),
        mb(rss_loaded),
        mb(peak_rss_mb().or(Some(rss_max))),
        if peak_rss_mb().is_some() {
            ""
        } else {
            " (highest sampled after a frame)"
        },
    );
    Ok(())
}

fn cameras() -> Result<()> {
    nokhwa::nokhwa_initialize(|granted| {
        if !granted {
            log::warn!("camera permission was not granted");
        }
    });
    let dirs = Dirs::locate()?;
    let cfg = Config::load(&dirs.config_file)?.camera;
    let list = camera::list();
    if list.is_empty() {
        println!("No cameras found.");
        return Ok(());
    }
    for c in list {
        let chosen = if c.index == cfg.index {
            " (selected)"
        } else {
            ""
        };
        println!("Camera {}: {}{chosen}", c.index, c.name);
        let formats = match camera::formats(c.index) {
            Ok(f) => f,
            Err(e) => {
                println!("  formats unavailable: {e:#}");
                continue;
            }
        };
        let used = camera::choose_format(&formats, cfg.width, cfg.height);
        for f in &formats {
            let note = if Some(*f) == used {
                "  <- Belim uses this"
            } else if !camera::is_supported(f.format()) {
                "  (not supported)"
            } else {
                ""
            };
            let size = format!("{}x{}", f.width(), f.height());
            println!(
                "  {:<6} {size:>9} {:>3} fps{note}",
                f.format().to_string(),
                f.frame_rate()
            );
        }
    }
    Ok(())
}

/// "4 min 05 s".
fn duration(seconds: f64) -> String {
    let s = seconds.max(0.0) as u64;
    match (s / 60, s % 60) {
        (0, s) => format!("{s} s"),
        (m, s) => format!("{m} min {s:02} s"),
    }
}

fn state_line(report: &FrameReport, fps: usize, status: &Status) -> String {
    let score = report.score.map_or_else(
        || "-".to_string(),
        |s| format!("{:.0} ({})", s.value * 100.0, score_source(&s)),
    );
    let next_break = match status.break_in_min {
        _ if status.break_due => " · break due".to_string(),
        Some(min) => format!(" · next break in {min} min"),
        None => String::new(),
    };
    format!(
        "state {} · label {} · score {score} · {fps} fps · mode {} · sitting {}{next_break}",
        report.state.as_str(),
        report.label.as_str(),
        report.mode.as_str(),
        duration(report.sitting_s),
    )
}

fn watch(index: Option<u32>, print: bool) -> Result<()> {
    let dirs = Dirs::locate()?;
    let mut cfg = Config::load(&dirs.config_file)?;
    if let Some(i) = index {
        cfg.camera.index = i;
    }
    println!(
        "Watching camera {}. Press Ctrl-C to stop.",
        cfg.camera.index
    );
    let (tx, rx) = channel();
    let worker = worker::spawn(
        cfg,
        dirs.models_dir.clone(),
        dirs.baseline_file(),
        SharedPreview::default(),
        move |event| {
            let _ = tx.send(event);
        },
    );
    if print {
        worker.send(worker::Command::SetFrameReports(true));
    }

    let start = Instant::now();
    let stamp = || format!("[{:>7.1} s]", start.elapsed().as_secs_f64());
    let mut status = Status::default();
    let mut latest: Option<FrameReport> = None;
    let mut frames = 0;
    let mut next_line = Instant::now() + Duration::from_secs(1);
    loop {
        let wait = next_line.saturating_duration_since(Instant::now());
        match rx.recv_timeout(wait) {
            Ok(WorkerEvent::Status(s)) => {
                if !print && s.headline != status.headline {
                    let detail = s.detail.as_deref().map(|d| format!(" ({d})"));
                    println!("{} {}{}", stamp(), s.headline, detail.unwrap_or_default());
                }
                status = s;
            }
            Ok(WorkerEvent::Notify { title, body, .. }) => {
                println!("{} notification: {title}: {body}", stamp());
            }
            Ok(WorkerEvent::Processed(report)) => {
                frames += 1;
                latest = Some(report);
            }
            Ok(WorkerEvent::Cameras(_) | WorkerEvent::Frame | WorkerEvent::StretchRep) => {}
            Err(RecvTimeoutError::Timeout) => {
                if print {
                    let line = match &latest {
                        Some(report) if frames > 0 => state_line(report, frames, &status),
                        _ => match &status.detail {
                            Some(d) => format!("{} ({d})", status.headline),
                            None => status.headline.clone(),
                        },
                    };
                    println!("{} {line}", stamp());
                }
                frames = 0;
                next_line += Duration::from_secs(1);
            }
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    worker.stop();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Cli;
    use crate::testing::TempDir;
    use belim_core::temporal::PostureState;
    use belim_core::types::lm;
    use clap::Parser;
    use clap::error::ErrorKind;

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("belim").chain(args.iter().copied()))
    }

    fn error_kind(args: &[&str]) -> ErrorKind {
        parse(args).err().expect("a usage error").kind()
    }

    #[test]
    fn no_subcommand_starts_the_tray() {
        let cli = parse(&[]).unwrap();
        assert!(cli.command.is_none() && !cli.hidden);
    }

    #[test]
    fn hidden_starts_the_tray_without_the_window() {
        let cli = parse(&["--hidden"]).unwrap();
        assert!(cli.command.is_none() && cli.hidden);
    }

    #[test]
    fn hidden_with_a_subcommand_is_rejected() {
        for args in [
            &["--hidden", "image", "x.png"][..],
            &["--hidden", "bench", "x.png"],
            &["--hidden", "cameras"],
            &["--hidden", "camera"],
        ] {
            assert_eq!(error_kind(args), ErrorKind::ArgumentConflict, "{args:?}");
        }
        assert!(parse(&["image", "x.png", "--hidden"]).is_err());
    }

    #[test]
    fn image_takes_a_file_and_an_optional_json_flag() {
        for args in [
            &["image", "a.png"][..],
            &["image", "a.png", "--json"],
            &["image", "--json", "a.png"],
        ] {
            let Some(Command::Image { file, json }) = parse(args).unwrap().command else {
                panic!("{args:?}");
            };
            assert_eq!(file, PathBuf::from("a.png"));
            assert_eq!(json, args.contains(&"--json"));
        }
    }

    #[test]
    fn bench_runs_300_frames_without_tracking_unless_told_otherwise() {
        let Some(Command::Bench { file, iters, track }) =
            parse(&["bench", "a.png"]).unwrap().command
        else {
            panic!("not bench");
        };
        assert_eq!((file, iters, track), (PathBuf::from("a.png"), 300, false));
        let args = ["bench", "a.png", "--iters", "7", "--track"];
        let Some(Command::Bench { iters, track, .. }) = parse(&args).unwrap().command else {
            panic!("not bench");
        };
        assert_eq!((iters, track), (7, true));
    }

    #[test]
    fn camera_takes_an_optional_index_and_print_flag() {
        let Some(Command::Camera { index, print }) = parse(&["camera"]).unwrap().command else {
            panic!("not camera");
        };
        assert_eq!((index, print), (None, false));
        let args = ["camera", "--index", "2", "--print"];
        let Some(Command::Camera { index, print }) = parse(&args).unwrap().command else {
            panic!("not camera");
        };
        assert_eq!((index, print), (Some(2), true));
        assert!(matches!(
            parse(&["cameras"]).unwrap().command,
            Some(Command::Cameras)
        ));
    }

    #[test]
    fn bad_command_lines_are_usage_errors() {
        assert_eq!(error_kind(&["image"]), ErrorKind::MissingRequiredArgument);
        assert_eq!(error_kind(&["bench"]), ErrorKind::MissingRequiredArgument);
        assert_eq!(
            error_kind(&["image", "a.png", "b.png"]),
            ErrorKind::UnknownArgument
        );
        assert_eq!(
            error_kind(&["bench", "a.png", "--iters", "abc"]),
            ErrorKind::ValueValidation
        );
        assert!(parse(&["bench", "a.png", "--iters", "-1"]).is_err());
        assert!(parse(&["camera", "--index", "-1"]).is_err());
        assert!(parse(&["frobnicate"]).is_err());
    }

    #[test]
    fn bench_with_no_iterations_is_refused_before_anything_is_loaded() {
        let err = run(Command::Bench {
            file: PathBuf::from("/nonexistent/frame.png"),
            iters: 0,
            track: false,
        })
        .unwrap_err();
        assert!(err.to_string().contains("at least 1"), "{err:#}");
    }

    #[test]
    fn a_file_that_is_not_there_or_not_a_picture_is_an_error_naming_it() {
        let err = read_frame(Path::new("/nonexistent/frame.png")).unwrap_err();
        assert!(format!("{err:#}").contains("/nonexistent/frame.png"));
        let tmp = TempDir::new("cli-read");
        let dir = tmp.path();
        let text = dir.join("notes.png");
        std::fs::write(&text, "this is not a picture").unwrap();
        let err = read_frame(&text).unwrap_err();
        assert!(format!("{err:#}").contains("notes.png"));
        let picture = dir.join("small.png");
        image::RgbImage::from_pixel(3, 2, image::Rgb([9, 8, 7]))
            .save(&picture)
            .unwrap();
        let frame = read_frame(&picture).unwrap();
        assert_eq!((frame.width, frame.height), (3, 2));
        assert_eq!(frame.data.len(), 3 * 2 * 3);
        assert_eq!(frame.data[..3], [9, 8, 7]);
    }

    fn refused_by_the_limits(err: &anyhow::Error) -> bool {
        matches!(
            err.downcast_ref::<image::ImageError>(),
            Some(image::ImageError::Limits(_))
        )
    }

    #[test]
    fn a_picture_wider_or_taller_than_the_limit_is_refused() {
        let tmp = TempDir::new("cli-sides");
        for (name, width, height, ok) in [
            ("widest.png", MAX_IMAGE_SIDE, 1, true),
            ("too-wide.png", MAX_IMAGE_SIDE + 1, 1, false),
            ("too-tall.png", 1, MAX_IMAGE_SIDE + 1, false),
        ] {
            let path = tmp.path().join(name);
            image::GrayImage::new(width, height).save(&path).unwrap();
            match read_frame(&path) {
                Ok(frame) => assert!(ok && frame.width == width as usize, "{name}"),
                Err(err) => {
                    assert!(!ok && refused_by_the_limits(&err), "{name}: {err:#}");
                    assert!(format!("{err:#}").contains(name), "{err:#}");
                }
            }
        }
    }

    /// A PNG that only claims to be `width` x `height` 16-bit RGBA: a valid header and no
    /// pixel data.
    fn png_claiming(width: u32, height: u32) -> Vec<u8> {
        fn crc32(bytes: &[u8]) -> u32 {
            let mut crc = !0u32;
            for &b in bytes {
                crc ^= u32::from(b);
                for _ in 0..8 {
                    crc = (crc >> 1) ^ (0xEDB8_8320 * (crc & 1));
                }
            }
            !crc
        }
        let mut png = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut chunk = |kind: &[u8; 4], data: &[u8]| {
            png.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let start = png.len();
            png.extend_from_slice(kind);
            png.extend_from_slice(data);
            let crc = crc32(&png[start..]);
            png.extend_from_slice(&crc.to_be_bytes());
        };
        let mut header = [width.to_be_bytes(), height.to_be_bytes()].concat();
        header.extend_from_slice(&[16, 6, 0, 0, 0]);
        chunk(b"IHDR", &header);
        chunk(b"IDAT", &[]);
        chunk(b"IEND", &[]);
        png
    }

    #[test]
    fn a_small_file_claiming_a_huge_picture_is_refused_before_it_is_allocated() {
        let tmp = TempDir::new("cli-claims");
        let path = tmp.path().join("claims-512-mb.png");
        std::fs::write(&path, png_claiming(8000, 8000)).unwrap();
        let err = read_frame(&path).unwrap_err();
        assert!(refused_by_the_limits(&err), "{err:#}");
    }

    fn encoded(img: &image::DynamicImage, format: image::ImageFormat) -> Vec<u8> {
        let mut bytes = Vec::new();
        img.write_to(&mut std::io::Cursor::new(&mut bytes), format)
            .unwrap();
        bytes
    }

    fn png_bytes(width: u32, height: u32) -> Vec<u8> {
        let img = image::RgbImage::from_fn(width, height, |x, y| {
            image::Rgb([(x * 7) as u8, (y * 5) as u8, 90])
        });
        encoded(&img.into(), image::ImageFormat::Png)
    }

    fn jpeg_bytes(width: u32, height: u32) -> Vec<u8> {
        let img = image::RgbImage::from_pixel(width, height, image::Rgb([120, 130, 140]));
        encoded(&img.into(), image::ImageFormat::Jpeg)
    }

    /// A JPEG whose frame header says `width` x `height` over data for a small picture.
    fn jpeg_claiming(width: u16, height: u16) -> Vec<u8> {
        let mut jpeg = jpeg_bytes(16, 16);
        let mut at = 2;
        while jpeg[at + 1] != 0xC0 {
            at += 2 + usize::from(u16::from_be_bytes([jpeg[at + 2], jpeg[at + 3]]));
        }
        jpeg[at + 5..at + 7].copy_from_slice(&height.to_be_bytes());
        jpeg[at + 7..at + 9].copy_from_slice(&width.to_be_bytes());
        jpeg
    }

    #[test]
    fn a_truncated_picture_is_an_error_naming_the_file_not_a_panic() {
        let tmp = TempDir::new("cli-truncated");
        let png = png_bytes(64, 64);
        let jpeg = jpeg_bytes(64, 64);
        for (name, whole, kept) in [
            ("half.png", &png, png.len() / 2),
            ("cut-in-the-pixels.png", &png, png.len() - 12 - 10),
            ("header-only.png", &png, 33),
            ("signature-only.png", &png, 8),
            ("one-byte.png", &png, 1),
            ("half.jpg", &jpeg, jpeg.len() / 2),
            ("header-only.jpg", &jpeg, 20),
        ] {
            let path = tmp.path().join(name);
            std::fs::write(&path, &whole[..kept]).unwrap();
            let err = open_image(&path).unwrap_err();
            assert!(format!("{err:#}").contains(name), "{name}: {err:#}");
            assert!(read_frame(&path).is_err(), "{name}");
        }
    }

    #[test]
    fn an_empty_file_is_an_error_naming_it() {
        let tmp = TempDir::new("cli-empty");
        let path = tmp.path().join("empty.png");
        std::fs::write(&path, b"").unwrap();
        let err = open_image(&path).unwrap_err();
        assert!(format!("{err:#}").contains("empty.png"), "{err:#}");
        let err = open_image(tmp.path()).unwrap_err();
        assert!(format!("{err:#}").contains("cli-empty"), "{err:#}");
    }

    #[test]
    fn a_picture_with_no_pixels_is_an_error() {
        let tmp = TempDir::new("cli-no-pixels");
        for (name, width, height) in [("0x0.png", 0, 0), ("0x5.png", 0, 5), ("5x0.png", 5, 0)] {
            let path = tmp.path().join(name);
            std::fs::write(&path, png_claiming(width, height)).unwrap();
            let err = open_image(&path).unwrap_err();
            assert!(!refused_by_the_limits(&err), "{name}: {err:#}");
            assert!(format!("{err:#}").contains(name), "{name}: {err:#}");
        }
    }

    #[test]
    fn a_one_pixel_picture_is_a_one_pixel_frame_whatever_its_colour_type() {
        let tmp = TempDir::new("cli-one-pixel");
        let pixels: [(&str, image::DynamicImage, [u8; 3]); 3] = [
            (
                "rgb.png",
                image::RgbImage::from_pixel(1, 1, image::Rgb([9, 8, 7])).into(),
                [9, 8, 7],
            ),
            (
                "grey.png",
                image::GrayImage::from_pixel(1, 1, image::Luma([77])).into(),
                [77; 3],
            ),
            (
                "rgba.png",
                image::RgbaImage::from_pixel(1, 1, image::Rgba([1, 2, 3, 0])).into(),
                [1, 2, 3],
            ),
        ];
        for (name, img, rgb) in pixels {
            let path = tmp.path().join(name);
            std::fs::write(&path, encoded(&img, image::ImageFormat::Png)).unwrap();
            let frame = read_frame(&path).unwrap();
            assert_eq!((frame.width, frame.height), (1, 1), "{name}");
            assert_eq!(frame.data, rgb, "{name}");
        }
    }

    #[test]
    fn the_format_is_taken_from_the_contents_not_the_name() {
        let tmp = TempDir::new("cli-format");
        let path = tmp.path().join("really-a-jpeg.png");
        std::fs::write(&path, jpeg_bytes(16, 8)).unwrap();
        let img = open_image(&path).unwrap();
        assert_eq!((img.width(), img.height()), (16, 8));
    }

    #[test]
    fn a_jpeg_claiming_a_huge_picture_is_refused_whatever_the_data_behind_it() {
        let tmp = TempDir::new("cli-jpeg-claims");
        for (name, width, height) in [
            ("65535-square.jpg", 65535, 65535),
            ("too-wide.jpg", 8193, 8),
            ("too-tall.jpg", 8, 8193),
        ] {
            let path = tmp.path().join(name);
            std::fs::write(&path, jpeg_claiming(width, height)).unwrap();
            let err = open_image(&path).unwrap_err();
            assert!(refused_by_the_limits(&err), "{name}: {err:#}");
            assert!(format!("{err:#}").contains(name), "{name}: {err:#}");
        }
    }

    #[test]
    fn summary_of_nothing_is_nothing() {
        assert_eq!(summary(&mut []), None);
    }

    #[test]
    fn summary_of_one_frame_is_that_frame_four_times() {
        assert_eq!(summary(&mut [5.0]), Some([5.0; 4]));
    }

    #[test]
    fn summary_gives_mean_median_p95_and_max_of_unsorted_times() {
        assert_eq!(
            summary(&mut [4.0, 1.0, 3.0, 2.0]),
            Some([2.5, 2.0, 4.0, 4.0])
        );
        let mut hundred: Vec<f32> = (1..=100).rev().map(|i| i as f32).collect();
        assert_eq!(summary(&mut hundred), Some([50.5, 50.0, 95.0, 100.0]));
        assert_eq!(summary(&mut [1.0, 2.0]), Some([1.5, 1.0, 2.0, 2.0]));
    }

    #[test]
    fn summary_survives_a_nan_time() {
        let mut times = [1.0, f32::NAN, 3.0];
        assert!(summary(&mut times).is_some());
    }

    #[test]
    fn durations_read_as_seconds_or_minutes_and_seconds() {
        assert_eq!(duration(0.0), "0 s");
        assert_eq!(duration(59.9), "59 s");
        assert_eq!(duration(60.0), "1 min 00 s");
        assert_eq!(duration(245.0), "4 min 05 s");
        assert_eq!(duration(3600.0), "60 min 00 s");
        assert_eq!(duration(-5.0), "0 s");
        assert_eq!(duration(f64::NAN), "0 s");
        assert!(duration(f64::INFINITY).ends_with(" s"));
    }

    #[test]
    fn a_score_names_the_models_it_came_from() {
        let score = |from_rules, from_yolo| Score {
            value: 0.5,
            from_rules,
            from_yolo,
        };
        assert_eq!(score_source(&score(true, false)), "rules");
        assert_eq!(score_source(&score(false, true)), "YOLO");
        assert_eq!(score_source(&score(true, true)), "rules + YOLO");
    }

    fn report(score: Option<Score>) -> FrameReport {
        FrameReport {
            state: PostureState::Good,
            label: Label::Good,
            score,
            mode: belim_core::features::FrameMode::Full,
            sitting_s: 245.0,
        }
    }

    fn status(break_in_min: Option<u32>, break_due: bool) -> Status {
        Status {
            break_in_min,
            break_due,
            ..Status::default()
        }
    }

    #[test]
    fn the_state_line_shows_the_next_break_or_that_one_is_due() {
        let start = "state good · label good · score - · 5 fps · mode full · sitting 4 min 05 s";
        let line = |status| state_line(&report(None), 5, &status);
        assert_eq!(
            line(status(Some(7), false)),
            format!("{start} · next break in 7 min")
        );
        assert_eq!(line(status(Some(7), true)), format!("{start} · break due"));
        assert_eq!(line(status(None, true)), format!("{start} · break due"));
        assert_eq!(line(status(None, false)), start);
    }

    #[test]
    fn the_state_line_shows_the_score_as_a_percentage_with_its_source() {
        let score = Score {
            value: 0.734,
            from_rules: true,
            from_yolo: true,
        };
        let line = state_line(&report(Some(score)), 5, &status(None, false));
        assert!(line.contains("score 73 (rules + YOLO)"), "{line}");
    }

    #[test]
    fn landmark_reports_carry_the_name_and_values_of_each_landmark() {
        assert!(landmarks(None).is_empty());
        let mut pose = Pose::default();
        pose.landmarks[lm::LEFT_SHOULDER] = belim_core::types::Landmark {
            x: 1.0,
            y: 2.0,
            z: 3.0,
            visibility: 0.5,
            presence: 0.25,
        };
        let reports = landmarks(Some(&pose));
        assert_eq!(reports.len(), 33);
        let l = &reports[lm::LEFT_SHOULDER];
        assert_eq!((l.index, l.name), (lm::LEFT_SHOULDER, "left_shoulder"));
        assert_eq!(
            (l.x, l.y, l.z, l.visibility, l.presence),
            (1.0, 2.0, 3.0, 0.5, 0.25)
        );
        assert_eq!(reports[lm::NOSE].name, "nose");
    }
}
