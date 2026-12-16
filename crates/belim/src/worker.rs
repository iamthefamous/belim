//! Worker thread: owns the camera and the vision pipeline, and reports status to the main thread.

use crate::camera::{self, CameraEntry, Capture};
use crate::config::Config;
use anyhow::Result;
use belim_core::calibration::{Baseline, Calibrator, DriftMonitor};
use belim_core::classifier::{Label, Opinion, RuleClassifier, Sensitivity, combine};
use belim_core::clock::{Clock, SystemClock};
use belim_core::features::{self, FrameMode};
use belim_core::pipeline::{Pipeline, PipelineConfig};
use belim_core::session::{SessionEvent, SittingTimer};
use belim_core::temporal::{PostureMonitor, PostureState};
use belim_core::types::{Pose, RgbFrame};
use belim_core::yolo::{PostureYolo, YOLO_FILE};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// How often to try again when the camera cannot be opened, seconds.
const CAMERA_RETRY_S: f64 = 60.0;
/// How often the worker wakes while the camera is off.
const IDLE_TICK: Duration = Duration::from_secs(1);
/// Time to get into position before calibration frames are collected, seconds.
const CALIBRATION_DELAY_S: f64 = 3.0;
const CALIBRATION_COLLECT_S: f64 = 10.0;
/// How long the outcome of a calibration stays on screen.
const CALIBRATION_RESULT_S: f64 = 8.0;
/// A "good posture" recorded with the shoulders or the head tilted more than this is refused:
/// the user was leaning, so it would make a poor reference. Degrees.
const MAX_BASELINE_SHOULDER_TILT_DEG: f32 = 10.0;
const MAX_BASELINE_HEAD_ROLL_DEG: f32 = 12.0;
/// Longest gap between two processed frames that still counts as watched time, seconds.
const MAX_WATCHED_GAP_S: f64 = 2.0;
/// A frame counts as due this much early, so camera timing jitter does not skip a frame.
const FRAME_SLACK_S: f64 = 0.01;
/// How often the posture YOLO judges a frame, seconds; frames in between reuse its last
/// opinion. One run takes about 140 ms of one core, several times the landmark model, and
/// posture alerts wait far longer than this anyway.
const YOLO_INTERVAL_S: f64 = 2.0;

const BREAK_IDEAS: [&str; 4] = [
    "Stand up and walk around for a few minutes.",
    "Raise both arms above your head five times.",
    "Slowly turn your head left and right three times.",
    "Lift your shoulders toward your ears and let them drop five times.",
];

/// Commands from the tray and the window to the worker.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Command {
    Pause(Duration),
    Resume,
    Calibrate,
    TakeBreak,
    StartStretch,
    SnoozeBreak,
    SetSensitivity(Sensitivity),
    SetBreakInterval(u32),
    /// Switch to the camera with this index.
    SetCamera(u32),
    /// Ask for the camera list; answered with [`WorkerEvent::Cameras`].
    ListCameras,
    /// Share frames and poses through [`SharedPreview`] while the window is open.
    SetPreview(bool),
    Quit,
}

/// Tray colour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Indicator {
    Good,
    Pending,
    Alert,
    /// Unknown, away, camera unavailable.
    #[default]
    Neutral,
    Paused,
}

/// Where recording the user's good posture stands.
#[derive(Clone, Debug, PartialEq)]
pub enum Setup {
    /// Recording starts in this many seconds.
    GetReady { seconds: u32 },
    /// Recording; this many of `total` seconds are left.
    HoldStill { seconds_left: u32, total: u32 },
    /// The last attempt just ended.
    Finished { ok: bool, message: String },
}

/// Totals since the app started.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Minutes the user was watched with a known posture, and how many of them were good.
    pub watched_min: u32,
    pub good_min: u32,
    pub alerts: u32,
    pub breaks: u32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Status {
    pub indicator: Indicator,
    /// The state in a few words, e.g. "Good posture".
    pub title: String,
    /// First line, e.g. "Posture: good · sitting 23 min".
    pub headline: String,
    /// Optional second line, e.g. "Face-only mode: shoulders not visible".
    pub detail: Option<String>,
    /// Whether the user's good posture has been recorded.
    pub calibrated: bool,
    /// Set while the good posture is being recorded, and shortly after.
    pub setup: Option<Setup>,
    /// Minutes of continuous sitting.
    pub sitting_min: u32,
    /// Minutes until the next break reminder, while the user is sitting and reminders are on.
    pub break_in_min: Option<u32>,
    pub stats: Stats,
}

/// Events from the worker to the main thread.
/// What a notification is about. It decides which sound goes with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alert {
    Info,
    Posture,
    Break,
}

#[derive(Clone, Debug, PartialEq)]
pub enum WorkerEvent {
    Status(Status),
    Notify {
        alert: Alert,
        title: String,
        body: String,
    },
    Cameras(Vec<CameraEntry>),
    /// [`SharedPreview`] changed.
    Frame,
}

/// The posture score of one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    /// 0 to 1; below 0.5 the frame counts as bad posture.
    pub value: f32,
    pub from_rules: bool,
    pub from_yolo: bool,
}

/// The latest frame, pose and score, shared with the window while it is open. A frame of
/// width 0 means there is nothing to show. Frames only ever live here and in the worker.
#[derive(Default)]
pub struct Preview {
    pub frame: RgbFrame,
    pub pose: Option<Pose>,
    pub score: Option<Score>,
    /// Incremented on every change.
    pub seq: u64,
}

pub type SharedPreview = Arc<Mutex<Preview>>;

pub struct WorkerHandle {
    tx: Sender<Command>,
    thread: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    pub fn send(&self, c: Command) {
        // The worker only stops after Quit, so a send error means it already exited.
        let _ = self.tx.send(c);
    }

    pub fn stop(mut self) {
        self.send(Command::Quit);
        let Some(thread) = self.thread.take() else {
            return;
        };
        // A stalled camera driver can block the worker in a frame read. Never hang on quit:
        // the OS releases the camera when the process exits.
        let deadline = Instant::now() + Duration::from_secs(2);
        while !thread.is_finished() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        if thread.is_finished() {
            let _ = thread.join();
        }
    }
}

/// Start the worker. `emit` delivers events to the main thread (an event-loop proxy).
pub fn spawn(
    cfg: Config,
    models_dir: PathBuf,
    baseline_file: PathBuf,
    preview: SharedPreview,
    emit: impl Fn(WorkerEvent) + Send + 'static,
) -> WorkerHandle {
    let (tx, rx) = channel();
    let thread = std::thread::Builder::new()
        .name("belim-worker".into())
        .spawn(move || Worker::new(cfg, models_dir, baseline_file, preview, emit).run(rx))
        .expect("spawn worker thread");
    WorkerHandle {
        tx,
        thread: Some(thread),
    }
}

/// `baseline.json` in the data dir.
#[derive(Serialize, Deserialize)]
struct SavedBaseline {
    camera: String,
    width: usize,
    height: usize,
    /// Seconds since the Unix epoch.
    saved_at: u64,
    baseline: Baseline,
}

fn load_baseline(path: &Path) -> Option<SavedBaseline> {
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text)
        .inspect_err(|e| log::warn!("ignoring {}: {e}", path.display()))
        .ok()
}

fn save_baseline(path: &Path, saved: &SavedBaseline) -> Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(saved)?)?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

struct Calibration {
    collect_from: f64,
    until: f64,
    calibrator: Calibrator,
}

struct Worker<E> {
    cfg: Config,
    models_dir: PathBuf,
    baseline_file: PathBuf,
    preview: SharedPreview,
    preview_on: bool,
    emit: E,
    clock: SystemClock,

    camera: Option<Capture>,
    /// Loaded with the camera and dropped on pause, to free the models' memory.
    pipeline: Option<Pipeline>,
    /// Loaded like `pipeline`, when its model file is present and it has a weight.
    yolo: Option<PostureYolo>,
    /// When YOLO next judges a frame, and its last opinion.
    yolo_due_at: f64,
    yolo_last: Option<Opinion>,
    frame: RgbFrame,
    /// Why the camera is not running: headline and detail for the status.
    problem: Option<(String, String)>,
    retry_at: f64,
    next_frame_at: f64,
    paused_until: Option<f64>,

    baseline: Option<SavedBaseline>,
    calibration: Option<Calibration>,
    classifier: RuleClassifier,
    monitor: PostureMonitor,
    timer: SittingTimer,
    drift: DriftMonitor,
    /// The "calibrate again" hint is shown once per baseline.
    drift_reported: bool,
    mode: FrameMode,
    break_idea: usize,
    last_status: Option<Status>,
    /// Outcome of the last calibration and when to stop showing it.
    calibration_result: Option<(f64, bool, String)>,
    /// When the previous frame was processed.
    last_processed: Option<f64>,
    watched_s: f64,
    good_s: f64,
    alerts: u32,
    breaks: u32,
}

impl<E: Fn(WorkerEvent)> Worker<E> {
    fn new(
        cfg: Config,
        models_dir: PathBuf,
        baseline_file: PathBuf,
        preview: SharedPreview,
        emit: E,
    ) -> Self {
        Self {
            baseline: load_baseline(&baseline_file),
            classifier: RuleClassifier::new(cfg.posture.thresholds, cfg.posture.sensitivity),
            monitor: PostureMonitor::new(cfg.temporal()),
            timer: SittingTimer::new(cfg.breaks()),
            cfg,
            models_dir,
            baseline_file,
            preview,
            preview_on: false,
            emit,
            clock: SystemClock::default(),
            camera: None,
            pipeline: None,
            yolo: None,
            yolo_due_at: 0.0,
            yolo_last: None,
            frame: RgbFrame::default(),
            problem: None,
            retry_at: 0.0,
            next_frame_at: 0.0,
            paused_until: None,
            calibration: None,
            drift: DriftMonitor::default(),
            drift_reported: false,
            mode: FrameMode::Uncertain,
            break_idea: 0,
            last_status: None,
            calibration_result: None,
            last_processed: None,
            watched_s: 0.0,
            good_s: 0.0,
            alerts: 0,
            breaks: 0,
        }
    }

    fn run(mut self, rx: Receiver<Command>) {
        // macOS asks for camera permission here; elsewhere this does nothing.
        nokhwa::nokhwa_initialize(|granted| {
            if !granted {
                log::warn!("camera permission was not granted");
            }
        });
        loop {
            // With the camera running, the frame read below paces the loop.
            let wait = if self.camera.is_some() {
                Duration::ZERO
            } else {
                IDLE_TICK
            };
            match rx.recv_timeout(wait) {
                Ok(Command::Quit) | Err(RecvTimeoutError::Disconnected) => return,
                Ok(cmd) => self.handle(cmd),
                Err(RecvTimeoutError::Timeout) => {}
            }
            self.tick();
        }
    }

    fn notify(&self, title: &str, body: &str) {
        self.notify_as(Alert::Info, title, body);
    }

    fn notify_as(&self, alert: Alert, title: &str, body: &str) {
        (self.emit)(WorkerEvent::Notify {
            alert,
            title: title.into(),
            body: body.into(),
        });
    }

    fn handle(&mut self, cmd: Command) {
        let now = self.clock.now();
        match cmd {
            Command::Quit => {}
            Command::Pause(d) => {
                self.paused_until = Some(now + d.as_secs_f64());
                self.stop_camera();
                self.pipeline = None;
                self.yolo = None;
                self.problem = None;
            }
            Command::Resume => {
                self.paused_until = None;
                self.retry_at = now;
            }
            Command::Calibrate => {
                if self.camera.is_none() {
                    self.notify(
                        "The camera is off",
                        "Resume or choose a working camera, then set your good posture.",
                    );
                    return;
                }
                let collect_from = now + CALIBRATION_DELAY_S;
                self.calibration = Some(Calibration {
                    collect_from,
                    until: collect_from + CALIBRATION_COLLECT_S,
                    calibrator: Calibrator::new(),
                });
                self.calibration_result = None;
            }
            Command::TakeBreak | Command::StartStretch => {
                self.timer.reset(now);
                self.breaks += 1;
                let idea = self.next_break_idea();
                self.notify("Break", idea);
            }
            Command::SnoozeBreak => self.timer.snooze(now),
            Command::SetSensitivity(s) => self.classifier.sensitivity = s,
            Command::SetBreakInterval(min) => {
                self.cfg.breaks.interval_min = min;
                self.timer.set_config(self.cfg.breaks());
            }
            Command::SetCamera(index) => {
                self.cfg.camera.index = index;
                self.stop_camera();
                self.problem = None;
                self.retry_at = now;
            }
            Command::ListCameras => (self.emit)(WorkerEvent::Cameras(camera::list())),
            Command::SetPreview(on) => {
                self.preview_on = on;
                if !on {
                    self.set_preview(None);
                }
            }
        }
    }

    fn next_break_idea(&mut self) -> &'static str {
        self.break_idea = (self.break_idea + 1) % BREAK_IDEAS.len();
        BREAK_IDEAS[self.break_idea]
    }

    /// Publish a frame, its pose and its score for the window, or clear the preview with `None`.
    fn set_preview(&self, content: Option<(&RgbFrame, Option<&Pose>, Option<Score>)>) {
        {
            let mut p = self.preview.lock().unwrap_or_else(PoisonError::into_inner);
            let seq = p.seq + 1;
            match content {
                Some((frame, pose, score)) => {
                    p.frame.resize(frame.width, frame.height);
                    p.frame.data.copy_from_slice(&frame.data);
                    p.pose = pose.cloned();
                    p.score = score;
                }
                // Drop the buffer too: no frame outlives the preview.
                None => *p = Preview::default(),
            }
            p.seq = seq;
        }
        (self.emit)(WorkerEvent::Frame);
    }

    /// Release the camera (its light turns off) and forget everything tied to the live view.
    fn stop_camera(&mut self) {
        self.camera = None;
        self.calibration = None;
        self.mode = FrameMode::Uncertain;
        self.monitor.reset();
        if let Some(p) = &mut self.pipeline {
            p.reset_tracking();
        }
        self.yolo_due_at = 0.0;
        self.yolo_last = None;
        if self.preview_on {
            self.set_preview(None);
        }
    }

    /// Stop the camera because of a problem, and try again in a minute.
    fn fail(&mut self, headline: &str, detail: &str) {
        self.stop_camera();
        self.problem = Some((headline.into(), detail.into()));
        self.retry_at = self.clock.now() + CAMERA_RETRY_S;
    }

    fn open_camera(&mut self) {
        if self.pipeline.is_none() {
            let start = Instant::now();
            match Pipeline::load(&self.models_dir, PipelineConfig::default()) {
                Ok(p) => {
                    log::info!("pose models loaded in {} ms", start.elapsed().as_millis());
                    self.pipeline = Some(p);
                }
                Err(e) => {
                    log::error!("{e}");
                    let detail = format!("Expected them in {}", self.models_dir.display());
                    return self.fail("Pose models are missing", &detail);
                }
            }
        }
        if self.yolo.is_none() {
            self.yolo = self.load_yolo();
        }
        let c = &self.cfg.camera;
        match Capture::open(c.index, c.width, c.height) {
            Ok(camera) => {
                self.camera = Some(camera);
                self.problem = None;
                self.next_frame_at = 0.0;
            }
            Err(e) => {
                log::warn!("{e:#}");
                self.fail(
                    "Camera unavailable",
                    "It may be unplugged or in use by another app. Trying again every minute.",
                );
            }
        }
    }

    /// The posture YOLO, if its model file is in the models folder and it has a weight.
    fn load_yolo(&self) -> Option<PostureYolo> {
        if self.cfg.posture.yolo_weight <= 0.0 {
            return None;
        }
        let path = self.models_dir.join(YOLO_FILE);
        if !path.exists() {
            log::info!("no {YOLO_FILE}; judging posture by the rules alone");
            return None;
        }
        let start = Instant::now();
        match PostureYolo::load(&path) {
            Ok(y) => {
                log::info!("posture YOLO loaded in {} ms", start.elapsed().as_millis());
                Some(y)
            }
            Err(e) => {
                log::warn!("{e}; judging posture by the rules alone");
                None
            }
        }
    }

    /// YOLO's opinion of the current frame, refreshed every [`YOLO_INTERVAL_S`].
    fn yolo_opinion(&mut self, now: f64) -> Option<Opinion> {
        let yolo = self.yolo.as_mut()?;
        if now >= self.yolo_due_at {
            self.yolo_due_at = now + YOLO_INTERVAL_S;
            match yolo.judge(&self.frame) {
                Ok(o) => self.yolo_last = o,
                Err(e) => {
                    log::warn!("posture YOLO: {e}; judging posture by the rules alone");
                    self.yolo = None;
                    self.yolo_last = None;
                }
            }
        }
        self.yolo_last
    }

    /// One step: open the camera if it is time, then read and maybe process one frame.
    fn tick(&mut self) {
        let now = self.clock.now();
        if self.paused_until.is_some_and(|t| now >= t) {
            self.paused_until = None;
            self.retry_at = now;
        }
        if self.camera.is_none() && self.paused_until.is_none() && now >= self.retry_at {
            self.open_camera();
        }
        match self.camera.as_mut() {
            // Nobody is being watched, which counts as being away.
            None => {
                self.monitor.update(now, Label::Away);
                let event = self.timer.update(now, false);
                self.on_session_event(event);
            }
            Some(camera) => {
                let due = now >= self.next_frame_at;
                match camera.read(due.then_some(&mut self.frame)) {
                    Ok(()) if due => self.process(),
                    Ok(()) => {}
                    Err(e) => {
                        log::warn!("{e:#}");
                        self.fail(
                            "Camera stopped",
                            "It may have been unplugged. Trying again every minute.",
                        );
                    }
                }
            }
        }
        self.report();
    }

    /// Run the pipeline on the current frame and feed the posture and break logic.
    fn process(&mut self) {
        let now = self.clock.now();
        let Some(pipeline) = self.pipeline.as_mut() else {
            return;
        };
        let pose = match pipeline.process(&self.frame, now) {
            Ok(p) => p.cloned(),
            Err(e) => {
                log::error!("pose pipeline: {e}");
                return self.fail("Pose tracking stopped", "Trying again in a minute.");
            }
        };
        let features = pose
            .as_ref()
            .map(|p| features::compute(p, self.frame.width as f32));
        self.mode = features.map_or(FrameMode::Uncertain, |f| f.mode);

        if let Some(c) = &mut self.calibration
            && now >= c.collect_from
            && let Some(f) = &features
        {
            c.calibrator.push(f);
        }
        if self.calibration.as_ref().is_some_and(|c| now >= c.until) {
            self.finish_calibration();
        }

        let (label, score) = match (&features, &self.baseline) {
            (None, _) => (Label::Away, None),
            (Some(_), None) => (Label::Uncertain, None),
            (Some(f), Some(b)) => {
                let rules = self.classifier.opinion(f, &b.baseline);
                let yolo = self.yolo_opinion(now);
                match combine(rules, yolo, self.cfg.posture.yolo_weight) {
                    Some((label, value)) => (
                        label,
                        Some(Score {
                            value,
                            from_rules: rules.is_some(),
                            from_yolo: yolo.is_some(),
                        }),
                    ),
                    None => (Label::Uncertain, None),
                }
            }
        };
        if self.preview_on {
            self.set_preview(Some((&self.frame, pose.as_ref(), score)));
        }
        if let Some(alert) = self.monitor.update(now, label) {
            self.alerts += 1;
            self.notify_as(Alert::Posture, "Posture check", alert.message());
        }
        let state = self.monitor.state();
        let gap = self.last_processed.replace(now).map_or(0.0, |t| now - t);
        if gap <= MAX_WATCHED_GAP_S {
            match state {
                PostureState::Good => {
                    self.watched_s += gap;
                    self.good_s += gap;
                }
                PostureState::BadPending | PostureState::Alerting => self.watched_s += gap,
                PostureState::Away | PostureState::Unknown => {}
            }
        }
        let away = state == PostureState::Away;
        let event = self.timer.update(now, !away);
        self.on_session_event(event);
        if let (Some(f), Some(b)) = (&features, &self.baseline)
            && self.drift.update(now, f, &b.baseline)
            && !self.drift_reported
        {
            self.drift_reported = true;
            self.notify(
                "Calibrate again?",
                "You or the camera seem to have moved. Sit up straight and set your good posture again.",
            );
        }

        let fps = if away && self.calibration.is_none() {
            self.cfg.camera.fps_away
        } else {
            self.cfg.camera.fps_active
        };
        self.next_frame_at = now + 1.0 / f64::from(fps) - FRAME_SLACK_S;
    }

    fn on_session_event(&mut self, event: Option<SessionEvent>) {
        match event {
            Some(SessionEvent::BreakDue { sitting_s }) => {
                let body = format!(
                    "You have been sitting for {} min. {}",
                    (sitting_s / 60.0).round() as u32,
                    self.next_break_idea()
                );
                self.notify_as(Alert::Break, "Time for a 3-minute break", &body);
            }
            Some(SessionEvent::BreakTaken { .. }) => self.breaks += 1,
            None => {}
        }
    }

    /// Show the outcome of a calibration in the window for a while, and as a notification.
    fn calibration_ended(&mut self, ok: bool, message: &str) {
        let until = self.clock.now() + CALIBRATION_RESULT_S;
        self.calibration_result = Some((until, ok, message.to_string()));
        let title = if ok {
            "Good posture saved"
        } else {
            "That did not work"
        };
        self.notify(title, message);
    }

    fn finish_calibration(&mut self) {
        let Some(c) = self.calibration.take() else {
            return;
        };
        match c.calibrator.finish() {
            Ok(baseline)
                if baseline.median.shoulder_tilt_deg.abs() > MAX_BASELINE_SHOULDER_TILT_DEG
                    || baseline.median.head_roll_deg.abs() > MAX_BASELINE_HEAD_ROLL_DEG =>
            {
                self.calibration_ended(
                    false,
                    "You seem to be leaning to one side. Sit level, with both shoulders at the \
                     same height, and try again.",
                );
            }
            Ok(baseline) => {
                let saved = SavedBaseline {
                    camera: self
                        .camera
                        .as_ref()
                        .map_or_else(String::new, |c| c.name().to_string()),
                    width: self.frame.width,
                    height: self.frame.height,
                    saved_at: SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map_or(0, |d| d.as_secs()),
                    baseline,
                };
                if let Err(e) = save_baseline(&self.baseline_file, &saved) {
                    log::warn!("saving the baseline: {e:#}");
                }
                self.baseline = Some(saved);
                self.monitor.reset();
                self.drift.reset();
                self.drift_reported = false;
                self.calibration_ended(true, "Belim will compare how you sit with this position.");
            }
            Err(e) => self.calibration_ended(false, &format!("Belim got {e}.")),
        }
    }

    /// Indicator, title, headline and detail of the current state.
    fn state_text(&self, now: f64) -> (Indicator, String, String, Option<&str>) {
        let neutral = |title: &str, headline: String, detail| {
            (Indicator::Neutral, title.to_string(), headline, detail)
        };
        if let Some(until) = self.paused_until {
            let headline = format!(
                "Paused · resumes in {} min",
                ((until - now) / 60.0).ceil().max(1.0) as u32
            );
            return (
                Indicator::Paused,
                "Paused".into(),
                headline,
                Some("Camera is off"),
            );
        }
        if let Some((headline, detail)) = &self.problem {
            return neutral(headline, headline.clone(), Some(detail.as_str()));
        }
        let Some(camera) = &self.camera else {
            return neutral("Starting camera…", "Starting camera…".into(), None);
        };
        if let Some(c) = &self.calibration {
            let (title, headline) = if now < c.collect_from {
                let s = (c.collect_from - now).ceil() as u32;
                ("Get ready", format!("Recording starts in {s} s"))
            } else {
                let s = (c.until - now).ceil() as u32;
                (
                    "Hold still",
                    format!("Recording your good posture · {s} s left"),
                )
            };
            return neutral(
                title,
                headline,
                Some("Sit up straight and look at the screen"),
            );
        }
        let Some(baseline) = &self.baseline else {
            return neutral(
                "Not set up yet",
                "Not set up yet".into(),
                Some("Sit up straight, then choose Set my good posture"),
            );
        };

        let sitting = format!("sitting {} min", (self.timer.sitting_s(now) / 60.0) as u32);
        let state = self.monitor.state();
        let (indicator, title, headline) = match state {
            PostureState::Away => (Indicator::Neutral, "Away", "Away".to_string()),
            PostureState::Unknown => (
                Indicator::Neutral,
                "Cannot see you clearly",
                "Posture: unsure".to_string(),
            ),
            PostureState::Good => (
                Indicator::Good,
                "Good posture",
                format!("Posture: good · {sitting}"),
            ),
            PostureState::BadPending | PostureState::Alerting => {
                let bad = self.monitor.dominant_bad();
                let title = match bad {
                    Some(Label::ForwardHead) => "Head too far forward",
                    Some(Label::LeaningIn) => "Too close to the screen",
                    Some(Label::HeadDown) => "Head down",
                    Some(Label::SideLean) => "Leaning sideways",
                    _ => "Check your posture",
                };
                let what = bad.map_or("needs attention", Label::describe);
                let indicator = if state == PostureState::Alerting {
                    Indicator::Alert
                } else {
                    Indicator::Pending
                };
                (indicator, title, format!("Posture: {what} · {sitting}"))
            }
        };
        let detail = if baseline.camera != camera.name() {
            Some("Set up with another camera: set your good posture again")
        } else if state == PostureState::Unknown {
            Some("Keep your face and shoulders in view")
        } else if self.mode == FrameMode::FaceOnly {
            Some("Face-only mode: shoulders not visible")
        } else {
            None
        };
        (indicator, title.to_string(), headline, detail)
    }

    fn status(&self, now: f64) -> Status {
        let (indicator, title, headline, detail) = self.state_text(now);
        let setup = match (&self.calibration, &self.calibration_result) {
            (Some(c), _) if now < c.collect_from => Some(Setup::GetReady {
                seconds: (c.collect_from - now).ceil() as u32,
            }),
            (Some(c), _) => Some(Setup::HoldStill {
                seconds_left: (c.until - now).ceil().max(0.0) as u32,
                total: CALIBRATION_COLLECT_S as u32,
            }),
            (None, Some((until, ok, message))) if now < *until => Some(Setup::Finished {
                ok: *ok,
                message: message.clone(),
            }),
            (None, _) => None,
        };
        Status {
            indicator,
            title,
            headline,
            detail: detail.map(Into::into),
            calibrated: self.baseline.is_some(),
            setup,
            sitting_min: (self.timer.sitting_s(now) / 60.0) as u32,
            break_in_min: self
                .timer
                .due_in_s(now)
                .filter(|_| self.camera.is_some())
                .map(|s| (s / 60.0).ceil() as u32),
            stats: Stats {
                watched_min: (self.watched_s / 60.0) as u32,
                good_min: (self.good_s / 60.0) as u32,
                alerts: self.alerts,
                breaks: self.breaks,
            },
        }
    }

    /// Send the status to the main thread when it changed.
    fn report(&mut self) {
        let status = self.status(self.clock.now());
        if self.last_status.as_ref() != Some(&status) {
            log::debug!("status: {} ({:?})", status.headline, status.detail);
            (self.emit)(WorkerEvent::Status(status.clone()));
            self.last_status = Some(status);
        }
    }
}
