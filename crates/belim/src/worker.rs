//! Worker thread: owns the camera and the vision pipeline, and reports status to the main thread.

use crate::camera::{self, CameraEntry, Capture};
use crate::config::Config;
use anyhow::Result;
use belim_core::calibration::{Baseline, Calibrator, DriftMonitor};
use belim_core::classifier::{Label, Opinion, RuleClassifier, Sensitivity, combine};
use belim_core::clock::{Clock, SystemClock};
use belim_core::exercises::{Exercise, GuidedStretch, Observation, StretchEvent, StretchProgress};
use belim_core::features::{self, Features, FrameMode};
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
/// A guided stretch that has not finished after this long ends by itself, so a forgotten one
/// does not keep posture alerts and break reminders off. Seconds.
const STRETCH_MAX_S: f64 = 15.0 * 60.0;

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
    /// Start a guided stretch. It counts as a break.
    StartStretch,
    /// Move the guided stretch on to its next exercise.
    SkipExercise,
    StopStretch,
    SnoozeBreak,
    SetSensitivity(Sensitivity),
    SetBreakInterval(u32),
    /// Switch to the camera with this index.
    SetCamera(u32),
    /// Ask for the camera list; answered with [`WorkerEvent::Cameras`].
    ListCameras,
    /// Share frames and poses through [`SharedPreview`] while the window is open.
    SetPreview(bool),
    /// Send a [`WorkerEvent::Processed`] for every processed frame.
    SetFrameReports(bool),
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
    /// A break reminder has fired and the user has neither taken the break nor snoozed it.
    pub break_due: bool,
    /// Set while a guided stretch runs.
    pub stretch: Option<StretchProgress>,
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
    /// The guided stretch counted a repetition.
    StretchRep,
    /// [`SharedPreview`] changed.
    Frame,
    /// Sent after every processed frame while [`Command::SetFrameReports`] is on.
    Processed(FrameReport),
}

/// The posture score of one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Score {
    /// 0 to 1; below 0.5 the frame counts as bad posture.
    pub value: f32,
    pub from_rules: bool,
    pub from_yolo: bool,
}

/// What the worker made of one frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameReport {
    pub state: PostureState,
    pub label: Label,
    pub score: Option<Score>,
    pub mode: FrameMode,
    pub sitting_s: f64,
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
        .spawn(move || {
            Worker::new(
                cfg,
                models_dir,
                baseline_file,
                preview,
                emit,
                SystemClock::default(),
            )
            .run(rx)
        })
        .expect("spawn worker thread");
    WorkerHandle {
        tx,
        thread: Some(thread),
    }
}

/// `baseline.json` in the data dir.
#[derive(Serialize, Deserialize)]
pub struct SavedBaseline {
    /// Name of the camera the good posture was recorded with.
    pub camera: String,
    width: usize,
    height: usize,
    /// Seconds since the Unix epoch.
    saved_at: u64,
    pub baseline: Baseline,
}

pub fn load_baseline(path: &Path) -> Option<SavedBaseline> {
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

/// The posture YOLO, if its model file is in `models_dir` and `yolo_weight` gives it a say.
pub fn load_yolo(models_dir: &Path, yolo_weight: f32) -> Option<PostureYolo> {
    if yolo_weight <= 0.0 {
        return None;
    }
    let path = models_dir.join(YOLO_FILE);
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

/// Label one frame and score its posture: the rules against the user's good posture, combined
/// with YOLO's opinion. YOLO only counts when there is a baseline, so callers can skip running
/// it otherwise. Without features nobody is there; without a baseline the label is Uncertain.
pub fn judge(
    features: Option<&Features>,
    baseline: Option<&Baseline>,
    classifier: &RuleClassifier,
    yolo: Option<Opinion>,
    yolo_weight: f32,
) -> (Label, Option<Score>) {
    let (f, b) = match (features, baseline) {
        (None, _) => return (Label::Away, None),
        (Some(_), None) => return (Label::Uncertain, None),
        (Some(f), Some(b)) => (f, b),
    };
    let rules = classifier.opinion(f, b);
    match combine(rules, yolo, yolo_weight) {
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

struct Calibration {
    collect_from: f64,
    until: f64,
    calibrator: Calibrator,
}

struct Stretch {
    exercises: GuidedStretch,
    /// When it ends by itself if it has not finished.
    until: f64,
}

struct Worker<E, C> {
    cfg: Config,
    models_dir: PathBuf,
    baseline_file: PathBuf,
    preview: SharedPreview,
    preview_on: bool,
    frame_reports: bool,
    emit: E,
    clock: C,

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
    stretch: Option<Stretch>,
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

impl<E: Fn(WorkerEvent), C: Clock> Worker<E, C> {
    fn new(
        cfg: Config,
        models_dir: PathBuf,
        baseline_file: PathBuf,
        preview: SharedPreview,
        emit: E,
        clock: C,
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
            frame_reports: false,
            emit,
            clock,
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
            stretch: None,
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
                self.stretch = None;
                self.calibration = Some(Calibration {
                    collect_from,
                    until: collect_from + CALIBRATION_COLLECT_S,
                    calibrator: Calibrator::new(),
                });
                self.calibration_result = None;
            }
            Command::TakeBreak => {
                // A guided stretch in progress already counted as this break.
                if self.stretch.take().is_none() {
                    self.breaks += 1;
                }
                self.timer.start_break(now);
                let idea = self.next_break_idea();
                self.notify("Break", idea);
            }
            Command::StartStretch => self.start_stretch(now),
            Command::SkipExercise => {
                if let Some(s) = &mut self.stretch {
                    s.exercises.skip();
                    self.announce_exercise();
                }
            }
            Command::StopStretch => self.stretch = None,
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
            Command::SetFrameReports(on) => self.frame_reports = on,
        }
    }

    fn start_stretch(&mut self, now: f64) {
        if self.stretch.is_some() {
            return;
        }
        // A camera that is still starting is fine: its frames follow in a moment.
        if self.paused_until.is_some() || self.problem.is_some() {
            self.notify(
                "The camera is off",
                "Resume or choose a working camera, then start the guided stretch.",
            );
            return;
        }
        self.calibration = None;
        self.timer.start_break(now);
        self.breaks += 1;
        // The posture monitor sits the stretch out, so a bad-posture episode from before it must
        // not carry on after it.
        self.monitor.reset();
        self.stretch = Some(Stretch {
            exercises: GuidedStretch::new(self.baseline.as_ref().map(|b| &b.baseline)),
            until: now + STRETCH_MAX_S,
        });
        self.announce_exercise();
    }

    /// Announce the exercise that starts now, or that the stretch is done, which ends it.
    fn announce_exercise(&mut self) {
        let Some(stretch) = &self.stretch else {
            return;
        };
        match stretch.exercises.progress() {
            Some(p) => {
                let title = format!("{}: {} of {}", p.exercise.name(), p.reps, p.target);
                let body = format!(
                    "Step {} of {}. {}",
                    p.index + 1,
                    p.total,
                    p.exercise.instruction()
                );
                self.notify(&title, &body);
            }
            None => {
                let done = stretch.exercises.completed();
                self.stretch = None;
                let body = format!(
                    "You did {done} of {} exercises. Sitting time starts again when you sit down.",
                    Exercise::ALL.len()
                );
                self.notify("Guided stretch done", &body);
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
        self.stretch = None;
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
            self.yolo = load_yolo(&self.models_dir, self.cfg.posture.yolo_weight);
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
            // Paused or no camera: whether the user sits or has left is unknown, so this time
            // counts as neither sitting nor a break.
            None => self.timer.freeze(now),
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

        let yolo = match (&features, &self.baseline) {
            (Some(_), Some(_)) => self.yolo_opinion(now),
            _ => None,
        };
        let (label, score) = judge(
            features.as_ref(),
            self.baseline.as_ref().map(|b| &b.baseline),
            &self.classifier,
            yolo,
            self.cfg.posture.yolo_weight,
        );
        if self.preview_on {
            self.set_preview(Some((&self.frame, pose.as_ref(), score)));
        }
        let gap = self.last_processed.replace(now).map_or(0.0, |t| now - t);
        // Exercises are not slouching, and the stretch is the break, so while it runs frames
        // only count repetitions.
        if self.stretch.is_some() {
            self.follow_stretch(now, pose.as_ref(), features.as_ref());
        } else {
            self.follow_sitting(now, gap, label, pose.is_some(), features.as_ref());
        }
        let state = self.monitor.state();
        if self.frame_reports {
            (self.emit)(WorkerEvent::Processed(FrameReport {
                state,
                label,
                score,
                mode: self.mode,
                sitting_s: self.timer.sitting_s(now),
            }));
        }

        let away = state == PostureState::Away;
        let fps = if away && self.calibration.is_none() {
            self.cfg.camera.fps_away
        } else {
            self.cfg.camera.fps_active
        };
        self.next_frame_at = now + 1.0 / f64::from(fps) - FRAME_SLACK_S;
    }

    /// Feed the posture monitor, the session totals, the sitting timer and the drift check.
    fn follow_sitting(
        &mut self,
        now: f64,
        gap: f64,
        label: Label,
        someone: bool,
        features: Option<&Features>,
    ) {
        if let Some(alert) = self.monitor.update(now, label) {
            self.alerts += 1;
            self.notify_as(Alert::Posture, "Posture check", alert.message());
        }
        if gap <= MAX_WATCHED_GAP_S {
            match self.monitor.state() {
                PostureState::Good => {
                    self.watched_s += gap;
                    self.good_s += gap;
                }
                PostureState::BadPending | PostureState::Alerting => self.watched_s += gap,
                PostureState::Away | PostureState::Unknown => {}
            }
        }
        // The timer waits minutes before an absence counts, so it needs no Away from the
        // monitor, which takes seconds and after a reset (as after a stretch) would count an
        // empty chair as sitting.
        let event = self.timer.update(now, someone);
        self.on_session_event(event);
        if let (Some(f), Some(b)) = (features, &self.baseline)
            && self.drift.update(now, f, &b.baseline)
            && !self.drift_reported
        {
            self.drift_reported = true;
            self.notify(
                "Calibrate again?",
                "You or the camera seem to have moved. Sit up straight and set your good posture again.",
            );
        }
    }

    /// Count the guided stretch's repetitions, announce each exercise, and end the stretch when
    /// it is done or has run too long.
    fn follow_stretch(&mut self, now: f64, pose: Option<&Pose>, features: Option<&Features>) {
        let Some(stretch) = &mut self.stretch else {
            return;
        };
        // The stretch is the break: its time is neither sitting nor away, and the grace for
        // leaving after a break started by hand counts from its end.
        self.timer.freeze(now);
        let seen = match (pose, features) {
            (Some(pose), Some(features)) => Observation::Person { pose, features },
            _ => Observation::Nobody,
        };
        let event = stretch.exercises.update(now, seen);
        if event.is_some() {
            (self.emit)(WorkerEvent::StretchRep);
        }
        if event == Some(StretchEvent::ExerciseDone) {
            self.announce_exercise();
        }
        if self.stretch.as_ref().is_some_and(|s| now >= s.until) {
            self.stretch = None;
            let body = format!(
                "It was not finished after {} minutes, so posture reminders are back on.",
                STRETCH_MAX_S / 60.0
            );
            self.notify("Guided stretch stopped", &body);
        }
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
        if let Some(p) = self.stretch.as_ref().and_then(|s| s.exercises.progress()) {
            let headline = format!(
                "{}: {} of {} · step {} of {}",
                p.exercise.name(),
                p.reps,
                p.target,
                p.index + 1,
                p.total
            );
            return neutral("Guided stretch", headline, Some(p.exercise.instruction()));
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
            break_due: self.timer.break_due(),
            stretch: self.stretch.as_ref().and_then(|s| s.exercises.progress()),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::TempDir;
    use belim_core::clock::FakeClock;
    use belim_core::types::{Landmark, lm};
    use std::cell::RefCell;
    use std::rc::Rc;

    const MIN: f64 = 60.0;

    /// A worker whose models folder does not exist, so it never opens a camera.
    fn worker() -> Worker<impl Fn(WorkerEvent), FakeClock> {
        Worker::new(
            Config::default(),
            PathBuf::from("/nonexistent/belim/models"),
            PathBuf::from("/nonexistent/belim/baseline.json"),
            SharedPreview::default(),
            |_| {},
            FakeClock::default(),
        )
    }

    /// What `process` tells the sitting timer, once a second for `seconds`.
    fn watch<E: Fn(WorkerEvent)>(w: &mut Worker<E, FakeClock>, seconds: f64, present: bool) {
        let end = w.clock.now() + seconds;
        while w.clock.now() < end {
            let event = w.timer.update(w.clock.now(), present);
            w.on_session_event(event);
            w.clock.advance(1.0);
        }
    }

    /// The worker loop without a camera, once a second for `seconds`.
    fn idle<E: Fn(WorkerEvent)>(w: &mut Worker<E, FakeClock>, seconds: f64) {
        let end = w.clock.now() + seconds;
        while w.clock.now() < end {
            w.tick();
            w.clock.advance(1.0);
        }
    }

    #[test]
    fn take_a_break_then_walk_away_counts_one_break() {
        let mut w = worker();
        watch(&mut w, 20.0 * MIN, true);
        w.handle(Command::TakeBreak);
        watch(&mut w, 3.0 * MIN + 30.0, false);
        assert_eq!(w.breaks, 1);
    }

    #[test]
    fn pause_counts_no_break_and_keeps_sitting_time() {
        let mut w = worker();
        watch(&mut w, 20.0 * MIN, true);
        let sitting = w.timer.sitting_s(w.clock.now());
        w.handle(Command::Pause(Duration::from_secs(30 * 60)));
        idle(&mut w, 5.0 * MIN);
        assert_eq!(w.breaks, 0);
        w.handle(Command::Resume);
        let now = w.clock.now();
        assert_eq!(w.timer.update(now, true), None);
        assert!((w.timer.sitting_s(now) - sitting).abs() < 1e-6);
    }

    #[test]
    fn camera_unavailable_counts_no_break_and_keeps_sitting_time() {
        let mut w = worker();
        watch(&mut w, 20.0 * MIN, true);
        let sitting = w.timer.sitting_s(w.clock.now());
        idle(&mut w, 10.0 * MIN);
        assert!(w.camera.is_none() && w.problem.is_some());
        assert_eq!(w.breaks, 0);
        let now = w.clock.now();
        assert_eq!(w.timer.update(now, true), None);
        assert!((w.timer.sitting_s(now) - sitting).abs() < 1e-6);
    }

    #[test]
    fn snooze_is_offered_only_when_a_break_is_due() {
        let mut w = worker();
        watch(&mut w, 10.0 * MIN, true);
        assert!(!w.status(w.clock.now()).break_due);
        let due = w.timer.due_in_s(w.clock.now());
        w.handle(Command::SnoozeBreak);
        assert_eq!(w.timer.due_in_s(w.clock.now()), due);
        watch(&mut w, 36.0 * MIN, true);
        assert!(w.status(w.clock.now()).break_due);
        w.handle(Command::SnoozeBreak);
        assert!(!w.status(w.clock.now()).break_due);
    }

    type Events = Rc<RefCell<Vec<WorkerEvent>>>;

    /// Sit until the first reminder has fired, with the clock a second past it.
    fn sit_until_reminded<E: Fn(WorkerEvent)>(w: &mut Worker<E, FakeClock>) {
        watch(w, 45.0 * MIN + 1.0, true);
    }

    /// Like `worker`, and a list of everything it tells the main thread.
    fn recording_worker() -> (Worker<impl Fn(WorkerEvent), FakeClock>, Events) {
        let events = Events::default();
        let sink = Rc::clone(&events);
        let w = Worker::new(
            Config::default(),
            PathBuf::from("/nonexistent/belim/models"),
            PathBuf::from("/nonexistent/belim/baseline.json"),
            SharedPreview::default(),
            move |e| sink.borrow_mut().push(e),
            FakeClock::default(),
        );
        (w, events)
    }

    fn notifications(events: &Events, kind: Alert) -> usize {
        let is_kind =
            |e: &&WorkerEvent| matches!(e, WorkerEvent::Notify { alert, .. } if *alert == kind);
        events.borrow().iter().filter(is_kind).count()
    }

    fn reports(events: &Events) -> Vec<FrameReport> {
        let report = |e: &WorkerEvent| match e {
            WorkerEvent::Processed(r) => Some(*r),
            _ => None,
        };
        events.borrow().iter().filter_map(report).collect()
    }

    #[test]
    fn a_due_break_stays_due_while_the_camera_is_gone() {
        let (mut w, events) = recording_worker();
        sit_until_reminded(&mut w);
        assert_eq!(notifications(&events, Alert::Break), 1);
        idle(&mut w, 10.0 * MIN);
        let status = w.status(w.clock.now());
        assert!(status.break_due);
        assert_eq!(status.break_in_min, None);
        assert_eq!(w.breaks, 0);
        assert_ne!(w.monitor.state(), PostureState::Away);
    }

    #[test]
    fn snoozing_while_the_camera_is_gone_counts_from_the_return() {
        let (mut w, events) = recording_worker();
        sit_until_reminded(&mut w);
        idle(&mut w, 10.0 * MIN);
        w.handle(Command::SnoozeBreak);
        assert!(!w.status(w.clock.now()).break_due);
        idle(&mut w, 30.0 * MIN);
        watch(&mut w, 10.0 * MIN, true);
        assert_eq!(notifications(&events, Alert::Break), 1);
        watch(&mut w, 1.0, true);
        assert_eq!(notifications(&events, Alert::Break), 2);
        assert!(w.status(w.clock.now()).break_due);
    }

    #[test]
    fn pausing_keeps_a_due_break_due() {
        let (mut w, _) = recording_worker();
        sit_until_reminded(&mut w);
        w.handle(Command::Pause(Duration::from_secs(30 * 60)));
        idle(&mut w, 5.0 * MIN);
        let status = w.status(w.clock.now());
        assert_eq!(status.indicator, Indicator::Paused);
        assert!(status.break_due);
        assert_eq!(w.breaks, 0);
    }

    #[test]
    fn a_pause_that_runs_out_resumes_without_losing_the_sitting_time() {
        let (mut w, _) = recording_worker();
        watch(&mut w, 20.0 * MIN, true);
        w.handle(Command::Pause(Duration::from_secs(5 * 60)));
        idle(&mut w, 6.0 * MIN);
        assert!(w.paused_until.is_none());
        assert_ne!(w.status(w.clock.now()).indicator, Indicator::Paused);
        assert_eq!(w.breaks, 0);
        let now = w.clock.now();
        assert_eq!(w.timer.update(now, true), None);
        assert!((w.timer.sitting_s(now) - 20.0 * MIN).abs() < 1e-6);
    }

    #[test]
    fn an_ignored_reminder_comes_back_after_another_interval_not_every_frame() {
        let (mut w, events) = recording_worker();
        sit_until_reminded(&mut w);
        assert_eq!(notifications(&events, Alert::Break), 1);
        watch(&mut w, 45.0 * MIN - 1.0, true);
        assert_eq!(notifications(&events, Alert::Break), 1);
        watch(&mut w, 1.0, true);
        assert_eq!(notifications(&events, Alert::Break), 2);
    }

    #[test]
    fn the_reminder_says_how_long_the_user_has_been_sitting() {
        let (mut w, events) = recording_worker();
        sit_until_reminded(&mut w);
        let events = events.borrow();
        let body = events.iter().find_map(|e| match e {
            WorkerEvent::Notify {
                alert: Alert::Break,
                body,
                ..
            } => Some(body),
            _ => None,
        });
        assert!(body.is_some_and(|b| b.starts_with("You have been sitting for 45 min.")));
    }

    #[test]
    fn taking_a_break_clears_a_due_reminder_and_counts_once() {
        for command in [Command::TakeBreak, Command::StartStretch] {
            let (mut w, events) = recording_worker();
            sit_until_reminded(&mut w);
            assert!(w.status(w.clock.now()).break_due);
            w.handle(command);
            let status = w.status(w.clock.now());
            assert!(!status.break_due, "{command:?}");
            assert_eq!(status.sitting_min, 0);
            assert_eq!(w.breaks, 1);
            assert_eq!(notifications(&events, Alert::Info), 1);
            watch(&mut w, 10.0 * MIN, false);
            assert_eq!(w.breaks, 1, "{command:?}: walking away counted again");
        }
    }

    #[test]
    fn the_interval_off_stops_reminders_and_turning_it_on_reminds_again() {
        let (mut w, events) = recording_worker();
        watch(&mut w, 10.0 * MIN, true);
        w.handle(Command::SetBreakInterval(0));
        assert_eq!(w.timer.due_in_s(w.clock.now()), None);
        watch(&mut w, 3.0 * 60.0 * MIN, true);
        assert_eq!(notifications(&events, Alert::Break), 0);
        assert!(!w.status(w.clock.now()).break_due);
        w.handle(Command::SetBreakInterval(30));
        watch(&mut w, 1.0, true);
        assert_eq!(notifications(&events, Alert::Break), 1);
    }

    #[test]
    fn a_longer_interval_clears_a_due_reminder_in_the_status() {
        let (mut w, _) = recording_worker();
        sit_until_reminded(&mut w);
        assert!(w.status(w.clock.now()).break_due);
        w.handle(Command::SetBreakInterval(60));
        assert!(!w.status(w.clock.now()).break_due);
        let due = w.timer.due_in_s(w.clock.now()).unwrap();
        assert!((due - (60.0 * MIN - w.clock.now())).abs() < 1e-6);
    }

    #[test]
    fn choosing_the_interval_that_is_already_set_changes_nothing() {
        let (mut w, events) = recording_worker();
        sit_until_reminded(&mut w);
        w.handle(Command::SnoozeBreak);
        let due = w.timer.due_in_s(w.clock.now());
        w.handle(Command::SetBreakInterval(w.cfg.breaks.interval_min));
        assert_eq!(
            w.timer.due_in_s(w.clock.now()),
            due,
            "the snooze was undone"
        );
        watch(&mut w, 1.0, true);
        assert_eq!(
            notifications(&events, Alert::Break),
            1,
            "reminded again at once"
        );
    }

    #[test]
    fn choosing_the_interval_that_is_already_set_keeps_a_due_reminder_due() {
        let (mut w, events) = recording_worker();
        sit_until_reminded(&mut w);
        assert_eq!(notifications(&events, Alert::Break), 1);
        let due = w.timer.due_in_s(w.clock.now());
        w.handle(Command::SetBreakInterval(w.cfg.breaks.interval_min));
        assert!(w.status(w.clock.now()).break_due);
        assert_eq!(w.timer.due_in_s(w.clock.now()), due);
        watch(&mut w, 1.0, true);
        assert_eq!(notifications(&events, Alert::Break), 1);
    }

    #[test]
    fn choosing_another_interval_after_a_snooze_counts_from_the_start_of_sitting() {
        let (mut w, events) = recording_worker();
        sit_until_reminded(&mut w);
        w.handle(Command::SnoozeBreak);
        w.handle(Command::SetBreakInterval(90));
        let due = w.timer.due_in_s(w.clock.now()).unwrap();
        assert!((due - (90.0 * MIN - w.clock.now())).abs() < 1e-6, "{due}");
        watch(&mut w, 40.0 * MIN, true);
        assert_eq!(notifications(&events, Alert::Break), 1);
    }

    fn features() -> Features {
        Features {
            neck_ratio: 0.5,
            head_pitch: 0.05,
            face_scale: 0.2,
            face_size_abs: 0.06,
            head_pitch_ears: 0.12,
            shoulder_width_px: 200.0,
            mode: FrameMode::Full,
            ..Features::default()
        }
    }

    fn opinion(good: f32, worst: Label) -> Option<Opinion> {
        Some(Opinion { good, worst })
    }

    #[test]
    fn nobody_in_view_is_away_whatever_else_is_known() {
        let c = RuleClassifier::default();
        let b = Baseline::from_single(&features());
        let yolo = opinion(0.9, Label::HeadDown);
        assert_eq!(judge(None, Some(&b), &c, yolo, 0.5), (Label::Away, None));
        assert_eq!(judge(None, None, &c, None, 0.5), (Label::Away, None));
    }

    #[test]
    fn without_a_good_posture_on_record_a_frame_is_uncertain() {
        let c = RuleClassifier::default();
        let f = features();
        let yolo = opinion(0.1, Label::HeadDown);
        assert_eq!(
            judge(Some(&f), None, &c, yolo, 0.5),
            (Label::Uncertain, None)
        );
    }

    #[test]
    fn the_rules_alone_score_the_baseline_posture_as_good() {
        let c = RuleClassifier::default();
        let f = features();
        let b = Baseline::from_single(&f);
        let (label, score) = judge(Some(&f), Some(&b), &c, None, 0.5);
        assert_eq!(label, Label::Good);
        let score = score.expect("a score");
        assert_eq!(score.value, 1.0);
        assert!(score.from_rules && !score.from_yolo);
    }

    #[test]
    fn rules_and_yolo_agreeing_on_a_slouch_name_the_rules_posture() {
        let c = RuleClassifier::default();
        let b = Baseline::from_single(&features());
        let slouch = Features {
            neck_ratio: 0.3,
            ..features()
        };
        let yolo = opinion(0.1, Label::HeadDown);
        let (label, score) = judge(Some(&slouch), Some(&b), &c, yolo, 0.5);
        assert_eq!(label, Label::ForwardHead);
        let score = score.expect("a score");
        assert!(score.value < 0.5);
        assert!(score.from_rules && score.from_yolo);
    }

    #[test]
    fn yolo_judges_alone_when_the_rules_cannot() {
        let c = RuleClassifier::default();
        let b = Baseline::from_single(&features());
        let unreadable = Features {
            mode: FrameMode::Uncertain,
            ..features()
        };
        let yolo = opinion(0.1, Label::HeadDown);
        let (label, score) = judge(Some(&unreadable), Some(&b), &c, yolo, 0.5);
        assert_eq!(label, Label::HeadDown);
        let score = score.expect("a score");
        assert!(!score.from_rules && score.from_yolo);
        let (label, score) = judge(Some(&unreadable), Some(&b), &c, None, 0.5);
        assert_eq!((label, score), (Label::Uncertain, None));
    }

    fn repo() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn yolo_is_off_without_a_weight_a_model_file_or_a_readable_model() {
        let models = repo().join("models");
        assert!(load_yolo(&models, 0.0).is_none());
        assert!(load_yolo(&models, -1.0).is_none());
        assert!(load_yolo(&repo().join("no-such-models"), 0.5).is_none());
        let broken = TempDir::new("broken-yolo");
        std::fs::write(broken.path().join(YOLO_FILE), b"not an onnx model").unwrap();
        assert!(load_yolo(broken.path(), 0.5).is_none());
    }

    #[test]
    fn yolo_loads_from_the_models_folder_when_it_has_a_weight() {
        assert!(load_yolo(&repo().join("models"), 0.5).is_some());
    }

    fn person() -> RgbFrame {
        crate::cli::read_frame(&repo().join("reference/test_frame_480.png"))
            .expect("reference frame")
    }

    /// A worker that has loaded the pose models, so `process` can be called on frames.
    fn seeing_worker() -> (Worker<impl Fn(WorkerEvent), FakeClock>, Events) {
        let (mut w, events) = recording_worker();
        w.pipeline = Some(
            Pipeline::load(&repo().join("models"), PipelineConfig::default()).expect("pose models"),
        );
        w.frame = person();
        (w, events)
    }

    #[test]
    fn processed_frames_are_reported_only_while_asked_for() {
        let (mut w, events) = seeing_worker();
        w.process();
        assert!(reports(&events).is_empty());
        w.handle(Command::SetFrameReports(true));
        w.clock.advance(1.0);
        w.process();
        let [report] = reports(&events)[..] else {
            panic!("expected one report");
        };
        assert_eq!(report.mode, FrameMode::Full);
        assert_eq!(report.label, Label::Uncertain, "no good posture on record");
        assert_eq!(report.score, None);
        assert!(
            (report.sitting_s - 1.0).abs() < 1e-6,
            "{}",
            report.sitting_s
        );
        w.handle(Command::SetFrameReports(false));
        w.clock.advance(1.0);
        w.process();
        assert_eq!(reports(&events).len(), 1);
    }

    /// The features of the person in `frame`, seen once without smoothing.
    fn features_of(frame: &RgbFrame) -> Features {
        let mut once = Pipeline::load(
            &repo().join("models"),
            PipelineConfig {
                smoothing: None,
                ..PipelineConfig::default()
            },
        )
        .expect("pose models");
        let pose = once
            .process(frame, 0.0)
            .unwrap()
            .cloned()
            .expect("a person");
        features::compute(&pose, frame.width as f32)
    }

    fn save_good_posture<E: Fn(WorkerEvent)>(w: &mut Worker<E, FakeClock>, good: &Features) {
        w.baseline = Some(SavedBaseline {
            camera: String::new(),
            width: w.frame.width,
            height: w.frame.height,
            saved_at: 0,
            baseline: Baseline::from_single(good),
        });
    }

    #[test]
    fn a_frame_like_the_saved_good_posture_scores_high() {
        let (mut w, events) = seeing_worker();
        let good = features_of(&w.frame);
        save_good_posture(&mut w, &good);
        w.handle(Command::SetFrameReports(true));
        w.process();
        let [report] = reports(&events)[..] else {
            panic!("expected one report");
        };
        assert_eq!(report.label, Label::Good);
        assert_eq!(report.state, PostureState::Good);
        let score = report.score.expect("a score");
        assert!(score.value > 0.9, "{}", score.value);
        assert!(score.from_rules && !score.from_yolo);
    }

    #[test]
    fn leaving_the_frame_for_three_minutes_counts_one_break() {
        let (mut w, events) = seeing_worker();
        w.handle(Command::SetFrameReports(true));
        w.process();
        let empty = RgbFrame::new(w.frame.width, w.frame.height);
        w.frame = empty;
        for _ in 0..21 {
            w.clock.advance(10.0);
            w.process();
        }
        assert_eq!(w.breaks, 1);
        let reports = reports(&events);
        let last = reports.last().expect("reports");
        assert_eq!(last.state, PostureState::Away);
        assert_eq!(last.label, Label::Away);
        assert_eq!(last.mode, FrameMode::Uncertain);
        assert_eq!(last.sitting_s, 0.0);
    }

    fn stretch<E: Fn(WorkerEvent)>(w: &Worker<E, FakeClock>) -> Option<StretchProgress> {
        w.status(w.clock.now()).stretch
    }

    fn titles(events: &Events) -> Vec<String> {
        let title = |e: &WorkerEvent| match e {
            WorkerEvent::Notify { title, .. } => Some(title.clone()),
            _ => None,
        };
        events.borrow().iter().filter_map(title).collect()
    }

    /// Process the current frame every `step` seconds for `seconds`. Steps of 5 s are far apart
    /// for a camera, but the posture monitor still sees several frames within its window and
    /// alert delay.
    fn see<E: Fn(WorkerEvent)>(w: &mut Worker<E, FakeClock>, seconds: f64, step: f64) {
        let end = w.clock.now() + seconds;
        while w.clock.now() < end {
            w.process();
            w.clock.advance(step);
        }
    }

    #[test]
    fn starting_a_guided_stretch_counts_one_break_and_announces_the_first_exercise() {
        let (mut w, events) = recording_worker();
        sit_until_reminded(&mut w);
        w.handle(Command::StartStretch);
        w.handle(Command::StartStretch);
        let status = w.status(w.clock.now());
        assert_eq!(w.breaks, 1);
        assert!(!status.break_due);
        assert_eq!(status.sitting_min, 0);
        assert_eq!(
            status.stretch,
            Some(StretchProgress {
                exercise: Exercise::ArmRaises,
                reps: 0,
                target: 5,
                index: 0,
                total: 4,
            })
        );
        assert_eq!(titles(&events)[1..], ["Arm raises: 0 of 5"]);
    }

    #[test]
    fn skip_moves_through_the_exercises_and_skipping_the_last_finishes_the_stretch() {
        let (mut w, events) = recording_worker();
        w.handle(Command::StartStretch);
        for (i, exercise) in Exercise::ALL.into_iter().enumerate() {
            let p = stretch(&w).expect("a stretch");
            assert_eq!((p.exercise, p.index), (exercise, i));
            w.handle(Command::SkipExercise);
        }
        assert_eq!(stretch(&w), None);
        assert_eq!(
            titles(&events),
            [
                "Arm raises: 0 of 5",
                "Neck turns: 0 of 6",
                "Shoulder shrugs: 0 of 5",
                "Stand up and walk: 0 of 1",
                "Guided stretch done",
            ]
        );
        w.handle(Command::SkipExercise);
        assert_eq!(titles(&events).len(), 5);
        assert_eq!(w.breaks, 1);
    }

    #[test]
    fn stop_ends_the_stretch_quietly_and_another_stretch_is_another_break() {
        let (mut w, events) = recording_worker();
        w.handle(Command::StartStretch);
        w.handle(Command::StopStretch);
        assert_eq!(stretch(&w), None);
        assert_eq!(titles(&events).len(), 1);
        w.handle(Command::StartStretch);
        assert!(stretch(&w).is_some());
        assert_eq!(w.breaks, 2);
    }

    #[test]
    fn taking_a_break_during_a_stretch_ends_it_without_counting_again() {
        let (mut w, _) = recording_worker();
        w.handle(Command::StartStretch);
        w.handle(Command::TakeBreak);
        assert_eq!(stretch(&w), None);
        assert_eq!(w.breaks, 1);
    }

    #[test]
    fn a_stretch_does_not_start_while_paused_or_with_the_camera_failing() {
        let (mut w, events) = recording_worker();
        w.handle(Command::Pause(Duration::from_secs(30 * 60)));
        w.handle(Command::StartStretch);
        assert_eq!(stretch(&w), None);
        assert_eq!(titles(&events), ["The camera is off"]);
        w.handle(Command::Resume);
        idle(&mut w, 1.0);
        assert!(w.problem.is_some());
        w.handle(Command::StartStretch);
        assert_eq!(stretch(&w), None);
        assert_eq!(titles(&events), ["The camera is off"; 2]);
        assert_eq!(w.breaks, 0);
    }

    #[test]
    fn pausing_or_losing_the_camera_ends_a_running_stretch() {
        let (mut w, _) = recording_worker();
        w.handle(Command::StartStretch);
        w.handle(Command::Pause(Duration::from_secs(30 * 60)));
        assert_eq!(stretch(&w), None);
        w.handle(Command::Resume);
        w.handle(Command::StartStretch);
        assert!(stretch(&w).is_some());
        idle(&mut w, 1.0);
        assert!(w.problem.is_some());
        assert_eq!(stretch(&w), None);
        assert_eq!(w.breaks, 2);
    }

    #[test]
    fn posture_alerts_wait_while_a_stretch_runs() {
        let (mut w, events) = seeing_worker();
        let mut good = features_of(&w.frame);
        // The frame now reads as the head pushed forward.
        good.neck_ratio *= 1.5;
        save_good_posture(&mut w, &good);
        w.handle(Command::StartStretch);
        see(&mut w, MIN, 5.0);
        assert!(stretch(&w).is_some());
        assert_eq!(notifications(&events, Alert::Posture), 0);
        assert_eq!(w.monitor.state(), PostureState::Unknown);
        w.handle(Command::StopStretch);
        see(&mut w, MIN, 5.0);
        assert_eq!(notifications(&events, Alert::Posture), 1);
    }

    #[test]
    fn a_stretch_then_staying_away_after_its_walk_counts_one_break() {
        let (mut w, events) = seeing_worker();
        see(&mut w, MIN, 5.0);
        w.handle(Command::StartStretch);
        for _ in 0..3 {
            w.handle(Command::SkipExercise);
        }
        assert_eq!(
            stretch(&w).map(|p| p.exercise),
            Some(Exercise::StandAndWalk)
        );
        w.frame = RgbFrame::new(w.frame.width, w.frame.height);
        for _ in 0..18 {
            w.clock.advance(20.0);
            w.process();
        }
        assert_eq!(stretch(&w), None);
        assert_eq!(titles(&events).last().unwrap(), "Guided stretch done");
        let reps = events
            .borrow()
            .iter()
            .filter(|e| **e == WorkerEvent::StretchRep)
            .count();
        assert_eq!(reps, 1);
        assert_eq!(w.breaks, 1);
        assert_eq!(w.timer.sitting_s(w.clock.now()), 0.0);
    }

    #[test]
    fn staying_a_little_after_taking_a_break_then_leaving_counts_one_break() {
        let mut w = worker();
        watch(&mut w, 20.0 * MIN, true);
        w.handle(Command::TakeBreak);
        watch(&mut w, 20.0, true);
        watch(&mut w, 3.0 * MIN + 30.0, false);
        watch(&mut w, MIN, true);
        assert_eq!(w.breaks, 1);
    }

    #[test]
    fn sitting_on_after_taking_a_break_then_leaving_counts_a_new_break() {
        let mut w = worker();
        w.handle(Command::TakeBreak);
        watch(&mut w, 40.0 * MIN, true);
        watch(&mut w, 3.0 * MIN + 30.0, false);
        assert_eq!(w.breaks, 2);
    }

    #[test]
    fn coming_back_briefly_after_a_long_stretch_then_leaving_counts_one_break() {
        let (mut w, _) = seeing_worker();
        let person = w.frame.clone();
        let empty = RgbFrame::new(person.width, person.height);
        see(&mut w, MIN, 20.0);
        w.handle(Command::StartStretch);
        // Longer than the grace for leaving after a break, before the walk even starts.
        see(&mut w, 6.0 * MIN, MIN);
        for _ in 0..3 {
            w.handle(Command::SkipExercise);
        }
        w.frame = empty.clone();
        see(&mut w, 1.5 * MIN, 20.0);
        assert_eq!(stretch(&w), None);
        w.frame = person;
        see(&mut w, 40.0, 20.0);
        w.frame = empty;
        see(&mut w, 4.0 * MIN, 20.0);
        assert_eq!(w.breaks, 1);
    }

    #[test]
    fn a_stretch_left_running_ends_by_itself() {
        let (mut w, events) = seeing_worker();
        w.handle(Command::StartStretch);
        w.process();
        w.clock.advance(STRETCH_MAX_S);
        w.process();
        assert_eq!(stretch(&w), None);
        assert_eq!(titles(&events).last().unwrap(), "Guided stretch stopped");
        assert_eq!(w.breaks, 1);
    }

    fn chimes(events: &Events) -> usize {
        events
            .borrow()
            .iter()
            .filter(|e| **e == WorkerEvent::StretchRep)
            .count()
    }

    fn landmark(pose: &mut Pose, i: usize, x: f32, y: f32) {
        pose.landmarks[i] = Landmark {
            x,
            y,
            z: 0.0,
            visibility: 1.0,
            presence: 1.0,
        };
    }

    /// Sitting upright facing the camera with the hands at chest height: shoulders 200 px apart
    /// at y = 210, ears 100 px above them, wrists below them.
    fn upright() -> Pose {
        let mut pose = Pose::default();
        landmark(&mut pose, lm::NOSE, 320.0, 120.0);
        landmark(&mut pose, lm::LEFT_EYE, 340.0, 100.0);
        landmark(&mut pose, lm::RIGHT_EYE, 300.0, 100.0);
        landmark(&mut pose, lm::LEFT_EAR, 360.0, 110.0);
        landmark(&mut pose, lm::RIGHT_EAR, 280.0, 110.0);
        landmark(&mut pose, lm::LEFT_SHOULDER, 420.0, 210.0);
        landmark(&mut pose, lm::RIGHT_SHOULDER, 220.0, 210.0);
        landmark(&mut pose, lm::LEFT_WRIST, 400.0, 300.0);
        landmark(&mut pose, lm::RIGHT_WRIST, 240.0, 300.0);
        pose
    }

    fn hands_up() -> Pose {
        let mut pose = upright();
        pose.landmarks[lm::LEFT_WRIST].y = 60.0;
        pose.landmarks[lm::RIGHT_WRIST].y = 60.0;
        pose
    }

    fn head_turned(offset: f32) -> Pose {
        let mut pose = upright();
        pose.landmarks[lm::NOSE].x = 320.0 + offset * 200.0;
        pose
    }

    fn shoulders_up(rise: f32) -> Pose {
        let mut pose = upright();
        pose.landmarks[lm::LEFT_SHOULDER].y -= rise * 200.0;
        pose.landmarks[lm::RIGHT_SHOULDER].y -= rise * 200.0;
        pose
    }

    /// Show the running stretch `pose` (or nobody) every 0.25 s for `seconds`.
    fn drive_stretch<E: Fn(WorkerEvent)>(
        w: &mut Worker<E, FakeClock>,
        pose: Option<&Pose>,
        seconds: f64,
    ) {
        let features = pose.map(|p| features::compute(p, 640.0));
        let end = w.clock.now() + seconds;
        while w.clock.now() < end - 1e-9 {
            let now = w.clock.now();
            w.follow_stretch(now, pose, features.as_ref());
            w.clock.advance(0.25);
        }
    }

    #[test]
    fn a_refused_stretch_leaves_the_reminder_and_the_sitting_time_alone() {
        for camera_failing in [false, true] {
            let (mut w, events) = recording_worker();
            sit_until_reminded(&mut w);
            let sitting = w.timer.sitting_s(w.clock.now());
            if !camera_failing {
                w.handle(Command::Pause(Duration::from_secs(30 * 60)));
            }
            idle(&mut w, 10.0 * MIN);
            assert_eq!(w.problem.is_some(), camera_failing);
            w.handle(Command::StartStretch);
            let status = w.status(w.clock.now());
            assert_eq!(status.stretch, None, "camera failing: {camera_failing}");
            assert!(status.break_due, "camera failing: {camera_failing}");
            assert_eq!(w.breaks, 0);
            assert!((w.timer.sitting_s(w.clock.now()) - sitting).abs() < 1e-6);
            assert_eq!(notifications(&events, Alert::Info), 1);
            assert_eq!(titles(&events).last().unwrap(), "The camera is off");
        }
    }

    #[test]
    fn stopping_or_skipping_with_no_stretch_running_changes_nothing() {
        let (mut w, events) = recording_worker();
        sit_until_reminded(&mut w);
        let due = w.timer.due_in_s(w.clock.now());
        let told = events.borrow().len();
        for _ in 0..2 {
            w.handle(Command::StopStretch);
            w.handle(Command::SkipExercise);
        }
        assert_eq!(events.borrow().len(), told);
        assert_eq!(stretch(&w), None);
        assert_eq!(w.breaks, 0);
        assert!(w.status(w.clock.now()).break_due);
        assert_eq!(w.timer.due_in_s(w.clock.now()), due);

        w.handle(Command::StartStretch);
        for _ in 0..4 {
            w.handle(Command::SkipExercise);
        }
        let told = events.borrow().len();
        w.handle(Command::StopStretch);
        w.handle(Command::SkipExercise);
        assert_eq!(events.borrow().len(), told);
        assert_eq!(w.breaks, 1);
    }

    #[test]
    fn stopping_or_skipping_leaves_a_calibration_under_way_alone() {
        let (mut w, _) = recording_worker();
        w.calibration = Some(Calibration {
            collect_from: 3.0,
            until: 13.0,
            calibrator: Calibrator::new(),
        });
        w.handle(Command::StopStretch);
        w.handle(Command::SkipExercise);
        assert!(w.calibration.is_some());
    }

    #[test]
    fn starting_a_stretch_ends_a_calibration_and_a_refused_calibration_leaves_the_stretch() {
        let (mut w, events) = recording_worker();
        w.calibration = Some(Calibration {
            collect_from: 3.0,
            until: 13.0,
            calibrator: Calibrator::new(),
        });
        w.handle(Command::StartStretch);
        assert!(w.calibration.is_none());
        assert!(stretch(&w).is_some());
        w.handle(Command::Calibrate);
        assert!(w.calibration.is_none());
        assert!(stretch(&w).is_some());
        assert_eq!(titles(&events).last().unwrap(), "The camera is off");
    }

    #[test]
    fn skipping_every_exercise_is_no_rep_and_the_end_says_nothing_was_done() {
        let (mut w, events) = recording_worker();
        w.handle(Command::StartStretch);
        for _ in 0..4 {
            w.handle(Command::SkipExercise);
        }
        assert_eq!(chimes(&events), 0);
        let events = events.borrow();
        let Some(WorkerEvent::Notify { title, body, .. }) = events.last() else {
            panic!("expected a notification last");
        };
        assert_eq!(title, "Guided stretch done");
        assert!(body.starts_with("You did 0 of 4 exercises."), "{body}");
    }

    #[test]
    fn switching_the_camera_ends_a_running_stretch_silently() {
        let (mut w, events) = recording_worker();
        w.handle(Command::StartStretch);
        let told = events.borrow().len();
        w.handle(Command::SetCamera(1));
        assert_eq!(stretch(&w), None);
        assert_eq!(events.borrow().len(), told);
        assert_eq!(w.cfg.camera.index, 1);
        assert_eq!(w.breaks, 1);
        w.handle(Command::StartStretch);
        assert!(stretch(&w).is_some());
        assert_eq!(w.breaks, 2);
    }

    #[test]
    fn a_stretch_stops_after_fifteen_minutes_and_not_a_moment_before() {
        let (mut w, events) = seeing_worker();
        w.handle(Command::StartStretch);
        for minute in 0..14 {
            w.process();
            if minute == 10 {
                w.handle(Command::SkipExercise);
            }
            w.clock.advance(MIN);
        }
        w.clock.advance(MIN - 0.5);
        w.process();
        assert!(stretch(&w).is_some(), "stopped at 14 min 59.5 s");
        assert_eq!(w.clock.now(), STRETCH_MAX_S - 0.5);
        w.clock.advance(0.5);
        w.process();
        assert_eq!(stretch(&w), None);
        let last = events.borrow().iter().rev().find_map(|e| match e {
            WorkerEvent::Notify { title, body, .. } => Some((title.clone(), body.clone())),
            _ => None,
        });
        let (title, body) = last.expect("a notification");
        assert_eq!(title, "Guided stretch stopped");
        assert!(body.contains("15 minutes"), "{body}");
        assert_eq!(w.breaks, 1);

        let told = titles(&events).len();
        see(&mut w, 30.0, 5.0);
        assert_eq!(titles(&events).len(), told, "the stop was announced again");
        assert!(w.timer.sitting_s(w.clock.now()) > 20.0);
    }

    #[test]
    fn posture_alerts_return_when_the_stretch_ends_however_it_ends() {
        for ending in [
            "stopped",
            "every exercise skipped",
            "a break taken",
            "timed out",
        ] {
            let (mut w, events) = seeing_worker();
            let mut good = features_of(&w.frame);
            good.neck_ratio *= 1.5;
            save_good_posture(&mut w, &good);
            w.handle(Command::StartStretch);
            see(&mut w, MIN, 5.0);
            assert_eq!(notifications(&events, Alert::Posture), 0, "{ending}");
            match ending {
                "stopped" => w.handle(Command::StopStretch),
                "every exercise skipped" => {
                    for _ in 0..4 {
                        w.handle(Command::SkipExercise);
                    }
                }
                "a break taken" => w.handle(Command::TakeBreak),
                _ => {
                    w.clock.advance(STRETCH_MAX_S);
                    w.process();
                }
            }
            assert_eq!(stretch(&w), None, "{ending}");
            see(&mut w, MIN, 5.0);
            assert_eq!(notifications(&events, Alert::Posture), 1, "{ending}");
        }
    }

    #[test]
    fn a_bad_posture_episode_from_before_a_stretch_starts_over_after_it() {
        let (mut w, events) = seeing_worker();
        let mut good = features_of(&w.frame);
        good.neck_ratio *= 1.5;
        save_good_posture(&mut w, &good);
        see(&mut w, 40.0, 5.0);
        assert_eq!(notifications(&events, Alert::Posture), 0);
        w.handle(Command::StartStretch);
        w.handle(Command::StopStretch);
        see(&mut w, 40.0, 5.0);
        assert_eq!(
            notifications(&events, Alert::Posture),
            0,
            "the alert delay counted the episode from before the stretch"
        );
        see(&mut w, MIN, 5.0);
        assert_eq!(notifications(&events, Alert::Posture), 1);
    }

    #[test]
    fn frames_in_a_stretch_add_to_no_totals_and_do_not_start_the_sitting_timer() {
        let (mut w, _) = seeing_worker();
        let good = features_of(&w.frame);
        save_good_posture(&mut w, &good);
        see(&mut w, 20.0, 1.0);
        let (watched, good_s) = (w.watched_s, w.good_s);
        assert!(watched > 10.0 && good_s > 10.0, "{watched} {good_s}");

        w.handle(Command::StartStretch);
        see(&mut w, 60.0, 1.0);
        assert_eq!((w.watched_s, w.good_s), (watched, good_s));
        assert_eq!(w.timer.sitting_s(w.clock.now()), 0.0);
        assert_eq!(w.status(w.clock.now()).sitting_min, 0);

        w.handle(Command::StopStretch);
        see(&mut w, 20.0, 1.0);
        assert!(w.watched_s > watched + 10.0, "{}", w.watched_s);
        assert!(w.good_s > good_s + 10.0);
        let sitting = w.timer.sitting_s(w.clock.now());
        assert!((19.0..=20.0).contains(&sitting), "{sitting}");
    }

    #[test]
    fn the_drift_hint_waits_for_the_end_of_a_stretch() {
        let (mut w, events) = seeing_worker();
        let mut good = features_of(&w.frame);
        good.shoulder_width_px *= 2.0;
        save_good_posture(&mut w, &good);
        let hints = |events: &Events| {
            titles(events)
                .iter()
                .filter(|t| *t == "Calibrate again?")
                .count()
        };
        w.handle(Command::StartStretch);
        see(&mut w, 300.0, 10.0);
        assert_eq!(hints(&events), 0);
        w.handle(Command::StopStretch);
        see(&mut w, 100.0, 10.0);
        assert_eq!(hints(&events), 0, "less than two minutes of drift so far");
        see(&mut w, 100.0, 10.0);
        assert_eq!(hints(&events), 1);
    }

    #[test]
    fn a_whole_guided_stretch_chimes_for_every_rep_and_announces_each_step_once() {
        for saved_posture in [true, false] {
            let (mut w, events) = recording_worker();
            if saved_posture {
                save_good_posture(&mut w, &features::compute(&upright(), 640.0));
            }
            w.handle(Command::StartStretch);
            let announced = |events: &Events| titles(events).len();
            drive_stretch(&mut w, Some(&upright()), 10.0);
            assert_eq!((chimes(&events), announced(&events)), (0, 1));

            for _ in 0..5 {
                drive_stretch(&mut w, Some(&hands_up()), 1.0);
                drive_stretch(&mut w, Some(&upright()), 1.0);
            }
            assert_eq!(chimes(&events), 5, "arm raises");
            assert_eq!(
                titles(&events),
                ["Arm raises: 0 of 5", "Neck turns: 0 of 6"]
            );

            for _ in 0..3 {
                drive_stretch(&mut w, Some(&head_turned(0.4)), 1.0);
                drive_stretch(&mut w, Some(&head_turned(-0.4)), 1.0);
            }
            assert_eq!(chimes(&events), 11, "neck turns");
            assert_eq!(announced(&events), 3);

            drive_stretch(&mut w, Some(&upright()), 1.5);
            for _ in 0..5 {
                drive_stretch(&mut w, Some(&shoulders_up(0.2)), 0.5);
                drive_stretch(&mut w, Some(&upright()), 0.5);
            }
            assert_eq!(
                chimes(&events),
                16,
                "shoulder shrugs, saved posture: {saved_posture}"
            );
            assert_eq!(announced(&events), 4);
            assert_eq!(
                stretch(&w).map(|p| p.exercise),
                Some(Exercise::StandAndWalk)
            );

            drive_stretch(&mut w, None, 61.0);
            assert_eq!(chimes(&events), 17);
            assert_eq!(stretch(&w), None);
            let titles = titles(&events);
            assert_eq!(titles.len(), 5);
            assert_eq!(titles.last().unwrap(), "Guided stretch done");
            let body = events.borrow().iter().rev().find_map(|e| match e {
                WorkerEvent::Notify { body, .. } => Some(body.clone()),
                _ => None,
            });
            assert!(body.unwrap().starts_with("You did 4 of 4 exercises."));
            assert_eq!(w.breaks, 1);
        }
    }
}
