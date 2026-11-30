//! Worker thread: owns the camera and the vision pipeline, and reports status to the main thread.

use belim_core::classifier::Sensitivity;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Commands from the tray to the worker.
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
    Quit,
}

/// Tray colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Indicator {
    Good,
    Pending,
    Alert,
    /// Unknown, away, camera unavailable.
    Neutral,
    Paused,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Status {
    pub indicator: Indicator,
    /// First line, e.g. "Posture: good · sitting 23 min".
    pub headline: String,
    /// Optional second line, e.g. "Face-only mode: shoulders not visible".
    pub detail: Option<String>,
}

/// Events from the worker to the main thread.
#[derive(Clone, Debug, PartialEq)]
pub enum WorkerEvent {
    Status(Status),
    Notify { title: String, body: String },
}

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
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Start the worker. `emit` delivers events to the main thread (an event-loop proxy).
pub fn spawn(emit: impl Fn(WorkerEvent) + Send + 'static) -> WorkerHandle {
    let (tx, rx) = channel();
    let thread = std::thread::Builder::new()
        .name("belim-worker".into())
        .spawn(move || run(rx, emit))
        .expect("spawn worker thread");
    WorkerHandle {
        tx,
        thread: Some(thread),
    }
}

fn run(rx: Receiver<Command>, emit: impl Fn(WorkerEvent)) {
    let mut paused_until: Option<Instant> = None;
    let report = |paused_until: Option<Instant>| {
        let status = match paused_until {
            Some(until) => Status {
                indicator: Indicator::Paused,
                headline: format!(
                    "Paused · resumes in {} min",
                    until.saturating_duration_since(Instant::now()).as_secs() / 60 + 1
                ),
                detail: Some("Camera is off".into()),
            },
            None => Status {
                indicator: Indicator::Neutral,
                headline: "Posture: waiting for camera".into(),
                detail: Some("Pose tracking is being connected".into()),
            },
        };
        emit(WorkerEvent::Status(status));
    };
    report(paused_until);
    loop {
        let cmd = match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(c) => c,
            Err(RecvTimeoutError::Timeout) => {
                if paused_until.is_some_and(|t| Instant::now() >= t) {
                    paused_until = None;
                }
                report(paused_until);
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => return,
        };
        match cmd {
            Command::Quit => return,
            Command::Pause(d) => paused_until = Some(Instant::now() + d),
            Command::Resume => paused_until = None,
            Command::Calibrate => emit(WorkerEvent::Notify {
                title: "Calibration".into(),
                body: "Sit up straight and look at the screen. Calibration starts in 3 seconds."
                    .into(),
            }),
            Command::TakeBreak | Command::StartStretch => emit(WorkerEvent::Notify {
                title: "Break".into(),
                body: "Stand up, roll your shoulders and look at something far away.".into(),
            }),
            Command::SnoozeBreak | Command::SetSensitivity(_) | Command::SetBreakInterval(_) => {}
        }
        report(paused_until);
    }
}
