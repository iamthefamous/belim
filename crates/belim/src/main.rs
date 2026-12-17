//! Belim: posture and break reminder in the system tray.

mod camera;
mod cli;
mod config;
mod notify;
mod platform;
mod sound;
#[cfg(test)]
mod testing;
mod tray;
mod window;
mod worker;

use anyhow::Result;
use belim_core::APP_NAME;
use belim_core::classifier::Sensitivity;
use camera::CameraEntry;
use clap::Parser;
use config::{Config, Dirs, Theme};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tray::Tray;
use tray_icon::menu::MenuEvent;
use window::{View, Window};
use winit::application::ApplicationHandler;
use winit::event::{StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::window::WindowId;
use worker::{Alert, Command, SharedPreview, Status, WorkerEvent, WorkerHandle};

#[derive(Parser)]
#[command(
    name = "belim",
    version,
    about = "Posture and break reminder in the system tray",
    args_conflicts_with_subcommands = true
)]
struct Cli {
    /// Start in the tray without opening the window.
    #[arg(long)]
    hidden: bool,
    #[command(subcommand)]
    command: Option<cli::Command>,
}

/// What a click in the tray menu or in the window asks for.
#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    OpenWindow,
    Calibrate,
    Pause(Duration),
    Resume,
    TakeBreak,
    StartStretch,
    SkipExercise,
    StopStretch,
    SnoozeBreak,
    Sensitivity(Sensitivity),
    BreakInterval(u32),
    SelectCamera(u32),
    RefreshCameras,
    Theme(Theme),
    ShowSkeleton(bool),
    /// Use this sound file (empty for none) for this kind of alert.
    Sound(Alert, String),
    PlaySound(String),
    OpenSounds,
    OpenSettings,
    OpenData,
    ToggleStartAtLogin,
    About,
    Quit,
}

enum UserEvent {
    Menu(MenuEvent),
    Worker(WorkerEvent),
    /// The window's UI wants to be drawn again after this delay.
    Repaint(Duration),
}

struct App {
    cfg: Config,
    dirs: Dirs,
    proxy: EventLoopProxy<UserEvent>,
    tray: Option<Tray>,
    worker: Option<WorkerHandle>,
    window: Option<Window>,
    /// Open the window as soon as the event loop is ready.
    show_window: bool,
    /// Camera frames for the window. The worker only fills it while the window is open.
    preview: SharedPreview,
    status: Status,
    cameras: Vec<CameraEntry>,
}

impl App {
    fn send(&self, c: Command) {
        if let Some(w) = &self.worker {
            w.send(c);
        }
    }

    fn save_config(&self) {
        if let Err(e) = self.cfg.save(&self.dirs.config_file) {
            log::warn!("saving config: {e:#}");
        }
    }

    fn open_window(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(w) = &self.window {
            return w.focus();
        }
        let proxy = Mutex::new(self.proxy.clone());
        let request_repaint = move |delay| {
            if let Ok(proxy) = proxy.lock() {
                let _ = proxy.send_event(UserEvent::Repaint(delay));
            }
        };
        match Window::open(event_loop, self.preview.clone(), request_repaint) {
            Ok(w) => {
                self.window = Some(w);
                self.send(Command::SetPreview(true));
                self.send(Command::ListCameras);
            }
            Err(e) => {
                log::error!("window unavailable: {e:#}");
                notify::show(APP_NAME, "The window could not be opened.");
            }
        }
    }

    fn close_window(&mut self, event_loop: &ActiveEventLoop) {
        self.window = None;
        self.send(Command::SetPreview(false));
        event_loop.set_control_flow(ControlFlow::Wait);
        // Without a tray icon there would be no way back to the app.
        if self.tray.is_none() {
            self.quit(event_loop);
        }
    }

    fn redraw_window(&self) {
        if let Some(w) = &self.window {
            w.request_redraw();
        }
    }

    fn quit(&mut self, event_loop: &ActiveEventLoop) {
        if let Some(w) = self.worker.take() {
            w.stop();
        }
        event_loop.exit();
    }

    fn handle(&mut self, action: Action, event_loop: &ActiveEventLoop) {
        match action {
            Action::OpenWindow => self.open_window(event_loop),
            Action::SelectCamera(index) => {
                self.cfg.camera.index = index;
                self.save_config();
                self.send(Command::SetCamera(index));
            }
            Action::RefreshCameras => self.send(Command::ListCameras),
            Action::Theme(theme) => {
                self.cfg.app.theme = theme;
                self.save_config();
            }
            Action::ShowSkeleton(on) => {
                self.cfg.app.show_skeleton = on;
                self.save_config();
            }
            Action::Sound(alert, name) => {
                // Let the user hear the choice.
                sound::play(&self.dirs.sounds_dir(), &name);
                match alert {
                    Alert::Posture => self.cfg.app.posture_sound = name,
                    Alert::Break => self.cfg.app.break_sound = name,
                    Alert::Info => return,
                }
                self.save_config();
            }
            Action::PlaySound(name) => sound::play(&self.dirs.sounds_dir(), &name),
            Action::OpenSounds => platform::open_path(&self.dirs.sounds_dir()),
            Action::Calibrate => self.send(Command::Calibrate),
            Action::Pause(d) => self.send(Command::Pause(d)),
            Action::Resume => self.send(Command::Resume),
            Action::TakeBreak => self.send(Command::TakeBreak),
            Action::StartStretch => self.send(Command::StartStretch),
            Action::SkipExercise => self.send(Command::SkipExercise),
            Action::StopStretch => self.send(Command::StopStretch),
            Action::SnoozeBreak => self.send(Command::SnoozeBreak),
            Action::Sensitivity(s) => {
                self.cfg.posture.sensitivity = s;
                self.save_config();
                if let Some(t) = &self.tray {
                    t.set_sensitivity(s);
                }
                self.send(Command::SetSensitivity(s));
            }
            Action::BreakInterval(m) => {
                self.cfg.breaks.interval_min = m;
                self.save_config();
                if let Some(t) = &mut self.tray {
                    t.set_break_interval(m);
                }
                self.send(Command::SetBreakInterval(m));
            }
            Action::OpenSettings => platform::open_path(&self.dirs.config_file),
            Action::OpenData => {
                let _ = std::fs::create_dir_all(&self.dirs.data_dir);
                platform::open_path(&self.dirs.data_dir);
            }
            Action::ToggleStartAtLogin => {
                let want = !self.cfg.app.start_at_login;
                match platform::set_start_at_login(want) {
                    Ok(now) => {
                        self.cfg.app.start_at_login = now;
                        self.save_config();
                    }
                    Err(e) => {
                        log::warn!("start at login: {e:#}");
                        notify::show(APP_NAME, "Could not change the start-at-login setting.");
                    }
                }
                if let Some(t) = &self.tray {
                    t.set_start_at_login(self.cfg.app.start_at_login);
                }
            }
            Action::About => notify::show(
                &format!("{APP_NAME} {}", env!("CARGO_PKG_VERSION")),
                "A posture reminder, not a medical device. Works offline: camera frames never \
                 leave this computer.",
            ),
            Action::Quit => self.quit(event_loop),
        }
    }
}

impl ApplicationHandler<UserEvent> for App {
    fn new_events(&mut self, event_loop: &ActiveEventLoop, cause: StartCause) {
        match cause {
            // macOS requires the tray icon to be created once the event loop is running.
            StartCause::Init if self.worker.is_none() => {
                match Tray::new(&self.cfg) {
                    Ok(t) => self.tray = Some(t),
                    Err(e) => log::error!("tray icon unavailable: {e:#}"),
                }
                let proxy = self.proxy.clone();
                self.worker = Some(worker::spawn(
                    self.cfg.clone(),
                    self.dirs.models_dir.clone(),
                    self.dirs.baseline_file(),
                    self.preview.clone(),
                    move |ev| {
                        let _ = proxy.send_event(UserEvent::Worker(ev));
                    },
                ));
            }
            // A delayed repaint the window's UI asked for is due.
            StartCause::ResumeTimeReached { .. } => {
                event_loop.set_control_flow(ControlFlow::Wait);
                self.redraw_window();
            }
            _ => {}
        }
    }

    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if std::mem::take(&mut self.show_window) {
            self.open_window(event_loop);
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, id: WindowId, event: WindowEvent) {
        let Some(window) = self.window.as_mut().filter(|w| w.id() == id) else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => self.close_window(event_loop),
            WindowEvent::RedrawRequested => {
                let sounds_dir = self.dirs.sounds_dir();
                let view = View {
                    sounds_dir: &sounds_dir,
                    cfg: &self.cfg,
                    status: &self.status,
                    cameras: &self.cameras,
                    in_tray: self.tray.is_some(),
                };
                for action in window.redraw(&view) {
                    self.handle(action, event_loop);
                }
            }
            event => window.on_event(&event),
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        // The window's OpenGL context must go before the event loop does.
        self.window = None;
    }

    fn user_event(&mut self, event_loop: &ActiveEventLoop, event: UserEvent) {
        match event {
            UserEvent::Menu(e) => {
                if let Some(a) = self.tray.as_ref().and_then(|t| t.action(e.id())) {
                    self.handle(a, event_loop);
                }
            }
            UserEvent::Worker(WorkerEvent::Status(s)) => {
                if let Some(t) = &mut self.tray {
                    t.set_status(&s);
                }
                self.status = s;
                self.redraw_window();
            }
            UserEvent::Worker(WorkerEvent::Cameras(cameras)) => {
                self.cameras = cameras;
                self.redraw_window();
            }
            UserEvent::Worker(WorkerEvent::Frame) => self.redraw_window(),
            UserEvent::Worker(WorkerEvent::Processed(_)) => {}
            UserEvent::Worker(WorkerEvent::StretchRep) => {
                if self.cfg.app.notifications {
                    sound::play(&self.dirs.sounds_dir(), sound::CHIME);
                }
            }
            UserEvent::Repaint(delay) if delay.is_zero() => self.redraw_window(),
            UserEvent::Repaint(delay) => {
                if let Some(at) = Instant::now().checked_add(delay)
                    && self.window.is_some()
                {
                    event_loop.set_control_flow(ControlFlow::WaitUntil(at));
                }
            }
            UserEvent::Worker(WorkerEvent::Notify { alert, title, body }) => {
                if self.cfg.app.notifications {
                    notify::show(&title, &body);
                    let sound = match alert {
                        Alert::Posture => &self.cfg.app.posture_sound,
                        Alert::Break => &self.cfg.app.break_sound,
                        Alert::Info => "",
                    };
                    sound::play(&self.dirs.sounds_dir(), sound);
                }
            }
        }
    }
}

fn run_tray(hidden: bool) -> Result<()> {
    let dirs = Dirs::locate()?;
    let Some(_instance) = platform::SingleInstance::acquire(&dirs.data_dir)? else {
        eprintln!("{APP_NAME} is already running.");
        return Ok(());
    };
    let cfg = Config::load_or_create(&dirs.config_file)?;
    if let Err(e) = sound::install_builtin(&dirs.sounds_dir()) {
        log::warn!("alert sounds: {e:#}");
    }
    notify::init();

    let event_loop = EventLoop::<UserEvent>::with_user_event().build()?;
    event_loop.set_control_flow(ControlFlow::Wait);
    let proxy = event_loop.create_proxy();
    let menu_proxy = proxy.clone();
    MenuEvent::set_event_handler(Some(std::sync::Arc::new(move |e| {
        let _ = menu_proxy.send_event(UserEvent::Menu(e));
    })));

    let mut app = App {
        cfg,
        dirs,
        proxy,
        tray: None,
        worker: None,
        window: None,
        show_window: !hidden,
        preview: SharedPreview::default(),
        status: Status {
            title: "Starting…".into(),
            headline: "Starting…".into(),
            ..Status::default()
        },
        cameras: Vec::new(),
    };
    event_loop.run_app(&mut app)?;
    if let Some(w) = app.worker.take() {
        w.stop();
    }
    Ok(())
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let cli = Cli::parse();
    match cli.command {
        None => run_tray(cli.hidden),
        Some(command) => cli::run(command),
    }
}
