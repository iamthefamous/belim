//! Belim: posture and break reminder in the system tray.

mod config;
mod notify;
mod platform;
mod tray;
mod worker;

use anyhow::Result;
use belim_core::APP_NAME;
use clap::Parser;
use config::{Config, Dirs};
use tray::{Action, Tray};
use tray_icon::menu::MenuEvent;
use winit::application::ApplicationHandler;
use winit::event::{StartCause, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop, EventLoopProxy};
use winit::window::WindowId;
use worker::{Command, WorkerEvent, WorkerHandle};

#[derive(Parser)]
#[command(
    name = "belim",
    version,
    about = "Posture and break reminder in the system tray"
)]
struct Cli {}

enum UserEvent {
    Menu(MenuEvent),
    Worker(WorkerEvent),
}

struct App {
    cfg: Config,
    dirs: Dirs,
    proxy: EventLoopProxy<UserEvent>,
    tray: Option<Tray>,
    worker: Option<WorkerHandle>,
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

    fn handle(&mut self, action: Action, event_loop: &ActiveEventLoop) {
        match action {
            Action::Calibrate => self.send(Command::Calibrate),
            Action::Pause(d) => self.send(Command::Pause(d)),
            Action::Resume => self.send(Command::Resume),
            Action::TakeBreak => self.send(Command::TakeBreak),
            Action::StartStretch => self.send(Command::StartStretch),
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
                if let Some(t) = &self.tray {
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
            Action::Quit => {
                if let Some(w) = self.worker.take() {
                    w.stop();
                }
                event_loop.exit();
            }
        }
    }
}

impl ApplicationHandler<UserEvent> for App {
    fn new_events(&mut self, _event_loop: &ActiveEventLoop, cause: StartCause) {
        // macOS requires the tray icon to be created once the event loop is running.
        if cause == StartCause::Init && self.tray.is_none() {
            match Tray::new(&self.cfg) {
                Ok(t) => self.tray = Some(t),
                Err(e) => log::error!("tray icon unavailable: {e:#}. Notifications still work."),
            }
            let proxy = self.proxy.clone();
            self.worker = Some(worker::spawn(move |ev| {
                let _ = proxy.send_event(UserEvent::Worker(ev));
            }));
        }
    }

    fn resumed(&mut self, _event_loop: &ActiveEventLoop) {}

    fn window_event(&mut self, _: &ActiveEventLoop, _: WindowId, _: WindowEvent) {}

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
            }
            UserEvent::Worker(WorkerEvent::Notify { title, body }) => {
                if self.cfg.app.notifications {
                    notify::show(&title, &body);
                }
            }
        }
    }
}

fn run_tray() -> Result<()> {
    let dirs = Dirs::locate()?;
    let Some(_instance) = platform::SingleInstance::acquire(&dirs.data_dir)? else {
        eprintln!("{APP_NAME} is already running.");
        return Ok(());
    };
    let cfg = Config::load_or_create(&dirs.config_file)?;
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
    };
    event_loop.run_app(&mut app)?;
    if let Some(w) = app.worker.take() {
        w.stop();
    }
    Ok(())
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let _cli = Cli::parse();
    run_tray()
}
