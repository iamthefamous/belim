//! The main window: welcome header, camera picker, live preview, quick controls and a settings
//! page.
//!
//! It is egui drawn with OpenGL on the app's own event loop. The window is created on demand
//! and destroyed on close, so the tray-only app holds no OpenGL context and no camera frame.

use crate::Action;
use crate::camera::CameraEntry;
use crate::config::{BREAK_INTERVAL_MAX_MIN, BREAK_INTERVAL_PRESETS_MIN, Config, Theme};
use crate::tray::{SENSITIVITIES, colour};
use crate::worker::{Alert, Indicator, Score, Setup, SharedPreview, Status};
use crate::{platform, sound};
use anyhow::{Context as _, Result, anyhow};
use belim_core::APP_NAME;
use belim_core::classifier::Sensitivity;
use belim_core::exercises::StretchProgress;
use belim_core::features::MIN_VISIBILITY;
use belim_core::types::{Pose, SKELETON};
use egui::{Color32, Rect, pos2, vec2};
use glow::HasContext as _;
use glutin::config::ConfigTemplateBuilder;
use glutin::context::{
    ContextApi, ContextAttributesBuilder, NotCurrentGlContext as _, PossiblyCurrentContext,
};
use glutin::display::{GetGlDisplay as _, GlDisplay as _};
use glutin::surface::{
    GlSurface as _, Surface, SurfaceAttributesBuilder, SwapInterval, WindowSurface,
};
use glutin_winit::{ApiPreference, DisplayBuilder};
use std::num::NonZeroU32;
use std::path::Path;
use std::sync::{Arc, PoisonError};
use std::time::Duration;
use winit::dpi::LogicalSize;
use winit::event::WindowEvent;
use winit::event_loop::ActiveEventLoop;
use winit::raw_window_handle::HasWindowHandle as _;
use winit::window::WindowId;

/// What the window shows. The app owns all of it.
pub struct View<'a> {
    pub cfg: &'a Config,
    pub status: &'a Status,
    pub cameras: &'a [CameraEntry],
    /// Whether closing the window leaves the app running in the tray.
    pub in_tray: bool,
    pub sounds_dir: &'a Path,
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
enum Page {
    #[default]
    Main,
    Settings,
}

/// What the window remembers between frames.
#[derive(Default)]
struct UiState {
    page: Page,
    /// The break slider's value. It differs from the config while the slider is dragged.
    break_min: u32,
    /// The config's break interval when `break_min` was last taken from it.
    break_seen: Option<u32>,
    /// The last interval that was not "off", restored when reminders are switched back on.
    last_break_min: u32,
    /// Sound files offered on the settings page; `None` until the folder has been read.
    sounds: Option<Vec<String>>,
}

pub struct Window {
    egui: egui_glow::EguiGlow,
    gl: Arc<glow::Context>,
    surface: Surface<WindowSurface>,
    context: PossiblyCurrentContext,
    preview: SharedPreview,
    /// The camera frame as a texture, and the pose and posture score seen in it.
    texture: Option<egui::TextureHandle>,
    pose: Option<Pose>,
    score: Option<Score>,
    /// `Preview::seq` of the frame in `texture`.
    seq: u64,
    ui: UiState,
    // Last, so it is dropped after the surface that draws into it.
    window: winit::window::Window,
}

fn nonzero(v: u32) -> NonZeroU32 {
    NonZeroU32::new(v).unwrap_or(NonZeroU32::MIN)
}

fn rgb([r, g, b]: [u8; 3]) -> Color32 {
    Color32::from_rgb(r, g, b)
}

impl Window {
    /// Create the window. `request_repaint` is called (from any thread) when the UI wants to
    /// be drawn again after the given delay.
    pub fn open(
        event_loop: &ActiveEventLoop,
        preview: SharedPreview,
        request_repaint: impl Fn(Duration) + Send + Sync + 'static,
    ) -> Result<Window> {
        let attributes = winit::window::Window::default_attributes()
            .with_title(APP_NAME)
            .with_inner_size(LogicalSize::new(980.0, 700.0))
            .with_min_inner_size(LogicalSize::new(760.0, 660.0));
        let template = ConfigTemplateBuilder::new()
            .with_depth_size(0)
            .with_stencil_size(0)
            .with_transparency(false);
        let (window, config) = DisplayBuilder::new()
            .with_preference(ApiPreference::FallbackEgl)
            .with_window_attributes(Some(attributes.clone()))
            .build(event_loop, template, |mut configs| {
                configs.next().expect("glutin offers at least one config")
            })
            .map_err(|e| anyhow!("no OpenGL display: {e}"))?;
        let display = config.display();
        let window = match window {
            Some(w) => w,
            None => glutin_winit::finalize_window(event_loop, attributes, &config)?,
        };
        let handle = window.window_handle()?.as_raw();

        // SAFETY: `handle` belongs to `window`, which outlives the context and the surface
        // made from it: it is the last field of `Window`.
        let (context, surface) = unsafe {
            let desktop = ContextAttributesBuilder::new().build(Some(handle));
            let gles = ContextAttributesBuilder::new()
                .with_context_api(ContextApi::Gles(None))
                .build(Some(handle));
            let context = display
                .create_context(&config, &desktop)
                .or_else(|_| display.create_context(&config, &gles))
                .context("creating the OpenGL context")?;
            let size = window.inner_size();
            let attributes = SurfaceAttributesBuilder::<WindowSurface>::new().build(
                handle,
                nonzero(size.width),
                nonzero(size.height),
            );
            let surface = display
                .create_window_surface(&config, &attributes)
                .context("creating the OpenGL surface")?;
            (context, surface)
        };
        let context = context.make_current(&surface)?;
        if let Err(e) = surface.set_swap_interval(&context, SwapInterval::Wait(NonZeroU32::MIN)) {
            log::debug!("vsync unavailable: {e}");
        }
        // SAFETY: the context is current on this thread, and `display` created it.
        let gl = Arc::new(unsafe {
            glow::Context::from_loader_function_cstr(|name| display.get_proc_address(name))
        });

        let egui = egui_glow::EguiGlow::new(event_loop, gl.clone(), None, None, true);
        egui.egui_ctx.set_zoom_factor(1.15);
        egui.egui_ctx
            .set_request_repaint_callback(move |info| request_repaint(info.delay));
        let this = Window {
            egui,
            gl,
            surface,
            context,
            preview,
            texture: None,
            pose: None,
            score: None,
            seq: 0,
            ui: UiState::default(),
            window,
        };
        this.sync_system_theme();
        Ok(this)
    }

    pub fn id(&self) -> WindowId {
        self.window.id()
    }

    pub fn focus(&self) {
        self.window.focus_window();
    }

    pub fn request_redraw(&self) {
        self.window.request_redraw();
    }

    /// Tell the UI whether the desktop is dark, where the window library does not report it.
    fn sync_system_theme(&self) {
        if let Some(dark) = platform::system_dark() {
            let theme = if dark {
                egui::Theme::Dark
            } else {
                egui::Theme::Light
            };
            self.egui.egui_ctx.options_mut(|o| o.fallback_theme = theme);
        }
    }

    /// Feed a window event to the UI.
    pub fn on_event(&mut self, event: &WindowEvent) {
        // The user may have changed the desktop theme or the sounds folder meanwhile.
        if let WindowEvent::Focused(true) = event {
            self.sync_system_theme();
            self.ui.sounds = None;
        }
        if let WindowEvent::Resized(size) = event {
            self.surface
                .resize(&self.context, nonzero(size.width), nonzero(size.height));
        }
        if self.egui.on_window_event(&self.window, event).repaint {
            self.window.request_redraw();
        }
    }

    /// Draw one frame. Returns what the user asked for.
    pub fn redraw(&mut self, view: &View) -> Vec<Action> {
        self.sync_preview();
        let mut actions = Vec::new();
        self.egui.egui_ctx.set_theme(match view.cfg.app.theme {
            Theme::System => egui::ThemePreference::System,
            Theme::Light => egui::ThemePreference::Light,
            Theme::Dark => egui::ThemePreference::Dark,
        });
        let texture = self.texture.as_ref();
        let pose = self.pose.as_ref().filter(|_| view.cfg.app.show_skeleton);
        let score = self.score;
        let state = &mut self.ui;
        self.egui.run(&self.window, |ui| {
            draw(ui, view, state, texture, pose, score, &mut actions);
        });
        // SAFETY: the context made current in `open` stays current on this thread.
        unsafe {
            self.gl.clear_color(0.0, 0.0, 0.0, 1.0);
            self.gl.clear(glow::COLOR_BUFFER_BIT);
        }
        self.egui.paint(&self.window);
        if let Err(e) = self.surface.swap_buffers(&self.context) {
            log::warn!("presenting the window: {e}");
        }
        actions
    }

    /// Upload the shared camera frame as a texture if it changed.
    fn sync_preview(&mut self) {
        let image = {
            let p = self.preview.lock().unwrap_or_else(PoisonError::into_inner);
            if p.seq == self.seq {
                return;
            }
            self.seq = p.seq;
            self.pose = p.pose.clone();
            self.score = p.score;
            (p.frame.width > 0)
                .then(|| egui::ColorImage::from_rgb([p.frame.width, p.frame.height], &p.frame.data))
        };
        let options = egui::TextureOptions::LINEAR;
        match (image, &mut self.texture) {
            (None, texture) => *texture = None,
            (Some(image), Some(texture)) => texture.set(image, options),
            (Some(image), texture @ None) => {
                *texture = Some(self.egui.egui_ctx.load_texture("camera", image, options));
            }
        }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        self.texture = None;
        self.egui.destroy();
    }
}

fn draw(
    root: &mut egui::Ui,
    view: &View,
    state: &mut UiState,
    texture: Option<&egui::TextureHandle>,
    pose: Option<&Pose>,
    score: Option<Score>,
    actions: &mut Vec<Action>,
) {
    // egui may run a frame's UI twice; only the last pass counts.
    actions.clear();
    egui::Panel::left("controls")
        .resizable(false)
        .exact_size(330.0)
        .show(root, |ui| match state.page {
            Page::Settings => settings(ui, view, state, actions),
            // Until a good posture is recorded, the panel walks the user through doing that.
            Page::Main if !view.status.calibrated => welcome(ui, view, state, actions),
            Page::Main => controls(ui, view, state, actions),
        });
    egui::CentralPanel::default().show(root, |ui| {
        banner(ui, view.status);
        let area = ui.available_rect_before_wrap();
        ui.allocate_rect(area, egui::Sense::hover());
        let (picture, strip) = area.split_top_bottom_at_y(area.bottom() - 30.0);
        preview(ui, picture, view.status, texture, pose, score);
        ui.painter_at(strip).text(
            strip.center(),
            egui::Align2::CENTER_CENTER,
            session_summary(view.status),
            egui::FontId::proportional(13.0),
            ui.visuals().weak_text_color(),
        );
    });
}

fn section(ui: &mut egui::Ui, title: &str) {
    ui.add_space(14.0);
    ui.strong(title);
    ui.add_space(2.0);
}

/// "1 alert", "3 alerts".
fn count(n: u32, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

/// "45 min", "1 h 5 min".
fn minutes(min: u32) -> String {
    match (min / 60, min % 60) {
        (0, m) => format!("{m} min"),
        (h, 0) => format!("{h} h"),
        (h, m) => format!("{h} h {m} min"),
    }
}

/// One line about how the session went so far.
fn session_summary(status: &Status) -> String {
    let s = status.stats;
    if s.watched_min == 0 {
        return "This session: nothing to show yet.".to_string();
    }
    format!(
        "This session: good posture {}% of {} · {} · {}",
        s.good_min * 100 / s.watched_min,
        minutes(s.watched_min),
        count(s.alerts, "alert"),
        count(s.breaks, "break"),
    )
}

/// The app mark: a person sitting with a straight back, seen from the side.
fn logo(ui: &mut egui::Ui, size: f32) {
    let (rect, _) = ui.allocate_exact_size(vec2(size, size), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, 0.24 * size, rgb(colour(Indicator::Good)));
    let at = |x: f32, y: f32| rect.min + vec2(x * size, y * size);
    let stroke = egui::Stroke::new(0.11 * size, Color32::WHITE);
    painter.circle_filled(at(0.44, 0.24), 0.11 * size, Color32::WHITE);
    // Back, thigh and lower leg, with round joints.
    let body = [
        at(0.44, 0.44),
        at(0.44, 0.68),
        at(0.70, 0.68),
        at(0.70, 0.88),
    ];
    for pair in body.windows(2) {
        painter.line_segment([pair[0], pair[1]], stroke);
    }
    for joint in body {
        painter.circle_filled(joint, stroke.width / 2.0, Color32::WHITE);
    }
}

fn header(ui: &mut egui::Ui, title: &str) {
    ui.add_space(10.0);
    ui.horizontal(|ui| {
        logo(ui, 44.0);
        ui.vertical(|ui| {
            ui.add_space(3.0);
            ui.heading(title);
            ui.label("Posture and break reminders");
        });
    });
}

/// Settings button and small print, below the scrolling part of the panel.
const FOOTER_HEIGHT: f32 = 92.0;

fn footer(ui: &mut egui::Ui, view: &View, state: &mut UiState) {
    ui.add_space(6.0);
    if ui.button("⚙ Settings").clicked() {
        state.page = Page::Settings;
    }
    ui.add_space(4.0);
    ui.weak("A posture reminder, not a medical device.");
    if view.in_tray {
        ui.weak(format!(
            "Closing this window keeps {APP_NAME} running in the tray."
        ));
    }
}

/// Everything above the footer, scrolling when the window is short.
fn body(ui: &mut egui::Ui, content: impl FnOnce(&mut egui::Ui)) {
    egui::ScrollArea::vertical()
        .max_height(ui.available_height() - FOOTER_HEIGHT)
        .auto_shrink(false)
        .show(ui, content);
}

fn camera_picker(ui: &mut egui::Ui, view: &View, actions: &mut Vec<Action>) {
    let selected = view.cfg.camera.index;
    let current = match view.cameras.iter().find(|c| c.index == selected) {
        Some(c) => c.name.clone(),
        None if view.cameras.is_empty() => "No camera found".to_string(),
        None => format!("Camera {selected} (not connected)"),
    };
    ui.horizontal(|ui| {
        egui::ComboBox::from_id_salt("camera")
            .selected_text(current)
            .width(190.0)
            .show_ui(ui, |ui| {
                for c in view.cameras {
                    let chosen = c.index == selected;
                    if ui.selectable_label(chosen, c.name.as_str()).clicked() && !chosen {
                        actions.push(Action::SelectCamera(c.index));
                    }
                }
            });
        if ui.button("Refresh").clicked() {
            actions.push(Action::RefreshCameras);
        }
    });
}

/// Whether the good posture is being recorded right now.
fn recording(status: &Status) -> bool {
    matches!(
        status.setup,
        Some(Setup::GetReady { .. } | Setup::HoldStill { .. })
    )
}

/// First run: choose the camera, then record the good posture.
fn welcome(ui: &mut egui::Ui, view: &View, state: &mut UiState, actions: &mut Vec<Action>) {
    header(ui, &format!("Welcome to {APP_NAME}"));
    body(ui, |ui| {
        ui.add_space(8.0);
        ui.label(format!(
            "{APP_NAME} watches how you sit and reminds you when you slouch or need a break. \
             The video never leaves this computer."
        ));

        section(ui, "Step 1 · Choose your camera");
        camera_picker(ui, view, actions);
        ui.weak("You should see yourself on the right.");

        section(ui, "Step 2 · Show your good posture");
        for tip in [
            "Sit back in your chair, shoulders level.",
            "Keep your face and both shoulders in the picture.",
            "Look at the screen and hold still.",
        ] {
            ui.label(format!("•  {tip}"));
        }
        ui.add_space(10.0);
        let busy = recording(view.status);
        let label = if busy {
            "Recording…"
        } else {
            "Set my good posture"
        };
        let text = egui::RichText::new(label)
            .size(16.0)
            .strong()
            .color(Color32::WHITE);
        let button = egui::Button::new(text)
            .fill(rgb(colour(Indicator::Good)))
            .min_size(vec2(ui.available_width() - 12.0, 42.0));
        // Centred, so the label sits in the middle of the wide button.
        ui.vertical_centered(|ui| {
            if ui.add_enabled(!busy, button).clicked() {
                actions.push(Action::Calibrate);
            }
        });
        ui.add_space(4.0);
        ui.weak("It takes about 13 seconds, and you can redo it at any time.");
    });
    footer(ui, view, state);
}

fn controls(ui: &mut egui::Ui, view: &View, state: &mut UiState, actions: &mut Vec<Action>) {
    header(ui, APP_NAME);
    body(ui, |ui| {
        section(ui, "Camera");
        camera_picker(ui, view, actions);
        let mut outline = view.cfg.app.show_skeleton;
        if ui.checkbox(&mut outline, "Show body outline").changed() {
            actions.push(Action::ShowSkeleton(outline));
        }

        section(ui, "Posture");
        ui.horizontal(|ui| {
            let again = ui
                .add_enabled(
                    !recording(view.status),
                    egui::Button::new("Set my good posture again"),
                )
                .on_hover_text("Sit up straight first. It takes about 13 seconds.");
            if again.clicked() {
                actions.push(Action::Calibrate);
            }
            if view.status.indicator == Indicator::Paused {
                if ui.button("Resume").clicked() {
                    actions.push(Action::Resume);
                }
            } else {
                ui.menu_button("Pause", |ui| {
                    for (label, min) in [("For 30 minutes", 30), ("For 1 hour", 60)] {
                        if ui.button(label).clicked() {
                            actions.push(Action::Pause(Duration::from_secs(min * 60)));
                            ui.close();
                        }
                    }
                });
            }
        });

        section(ui, "Alert sensitivity");
        ui.horizontal(|ui| {
            for (s, label) in SENSITIVITIES {
                let chosen = view.cfg.posture.sensitivity == s;
                if ui.selectable_label(chosen, label).clicked() && !chosen {
                    actions.push(Action::Sensitivity(s));
                }
            }
        });
        ui.weak(match view.cfg.posture.sensitivity {
            Sensitivity::Low => "Only a clear slouch counts. Fewest alerts.",
            Sensitivity::Medium => "A balanced setting for most people.",
            Sensitivity::High => "Small slouches count too. Most alerts.",
        });

        section(ui, "Breaks");
        breaks(ui, view, state, actions);
    });
    footer(ui, view, state);
}

/// Break reminders: on or off, how often, and the break actions or the guided stretch in
/// progress.
fn breaks(ui: &mut egui::Ui, view: &View, state: &mut UiState, actions: &mut Vec<Action>) {
    let saved = view.cfg.breaks.interval_min;
    if state.break_seen != Some(saved) {
        state.break_seen = Some(saved);
        state.break_min = saved;
        if saved > 0 {
            state.last_break_min = saved;
        }
    }
    let mut on = saved > 0;
    if ui.checkbox(&mut on, "Remind me to take breaks").changed() {
        let restored = match state.last_break_min {
            0 => crate::config::BreaksConfig::default().interval_min,
            min => min,
        };
        actions.push(Action::BreakInterval(if on { restored } else { 0 }));
    }
    if saved == 0 {
        if let Some(p) = &view.status.stretch {
            stretch_progress(ui, p, actions);
        }
        return;
    }

    ui.add_space(2.0);
    ui.label("After sitting for");
    ui.horizontal(|ui| {
        for m in BREAK_INTERVAL_PRESETS_MIN {
            let chosen = saved == m;
            if ui.selectable_label(chosen, minutes(m)).clicked() && !chosen {
                actions.push(Action::BreakInterval(m));
            }
        }
    });
    // Hours and minutes on wheels, like a phone's timer.
    let (mut hours, mut mins) = (state.break_min / 60, state.break_min % 60);
    let max_hours = BREAK_INTERVAL_MAX_MIN / 60;
    let mut turning = false;
    ui.horizontal(|ui| {
        turning |= wheel(ui, "break hours", &mut hours, max_hours);
        ui.label("hours");
        ui.add_space(10.0);
        // At the longest interval there are no minutes left to add.
        let max_mins = if hours == max_hours { 0 } else { 59 };
        turning |= wheel(ui, "break minutes", &mut mins, max_mins);
        ui.label("min");
    });
    state.break_min = (hours * 60 + mins).min(BREAK_INTERVAL_MAX_MIN);
    // Apply once the wheels rest, not at every step of a spin.
    if !turning && state.break_min != saved {
        actions.push(Action::BreakInterval(state.break_min));
    }
    ui.weak(match view.status.break_in_min {
        _ if view.status.break_due => "Time for a break.".to_string(),
        Some(left) => format!("Next break in {}.", minutes(left)),
        None => "The countdown starts when you sit down.".to_string(),
    });
    ui.add_space(4.0);
    if let Some(p) = &view.status.stretch {
        return stretch_progress(ui, p, actions);
    }
    ui.horizontal_wrapped(|ui| {
        if ui.button("Take a break now").clicked() {
            actions.push(Action::TakeBreak);
        }
        if view.cfg.breaks.guided_stretch && ui.button("Start guided stretch").clicked() {
            actions.push(Action::StartStretch);
        }
        if view.status.break_due {
            let snooze = format!("Snooze {} min", view.cfg.breaks.snooze_min);
            if ui.button(snooze).clicked() {
                actions.push(Action::SnoozeBreak);
            }
        }
    });
}

/// The exercise in progress, what to do, how far along it is, and Skip and Stop.
fn stretch_progress(ui: &mut egui::Ui, p: &StretchProgress, actions: &mut Vec<Action>) {
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.strong(p.exercise.name());
        ui.weak(format!("Step {} of {}", p.index + 1, p.total));
    });
    ui.label(p.exercise.instruction());
    let done = p.reps as f32 / p.target.max(1) as f32;
    ui.add(egui::ProgressBar::new(done).text(format!("{} of {}", p.reps, p.target)));
    ui.horizontal(|ui| {
        if ui.button("Skip").clicked() {
            actions.push(Action::SkipExercise);
        }
        if ui.button("Stop").clicked() {
            actions.push(Action::StopStretch);
        }
    });
}

/// The posture state in large type above the camera picture.
fn banner(ui: &mut egui::Ui, status: &Status) {
    ui.add_space(8.0);
    ui.horizontal(|ui| {
        let (dot, _) = ui.allocate_exact_size(vec2(20.0, 20.0), egui::Sense::hover());
        ui.painter()
            .circle_filled(dot.center(), 8.0, rgb(colour(status.indicator)));
        ui.label(egui::RichText::new(&status.title).size(24.0).strong());
    });
    let watching = status.calibrated
        && matches!(
            status.indicator,
            Indicator::Good | Indicator::Pending | Indicator::Alert
        );
    // Always present, so the picture below keeps its place.
    ui.label(match (&status.detail, status.break_in_min) {
        (Some(detail), _) => detail.clone(),
        (None, Some(left)) if watching => format!(
            "Sitting for {} · next break in {}",
            minutes(status.sitting_min),
            minutes(left)
        ),
        (None, None) if watching => format!("Sitting for {}", minutes(status.sitting_min)),
        (None, _) => String::new(),
    });
    ui.add_space(6.0);
}

/// The camera frame in `area`, mirrored like a mirror, framed in the status colour, with the
/// detected skeleton, the posture score and the recording progress on top.
fn preview(
    ui: &egui::Ui,
    area: Rect,
    status: &Status,
    texture: Option<&egui::TextureHandle>,
    pose: Option<&Pose>,
    score: Option<Score>,
) {
    let painter = ui.painter_at(area);
    let Some(texture) = texture else {
        painter.text(
            area.center(),
            egui::Align2::CENTER_CENTER,
            &status.headline,
            egui::FontId::proportional(16.0),
            ui.visuals().weak_text_color(),
        );
        return;
    };
    let size = texture.size_vec2();
    let scale = (area.width() / size.x).min(area.height() / size.y);
    let rect = Rect::from_center_size(area.center(), size * scale);
    let mirrored = Rect::from_min_max(pos2(1.0, 0.0), pos2(0.0, 1.0));
    painter.image(texture.id(), rect, mirrored, Color32::WHITE);
    let colour = rgb(colour(status.indicator));
    // Body points outside the picture are not drawn over the empty margin.
    let painter = painter.with_clip_rect(rect);

    if let Some(pose) = pose {
        // Landmarks are in frame pixels; the frame is drawn mirrored.
        let at = |i: usize| {
            let p = pose.point(i);
            pos2(rect.right() - p.x * scale, rect.top() + p.y * scale)
        };
        let visible = |i: usize| pose.visible(i, MIN_VISIBILITY);
        for (a, b) in SKELETON {
            if visible(a) && visible(b) {
                painter.line_segment([at(a), at(b)], egui::Stroke::new(2.5, colour));
            }
        }
        for i in SKELETON.iter().flat_map(|&(a, b)| [a, b]) {
            if visible(i) {
                painter.circle_filled(at(i), 4.0, colour);
                painter.circle_stroke(at(i), 4.0, egui::Stroke::new(1.0, Color32::WHITE));
            }
        }
    }
    painter.rect_stroke(
        rect,
        0.0,
        egui::Stroke::new(5.0, colour),
        egui::StrokeKind::Inside,
    );
    if let Some(score) = score {
        score_badge(&painter, rect, score);
    }
    if let Some(setup) = &status.setup {
        setup_overlay(&painter, rect, setup);
    }
}

/// The frame's posture score in the picture's top-left corner, and the models that gave it.
fn score_badge(painter: &egui::Painter, rect: Rect, score: Score) {
    let models = match (score.from_rules, score.from_yolo) {
        (true, true) => "rules + YOLO",
        (true, false) => "rules",
        _ => "YOLO",
    };
    let text = format!("Posture score {:.0} · {models}", score.value * 100.0);
    let galley = painter.layout_no_wrap(text, egui::FontId::proportional(14.0), Color32::WHITE);
    let at = rect.min + vec2(14.0, 14.0);
    let background = Rect::from_min_size(at, galley.size()).expand(6.0);
    painter.rect_filled(background, 6.0, Color32::from_black_alpha(150));
    painter.galley(at, galley, Color32::WHITE);
}

/// Progress of recording the good posture, over the dimmed camera picture.
fn setup_overlay(painter: &egui::Painter, rect: Rect, setup: &Setup) {
    painter.rect_filled(rect, 0.0, Color32::from_black_alpha(150));
    let centre = rect.center();
    let text = |offset: f32, size: f32, text: &str, colour: Color32| {
        let galley = painter.layout(
            text.to_string(),
            egui::FontId::proportional(size),
            colour,
            rect.width() * 0.8,
        );
        let at = centre + vec2(-galley.size().x / 2.0, offset - galley.size().y / 2.0);
        painter.galley(at, galley, colour);
    };
    let good = rgb(colour(Indicator::Good));
    match setup {
        Setup::GetReady { seconds } => {
            text(-50.0, 26.0, "Sit up straight. Get ready…", Color32::WHITE);
            text(20.0, 72.0, &seconds.to_string(), Color32::WHITE);
        }
        Setup::HoldStill {
            seconds_left,
            total,
        } => {
            text(-40.0, 30.0, "Hold still", Color32::WHITE);
            let bar =
                Rect::from_center_size(centre + vec2(0.0, 10.0), vec2(rect.width() * 0.6, 12.0));
            painter.rect_filled(bar, 6.0, Color32::from_white_alpha(70));
            let done = 1.0 - *seconds_left as f32 / (*total).max(1) as f32;
            let filled = Rect::from_min_size(bar.min, vec2(bar.width() * done, bar.height()));
            painter.rect_filled(filled, 6.0, good);
            text(
                45.0,
                18.0,
                &format!("{seconds_left} s left"),
                Color32::WHITE,
            );
        }
        Setup::Finished { ok, message } => {
            let (title, colour) = if *ok {
                ("Good posture saved", good)
            } else {
                ("That did not work", rgb(colour(Indicator::Pending)))
            };
            text(-40.0, 30.0, title, colour);
            text(20.0, 17.0, message, Color32::WHITE);
        }
    }
}

/// A picker wheel for a number in `0..=max`: the value sits in the middle row with its
/// neighbours above and below. Scroll or drag to turn it, or click a neighbour to step to it.
/// Returns whether it is being turned right now.
fn wheel(ui: &mut egui::Ui, name: &str, value: &mut u32, max: u32) -> bool {
    const ROW: f32 = 26.0;
    let (rect, response) =
        ui.allocate_exact_size(vec2(52.0, 3.0 * ROW), egui::Sense::click_and_drag());
    let id = ui.id().with(name);
    *value = (*value).min(max);

    // While turning, the wheel sits at a fractional position between two values.
    let mut position = ui.data(|d| d.get_temp::<f32>(id)).unwrap_or(*value as f32);
    let scroll = if response.hovered() {
        ui.input_mut(|i| std::mem::take(&mut i.smooth_scroll_delta.y))
    } else {
        0.0
    };
    let moved = response.drag_delta().y + scroll;
    let turning = response.dragged() || moved != 0.0;
    if turning {
        position = (position - moved / ROW).clamp(0.0, max as f32);
        *value = position.round() as u32;
    } else {
        if response.clicked()
            && let Some(at) = response.interact_pointer_pos()
        {
            let step = ((at.y - rect.center().y) / ROW).round() as i64;
            *value = (i64::from(*value) + step).clamp(0, i64::from(max)) as u32;
        }
        // At rest the wheel snaps to the value.
        position = *value as f32;
    }
    ui.data_mut(|d| d.insert_temp(id, position));

    let visuals = ui.visuals();
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, visuals.extreme_bg_color);
    let band = Rect::from_center_size(rect.center(), vec2(rect.width(), ROW));
    painter.rect_filled(band, 6.0, visuals.selection.bg_fill.gamma_multiply(0.35));
    let nearest = position.round() as i64;
    for shown in (nearest - 2)..=(nearest + 2) {
        if !(0..=i64::from(max)).contains(&shown) {
            continue;
        }
        let y = rect.center().y + (shown as f32 - position) * ROW;
        let (size, colour) = if shown == nearest {
            (18.0, visuals.strong_text_color())
        } else {
            (14.0, visuals.weak_text_color())
        };
        painter.text(
            pos2(rect.center().x, y),
            egui::Align2::CENTER_CENTER,
            shown,
            egui::FontId::proportional(size),
            colour,
        );
    }
    turning
}

/// The settings page: appearance, alert sounds and start at login.
fn settings(ui: &mut egui::Ui, view: &View, state: &mut UiState, actions: &mut Vec<Action>) {
    ui.add_space(10.0);
    ui.horizontal(|ui| {
        if ui.button("⏴ Back").clicked() {
            state.page = Page::Main;
        }
        ui.heading("Settings");
    });

    section(ui, "Appearance");
    ui.horizontal(|ui| {
        for (theme, label) in [
            (Theme::System, "System"),
            (Theme::Light, "Light"),
            (Theme::Dark, "Dark"),
        ] {
            let chosen = view.cfg.app.theme == theme;
            if ui.selectable_label(chosen, label).clicked() && !chosen {
                actions.push(Action::Theme(theme));
            }
        }
    });

    section(ui, "Alert sounds");
    let sounds = state
        .sounds
        .get_or_insert_with(|| sound::list(view.sounds_dir));
    egui::Grid::new("sounds")
        .num_columns(3)
        .spacing([8.0, 6.0])
        .show(ui, |ui| {
            for (label, alert, current) in [
                ("Bad posture", Alert::Posture, &view.cfg.app.posture_sound),
                ("Break time", Alert::Break, &view.cfg.app.break_sound),
            ] {
                ui.label(label);
                let shown = match current.as_str() {
                    "" => "None",
                    name => sound::title(name),
                };
                egui::ComboBox::from_id_salt(label)
                    .selected_text(shown)
                    .width(150.0)
                    .show_ui(ui, |ui| {
                        let none = current.is_empty();
                        if ui.selectable_label(none, "None").clicked() && !none {
                            actions.push(Action::Sound(alert, String::new()));
                        }
                        for name in sounds.iter() {
                            let chosen = name == current;
                            if ui.selectable_label(chosen, sound::title(name)).clicked() && !chosen
                            {
                                actions.push(Action::Sound(alert, name.clone()));
                            }
                        }
                    });
                let play = ui
                    .add_enabled(!current.is_empty(), egui::Button::new("▶"))
                    .on_hover_text("Play this sound");
                if play.clicked() {
                    actions.push(Action::PlaySound(current.clone()));
                }
                ui.end_row();
            }
        });
    ui.add_space(4.0);
    ui.weak(
        "To use your own sound, copy a .wav, .ogg or .mp3 file into the sounds folder. \
         It then appears in the lists above.",
    );
    ui.add_space(2.0);
    if ui.button("Open sounds folder").clicked() {
        actions.push(Action::OpenSounds);
    }

    section(ui, "General");
    let mut at_login = view.cfg.app.start_at_login;
    if ui.checkbox(&mut at_login, "Start at login").changed() {
        actions.push(Action::ToggleStartAtLogin);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::epaint::Shape;
    use egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect};

    fn collect(shape: &Shape, out: &mut Vec<(String, Rect)>) {
        match shape {
            Shape::Text(t) => {
                let rect = Rect::from_min_size(t.pos, t.galley.size());
                out.push((t.galley.text().to_string(), rect));
            }
            Shape::Vec(shapes) => shapes.iter().for_each(|s| collect(s, out)),
            _ => {}
        }
    }

    /// The breaks section drawn headless, with the clicks asked of it.
    struct Section {
        ctx: egui::Context,
        state: UiState,
        text: Vec<(String, Rect)>,
        actions: Vec<Action>,
    }

    impl Section {
        fn new(interval_min: u32, break_due: bool) -> (Section, Config, Status) {
            let mut cfg = Config::default();
            cfg.breaks.interval_min = interval_min;
            let status = Status {
                break_due,
                ..Status::default()
            };
            let section = Section {
                ctx: egui::Context::default(),
                state: UiState::default(),
                text: Vec::new(),
                actions: Vec::new(),
            };
            (section, cfg, status)
        }

        fn draw(&mut self, cfg: &Config, status: &Status, events: Vec<Event>) {
            let view = View {
                cfg,
                status,
                cameras: &[],
                in_tray: true,
                sounds_dir: Path::new(""),
            };
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(600.0, 800.0))),
                events,
                ..RawInput::default()
            };
            let (state, actions) = (&mut self.state, &mut self.actions);
            let out = self
                .ctx
                .run_ui(input, |ui| breaks(ui, &view, state, actions));
            self.text.clear();
            for clipped in &out.shapes {
                collect(&clipped.shape, &mut self.text);
            }
        }

        fn has(&self, text: &str) -> bool {
            self.text.iter().any(|(t, _)| t == text)
        }

        fn click(&mut self, cfg: &Config, status: &Status, label: &str) {
            let (_, rect) = self
                .text
                .iter()
                .find(|(t, _)| t == label)
                .unwrap_or_else(|| panic!("no {label:?} in {:?}", self.text))
                .clone();
            let pos = rect.center();
            let button = |pressed| Event::PointerButton {
                pos,
                button: PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            self.draw(cfg, status, vec![Event::PointerMoved(pos)]);
            self.draw(cfg, status, vec![button(true)]);
            self.draw(cfg, status, vec![button(false)]);
        }
    }

    #[test]
    fn minutes_read_as_minutes_hours_or_both() {
        assert_eq!(minutes(0), "0 min");
        assert_eq!(minutes(45), "45 min");
        assert_eq!(minutes(60), "1 h");
        assert_eq!(minutes(65), "1 h 5 min");
        assert_eq!(minutes(180), "3 h");
    }

    #[test]
    fn every_preset_is_offered_while_reminders_are_on() {
        let (mut s, cfg, status) = Section::new(45, false);
        s.draw(&cfg, &status, vec![]);
        for m in BREAK_INTERVAL_PRESETS_MIN {
            assert!(s.has(&minutes(m)), "{m} min missing in {:?}", s.text);
        }
    }

    #[test]
    fn with_reminders_off_only_the_switch_is_shown() {
        let (mut s, cfg, status) = Section::new(0, false);
        s.draw(&cfg, &status, vec![]);
        assert!(s.has("Remind me to take breaks"));
        for m in BREAK_INTERVAL_PRESETS_MIN {
            assert!(!s.has(&minutes(m)), "{m} min shown");
        }
        assert!(!s.has("After sitting for"));
    }

    #[test]
    fn snooze_is_shown_only_when_a_break_is_due() {
        let (mut s, cfg, status) = Section::new(45, false);
        s.draw(&cfg, &status, vec![]);
        assert!(s.has("Take a break now"));
        assert!(!s.text.iter().any(|(t, _)| t.starts_with("Snooze")));
        assert!(s.has("The countdown starts when you sit down."));
        let due = Status {
            break_due: true,
            ..status
        };
        s.draw(&cfg, &due, vec![]);
        assert!(s.has("Take a break now"));
        assert!(s.has("Snooze 10 min"));
        assert!(s.has("Time for a break."));
    }

    #[test]
    fn clicking_a_preset_asks_for_it_but_the_current_one_asks_for_nothing() {
        let (mut s, cfg, status) = Section::new(45, false);
        s.draw(&cfg, &status, vec![]);
        s.click(&cfg, &status, "1 h");
        assert_eq!(s.actions, [Action::BreakInterval(60)]);
        s.actions.clear();
        s.click(&cfg, &status, "45 min");
        assert_eq!(s.actions, []);
    }

    #[test]
    fn clicking_the_break_buttons_asks_for_a_break_or_a_snooze() {
        let (mut s, cfg, status) = Section::new(45, true);
        s.draw(&cfg, &status, vec![]);
        s.click(&cfg, &status, "Snooze 10 min");
        assert_eq!(s.actions, [Action::SnoozeBreak]);
        s.actions.clear();
        s.click(&cfg, &status, "Take a break now");
        assert_eq!(s.actions, [Action::TakeBreak]);
    }

    #[test]
    fn start_guided_stretch_sits_next_to_take_a_break_and_asks_for_a_stretch() {
        let (mut s, cfg, status) = Section::new(45, false);
        s.draw(&cfg, &status, vec![]);
        assert!(s.has("Take a break now"));
        s.click(&cfg, &status, "Start guided stretch");
        assert_eq!(s.actions, [Action::StartStretch]);
    }

    #[test]
    fn with_guided_stretches_off_in_the_config_none_is_offered() {
        let (mut s, mut cfg, status) = Section::new(45, false);
        cfg.breaks.guided_stretch = false;
        s.draw(&cfg, &status, vec![]);
        assert!(s.has("Take a break now"));
        assert!(!s.has("Start guided stretch"));
    }

    fn stretching(status: Status) -> Status {
        Status {
            stretch: Some(StretchProgress {
                exercise: belim_core::exercises::Exercise::NeckTurns,
                reps: 2,
                target: 6,
                index: 1,
                total: 4,
            }),
            ..status
        }
    }

    #[test]
    fn a_running_stretch_shows_its_exercise_and_progress_instead_of_the_break_buttons() {
        let (mut s, cfg, status) = Section::new(45, false);
        let status = stretching(status);
        s.draw(&cfg, &status, vec![]);
        for text in [
            "Neck turns",
            "Step 2 of 4",
            "2 of 6",
            "Turn your head slowly to one side, then to the other, 3 times each side.",
            "Skip",
            "Stop",
        ] {
            assert!(s.has(text), "{text:?} missing in {:?}", s.text);
        }
        assert!(!s.has("Start guided stretch"));
        assert!(!s.has("Take a break now"));
    }

    #[test]
    fn skip_and_stop_ask_for_the_next_exercise_or_the_end_of_the_stretch() {
        let (mut s, cfg, status) = Section::new(45, false);
        let status = stretching(status);
        s.draw(&cfg, &status, vec![]);
        s.click(&cfg, &status, "Skip");
        assert_eq!(s.actions, [Action::SkipExercise]);
        s.actions.clear();
        s.click(&cfg, &status, "Stop");
        assert_eq!(s.actions, [Action::StopStretch]);
    }

    #[test]
    fn a_stretch_started_from_the_tray_shows_with_reminders_off() {
        let (mut s, cfg, status) = Section::new(0, false);
        s.draw(&cfg, &stretching(status), vec![]);
        assert!(s.has("Neck turns"));
        assert!(s.has("Stop"));
        assert!(!s.has("After sitting for"));
    }

    #[test]
    fn a_running_stretch_can_still_be_stopped_with_guided_stretches_off_in_the_config() {
        let (mut s, mut cfg, status) = Section::new(45, false);
        cfg.breaks.guided_stretch = false;
        let status = stretching(status);
        s.draw(&cfg, &status, vec![]);
        assert!(s.has("Skip") && s.has("Stop"), "{:?}", s.text);
        s.click(&cfg, &status, "Stop");
        assert_eq!(s.actions, [Action::StopStretch]);
        let idle = Status {
            stretch: None,
            ..status
        };
        s.draw(&cfg, &idle, vec![]);
        assert!(s.has("Take a break now"));
        assert!(!s.has("Start guided stretch"));
    }
}
