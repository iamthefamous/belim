//! Tray icon and menu (main thread).

use crate::Action;
use crate::config::{BREAK_INTERVAL_PRESETS_MIN, Config};
use crate::worker::{Indicator, Status};
use anyhow::Result;
use belim_core::classifier::Sensitivity;
use std::time::Duration;
use tray_icon::menu::{CheckMenuItem, Menu, MenuId, MenuItem, PredefinedMenuItem, Submenu};
use tray_icon::{Icon, TrayIcon, TrayIconBuilder};

pub const SENSITIVITIES: [(Sensitivity, &str); 3] = [
    (Sensitivity::Low, "Low"),
    (Sensitivity::Medium, "Medium"),
    (Sensitivity::High, "High"),
];

pub struct Tray {
    icon: TrayIcon,
    status_item: MenuItem,
    detail_item: MenuItem,
    pause_30: MenuItem,
    pause_60: MenuItem,
    resume: MenuItem,
    snooze: MenuItem,
    /// "Start guided stretch", or "Stop guided stretch" while one runs. Absent when guided
    /// stretches are turned off in the config.
    stretch: Option<MenuItem>,
    stretching: bool,
    sensitivity: Vec<(Sensitivity, CheckMenuItem)>,
    interval_menu: Submenu,
    /// "Off" (0) and the presets.
    intervals: Vec<(u32, CheckMenuItem)>,
    /// Shows an interval set in the window that is not offered here. It is in the menu only
    /// while that is the configured interval.
    custom_interval: CheckMenuItem,
    custom_shown: bool,
    start_at_login: CheckMenuItem,
    actions: Vec<(MenuId, Action)>,
    last_indicator: Option<Indicator>,
}

impl Tray {
    pub fn new(cfg: &Config) -> Result<Tray> {
        let menu = Menu::new();
        let status_item = MenuItem::new("Starting…", false, None);
        let detail_item = MenuItem::new("", false, None);
        let mut actions = Vec::new();
        let mut item = |label: &str, action: Action| {
            let i = MenuItem::new(label, true, None);
            actions.push((i.id().clone(), action));
            i
        };
        let open = item(
            &format!("Open {}", belim_core::APP_NAME),
            Action::OpenWindow,
        );
        let calibrate = item("Set my good posture", Action::Calibrate);
        let pause_30 = item("Pause 30 min", Action::Pause(Duration::from_secs(30 * 60)));
        let pause_60 = item("Pause 1 h", Action::Pause(Duration::from_secs(60 * 60)));
        let resume = item("Resume", Action::Resume);
        let take_break = item("Take a break now", Action::TakeBreak);
        let stretch = cfg
            .breaks
            .guided_stretch
            .then(|| MenuItem::new(stretch_item(false).0, true, None));
        let snooze = item(
            &format!("Snooze break {} min", cfg.breaks.snooze_min),
            Action::SnoozeBreak,
        );
        let open_settings = item("Open settings file", Action::OpenSettings);
        let open_data = item("Open data folder", Action::OpenData);
        let about = item(&format!("About {}", belim_core::APP_NAME), Action::About);
        let quit = item("Quit", Action::Quit);
        resume.set_enabled(false);
        snooze.set_enabled(false);

        let sens_menu = Submenu::new("Sensitivity", true);
        let mut sensitivity = Vec::new();
        for (s, label) in SENSITIVITIES {
            let c = CheckMenuItem::new(label, true, cfg.posture.sensitivity == s, None);
            actions.push((c.id().clone(), Action::Sensitivity(s)));
            sens_menu.append(&c)?;
            sensitivity.push((s, c));
        }
        let interval_menu = Submenu::new("Break interval", true);
        let mut intervals = Vec::new();
        for m in std::iter::once(0).chain(BREAK_INTERVAL_PRESETS_MIN) {
            let label = match m {
                0 => "Off".to_string(),
                m => format!("{m} min"),
            };
            let c = CheckMenuItem::new(label, true, false, None);
            actions.push((c.id().clone(), Action::BreakInterval(m)));
            interval_menu.append(&c)?;
            intervals.push((m, c));
        }
        let custom_interval = CheckMenuItem::new("", false, true, None);
        let start_at_login =
            CheckMenuItem::new("Start at login", true, cfg.app.start_at_login, None);
        actions.push((start_at_login.id().clone(), Action::ToggleStartAtLogin));

        let sep = PredefinedMenuItem::separator;
        menu.append_items(&[
            &status_item,
            &detail_item,
            &sep(),
            &open,
            &calibrate,
            &pause_30,
            &pause_60,
            &resume,
            &sep(),
            &take_break,
        ])?;
        if let Some(stretch) = &stretch {
            menu.append(stretch)?;
        }
        menu.append_items(&[
            &snooze,
            &sep(),
            &sens_menu,
            &interval_menu,
            &sep(),
            &open_settings,
            &open_data,
            &start_at_login,
            &about,
            &sep(),
            &quit,
        ])?;

        let icon = TrayIconBuilder::new()
            .with_menu(Box::new(menu))
            .with_tooltip(belim_core::APP_NAME)
            .with_title(belim_core::APP_NAME)
            .with_icon(status_icon(Indicator::Neutral))
            .build()?;

        let mut tray = Tray {
            icon,
            status_item,
            detail_item,
            pause_30,
            pause_60,
            resume,
            snooze,
            stretch,
            stretching: false,
            sensitivity,
            interval_menu,
            intervals,
            custom_interval,
            custom_shown: false,
            start_at_login,
            actions,
            last_indicator: None,
        };
        tray.set_break_interval(cfg.breaks.interval_min);
        Ok(tray)
    }

    pub fn action(&self, id: &MenuId) -> Option<Action> {
        if self.stretch.as_ref().is_some_and(|s| s.id() == id) {
            return Some(stretch_item(self.stretching).1);
        }
        self.actions
            .iter()
            .find(|(i, _)| i == id)
            .map(|(_, a)| a.clone())
    }

    pub fn set_status(&mut self, s: &Status) {
        self.status_item.set_text(&s.headline);
        self.detail_item.set_text(s.detail.as_deref().unwrap_or(""));
        let tooltip = match &s.detail {
            Some(d) => format!("{}\n{d}", s.headline),
            None => s.headline.clone(),
        };
        if let Err(e) = self.icon.set_tooltip(Some(tooltip)) {
            log::debug!("tooltip: {e}");
        }
        if self.last_indicator != Some(s.indicator) {
            if let Err(e) = self.icon.set_icon(Some(status_icon(s.indicator))) {
                log::warn!("tray icon: {e}");
            }
            self.last_indicator = Some(s.indicator);
        }
        let paused = s.indicator == Indicator::Paused;
        self.pause_30.set_enabled(!paused);
        self.pause_60.set_enabled(!paused);
        self.resume.set_enabled(paused);
        self.snooze.set_enabled(s.break_due);
        let stretching = s.stretch.is_some();
        if stretching != self.stretching {
            if let Some(item) = &self.stretch {
                item.set_text(stretch_item(stretching).0);
            }
            self.stretching = stretching;
        }
    }

    pub fn set_sensitivity(&self, s: Sensitivity) {
        for (v, item) in &self.sensitivity {
            item.set_checked(*v == s);
        }
    }

    pub fn set_break_interval(&mut self, min: u32) {
        for (v, item) in &self.intervals {
            item.set_checked(*v == min);
        }
        let custom = custom_interval(min);
        if let Some(m) = custom {
            self.custom_interval.set_text(format!("Custom ({m} min)"));
        }
        if custom.is_some() != self.custom_shown {
            let changed = if custom.is_some() {
                self.interval_menu.append(&self.custom_interval)
            } else {
                self.interval_menu.remove(&self.custom_interval)
            };
            match changed {
                Ok(()) => self.custom_shown = custom.is_some(),
                Err(e) => log::warn!("break interval menu: {e}"),
            }
        }
    }

    pub fn set_start_at_login(&self, on: bool) {
        self.start_at_login.set_checked(on);
    }
}

/// Label and action of the guided stretch item.
fn stretch_item(stretching: bool) -> (&'static str, Action) {
    if stretching {
        ("Stop guided stretch", Action::StopStretch)
    } else {
        ("Start guided stretch", Action::StartStretch)
    }
}

/// The break interval to show as "Custom": one that is neither off nor a preset.
fn custom_interval(min: u32) -> Option<u32> {
    (min != 0 && !BREAK_INTERVAL_PRESETS_MIN.contains(&min)).then_some(min)
}

/// Colour per indicator: green, amber, red, grey.
pub fn colour(ind: Indicator) -> [u8; 3] {
    match ind {
        Indicator::Good => [0x2e, 0xa0, 0x43],
        Indicator::Pending => [0xe8, 0xa3, 0x17],
        Indicator::Alert => [0xd9, 0x3a, 0x2f],
        Indicator::Neutral | Indicator::Paused => [0x8a, 0x8f, 0x98],
    }
}

/// Draw the tray icon: a filled anti-aliased disc, or a ring while paused.
pub fn status_icon(ind: Indicator) -> Icon {
    const N: usize = 32;
    let [r, g, b] = colour(ind);
    let mut rgba = vec![0u8; N * N * 4];
    let c = (N as f32 - 1.0) / 2.0;
    let outer = N as f32 / 2.0 - 1.5;
    let inner = if ind == Indicator::Paused {
        outer - 5.0
    } else {
        -1.0
    };
    for y in 0..N {
        for x in 0..N {
            let d = (x as f32 - c).hypot(y as f32 - c);
            let a_out = (outer + 0.5 - d).clamp(0.0, 1.0);
            let a_in = (d - inner + 0.5).clamp(0.0, 1.0);
            let a = (a_out * a_in * 255.0) as u8;
            let p = (y * N + x) * 4;
            rgba[p..p + 4].copy_from_slice(&[r, g, b, a]);
        }
    }
    Icon::from_rgba(rgba, N as u32, N as u32).expect("valid icon size")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::BREAK_INTERVAL_MAX_MIN;

    #[test]
    fn every_interval_the_window_can_set_has_one_checked_tray_item() {
        for min in 0..=BREAK_INTERVAL_MAX_MIN {
            let off = usize::from(min == 0);
            let presets = BREAK_INTERVAL_PRESETS_MIN.iter().filter(|&&m| m == min);
            let custom = usize::from(custom_interval(min).is_some());
            assert_eq!(off + presets.count() + custom, 1, "{min} min");
        }
        assert_eq!(custom_interval(50), Some(50));
        assert_eq!(custom_interval(45), None);
    }

    #[test]
    fn the_stretch_item_starts_a_stretch_or_stops_the_one_running() {
        assert_eq!(
            stretch_item(false),
            ("Start guided stretch", Action::StartStretch)
        );
        assert_eq!(
            stretch_item(true),
            ("Stop guided stretch", Action::StopStretch)
        );
    }

    #[test]
    fn off_and_every_preset_are_never_custom() {
        for min in std::iter::once(0).chain(BREAK_INTERVAL_PRESETS_MIN) {
            assert_eq!(custom_interval(min), None, "{min} min");
        }
    }

    #[test]
    fn short_long_and_in_between_intervals_are_custom() {
        for min in [
            1,
            29,
            31,
            44,
            46,
            59,
            61,
            89,
            91,
            120,
            BREAK_INTERVAL_MAX_MIN,
        ] {
            assert_eq!(custom_interval(min), Some(min), "{min} min");
        }
    }
}
