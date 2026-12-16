//! `config.toml` in the platform config dir: created with defaults on first run, validated on
//! load. A missing, mistyped or out-of-range value falls back to its default with a warning.

use anyhow::{Context, Result};
use belim_core::classifier::{Sensitivity, Thresholds};
use belim_core::session::BreakConfig;
use belim_core::temporal::TemporalConfig;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Config {
    pub camera: CameraConfig,
    pub posture: PostureConfig,
    pub breaks: BreaksConfig,
    pub privacy: PrivacyConfig,
    pub app: AppConfig,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CameraConfig {
    pub index: u32,
    pub width: u32,
    pub height: u32,
    pub fps_active: u32,
    pub fps_away: u32,
}

impl Default for CameraConfig {
    fn default() -> Self {
        Self {
            index: 0,
            width: 640,
            height: 480,
            fps_active: 5,
            fps_away: 1,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ClassifierKind {
    #[default]
    Rules,
    Learned,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PostureConfig {
    pub sensitivity: Sensitivity,
    pub window_s: u32,
    pub alert_delay_s: u32,
    pub cooldown_s: u32,
    pub classifier: ClassifierKind,
    pub learned_model: String,
    /// Share of the posture score that comes from the posture YOLO, when its model file is in
    /// the models folder; the rules give the rest. 0 turns YOLO off.
    pub yolo_weight: f32,
    pub thresholds: Thresholds,
}

impl Default for PostureConfig {
    fn default() -> Self {
        Self {
            sensitivity: Sensitivity::Medium,
            window_s: 30,
            alert_delay_s: 45,
            cooldown_s: 600,
            classifier: ClassifierKind::Rules,
            learned_model: "posture_classifier.onnx".into(),
            yolo_weight: 0.5,
            thresholds: Thresholds::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BreaksConfig {
    pub interval_min: u32,
    pub away_reset_min: u32,
    pub snooze_min: u32,
    pub guided_stretch: bool,
}

impl Default for BreaksConfig {
    fn default() -> Self {
        Self {
            interval_min: 45,
            away_reset_min: 3,
            snooze_min: 10,
            guided_stretch: true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct PrivacyConfig {
    /// Per-minute CSV summaries in the data dir.
    pub log_summaries: bool,
    pub show_preview: bool,
}

/// Window colours.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum Theme {
    /// Follow the desktop's light or dark setting.
    #[default]
    System,
    Light,
    Dark,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub start_at_login: bool,
    pub notifications: bool,
    pub theme: Theme,
    /// Draw the detected body lines over the camera picture in the window.
    pub show_skeleton: bool,
    /// Sound played with a posture alert: a file name in the sounds folder, or empty for none.
    pub posture_sound: String,
    /// Sound played with a break reminder, like `posture_sound`.
    pub break_sound: String,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            start_at_login: false,
            notifications: true,
            theme: Theme::System,
            show_skeleton: true,
            // A calm default: this can play many times a day, often with other people around.
            posture_sound: crate::sound::CHIME.into(),
            break_sound: crate::sound::BELL.into(),
        }
    }
}

/// Break interval options offered in the tray menu, minutes.
pub const BREAK_INTERVALS_MIN: [u32; 3] = [30, 45, 60];

/// Longest break interval, minutes. An interval of 0 turns break reminders off.
pub const BREAK_INTERVAL_MAX_MIN: u32 = 180;

impl Config {
    pub fn temporal(&self) -> TemporalConfig {
        TemporalConfig {
            window_s: self.posture.window_s as f64,
            alert_delay_s: self.posture.alert_delay_s as f64,
            cooldown_s: self.posture.cooldown_s as f64,
            ..TemporalConfig::default()
        }
    }

    pub fn breaks(&self) -> BreakConfig {
        BreakConfig {
            // 0 means "never": an infinite interval is never due.
            interval_s: match self.breaks.interval_min {
                0 => f64::INFINITY,
                min => min as f64 * 60.0,
            },
            away_reset_s: self.breaks.away_reset_min as f64 * 60.0,
            snooze_s: self.breaks.snooze_min as f64 * 60.0,
        }
    }

    /// Load `path`, creating it with defaults if it does not exist.
    pub fn load_or_create(path: &Path) -> Result<Config> {
        if !path.exists() {
            let cfg = Config::default();
            cfg.save(path)?;
            log::info!("created default config at {}", path.display());
            return Ok(cfg);
        }
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        Ok(Config::parse_lenient(&text))
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let body = toml::to_string_pretty(self)?;
        let text = format!(
            "# {} settings. Edit and restart the app, or use the tray menu.\n\n{body}",
            belim_core::APP_NAME
        );
        // Write then rename, so a crash never leaves a half-written config.
        let tmp = path.with_extension("toml.tmp");
        std::fs::write(&tmp, text)?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Parse TOML, keeping every valid value and replacing invalid ones with defaults.
    pub fn parse_lenient(text: &str) -> Config {
        let user: toml::Table = match text.parse() {
            Ok(t) => t,
            Err(e) => {
                log::warn!("config is not valid TOML ({e}); using defaults");
                return Config::default();
            }
        };
        let defaults = toml::Table::try_from(Config::default()).expect("defaults serialise");
        let merged = merge(defaults, user, "");
        let mut cfg: Config = toml::Value::Table(merged).try_into().unwrap_or_else(|e| {
            log::warn!("config could not be read ({e}); using defaults");
            Config::default()
        });
        cfg.validate();
        cfg
    }

    /// Replace out-of-range values with defaults.
    fn validate(&mut self) {
        let d = Config::default();
        fn check<T: PartialOrd + Copy + std::fmt::Debug>(
            name: &str,
            v: &mut T,
            lo: T,
            hi: T,
            def: T,
        ) {
            if !(lo..=hi).contains(v) {
                log::warn!("config {name} = {v:?} is outside {lo:?}..={hi:?}; using {def:?}");
                *v = def;
            }
        }
        check(
            "camera.width",
            &mut self.camera.width,
            160,
            4096,
            d.camera.width,
        );
        check(
            "camera.height",
            &mut self.camera.height,
            120,
            4096,
            d.camera.height,
        );
        check(
            "camera.fps_active",
            &mut self.camera.fps_active,
            1,
            30,
            d.camera.fps_active,
        );
        check(
            "camera.fps_away",
            &mut self.camera.fps_away,
            1,
            30,
            d.camera.fps_away,
        );
        let p = &mut self.posture;
        check(
            "posture.window_s",
            &mut p.window_s,
            5,
            600,
            d.posture.window_s,
        );
        check(
            "posture.alert_delay_s",
            &mut p.alert_delay_s,
            5,
            3600,
            d.posture.alert_delay_s,
        );
        check(
            "posture.cooldown_s",
            &mut p.cooldown_s,
            0,
            86_400,
            d.posture.cooldown_s,
        );
        check(
            "posture.yolo_weight",
            &mut p.yolo_weight,
            0.0,
            1.0,
            d.posture.yolo_weight,
        );
        let (t, dt) = (&mut p.thresholds, d.posture.thresholds);
        check(
            "thresholds.forward_head_drop",
            &mut t.forward_head_drop,
            0.01,
            0.9,
            dt.forward_head_drop,
        );
        check(
            "thresholds.leaning_in_rise",
            &mut t.leaning_in_rise,
            0.01,
            2.0,
            dt.leaning_in_rise,
        );
        check(
            "thresholds.head_down_delta",
            &mut t.head_down_delta,
            0.01,
            2.0,
            dt.head_down_delta,
        );
        check(
            "thresholds.side_lean_offset",
            &mut t.side_lean_offset,
            0.01,
            2.0,
            dt.side_lean_offset,
        );
        check(
            "thresholds.shoulder_tilt_deg",
            &mut t.shoulder_tilt_deg,
            0.5,
            45.0,
            dt.shoulder_tilt_deg,
        );
        let b = &mut self.breaks;
        check(
            "breaks.interval_min",
            &mut b.interval_min,
            0,
            BREAK_INTERVAL_MAX_MIN,
            d.breaks.interval_min,
        );
        check(
            "breaks.away_reset_min",
            &mut b.away_reset_min,
            1,
            120,
            d.breaks.away_reset_min,
        );
        check(
            "breaks.snooze_min",
            &mut b.snooze_min,
            1,
            240,
            d.breaks.snooze_min,
        );
        if p.learned_model.contains(['/', '\\']) || p.learned_model.contains("..") {
            log::warn!("config posture.learned_model must be a file name in the models folder");
            p.learned_model = d.posture.learned_model;
        }
        let a = &mut self.app;
        for (name, sound, def) in [
            ("posture_sound", &mut a.posture_sound, d.app.posture_sound),
            ("break_sound", &mut a.break_sound, d.app.break_sound),
        ] {
            if !crate::sound::is_file_name(sound) {
                log::warn!("config app.{name} must be a file name in the sounds folder");
                *sound = def;
            }
        }
    }
}

/// Overlay `user` on `defaults`: keep each user value whose type matches the default's, recurse
/// into tables, and warn about everything else.
fn merge(mut defaults: toml::Table, user: toml::Table, prefix: &str) -> toml::Table {
    for (key, uv) in user {
        let name = format!("{prefix}{key}");
        match defaults.get_mut(&key) {
            None => log::warn!("config: unknown setting {name} ignored"),
            Some(toml::Value::Table(dt)) => match uv {
                toml::Value::Table(ut) => {
                    let sub = std::mem::take(dt);
                    *dt = merge(sub, ut, &format!("{name}."));
                }
                _ => log::warn!("config: {name} should be a table; using defaults"),
            },
            Some(dv) => {
                let ok = std::mem::discriminant(dv) == std::mem::discriminant(&uv)
                    || matches!(
                        (&*dv, &uv),
                        (toml::Value::Float(_), toml::Value::Integer(_))
                    );
                if ok {
                    *dv = match uv {
                        toml::Value::Integer(i) if dv.is_float() => toml::Value::Float(i as f64),
                        other => other,
                    };
                } else {
                    log::warn!("config: {name} has the wrong type; using default {dv}");
                }
            }
        }
    }
    defaults
}

/// Where the app keeps its files.
pub struct Dirs {
    pub config_file: PathBuf,
    pub data_dir: PathBuf,
    /// Folder with the pose models.
    pub models_dir: PathBuf,
}

/// The `models` folder next to the executable, or in a parent folder when running from a
/// build tree (`target/release/belim` finds the repository's `models`).
fn find_models_dir() -> PathBuf {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_path_buf))
        .unwrap_or_default();
    exe_dir
        .ancestors()
        .map(|dir| dir.join("models"))
        .find(|dir| dir.join(belim_core::pipeline::DETECTOR_FILE).is_file())
        .unwrap_or_else(|| exe_dir.join("models"))
}

impl Dirs {
    pub fn locate() -> Result<Dirs> {
        let pd = directories::ProjectDirs::from("", "", belim_core::APP_NAME)
            .context("no home directory found")?;
        Ok(Dirs {
            config_file: pd.config_dir().join("config.toml"),
            data_dir: pd.data_dir().to_path_buf(),
            models_dir: find_models_dir(),
        })
    }

    pub fn baseline_file(&self) -> PathBuf {
        self.data_dir.join("baseline.json")
    }

    /// Folder with the alert sounds: the built-in ones and any the user adds.
    pub fn sounds_dir(&self) -> PathBuf {
        self.data_dir.join("sounds")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_round_trip() {
        let text = toml::to_string_pretty(&Config::default()).unwrap();
        assert_eq!(Config::parse_lenient(&text), Config::default());
    }

    #[test]
    fn invalid_values_fall_back_individually() {
        let cfg = Config::parse_lenient(
            r#"
            [camera]
            index = 2
            fps_active = 500
            [posture]
            sensitivity = "high"
            alert_delay_s = "soon"
            [posture.thresholds]
            shoulder_tilt_deg = 10
            [breaks]
            interval_min = 30
            "#,
        );
        assert_eq!(cfg.camera.index, 2);
        assert_eq!(cfg.camera.fps_active, 5); // out of range
        assert_eq!(cfg.posture.sensitivity, Sensitivity::High);
        assert_eq!(cfg.posture.alert_delay_s, 45); // wrong type
        assert_eq!(cfg.posture.thresholds.shoulder_tilt_deg, 10.0); // integer accepted
        assert_eq!(cfg.breaks.interval_min, 30);
    }

    #[test]
    fn break_interval_is_0_to_180_and_0_means_never() {
        let cfg = Config::parse_lenient("[breaks]\ninterval_min = 0\n");
        assert_eq!(cfg.breaks.interval_min, 0);
        assert_eq!(cfg.breaks().interval_s, f64::INFINITY);
        let cfg = Config::parse_lenient("[breaks]\ninterval_min = 180\n");
        assert_eq!(cfg.breaks().interval_s, 180.0 * 60.0);
        let cfg = Config::parse_lenient("[breaks]\ninterval_min = 181\n");
        assert_eq!(cfg.breaks.interval_min, 45);
    }

    #[test]
    fn sound_cannot_escape_sounds_dir() {
        let cfg =
            Config::parse_lenient("[app]\nposture_sound = \"../x.wav\"\nbreak_sound = \"\"\n");
        assert_eq!(cfg.app.posture_sound, crate::sound::CHIME);
        assert_eq!(cfg.app.break_sound, "");
    }

    #[test]
    fn bad_enum_value_falls_back() {
        let cfg = Config::parse_lenient("[posture]\nsensitivity = \"extreme\"\n");
        assert_eq!(cfg, Config::default());
    }

    #[test]
    fn yolo_weight_is_0_to_1() {
        let cfg = Config::parse_lenient("[posture]\nyolo_weight = 0\n");
        assert_eq!(cfg.posture.yolo_weight, 0.0);
        let cfg = Config::parse_lenient("[posture]\nyolo_weight = 1.5\n");
        assert_eq!(cfg.posture.yolo_weight, 0.5);
    }

    #[test]
    fn model_name_cannot_escape_models_dir() {
        let cfg = Config::parse_lenient("[posture]\nlearned_model = \"../../etc/x.onnx\"\n");
        assert_eq!(cfg.posture.learned_model, "posture_classifier.onnx");
    }
}
