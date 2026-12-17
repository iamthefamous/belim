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

/// Break intervals offered as quick choices in the tray menu and the window, minutes. The
/// window's wheels can also set any other value up to [`BREAK_INTERVAL_MAX_MIN`].
pub const BREAK_INTERVAL_PRESETS_MIN: [u32; 4] = [30, 45, 60, 90];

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
        Config::load(path)
    }

    /// Load `path`, or use the defaults if it does not exist.
    pub fn load(path: &Path) -> Result<Config> {
        if !path.exists() {
            return Ok(Config::default());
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
        let merged = merge(&defaults, defaults.clone(), user, &[]);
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

/// Overlay `user` on `defaults`, the table at `path` in `root` (the whole default config): keep
/// each user value the config can read, recurse into tables, and warn about everything else.
fn merge(
    root: &toml::Table,
    mut defaults: toml::Table,
    user: toml::Table,
    path: &[String],
) -> toml::Table {
    for (key, uv) in user {
        let path = [path, std::slice::from_ref(&key)].concat();
        let name = path.join(".");
        match defaults.get_mut(&key) {
            None => log::warn!("config: unknown setting {name} ignored"),
            Some(toml::Value::Table(dt)) => match uv {
                toml::Value::Table(ut) => {
                    let sub = std::mem::take(dt);
                    *dt = merge(root, sub, ut, &path);
                }
                _ => log::warn!("config: {name} should be a table; using defaults"),
            },
            Some(dv) => {
                let uv = match uv {
                    toml::Value::Integer(i) if dv.is_float() => toml::Value::Float(i as f64),
                    other => other,
                };
                if readable_alone(root, &path, &uv) {
                    *dv = uv;
                } else {
                    log::warn!("config: {name} = {uv} is not a valid value; using default {dv}");
                }
            }
        }
    }
    defaults
}

/// Whether the default config with only `value` at `path` can still be read. Checking each value
/// on its own keeps one wrong type, negative count or unknown choice from discarding the rest.
fn readable_alone(root: &toml::Table, path: &[String], value: &toml::Value) -> bool {
    let Some((key, parents)) = path.split_last() else {
        return false;
    };
    let mut table = root.clone();
    let mut slot = &mut table;
    for parent in parents {
        match slot.get_mut(parent) {
            Some(toml::Value::Table(t)) => slot = t,
            _ => return false,
        }
    }
    slot.insert(key.clone(), value.clone());
    toml::Value::Table(table).try_into::<Config>().is_ok()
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
    use crate::testing::TempDir;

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
    fn break_presets_are_valid_intervals() {
        let d = BreaksConfig::default().interval_min;
        assert!(BREAK_INTERVAL_PRESETS_MIN.contains(&d));
        for m in BREAK_INTERVAL_PRESETS_MIN {
            let cfg = Config::parse_lenient(&format!("[breaks]\ninterval_min = {m}\n"));
            assert_eq!(cfg.breaks.interval_min, m);
            assert!(m > 0, "0 is the separate \"Off\" choice");
        }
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

    #[test]
    fn load_of_a_missing_file_gives_the_defaults_and_creates_nothing() {
        let dir = TempDir::new("config-missing");
        let path = dir.path().join("settings").join("config.toml");
        assert_eq!(Config::load(&path).unwrap(), Config::default());
        assert!(!path.exists());
        assert!(!dir.path().join("settings").exists());
    }

    #[test]
    fn load_keeps_valid_values_and_replaces_invalid_ones() {
        let dir = TempDir::new("config-lenient");
        let path = dir.path().join("config.toml");
        std::fs::write(
            &path,
            "[breaks]\ninterval_min = 90\n[camera]\nindex = \"two\"\n",
        )
        .unwrap();
        let cfg = Config::load(&path).unwrap();
        assert_eq!(cfg.breaks.interval_min, 90);
        assert_eq!(cfg.camera.index, 0);
    }

    #[test]
    fn load_of_a_file_that_is_not_toml_gives_the_defaults() {
        let dir = TempDir::new("config-garbage");
        let path = dir.path().join("config.toml");
        std::fs::write(&path, "[breaks\ninterval_min == ??").unwrap();
        assert_eq!(Config::load(&path).unwrap(), Config::default());
    }

    #[test]
    fn load_of_a_path_that_cannot_be_read_is_an_error_naming_it() {
        let dir = TempDir::new("config-unreadable");
        let err = Config::load(dir.path()).unwrap_err();
        assert!(format!("{err:#}").contains("reading"), "{err:#}");
    }

    #[test]
    fn load_or_create_writes_the_defaults_once_and_never_overwrites() {
        let dir = TempDir::new("config-create");
        let path = dir.path().join("nested").join("config.toml");
        assert_eq!(Config::load_or_create(&path).unwrap(), Config::default());
        assert_eq!(Config::load(&path).unwrap(), Config::default());
        std::fs::write(&path, "[breaks]\ninterval_min = 60\n").unwrap();
        assert_eq!(
            Config::load_or_create(&path).unwrap().breaks.interval_min,
            60
        );
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "[breaks]\ninterval_min = 60\n"
        );
    }

    #[test]
    fn presets_ascend_and_fit_the_allowed_range() {
        assert!(BREAK_INTERVAL_PRESETS_MIN.windows(2).all(|w| w[0] < w[1]));
        let last = BREAK_INTERVAL_PRESETS_MIN.last().unwrap();
        assert!(*last <= BREAK_INTERVAL_MAX_MIN);
    }

    #[test]
    fn every_interval_the_window_can_set_is_kept_and_converted_to_seconds() {
        for min in 0..=BREAK_INTERVAL_MAX_MIN {
            let cfg = Config::parse_lenient(&format!("[breaks]\ninterval_min = {min}\n"));
            assert_eq!(cfg.breaks.interval_min, min);
            match min {
                0 => assert_eq!(cfg.breaks().interval_s, f64::INFINITY),
                min => assert_eq!(cfg.breaks().interval_s, f64::from(min) * 60.0),
            }
        }
    }

    #[test]
    fn a_negative_interval_does_not_reset_the_other_settings() {
        let cfg = Config::parse_lenient("[camera]\nindex = 2\n[breaks]\ninterval_min = -1\n");
        assert_eq!(cfg.breaks.interval_min, 45);
        assert_eq!(cfg.camera.index, 2);
    }

    #[test]
    fn a_negative_or_fractional_interval_falls_back_to_the_default() {
        for value in ["-1", "45.5", "\"45\"", "true"] {
            let cfg = Config::parse_lenient(&format!("[breaks]\ninterval_min = {value}\n"));
            assert_eq!(cfg.breaks.interval_min, 45, "{value}");
        }
    }

    #[test]
    fn a_valid_value_beside_invalid_ones_in_the_same_table_is_kept() {
        let cfg = Config::parse_lenient(
            r#"
            [camera]
            index = 3
            width = -5
            height = 720
            fps_active = "fast"
            fps_away = 2
            [breaks]
            interval_min = -1
            away_reset_min = 5
            snooze_min = 20
            guided_stretch = 1
            "#,
        );
        let mut want = Config::default();
        want.camera.index = 3;
        want.camera.height = 720;
        want.camera.fps_away = 2;
        want.breaks.away_reset_min = 5;
        want.breaks.snooze_min = 20;
        assert_eq!(cfg, want);
    }

    #[test]
    fn a_bad_value_in_a_nested_table_keeps_its_siblings_and_the_other_tables() {
        let cfg = Config::parse_lenient(
            r#"
            [posture]
            sensitivity = "high"
            [posture.thresholds]
            forward_head_drop = "lots"
            leaning_in_rise = 0.3
            head_down_delta = -1.0
            side_lean_offset = true
            shoulder_tilt_deg = 12
            [breaks]
            interval_min = 60
            "#,
        );
        let mut want = Config::default();
        want.posture.sensitivity = Sensitivity::High;
        want.posture.thresholds.leaning_in_rise = 0.3;
        want.posture.thresholds.shoulder_tilt_deg = 12.0;
        want.breaks.interval_min = 60;
        assert_eq!(cfg, want);
    }

    #[test]
    fn dotted_keys_are_checked_one_by_one_too() {
        let cfg = Config::parse_lenient(
            "posture.thresholds.shoulder_tilt_deg = 12\nposture.sensitivity = \"bogus\"\n",
        );
        let mut want = Config::default();
        want.posture.thresholds.shoulder_tilt_deg = 12.0;
        assert_eq!(cfg, want);
    }

    #[test]
    fn unknown_settings_are_ignored_and_never_fatal() {
        let cfg = Config::parse_lenient(
            r#"
            volume = 3
            [extras]
            colour = "red"
            [extras.deeper]
            x = 1
            [camera]
            index = 1
            rotation = 90
            [posture.thresholds]
            mystery = 1
            shoulder_tilt_deg = 12
            "#,
        );
        let mut want = Config::default();
        want.camera.index = 1;
        want.posture.thresholds.shoulder_tilt_deg = 12.0;
        assert_eq!(cfg, want);
    }

    #[test]
    fn a_float_setting_given_as_an_integer_is_accepted_within_its_range() {
        let cfg = Config::parse_lenient(
            "[posture]\nyolo_weight = 1\n[posture.thresholds]\nleaning_in_rise = 1\nshoulder_tilt_deg = 10\n",
        );
        assert_eq!(cfg.posture.yolo_weight, 1.0);
        assert_eq!(cfg.posture.thresholds.leaning_in_rise, 1.0);
        assert_eq!(cfg.posture.thresholds.shoulder_tilt_deg, 10.0);
        let cfg = Config::parse_lenient("[posture]\nyolo_weight = 2\n");
        assert_eq!(cfg.posture.yolo_weight, 0.5);
    }

    #[test]
    fn a_float_given_for_a_whole_number_setting_falls_back_alone() {
        let cfg = Config::parse_lenient(
            "[camera]\nindex = 2.0\nwidth = 800\nfps_active = 1e1\n[posture]\nwindow_s = 60\n",
        );
        let mut want = Config::default();
        want.camera.width = 800;
        want.posture.window_s = 60;
        assert_eq!(cfg, want);
    }

    #[test]
    fn a_number_too_large_for_the_setting_falls_back_alone() {
        let cfg = Config::parse_lenient("[camera]\nindex = 99999999999\nwidth = 800\n");
        let mut want = Config::default();
        want.camera.width = 800;
        assert_eq!(cfg, want);
    }

    #[test]
    fn a_table_array_or_date_where_a_value_belongs_falls_back_alone() {
        let cfg = Config::parse_lenient(
            r#"
            [camera]
            width = 800
            height = 1970-01-01T00:00:00Z
            fps_active = [1, 2]
            [camera.index]
            x = 1
            "#,
        );
        let mut want = Config::default();
        want.camera.width = 800;
        assert_eq!(cfg, want);
    }

    #[test]
    fn a_value_where_a_table_belongs_falls_back_alone() {
        let cfg = Config::parse_lenient(
            "breaks = \"often\"\n[camera]\nindex = 1\n[posture]\nthresholds = 5\nsensitivity = \"low\"\n",
        );
        let mut want = Config::default();
        want.camera.index = 1;
        want.posture.sensitivity = Sensitivity::Low;
        assert_eq!(cfg, want);
    }

    #[test]
    fn a_wrong_choice_or_type_for_text_and_flags_falls_back_alone() {
        let cfg = Config::parse_lenient(
            r#"
            [posture]
            classifier = "learned"
            sensitivity = "extreme"
            learned_model = 7
            [app]
            theme = "purple"
            notifications = 0
            show_skeleton = false
            posture_sound = 5
            break_sound = ""
            "#,
        );
        let mut want = Config::default();
        want.posture.classifier = ClassifierKind::Learned;
        want.app.show_skeleton = false;
        want.app.break_sound = String::new();
        assert_eq!(cfg, want);
    }

    #[test]
    fn every_invalid_value_at_once_gives_the_defaults() {
        let cfg = Config::parse_lenient(
            r#"
            [camera]
            index = -1
            width = "wide"
            [posture]
            sensitivity = 3
            yolo_weight = "half"
            [posture.thresholds]
            shoulder_tilt_deg = "steep"
            [breaks]
            interval_min = -45
            guided_stretch = "yes"
            [privacy]
            show_preview = 1
            [app]
            theme = false
            "#,
        );
        assert_eq!(cfg, Config::default());
    }

    #[test]
    fn a_config_with_every_setting_changed_is_read_back_unchanged() {
        let changed = Config {
            camera: CameraConfig {
                index: 1,
                width: 1280,
                height: 720,
                fps_active: 10,
                fps_away: 2,
            },
            posture: PostureConfig {
                sensitivity: Sensitivity::High,
                window_s: 60,
                alert_delay_s: 90,
                cooldown_s: 300,
                classifier: ClassifierKind::Learned,
                learned_model: "other.onnx".into(),
                yolo_weight: 0.25,
                thresholds: Thresholds {
                    forward_head_drop: 0.2,
                    leaning_in_rise: 0.25,
                    head_down_delta: 0.15,
                    side_lean_offset: 0.3,
                    shoulder_tilt_deg: 12.5,
                },
            },
            breaks: BreaksConfig {
                interval_min: 90,
                away_reset_min: 5,
                snooze_min: 15,
                guided_stretch: false,
            },
            privacy: PrivacyConfig {
                log_summaries: true,
                show_preview: true,
            },
            app: AppConfig {
                start_at_login: true,
                notifications: false,
                theme: Theme::Dark,
                show_skeleton: false,
                posture_sound: "ding.wav".into(),
                break_sound: String::new(),
            },
        };
        let text = toml::to_string_pretty(&changed).unwrap();
        assert_eq!(Config::parse_lenient(&text), changed);
    }

    #[test]
    fn guided_stretches_are_on_unless_the_file_turns_them_off() {
        assert!(Config::default().breaks.guided_stretch);
        assert!(
            Config::parse_lenient("[breaks]\ninterval_min = 30\n")
                .breaks
                .guided_stretch
        );
        assert!(Config::parse_lenient("").breaks.guided_stretch);

        let off = Config::parse_lenient("[breaks]\nguided_stretch = false\ninterval_min = 30\n");
        assert!(!off.breaks.guided_stretch);
        assert_eq!(off.breaks.interval_min, 30);
        let dotted = Config::parse_lenient("breaks.guided_stretch = false\n");
        assert!(!dotted.breaks.guided_stretch);
        assert_eq!(dotted.breaks.interval_min, 45);
    }
}
