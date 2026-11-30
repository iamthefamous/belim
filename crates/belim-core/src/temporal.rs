//! Temporal filter and alert state machine: turns per-frame labels into calm, rare notifications.

use crate::classifier::Label;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TemporalConfig {
    /// Sliding window length, seconds.
    pub window_s: f64,
    /// Bad posture must last this long (from its onset) before a notification.
    pub alert_delay_s: f64,
    /// Minimum time between two notifications.
    pub cooldown_s: f64,
    /// Bad fraction that starts a bad episode.
    pub enter_fraction: f32,
    /// Bad fraction below which a bad episode ends (hysteresis).
    pub leave_fraction: f32,
    /// Good fraction must stay at or above `enter_fraction` this long to clear an alert.
    pub recover_s: f64,
    /// More than this fraction of uncertain frames makes the state Unknown.
    pub max_uncertain_fraction: f32,
    /// No pose for this long means Away.
    pub away_after_s: f64,
}

impl Default for TemporalConfig {
    fn default() -> Self {
        Self {
            window_s: 30.0,
            alert_delay_s: 45.0,
            cooldown_s: 600.0,
            enter_fraction: 0.7,
            leave_fraction: 0.3,
            recover_s: 10.0,
            max_uncertain_fraction: 0.5,
            away_after_s: 5.0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PostureState {
    /// Not enough reliable frames (grey tray).
    #[default]
    Unknown,
    Good,
    /// Bad posture seen, waiting for the alert delay (amber tray).
    BadPending,
    /// Bad posture has lasted the alert delay (red tray).
    Alerting,
    /// No person in front of the camera.
    Away,
}

impl PostureState {
    pub fn as_str(self) -> &'static str {
        match self {
            PostureState::Unknown => "unknown",
            PostureState::Good => "good",
            PostureState::BadPending => "bad_pending",
            PostureState::Alerting => "alerting",
            PostureState::Away => "away",
        }
    }
}

/// A posture notification to show.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PostureAlert {
    /// The most frequent bad label in the window.
    pub label: Label,
}

impl PostureAlert {
    pub fn message(&self) -> &'static str {
        match self.label {
            Label::ForwardHead => {
                "Your head has been forward for a while. Sit back and lift your chest."
            }
            Label::LeaningIn => {
                "You have been leaning toward the screen. Sit back and let the chair support you."
            }
            Label::HeadDown => {
                "You have been looking down for a while. Raise your screen or your chin a little."
            }
            Label::SideLean => {
                "You have been leaning to one side. Centre your weight and level your shoulders."
            }
            _ => "Time for a quick posture check.",
        }
    }
}

#[derive(Debug)]
pub struct PostureMonitor {
    cfg: TemporalConfig,
    window: VecDeque<(f64, Label)>,
    state: PostureState,
    bad_onset: Option<f64>,
    good_since: Option<f64>,
    last_alert: Option<f64>,
    /// First frame of the current run without a pose.
    absent_since: Option<f64>,
}

impl PostureMonitor {
    pub fn new(cfg: TemporalConfig) -> Self {
        Self {
            cfg,
            // 5 fps x 30 s = 150 frames; leave room for faster capture.
            window: VecDeque::with_capacity(512),
            state: PostureState::Unknown,
            bad_onset: None,
            good_since: None,
            last_alert: None,
            absent_since: None,
        }
    }

    pub fn config(&self) -> &TemporalConfig {
        &self.cfg
    }

    pub fn set_config(&mut self, cfg: TemporalConfig) {
        self.cfg = cfg;
    }

    pub fn state(&self) -> PostureState {
        self.state
    }

    /// Forget the window and current episode (after a pause or recalibration). The cooldown
    /// is kept so a restart cannot cause an immediate second notification.
    pub fn reset(&mut self) {
        self.window.clear();
        self.state = PostureState::Unknown;
        self.bad_onset = None;
        self.good_since = None;
        self.absent_since = None;
    }

    /// Most frequent bad label in the window.
    pub fn dominant_bad(&self) -> Option<Label> {
        let mut counts = [0usize; 4];
        for &(_, l) in &self.window {
            match l {
                Label::ForwardHead => counts[0] += 1,
                Label::LeaningIn => counts[1] += 1,
                Label::HeadDown => counts[2] += 1,
                Label::SideLean => counts[3] += 1,
                _ => {}
            }
        }
        let labels = [
            Label::ForwardHead,
            Label::LeaningIn,
            Label::HeadDown,
            Label::SideLean,
        ];
        let (i, &n) = counts
            .iter()
            .enumerate()
            .max_by_key(|&(i, &n)| (n, 3 - i))?;
        (n > 0).then_some(labels[i])
    }

    /// Feed one per-frame label at time `now` (seconds). Returns a notification to show, if any.
    pub fn update(&mut self, now: f64, label: Label) -> Option<PostureAlert> {
        if label == Label::Away {
            let since = *self.absent_since.get_or_insert(now);
            if self.state != PostureState::Away && now - since >= self.cfg.away_after_s {
                self.state = PostureState::Away;
                self.window.clear();
                self.bad_onset = None;
                self.good_since = None;
            }
            return None;
        }
        self.absent_since = None;
        if self.state == PostureState::Away {
            self.state = PostureState::Unknown;
        }
        self.window.push_back((now, label));
        self.prune(now);

        let (mut good, mut bad, mut uncertain) = (0usize, 0usize, 0usize);
        for &(_, l) in &self.window {
            match l {
                Label::Good => good += 1,
                Label::Uncertain => uncertain += 1,
                l if l.is_bad() => bad += 1,
                _ => {}
            }
        }
        let total = good + bad + uncertain;
        if total == 0 || uncertain as f32 > self.cfg.max_uncertain_fraction * total as f32 {
            self.state = PostureState::Unknown;
            self.bad_onset = None;
            self.good_since = None;
            return None;
        }
        let judged = (good + bad).max(1) as f32;
        let bad_frac = bad as f32 / judged;
        let good_frac = good as f32 / judged;

        // Track when the current bad episode began, so the alert delay counts from the onset.
        if label.is_bad() && self.bad_onset.is_none() {
            self.bad_onset = Some(now);
        }
        if bad_frac < self.cfg.leave_fraction && self.state != PostureState::Alerting {
            self.bad_onset = None;
        }
        if good_frac >= self.cfg.enter_fraction {
            self.good_since.get_or_insert(now);
        } else {
            self.good_since = None;
        }

        match self.state {
            PostureState::Unknown | PostureState::Good | PostureState::Away => {
                self.state = if bad_frac >= self.cfg.enter_fraction {
                    PostureState::BadPending
                } else {
                    PostureState::Good
                };
            }
            PostureState::BadPending => {
                if bad_frac < self.cfg.leave_fraction {
                    self.state = PostureState::Good;
                }
            }
            PostureState::Alerting => {
                let recovered = self
                    .good_since
                    .is_some_and(|t| now - t >= self.cfg.recover_s);
                if recovered {
                    self.state = PostureState::Good;
                    self.bad_onset = None;
                }
            }
        }

        if self.state == PostureState::BadPending
            && self
                .bad_onset
                .is_some_and(|t| now - t >= self.cfg.alert_delay_s)
        {
            self.state = PostureState::Alerting;
        }

        if self.state == PostureState::Alerting {
            let cooled = self
                .last_alert
                .is_none_or(|t| now - t >= self.cfg.cooldown_s);
            let still_bad = bad_frac >= self.cfg.enter_fraction;
            if cooled && still_bad {
                self.last_alert = Some(now);
                return self.dominant_bad().map(|label| PostureAlert { label });
            }
        }
        None
    }

    fn prune(&mut self, now: f64) {
        while self
            .window
            .front()
            .is_some_and(|&(t, _)| now - t > self.cfg.window_s)
        {
            self.window.pop_front();
        }
    }
}
