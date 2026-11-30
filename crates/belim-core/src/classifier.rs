//! Per-frame posture labels: rule-based classifier relative to the calibrated baseline.

use crate::calibration::Baseline;
use crate::features::{Features, FrameMode};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Label {
    Good,
    ForwardHead,
    LeaningIn,
    HeadDown,
    SideLean,
    Uncertain,
    Away,
}

impl Label {
    pub const ALL: [Label; 7] = [
        Label::Good,
        Label::ForwardHead,
        Label::LeaningIn,
        Label::HeadDown,
        Label::SideLean,
        Label::Uncertain,
        Label::Away,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Label::Good => "good",
            Label::ForwardHead => "forward_head",
            Label::LeaningIn => "leaning_in",
            Label::HeadDown => "head_down",
            Label::SideLean => "side_lean",
            Label::Uncertain => "uncertain",
            Label::Away => "away",
        }
    }

    pub fn parse(s: &str) -> Option<Label> {
        Label::ALL.into_iter().find(|l| l.as_str() == s)
    }

    pub fn is_bad(self) -> bool {
        matches!(
            self,
            Label::ForwardHead | Label::LeaningIn | Label::HeadDown | Label::SideLean
        )
    }

    /// Short human description, used in the tray tooltip.
    pub fn describe(self) -> &'static str {
        match self {
            Label::Good => "good",
            Label::ForwardHead => "head forward",
            Label::LeaningIn => "leaning in",
            Label::HeadDown => "head down",
            Label::SideLean => "leaning sideways",
            Label::Uncertain => "unsure",
            Label::Away => "away",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sensitivity {
    Low,
    #[default]
    Medium,
    High,
}

impl Sensitivity {
    /// Multiplier applied to every threshold.
    pub fn factor(self) -> f32 {
        match self {
            Sensitivity::Low => 1.5,
            Sensitivity::Medium => 1.0,
            Sensitivity::High => 0.7,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Thresholds {
    /// ForwardHead if neck_ratio < base * (1 - x).
    pub forward_head_drop: f32,
    /// LeaningIn if face_scale > base * (1 + x).
    pub leaning_in_rise: f32,
    /// HeadDown if head_pitch > base + x.
    pub head_down_delta: f32,
    /// SideLean if |lateral_offset - base| > x.
    pub side_lean_offset: f32,
    /// SideLean if |shoulder_tilt_deg - base| > x.
    pub shoulder_tilt_deg: f32,
}

impl Default for Thresholds {
    fn default() -> Self {
        Self {
            forward_head_drop: 0.15,
            leaning_in_rise: 0.15,
            head_down_delta: 0.12,
            side_lean_offset: 0.20,
            shoulder_tilt_deg: 8.0,
        }
    }
}

/// Ear distance is roughly 0.4 x shoulder width, so ear-normalised head pitch moves about 2.5x
/// as much as the shoulder-normalised one.
const EAR_PITCH_SCALE: f32 = 2.5;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RuleClassifier {
    pub thresholds: Thresholds,
    pub sensitivity: Sensitivity,
}

impl RuleClassifier {
    pub fn new(thresholds: Thresholds, sensitivity: Sensitivity) -> Self {
        Self {
            thresholds,
            sensitivity,
        }
    }

    /// Label one frame. Priority when several rules match: ForwardHead, LeaningIn, HeadDown,
    /// SideLean.
    pub fn classify(&self, f: &Features, base: &Baseline) -> Label {
        let k = self.sensitivity.factor();
        let t = &self.thresholds;
        let b = &base.median;
        match f.mode {
            FrameMode::Uncertain => Label::Uncertain,
            FrameMode::Full => {
                if f.neck_ratio < b.neck_ratio * (1.0 - t.forward_head_drop * k) {
                    Label::ForwardHead
                } else if f.face_scale > b.face_scale * (1.0 + t.leaning_in_rise * k) {
                    Label::LeaningIn
                } else if f.head_pitch - b.head_pitch > t.head_down_delta * k {
                    Label::HeadDown
                } else if (f.lateral_offset - b.lateral_offset).abs() > t.side_lean_offset * k
                    || (f.shoulder_tilt_deg - b.shoulder_tilt_deg).abs() > t.shoulder_tilt_deg * k
                {
                    Label::SideLean
                } else {
                    Label::Good
                }
            }
            // Shoulders hidden: judge only what the face shows.
            FrameMode::FaceOnly => {
                if f.face_size_abs > b.face_size_abs * (1.0 + t.leaning_in_rise * k) {
                    Label::LeaningIn
                } else if f.head_pitch_ears - b.head_pitch_ears
                    > t.head_down_delta * EAR_PITCH_SCALE * k
                {
                    Label::HeadDown
                } else {
                    Label::Good
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::Baseline;

    fn base() -> Baseline {
        let f = Features {
            neck_ratio: 0.5,
            head_pitch: 0.05,
            face_scale: 0.2,
            face_size_abs: 0.06,
            head_pitch_ears: 0.12,
            shoulder_width_px: 200.0,
            mode: FrameMode::Full,
            ..Default::default()
        };
        Baseline::from_single(&f)
    }

    fn good() -> Features {
        base().median
    }

    #[test]
    fn baseline_is_good() {
        let c = RuleClassifier::default();
        assert_eq!(c.classify(&good(), &base()), Label::Good);
    }

    #[test]
    fn each_rule_fires() {
        let c = RuleClassifier::default();
        let b = base();
        let mut f = good();
        f.neck_ratio = 0.4;
        assert_eq!(c.classify(&f, &b), Label::ForwardHead);
        let mut f = good();
        f.face_scale = 0.24;
        assert_eq!(c.classify(&f, &b), Label::LeaningIn);
        let mut f = good();
        f.head_pitch = 0.2;
        assert_eq!(c.classify(&f, &b), Label::HeadDown);
        let mut f = good();
        f.lateral_offset = -0.25;
        assert_eq!(c.classify(&f, &b), Label::SideLean);
        let mut f = good();
        f.shoulder_tilt_deg = 9.0;
        assert_eq!(c.classify(&f, &b), Label::SideLean);
    }

    #[test]
    fn priority_and_sensitivity() {
        let b = base();
        let mut f = good();
        f.neck_ratio = 0.4;
        f.head_pitch = 0.3;
        assert_eq!(
            RuleClassifier::default().classify(&f, &b),
            Label::ForwardHead
        );
        let mut f = good();
        f.head_pitch = 0.05 + 0.13; // over medium (0.12), under low (0.18)
        assert_eq!(
            RuleClassifier::new(Thresholds::default(), Sensitivity::Low).classify(&f, &b),
            Label::Good
        );
        assert_eq!(
            RuleClassifier::new(Thresholds::default(), Sensitivity::Medium).classify(&f, &b),
            Label::HeadDown
        );
    }

    #[test]
    fn uncertain_and_face_only() {
        let c = RuleClassifier::default();
        let b = base();
        let mut f = good();
        f.mode = FrameMode::Uncertain;
        assert_eq!(c.classify(&f, &b), Label::Uncertain);
        let mut f = good();
        f.mode = FrameMode::FaceOnly;
        f.neck_ratio = 0.0; // ignored in face-only mode
        assert_eq!(c.classify(&f, &b), Label::Good);
        f.head_pitch_ears = 0.12 + 0.4;
        assert_eq!(c.classify(&f, &b), Label::HeadDown);
    }
}
