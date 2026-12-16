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

/// The bad postures in rule priority order.
const BAD: [Label; 4] = [
    Label::ForwardHead,
    Label::LeaningIn,
    Label::HeadDown,
    Label::SideLean,
];

/// What one model makes of a frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Opinion {
    /// 1 for clearly good posture, 0 for clearly bad; below 0.5 counts as bad.
    pub good: f32,
    /// The bad posture this model would name.
    pub worst: Label,
}

/// One frame judged by the rules and YOLO together: the posture score is
/// `(1 - yolo_weight) * rules + yolo_weight * yolo`, and below 0.5 the frame is bad. The rules
/// name the bad posture when they see one, since they know the user's own baseline and tell
/// leaning in from head forward; otherwise YOLO names it. A model with no opinion (`None`)
/// leaves the decision to the other. Returns the label and the score, or `None` if neither
/// model could judge the frame.
pub fn combine(
    rules: Option<Opinion>,
    yolo: Option<Opinion>,
    yolo_weight: f32,
) -> Option<(Label, f32)> {
    let (good, worst) = match (rules, yolo) {
        (Some(r), Some(y)) => (
            (1.0 - yolo_weight) * r.good + yolo_weight * y.good,
            if r.good < 0.5 { r.worst } else { y.worst },
        ),
        (Some(o), None) | (None, Some(o)) => (o.good, o.worst),
        (None, None) => return None,
    };
    let label = if good >= 0.5 { Label::Good } else { worst };
    Some((label, good))
}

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

    /// How far the frame has moved from the baseline towards each posture in [`BAD`], as a
    /// multiple of that posture's threshold: above 1 its rule fires. `None` when the features
    /// are not reliable.
    fn ratios(&self, f: &Features, base: &Baseline) -> Option<[f32; 4]> {
        let k = self.sensitivity.factor();
        let t = &self.thresholds;
        let b = &base.median;
        match f.mode {
            FrameMode::Uncertain => None,
            FrameMode::Full => Some([
                (b.neck_ratio - f.neck_ratio) / (b.neck_ratio * t.forward_head_drop * k),
                (f.face_scale - b.face_scale) / (b.face_scale * t.leaning_in_rise * k),
                (f.head_pitch - b.head_pitch) / (t.head_down_delta * k),
                ((f.lateral_offset - b.lateral_offset).abs() / (t.side_lean_offset * k)).max(
                    (f.shoulder_tilt_deg - b.shoulder_tilt_deg).abs() / (t.shoulder_tilt_deg * k),
                ),
            ]),
            // Shoulders hidden: judge only what the face shows.
            FrameMode::FaceOnly => Some([
                0.0,
                (f.face_size_abs - b.face_size_abs) / (b.face_size_abs * t.leaning_in_rise * k),
                (f.head_pitch_ears - b.head_pitch_ears) / (t.head_down_delta * EAR_PITCH_SCALE * k),
                0.0,
            ]),
        }
    }

    /// The rules' opinion of one frame. The score follows the largest ratio: 1 at the baseline,
    /// 0.5 at its threshold, where the rule fires, and 0 at twice the threshold. When several
    /// rules fire, the first in [`BAD`] order names the posture.
    pub fn opinion(&self, f: &Features, base: &Baseline) -> Option<Opinion> {
        let ratios = self.ratios(f, base)?;
        // f32::max skips NaN (a zero change over a zero threshold), which never fires a rule.
        let max = ratios.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let worst = BAD
            .into_iter()
            .zip(ratios)
            .find(|&(_, r)| r > 1.0)
            .or_else(|| BAD.into_iter().zip(ratios).find(|&(_, r)| r == max))
            .map_or(BAD[0], |(label, _)| label);
        Some(Opinion {
            good: (1.0 - max / 2.0).clamp(0.0, 1.0),
            worst,
        })
    }

    /// Label one frame by the rules alone. Priority when several rules match: ForwardHead,
    /// LeaningIn, HeadDown, SideLean.
    pub fn classify(&self, f: &Features, base: &Baseline) -> Label {
        combine(self.opinion(f, base), None, 0.0).map_or(Label::Uncertain, |(label, _)| label)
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
    fn rule_score_follows_the_largest_ratio() {
        let c = RuleClassifier::default();
        let b = base();
        assert_eq!(c.opinion(&good(), &b).unwrap().good, 1.0);
        let mut f = good();
        f.head_pitch = 0.05 + 0.06; // half the threshold
        assert!((c.opinion(&f, &b).unwrap().good - 0.75).abs() < 1e-5);
        f.neck_ratio = 0.4; // fires, and comes first by priority
        f.head_pitch = 0.05 + 0.24; // twice its threshold
        let o = c.opinion(&f, &b).unwrap();
        assert_eq!(o.worst, Label::ForwardHead);
        assert_eq!(o.good, 0.0);
    }

    #[test]
    fn combine_weights_the_scores() {
        let yolo = Opinion {
            good: 0.1,
            worst: Label::HeadDown,
        };
        let calm = Opinion {
            good: 0.8,
            worst: Label::LeaningIn,
        };
        let (label, score) = combine(Some(calm), Some(yolo), 0.5).unwrap();
        assert!((score - 0.45).abs() < 1e-6);
        assert_eq!(
            label,
            Label::HeadDown,
            "rules see good posture, so YOLO names it"
        );
        let alarmed = Opinion { good: 0.3, ..calm };
        assert_eq!(
            combine(Some(alarmed), Some(yolo), 0.5).unwrap().0,
            Label::LeaningIn
        );
        let content = Opinion { good: 0.9, ..yolo };
        assert_eq!(
            combine(Some(alarmed), Some(content), 0.5).unwrap().0,
            Label::Good
        );
        assert_eq!(combine(None, Some(yolo), 0.5), Some((Label::HeadDown, 0.1)));
        assert_eq!(
            combine(Some(alarmed), None, 0.5),
            Some((Label::LeaningIn, 0.3))
        );
        assert_eq!(combine(None, None, 0.5), None);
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
