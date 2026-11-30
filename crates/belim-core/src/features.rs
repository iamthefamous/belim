//! Posture features from projected 2D landmarks (front camera).
//!
//! All features are ratios or angles, so they do not depend on the camera resolution. Angles are
//! folded into (-90°, 90°] so a mirrored frame gives the same values as an unmirrored one.

use crate::types::{Pose, lm};
use serde::{Deserialize, Serialize};

/// Minimum visibility for a landmark to count as visible.
pub const MIN_VISIBILITY: f32 = 0.5;

/// Ordered feature names. This order is used in recordings, evaluation and the learned model's
/// `feature_spec.json`.
pub const FEATURE_NAMES: [&str; NUM_FEATURES] = [
    "neck_ratio",
    "head_pitch",
    "face_scale",
    "face_size_abs",
    "shoulder_tilt_deg",
    "head_roll_deg",
    "lateral_offset",
    "head_pitch_ears",
    "world_forward_head",
];
pub const NUM_FEATURES: usize = 9;

/// Index of each feature in [`Features::to_array`].
pub mod idx {
    pub const NECK_RATIO: usize = 0;
    pub const HEAD_PITCH: usize = 1;
    pub const FACE_SCALE: usize = 2;
    pub const FACE_SIZE_ABS: usize = 3;
    pub const SHOULDER_TILT_DEG: usize = 4;
    pub const HEAD_ROLL_DEG: usize = 5;
    pub const LATERAL_OFFSET: usize = 6;
    pub const HEAD_PITCH_EARS: usize = 7;
    pub const WORLD_FORWARD_HEAD: usize = 8;
}

/// Which landmarks a frame can be judged on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FrameMode {
    /// Face, ears and both shoulders visible: every feature is valid.
    Full,
    /// Face visible but shoulders are not: only face features are valid.
    FaceOnly,
    /// Not enough visible landmarks to judge posture.
    #[default]
    Uncertain,
}

impl FrameMode {
    pub fn as_str(self) -> &'static str {
        match self {
            FrameMode::Full => "full",
            FrameMode::FaceOnly => "face_only",
            FrameMode::Uncertain => "uncertain",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Features {
    /// (shoulder_mid.y - ear_mid.y) / S. Goes down when slouching or pushing the head forward.
    pub neck_ratio: f32,
    /// (nose.y - ear_mid.y) / S. Goes up when looking down.
    pub head_pitch: f32,
    /// |eye_l - eye_r| / S. Goes up when leaning toward the screen.
    pub face_scale: f32,
    /// |eye_l - eye_r| / frame width. Distance to the screen.
    pub face_size_abs: f32,
    /// Angle of the shoulder line from horizontal, degrees.
    pub shoulder_tilt_deg: f32,
    /// Angle of the eye line from horizontal, degrees.
    pub head_roll_deg: f32,
    /// (nose.x - shoulder_mid.x) / S. Sign flips with mirroring; compare against the baseline.
    pub lateral_offset: f32,
    /// (nose.y - ear_mid.y) / ear distance. Head pitch for face-only mode.
    pub head_pitch_ears: f32,
    /// Mean ear z minus mean shoulder z in world metres (experimental, for evaluation only).
    pub world_forward_head: f32,
    /// Shoulder width S in frame pixels, used to detect a moved camera or chair.
    pub shoulder_width_px: f32,
    pub mode: FrameMode,
}

impl Features {
    pub fn to_array(&self) -> [f32; NUM_FEATURES] {
        [
            self.neck_ratio,
            self.head_pitch,
            self.face_scale,
            self.face_size_abs,
            self.shoulder_tilt_deg,
            self.head_roll_deg,
            self.lateral_offset,
            self.head_pitch_ears,
            self.world_forward_head,
        ]
    }

    pub fn from_array(a: &[f32; NUM_FEATURES], shoulder_width_px: f32, mode: FrameMode) -> Self {
        Self {
            neck_ratio: a[idx::NECK_RATIO],
            head_pitch: a[idx::HEAD_PITCH],
            face_scale: a[idx::FACE_SCALE],
            face_size_abs: a[idx::FACE_SIZE_ABS],
            shoulder_tilt_deg: a[idx::SHOULDER_TILT_DEG],
            head_roll_deg: a[idx::HEAD_ROLL_DEG],
            lateral_offset: a[idx::LATERAL_OFFSET],
            head_pitch_ears: a[idx::HEAD_PITCH_EARS],
            world_forward_head: a[idx::WORLD_FORWARD_HEAD],
            shoulder_width_px,
            mode,
        }
    }
}

/// Classify which landmarks are usable in this frame.
pub fn frame_mode(pose: &Pose) -> FrameMode {
    let v = |i| pose.visible(i, MIN_VISIBILITY);
    let face = v(lm::NOSE) && v(lm::LEFT_EYE) && v(lm::RIGHT_EYE);
    let ear = v(lm::LEFT_EAR) || v(lm::RIGHT_EAR);
    let shoulders = v(lm::LEFT_SHOULDER) && v(lm::RIGHT_SHOULDER);
    match (face && ear, shoulders) {
        (true, true) => FrameMode::Full,
        (true, false) => FrameMode::FaceOnly,
        _ => FrameMode::Uncertain,
    }
}

/// Angle of the vector a→b from horizontal in degrees, folded into (-90, 90].
fn line_angle_deg(dx: f32, dy: f32) -> f32 {
    let (dx, dy) = if dx < 0.0 { (-dx, -dy) } else { (dx, dy) };
    dy.atan2(dx).to_degrees()
}

/// Compute all features. Values that need invisible landmarks are still computed (the model
/// always predicts every landmark); [`Features::mode`] says which ones can be trusted.
pub fn compute(pose: &Pose, frame_width: f32) -> Features {
    let p = |i| pose.point(i);
    let (sl, sr) = (p(lm::LEFT_SHOULDER), p(lm::RIGHT_SHOULDER));
    let (el, er) = (p(lm::LEFT_EYE), p(lm::RIGHT_EYE));
    let (al, ar) = (p(lm::LEFT_EAR), p(lm::RIGHT_EAR));
    let nose = p(lm::NOSE);

    let s = sl.dist(sr).max(1e-3);
    let shoulder_mid = sl.mid(sr);
    let ear_mid = al.mid(ar);
    let eye_dist = el.dist(er);
    let ear_dist = al.dist(ar).max(1e-3);

    let w = &pose.world;
    let ear_z = (w[lm::LEFT_EAR][2] + w[lm::RIGHT_EAR][2]) * 0.5;
    let shoulder_z = (w[lm::LEFT_SHOULDER][2] + w[lm::RIGHT_SHOULDER][2]) * 0.5;

    Features {
        neck_ratio: (shoulder_mid.y - ear_mid.y) / s,
        head_pitch: (nose.y - ear_mid.y) / s,
        face_scale: eye_dist / s,
        face_size_abs: eye_dist / frame_width.max(1.0),
        shoulder_tilt_deg: line_angle_deg(sl.x - sr.x, sl.y - sr.y),
        head_roll_deg: line_angle_deg(el.x - er.x, el.y - er.y),
        lateral_offset: (nose.x - shoulder_mid.x) / s,
        head_pitch_ears: (nose.y - ear_mid.y) / ear_dist,
        world_forward_head: ear_z - shoulder_z,
        shoulder_width_px: s,
        mode: frame_mode(pose),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Landmark;

    /// Synthetic upright pose: shoulders 200 px apart, ears 100 px above the shoulder line.
    pub(crate) fn synthetic_pose() -> Pose {
        let mut pose = Pose::default();
        let mut set = |i: usize, x: f32, y: f32| {
            pose.landmarks[i] = Landmark {
                x,
                y,
                z: 0.0,
                visibility: 1.0,
                presence: 1.0,
            }
        };
        set(lm::NOSE, 320.0, 120.0);
        set(lm::LEFT_EYE, 340.0, 100.0);
        set(lm::RIGHT_EYE, 300.0, 100.0);
        set(lm::LEFT_EAR, 360.0, 110.0);
        set(lm::RIGHT_EAR, 280.0, 110.0);
        set(lm::LEFT_SHOULDER, 420.0, 210.0);
        set(lm::RIGHT_SHOULDER, 220.0, 210.0);
        pose
    }

    #[test]
    fn upright_synthetic_features() {
        let f = compute(&synthetic_pose(), 640.0);
        assert_eq!(f.mode, FrameMode::Full);
        assert!((f.neck_ratio - 0.5).abs() < 1e-6);
        assert!((f.head_pitch - 0.05).abs() < 1e-6);
        assert!((f.face_scale - 0.2).abs() < 1e-6);
        assert!((f.face_size_abs - 40.0 / 640.0).abs() < 1e-6);
        assert!(f.shoulder_tilt_deg.abs() < 1e-4);
        assert!(f.head_roll_deg.abs() < 1e-4);
        assert!(f.lateral_offset.abs() < 1e-6);
        assert!((f.head_pitch_ears - 10.0 / 80.0).abs() < 1e-6);
        assert!((f.shoulder_width_px - 200.0).abs() < 1e-4);
    }

    #[test]
    fn mirrored_frame_gives_same_angles() {
        let mut pose = synthetic_pose();
        pose.landmarks[lm::LEFT_SHOULDER].y = 230.0; // raise the right shoulder by 20 px
        let a = compute(&pose, 640.0);
        for l in pose.landmarks.iter_mut() {
            l.x = 640.0 - l.x;
        }
        let b = compute(&pose, 640.0);
        assert!((a.shoulder_tilt_deg.abs() - b.shoulder_tilt_deg.abs()).abs() < 1e-4);
        assert!(a.shoulder_tilt_deg.abs() > 5.0);
        assert!((a.neck_ratio - b.neck_ratio).abs() < 1e-6);
    }

    #[test]
    fn slouch_lowers_neck_ratio() {
        let base = compute(&synthetic_pose(), 640.0);
        let mut pose = synthetic_pose();
        for i in [
            lm::NOSE,
            lm::LEFT_EYE,
            lm::RIGHT_EYE,
            lm::LEFT_EAR,
            lm::RIGHT_EAR,
        ] {
            pose.landmarks[i].y += 40.0;
        }
        let f = compute(&pose, 640.0);
        assert!(f.neck_ratio < base.neck_ratio * 0.85);
    }

    #[test]
    fn hidden_shoulders_switch_to_face_only() {
        let mut pose = synthetic_pose();
        pose.landmarks[lm::LEFT_SHOULDER].visibility = 0.1;
        assert_eq!(frame_mode(&pose), FrameMode::FaceOnly);
        pose.landmarks[lm::NOSE].visibility = 0.1;
        assert_eq!(frame_mode(&pose), FrameMode::Uncertain);
    }
}
