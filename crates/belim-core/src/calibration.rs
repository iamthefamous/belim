//! Calibration: the user's own "good posture" baseline, and drift detection.

use crate::features::{Features, FrameMode, NUM_FEATURES};
use serde::{Deserialize, Serialize};

/// Frames needed for a valid calibration (10 s at 5 fps gives about 50).
pub const MIN_CALIBRATION_FRAMES: usize = 30;
/// 1.4826 x MAD estimates the standard deviation for normally distributed data.
const MAD_TO_SIGMA: f32 = 1.4826;
/// Smallest spread per feature (same order as [`crate::features::FEATURE_NAMES`]), so a very still calibration
/// does not make every later frame look abnormal.
const SPREAD_FLOOR: [f32; NUM_FEATURES] = [0.01, 0.01, 0.005, 0.001, 0.5, 0.5, 0.01, 0.02, 0.01];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Baseline {
    /// Median of each feature over the calibration frames.
    pub median: Features,
    /// Robust spread (1.4826 x MAD, floored) per feature, in
    /// [`crate::features::FEATURE_NAMES`] order.
    pub spread: [f32; NUM_FEATURES],
    /// Number of valid frames used.
    pub frames: usize,
}

impl Baseline {
    /// Baseline from one frame (tests and manual setups).
    pub fn from_single(f: &Features) -> Self {
        Self {
            median: *f,
            spread: SPREAD_FLOOR,
            frames: 1,
        }
    }
}

#[derive(Debug, thiserror::Error, PartialEq)]
pub enum CalibrationError {
    #[error(
        "only {got} usable frames (need {MIN_CALIBRATION_FRAMES}). Sit facing the camera with your \
         face and both shoulders in view, then try again"
    )]
    TooFewFrames { got: usize },
}

/// Collects frames during calibration. Only frames where every landmark is visible are kept.
#[derive(Debug, Default)]
pub struct Calibrator {
    samples: Vec<[f32; NUM_FEATURES]>,
    shoulder_widths: Vec<f32>,
}

impl Calibrator {
    pub fn new() -> Self {
        Self {
            samples: Vec::with_capacity(64),
            shoulder_widths: Vec::with_capacity(64),
        }
    }

    /// Add a frame; returns whether it was usable.
    pub fn push(&mut self, f: &Features) -> bool {
        if f.mode != FrameMode::Full {
            return false;
        }
        let a = f.to_array();
        if a.iter().any(|v| !v.is_finite()) {
            return false;
        }
        self.samples.push(a);
        self.shoulder_widths.push(f.shoulder_width_px);
        true
    }

    pub fn len(&self) -> usize {
        self.samples.len()
    }

    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    pub fn finish(&self) -> Result<Baseline, CalibrationError> {
        let n = self.samples.len();
        if n < MIN_CALIBRATION_FRAMES {
            return Err(CalibrationError::TooFewFrames { got: n });
        }
        let mut median = [0.0; NUM_FEATURES];
        let mut spread = [0.0; NUM_FEATURES];
        let mut col = Vec::with_capacity(n);
        for j in 0..NUM_FEATURES {
            col.clear();
            col.extend(self.samples.iter().map(|s| s[j]));
            let m = median_of(&mut col);
            for v in col.iter_mut() {
                *v = (*v - m).abs();
            }
            median[j] = m;
            spread[j] = (MAD_TO_SIGMA * median_of(&mut col)).max(SPREAD_FLOOR[j]);
        }
        let mut widths = self.shoulder_widths.clone();
        let s = median_of(&mut widths);
        Ok(Baseline {
            median: Features::from_array(&median, s, FrameMode::Full),
            spread,
            frames: n,
        })
    }
}

/// Median of a non-empty slice (reorders it).
pub fn median_of(v: &mut [f32]) -> f32 {
    assert!(!v.is_empty(), "median of empty slice");
    v.sort_unstable_by(f32::total_cmp);
    let n = v.len();
    if !n.is_multiple_of(2) {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) * 0.5
    }
}

/// Suggests recalibration when the shoulder width or face size drifts more than 25% from the
/// baseline for 2 minutes (camera or chair moved).
#[derive(Debug)]
pub struct DriftMonitor {
    drift_since: Option<f64>,
    recent_s: Vec<f32>,
    recent_face: Vec<f32>,
    scratch: Vec<f32>,
    next: usize,
}

const DRIFT_FRACTION: f32 = 0.25;
const DRIFT_HOLD_S: f64 = 120.0;
const DRIFT_WINDOW: usize = 25;

impl Default for DriftMonitor {
    fn default() -> Self {
        Self {
            drift_since: None,
            recent_s: Vec::with_capacity(DRIFT_WINDOW),
            recent_face: Vec::with_capacity(DRIFT_WINDOW),
            scratch: Vec::with_capacity(DRIFT_WINDOW),
            next: 0,
        }
    }
}

impl DriftMonitor {
    /// Feed a frame; returns true once the drift has lasted long enough.
    pub fn update(&mut self, now: f64, f: &Features, base: &Baseline) -> bool {
        if f.mode != FrameMode::Full {
            return false;
        }
        if self.recent_s.len() < DRIFT_WINDOW {
            self.recent_s.push(f.shoulder_width_px);
            self.recent_face.push(f.face_size_abs);
        } else {
            self.recent_s[self.next] = f.shoulder_width_px;
            self.recent_face[self.next] = f.face_size_abs;
            self.next = (self.next + 1) % DRIFT_WINDOW;
        }
        let rel = |cur: f32, b: f32| (cur / b.max(1e-6) - 1.0).abs();
        self.scratch.clear();
        self.scratch.extend_from_slice(&self.recent_s);
        let s = median_of(&mut self.scratch);
        self.scratch.clear();
        self.scratch.extend_from_slice(&self.recent_face);
        let face = median_of(&mut self.scratch);
        let drifted = rel(s, base.median.shoulder_width_px) > DRIFT_FRACTION
            || rel(face, base.median.face_size_abs) > DRIFT_FRACTION;
        if !drifted {
            self.drift_since = None;
            return false;
        }
        let since = *self.drift_since.get_or_insert(now);
        now - since >= DRIFT_HOLD_S
    }

    pub fn reset(&mut self) {
        *self = Self::default();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(neck: f32) -> Features {
        Features {
            neck_ratio: neck,
            face_size_abs: 0.06,
            shoulder_width_px: 200.0,
            mode: FrameMode::Full,
            ..Default::default()
        }
    }

    #[test]
    fn median_and_mad_resist_outliers() {
        let mut c = Calibrator::new();
        for i in 0..40 {
            c.push(&frame(0.5 + (i % 3) as f32 * 0.01));
        }
        for _ in 0..5 {
            c.push(&frame(5.0)); // gross outliers
        }
        let b = c.finish().unwrap();
        assert!((b.median.neck_ratio - 0.51).abs() < 1e-6);
        assert!(b.spread[0] < 0.05);
        assert_eq!(b.frames, 45);
    }

    #[test]
    fn too_few_frames_fails() {
        let mut c = Calibrator::new();
        for _ in 0..10 {
            c.push(&frame(0.5));
        }
        let mut hidden = frame(0.5);
        hidden.mode = FrameMode::FaceOnly;
        for _ in 0..30 {
            assert!(!c.push(&hidden));
        }
        assert_eq!(
            c.finish().unwrap_err(),
            CalibrationError::TooFewFrames { got: 10 }
        );
    }

    #[test]
    fn spread_has_floor() {
        let mut c = Calibrator::new();
        for _ in 0..30 {
            c.push(&frame(0.5));
        }
        let b = c.finish().unwrap();
        assert_eq!(b.spread, SPREAD_FLOOR);
    }

    #[test]
    fn drift_needs_two_minutes() {
        let b = Baseline::from_single(&frame(0.5));
        let mut d = DriftMonitor::default();
        let mut moved = frame(0.5);
        moved.shoulder_width_px = 300.0;
        let mut t = 0.0;
        let mut fired_at = None;
        while t < 200.0 {
            if d.update(t, &moved, &b) && fired_at.is_none() {
                fired_at = Some(t);
            }
            t += 1.0;
        }
        let at = fired_at.expect("drift should fire");
        assert!((120.0..=135.0).contains(&at), "fired at {at}");
    }
}
