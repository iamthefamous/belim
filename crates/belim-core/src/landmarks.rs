//! BlazePose landmark model: rotated ROI crop, decode, projection back to the frame.
//!
//! MediaPipe v0.10.21 `pose_landmark_by_roi_cpu.pbtxt`: 256x256 crop, range [0, 1], default
//! (replicate) border; 39 landmarks x (x, y, z, visibility logit, presence logit) in crop
//! pixels; pose-present score already in 0..1, threshold 0.5.
//! MediaPipe also refines x/y with the heatmap output; the kit's pruned model drops the heatmap,
//! so that step is skipped here.

use crate::imgproc::{Border, RotatedRect, warp_into};
use crate::inference::{OnnxModel, Result};
use crate::roi::Roi;
use crate::types::{Landmark, NUM_MODEL_LANDMARKS, Pose, RgbFrame};
use std::path::Path;

pub const LANDMARK_INPUT_SIZE: usize = 256;
pub const MIN_POSE_PRESENCE: f32 = 0.5;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Decode raw outputs into `pose`, projecting image landmarks through `roi` into frame pixels
/// and rotating world landmarks by the ROI rotation (MediaPipe `LandmarkProjectionCalculator`,
/// `WorldLandmarkProjectionCalculator`).
pub fn decode(raw: &[f32], world: &[f32], score: f32, roi: &Roi, pose: &mut Pose) {
    let n = LANDMARK_INPUT_SIZE as f32;
    let (sin, cos) = roi.rotation.sin_cos();
    for j in 0..NUM_MODEL_LANDMARKS {
        let r = &raw[j * 5..j * 5 + 5];
        let p = roi.to_frame(r[0] / n - 0.5, r[1] / n - 0.5);
        pose.landmarks[j] = Landmark {
            x: p.x,
            y: p.y,
            z: r[2] / n * roi.side,
            visibility: sigmoid(r[3]),
            presence: sigmoid(r[4]),
        };
        let w = &world[j * 3..j * 3 + 3];
        pose.world[j] = [cos * w[0] - sin * w[1], sin * w[0] + cos * w[1], w[2]];
    }
    pose.score = score;
}

pub struct Landmarker {
    model: OnnxModel,
}

impl Landmarker {
    pub fn load(path: &Path) -> Result<Landmarker> {
        let n = LANDMARK_INPUT_SIZE;
        Ok(Landmarker {
            model: OnnxModel::load(path, &[1, n, n, 3])?,
        })
    }

    /// Run the landmark model on `roi`, writing the result into `pose`. Returns the
    /// pose-present score (the pose is valid when it is at least [`MIN_POSE_PRESENCE`]).
    pub fn run(&mut self, frame: &RgbFrame, roi: &Roi, pose: &mut Pose) -> Result<f32> {
        let n = LANDMARK_INPUT_SIZE;
        let rect = RotatedRect {
            cx: roi.cx,
            cy: roi.cy,
            width: roi.side,
            height: roi.side,
            rotation: roi.rotation,
        };
        warp_into(
            frame,
            rect,
            n,
            n,
            Border::Replicate,
            1.0 / 255.0,
            0.0,
            self.model.input_mut(),
        );
        self.model.run()?;
        let score = self.model.output(1, 1)?[0];
        let raw = self.model.output(0, NUM_MODEL_LANDMARKS * 5)?;
        let world = self.model.output(2, NUM_MODEL_LANDMARKS * 3)?;
        decode(raw, world, score, roi, pose);
        Ok(score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crop_centre_maps_to_roi_centre() {
        let roi = Roi {
            cx: 300.0,
            cy: 200.0,
            side: 320.0,
            rotation: 0.3,
        };
        let mut raw = vec![0.0; NUM_MODEL_LANDMARKS * 5];
        raw[0] = 128.0;
        raw[1] = 128.0;
        raw[3] = 10.0;
        let world = vec![0.0; NUM_MODEL_LANDMARKS * 3];
        let mut pose = Pose::default();
        decode(&raw, &world, 0.9, &roi, &mut pose);
        let l = pose.landmarks[0];
        assert!((l.x - 300.0).abs() < 1e-3 && (l.y - 200.0).abs() < 1e-3);
        assert!(l.visibility > 0.99);
        assert!((pose.landmarks[1].visibility - 0.5).abs() < 1e-6);
        assert_eq!(pose.score, 0.9);
    }
}
