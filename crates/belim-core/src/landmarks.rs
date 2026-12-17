//! BlazePose landmark model: rotated ROI crop, decode, heatmap refinement, projection back to
//! the frame.
//!
//! MediaPipe v0.10.21 `pose_landmark_by_roi_cpu.pbtxt`: 256x256 crop, range [0, 1], default
//! (replicate) border; 39 landmarks x (x, y, z, visibility logit, presence logit) in crop
//! pixels; pose-present score already in 0..1, threshold 0.5. Before projection, x and y are
//! refined with the model's 64x64 heatmap (`RefineLandmarksFromHeatmapCalculator`, kernel 7).

use crate::imgproc::{Border, RotatedRect, warp_into};
use crate::inference::{OnnxModel, Result};
use crate::roi::Roi;
use crate::types::{Landmark, NUM_MODEL_LANDMARKS, Pose, RgbFrame};
use std::path::Path;

pub const LANDMARK_INPUT_SIZE: usize = 256;
pub const MIN_POSE_PRESENCE: f32 = 0.5;
/// Side of the landmark model's heatmap, which has one layer per landmark (HWC layout).
pub const HEATMAP_SIZE: usize = 64;
/// `kernel_size` in MediaPipe's pose graph.
const HEATMAP_KERNEL: usize = 7;
/// `min_confidence_to_refine`, MediaPipe's default.
const MIN_HEATMAP_CONFIDENCE: f32 = 0.5;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// MediaPipe `RefineLandmarksFromHeatmap` for landmark `index` at crop position (`x`, `y`), both
/// 0 to 1: the confidence-weighted mean cell of the kernel window around the point, used when
/// the window's most confident cell reaches [`MIN_HEATMAP_CONFIDENCE`]. Cell `c` maps to
/// `c / 64`, as in MediaPipe.
pub fn refine_from_heatmap(heatmap: &[f32], index: usize, x: f32, y: f32) -> (f32, f32) {
    let n = HEATMAP_SIZE as i64;
    // `as` truncates toward zero, like MediaPipe's float-to-int conversion.
    let (col, row) = ((x * n as f32) as i64, (y * n as f32) as i64);
    let half = (HEATMAP_KERNEL as i64 - 1) / 2;
    // MediaPipe checks the column twice and never the bottom edge, so a point just below the
    // heatmap is still refined from its last rows. Further below, its window is empty and the
    // point is kept.
    if col < 0 || col >= n || row < 0 || row - half >= n {
        return (x, y);
    }
    let (mut sum, mut col_sum, mut row_sum, mut max) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for r in (row - half).max(0)..(row + half + 1).min(n) {
        for c in (col - half).max(0)..(col + half + 1).min(n) {
            let confidence = sigmoid(heatmap[(r * n + c) as usize * NUM_MODEL_LANDMARKS + index]);
            sum += confidence;
            max = max.max(confidence);
            col_sum += c as f32 * confidence;
            row_sum += r as f32 * confidence;
        }
    }
    if max >= MIN_HEATMAP_CONFIDENCE && sum > 0.0 {
        (col_sum / n as f32 / sum, row_sum / n as f32 / sum)
    } else {
        (x, y)
    }
}

/// Decode raw outputs into `pose`: refine image landmarks with `heatmap`, project them through
/// `roi` into frame pixels, and rotate world landmarks by the ROI rotation (MediaPipe
/// `LandmarkProjectionCalculator`, `WorldLandmarkProjectionCalculator`).
pub fn decode(raw: &[f32], heatmap: &[f32], world: &[f32], score: f32, roi: &Roi, pose: &mut Pose) {
    let n = LANDMARK_INPUT_SIZE as f32;
    let (sin, cos) = roi.rotation.sin_cos();
    for j in 0..NUM_MODEL_LANDMARKS {
        let r = &raw[j * 5..j * 5 + 5];
        let (x, y) = refine_from_heatmap(heatmap, j, r[0] / n, r[1] / n);
        let p = roi.to_frame(x - 0.5, y - 0.5);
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
        let heatmap = self
            .model
            .output(2, HEATMAP_SIZE * HEATMAP_SIZE * NUM_MODEL_LANDMARKS)?;
        let world = self.model.output(3, NUM_MODEL_LANDMARKS * 3)?;
        decode(raw, heatmap, world, score, roi, pose);
        Ok(score)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CELLS: usize = HEATMAP_SIZE * HEATMAP_SIZE;

    /// A heatmap with no confident cell, so nothing is refined.
    fn flat_heatmap() -> Vec<f32> {
        vec![-10.0; CELLS * NUM_MODEL_LANDMARKS]
    }

    fn set(heatmap: &mut [f32], index: usize, col: usize, row: usize, logit: f32) {
        heatmap[(row * HEATMAP_SIZE + col) * NUM_MODEL_LANDMARKS + index] = logit;
    }

    fn close(a: (f32, f32), b: (f32, f32)) -> bool {
        (a.0 - b.0).abs() < 1e-3 && (a.1 - b.1).abs() < 1e-3
    }

    #[test]
    fn refinement_moves_to_the_confident_cell() {
        let mut hm = flat_heatmap();
        set(&mut hm, 5, 40, 20, 10.0);
        assert!(close(
            refine_from_heatmap(&hm, 5, 0.6, 0.33),
            (40.0 / 64.0, 20.0 / 64.0)
        ));
        assert_eq!(refine_from_heatmap(&hm, 4, 0.6, 0.33), (0.6, 0.33));
        // The cell is outside the 7x7 window around this point.
        assert_eq!(refine_from_heatmap(&hm, 5, 0.6, 0.6), (0.6, 0.6));
    }

    #[test]
    fn refinement_averages_by_confidence() {
        let mut hm = flat_heatmap();
        set(&mut hm, 0, 30, 30, 10.0);
        set(&mut hm, 0, 32, 30, 10.0);
        assert!(close(
            refine_from_heatmap(&hm, 0, 0.48, 0.47),
            (31.0 / 64.0, 30.0 / 64.0)
        ));
        // Below the confidence threshold everywhere: unchanged.
        let mut hm = flat_heatmap();
        set(&mut hm, 0, 30, 30, -0.1);
        assert_eq!(refine_from_heatmap(&hm, 0, 0.48, 0.47), (0.48, 0.47));
    }

    #[test]
    fn refinement_edges_follow_mediapipe() {
        let mut hm = flat_heatmap();
        set(&mut hm, 2, 0, 63, 10.0);
        // The window is clipped at the left and bottom edges.
        assert!(close(
            refine_from_heatmap(&hm, 2, 0.01, 0.99),
            (0.0, 63.0 / 64.0)
        ));
        // Left of the heatmap: kept as it is.
        assert_eq!(refine_from_heatmap(&hm, 2, -0.1, 0.99), (-0.1, 0.99));
        // Just below it: still refined from the last rows, as MediaPipe does.
        assert!(close(
            refine_from_heatmap(&hm, 2, 0.01, 1.02),
            (0.0, 63.0 / 64.0)
        ));
        // Far below: the window is empty.
        assert_eq!(refine_from_heatmap(&hm, 2, 0.01, 1.2), (0.01, 1.2));
    }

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
        decode(&raw, &flat_heatmap(), &world, 0.9, &roi, &mut pose);
        let l = pose.landmarks[0];
        assert!((l.x - 300.0).abs() < 1e-3 && (l.y - 200.0).abs() < 1e-3);
        assert!(l.visibility > 0.99);
        assert!((pose.landmarks[1].visibility - 0.5).abs() < 1e-6);
        assert_eq!(pose.score, 0.9);
    }
}
