//! BlazePose person detector: letterboxed input, SSD decode, weighted NMS, letterbox removal.
//!
//! Constants from MediaPipe v0.10.21 `pose_detection_cpu.pbtxt`: 2254 boxes x 12 coords,
//! XYWH order (`reverse_output_order: true`), scale 224, 4 keypoints, sigmoid scores clipped to
//! ±100, min score 0.5, weighted NMS with IoU 0.3.

use crate::anchors::{POSE_INPUT_SIZE, POSE_NUM_ANCHORS, pose_anchors};
use crate::imgproc::{Border, RotatedRect, warp_into};
use crate::inference::{OnnxModel, Result};
use crate::types::{Point, RgbFrame};
use std::path::Path;

const NUM_COORDS: usize = 12;
const NUM_KEYPOINTS: usize = 4;
const SCORE_CLIP: f32 = 100.0;
pub const MIN_SCORE: f32 = 0.5;
pub const NMS_IOU: f32 = 0.3;

/// A person detection in normalised coordinates (of the letterboxed input until
/// [`remove_letterbox`], of the frame after).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Detection {
    pub score: f32,
    /// xmin, ymin, xmax, ymax.
    pub bbox: [f32; 4],
    /// 0: mid-hip centre, 1: full-body circle point, 2: mid-shoulder centre, 3: upper-body point.
    pub keypoints: [Point; NUM_KEYPOINTS],
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Decode raw model outputs into candidate detections above `min_score`.
pub fn decode(
    regressors: &[f32],
    logits: &[f32],
    anchors: &[Point],
    min_score: f32,
    out: &mut Vec<Detection>,
) {
    out.clear();
    let s = POSE_INPUT_SIZE as f32;
    for (i, a) in anchors.iter().enumerate() {
        let score = sigmoid(logits[i].clamp(-SCORE_CLIP, SCORE_CLIP));
        if score < min_score {
            continue;
        }
        let r = &regressors[i * NUM_COORDS..(i + 1) * NUM_COORDS];
        let (cx, cy) = (r[0] / s + a.x, r[1] / s + a.y);
        let (w, h) = (r[2] / s, r[3] / s);
        let mut keypoints = [Point::default(); NUM_KEYPOINTS];
        for (k, kp) in keypoints.iter_mut().enumerate() {
            *kp = Point::new(r[4 + 2 * k] / s + a.x, r[5 + 2 * k] / s + a.y);
        }
        out.push(Detection {
            score,
            bbox: [cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0],
            keypoints,
        });
    }
}

pub fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

/// First output of MediaPipe's weighted NMS: the best detection, with box and keypoints
/// averaged (weighted by score) over every candidate overlapping it by more than `threshold`.
/// The best score is kept.
pub fn weighted_nms_top(dets: &[Detection], threshold: f32) -> Option<Detection> {
    let best = dets.iter().max_by(|a, b| a.score.total_cmp(&b.score))?;
    let mut total = 0.0;
    let mut bbox = [0.0f32; 4];
    let mut kps = [Point::default(); NUM_KEYPOINTS];
    for d in dets.iter().filter(|d| iou(&d.bbox, &best.bbox) > threshold) {
        total += d.score;
        for (acc, v) in bbox.iter_mut().zip(d.bbox) {
            *acc += v * d.score;
        }
        for (acc, k) in kps.iter_mut().zip(d.keypoints) {
            acc.x += k.x * d.score;
            acc.y += k.y * d.score;
        }
    }
    if total <= 0.0 {
        return Some(*best);
    }
    bbox.iter_mut().for_each(|v| *v /= total);
    kps.iter_mut().for_each(|k| {
        k.x /= total;
        k.y /= total;
    });
    Some(Detection {
        score: best.score,
        bbox,
        keypoints: kps,
    })
}

/// Letterbox padding (left, top, right, bottom) as fractions of the square input, for a frame
/// of `w` x `h` (MediaPipe `PadRoi`).
pub fn letterbox_padding(w: f32, h: f32) -> [f32; 4] {
    if h < w {
        let p = (1.0 - h / w) / 2.0;
        [0.0, p, 0.0, p]
    } else {
        let p = (1.0 - w / h) / 2.0;
        [p, 0.0, p, 0.0]
    }
}

/// Map a detection from letterboxed input coordinates to normalised frame coordinates.
pub fn remove_letterbox(d: &Detection, pad: [f32; 4]) -> Detection {
    let sx = 1.0 - pad[0] - pad[2];
    let sy = 1.0 - pad[1] - pad[3];
    let fx = |x: f32| (x - pad[0]) / sx;
    let fy = |y: f32| (y - pad[1]) / sy;
    let mut out = *d;
    out.bbox = [fx(d.bbox[0]), fy(d.bbox[1]), fx(d.bbox[2]), fy(d.bbox[3])];
    for k in out.keypoints.iter_mut() {
        *k = Point::new(fx(k.x), fy(k.y));
    }
    out
}

pub struct Detector {
    model: OnnxModel,
    anchors: Vec<Point>,
    candidates: Vec<Detection>,
}

impl Detector {
    pub fn load(path: &Path) -> Result<Detector> {
        Ok(Detector {
            model: OnnxModel::load(path, &[1, POSE_INPUT_SIZE, POSE_INPUT_SIZE, 3])?,
            anchors: pose_anchors(),
            candidates: Vec::with_capacity(POSE_NUM_ANCHORS),
        })
    }

    /// Detect the most confident person. Coordinates are normalised to the frame.
    pub fn detect(&mut self, frame: &RgbFrame) -> Result<Option<Detection>> {
        let (w, h) = (frame.width as f32, frame.height as f32);
        let side = w.max(h);
        let rect = RotatedRect {
            cx: w / 2.0,
            cy: h / 2.0,
            width: side,
            height: side,
            rotation: 0.0,
        };
        let n = POSE_INPUT_SIZE;
        warp_into(
            frame,
            rect,
            n,
            n,
            Border::Zero,
            2.0 / 255.0,
            -1.0,
            self.model.input_mut(),
        );
        self.model.run()?;
        let regressors = self.model.output(0, POSE_NUM_ANCHORS * NUM_COORDS)?;
        let logits = self.model.output(1, POSE_NUM_ANCHORS)?;
        decode(
            regressors,
            logits,
            &self.anchors,
            MIN_SCORE,
            &mut self.candidates,
        );
        Ok(weighted_nms_top(&self.candidates, NMS_IOU)
            .map(|d| remove_letterbox(&d, letterbox_padding(w, h))))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(score: f32, bbox: [f32; 4], k: f32) -> Detection {
        Detection {
            score,
            bbox,
            keypoints: [Point::new(k, k); NUM_KEYPOINTS],
        }
    }

    #[test]
    fn iou_cases() {
        let a = [0.0, 0.0, 1.0, 1.0];
        assert_eq!(iou(&a, &a), 1.0);
        assert_eq!(iou(&a, &[2.0, 2.0, 3.0, 3.0]), 0.0);
        assert!((iou(&a, &[0.5, 0.0, 1.5, 1.0]) - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn weighted_nms_averages_overlaps_only() {
        let dets = [
            det(0.9, [0.0, 0.0, 1.0, 1.0], 0.5),
            det(0.6, [0.1, 0.0, 1.1, 1.0], 0.8), // overlaps the best
            det(0.95, [5.0, 5.0, 6.0, 6.0], 9.0), // separate, but the best overall
        ];
        let top = weighted_nms_top(&dets, 0.3).unwrap();
        assert_eq!(top.score, 0.95);
        assert_eq!(top.bbox, [5.0, 5.0, 6.0, 6.0]);
        let top = weighted_nms_top(&dets[..2], 0.3).unwrap();
        assert_eq!(top.score, 0.9);
        let w = 0.9 / 1.5;
        assert!((top.bbox[0] - (0.0 * w + 0.1 * (1.0 - w))).abs() < 1e-6);
        assert!((top.keypoints[0].x - (0.5 * w + 0.8 * (1.0 - w))).abs() < 1e-6);
        assert!(weighted_nms_top(&[], 0.3).is_none());
    }

    #[test]
    fn decode_applies_anchor_offset_and_threshold() {
        let anchors = [Point::new(0.5, 0.5), Point::new(0.25, 0.75)];
        let mut regs = vec![0.0; 2 * NUM_COORDS];
        regs[0] = 22.4; // +0.1 in x
        regs[2] = 112.0; // width 0.5
        regs[3] = 56.0; // height 0.25
        regs[4] = -22.4; // keypoint 0 x: -0.1
        let logits = [2.0, -3.0];
        let mut out = Vec::new();
        decode(&regs, &logits, &anchors, 0.5, &mut out);
        assert_eq!(out.len(), 1);
        let d = out[0];
        assert!((d.score - sigmoid(2.0)).abs() < 1e-6);
        assert!((d.bbox[0] - 0.35).abs() < 1e-6 && (d.bbox[2] - 0.85).abs() < 1e-6);
        assert!((d.bbox[1] - 0.375).abs() < 1e-6);
        assert!((d.keypoints[0].x - 0.4).abs() < 1e-6);
    }

    #[test]
    fn letterbox_round_trip_640x480() {
        let pad = letterbox_padding(640.0, 480.0);
        assert_eq!(pad, [0.0, 0.125, 0.0, 0.125]);
        // The letterboxed point (0.5, 0.125) is the frame's top centre.
        let d = remove_letterbox(&det(1.0, [0.5, 0.125, 0.5, 0.875], 0.125), pad);
        assert!((d.bbox[1]).abs() < 1e-6 && (d.bbox[3] - 1.0).abs() < 1e-6);
        assert!((d.keypoints[0].x - 0.125).abs() < 1e-6 && d.keypoints[0].y.abs() < 1e-6);
    }
}
