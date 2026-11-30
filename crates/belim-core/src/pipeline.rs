//! Detector ▸ ROI ▸ landmarks ▸ tracking ▸ smoothing.

use crate::detector::{Detection, Detector};
use crate::inference::Result;
use crate::landmarks::{Landmarker, MIN_POSE_PRESENCE};
use crate::roi::Roi;
use crate::smoothing::{LandmarkFilter, OneEuroParams};
use crate::types::{Point, Pose, RgbFrame, lm};
use std::path::Path;
use std::time::Instant;

pub const DETECTOR_FILE: &str = "pose_detection.onnx";
pub const LANDMARK_FILE: &str = "pose_landmark_full.onnx";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PipelineConfig {
    /// Reuse the previous frame's ROI and skip the detector while the pose is present.
    pub tracking: bool,
    /// Re-run the detector when the tracked ROI side changes by more than this in one step.
    pub max_side_change: f32,
    /// Landmark smoothing; `None` disables it.
    pub smoothing: Option<OneEuroParams>,
}

impl Default for PipelineConfig {
    fn default() -> Self {
        Self {
            tracking: true,
            max_side_change: 0.4,
            smoothing: Some(OneEuroParams::default()),
        }
    }
}

/// Milliseconds spent in each stage of the last processed frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Timings {
    /// `None` when the detector was skipped because of tracking.
    pub detector_ms: Option<f32>,
    pub landmarks_ms: f32,
}

pub struct Pipeline {
    cfg: PipelineConfig,
    detector: Detector,
    landmarker: Landmarker,
    roi: Option<Roi>,
    last_detection: Option<Detection>,
    pose: Pose,
    filter: LandmarkFilter,
    timings: Timings,
}

/// ROI from a frame-normalised detection (keypoint 0 = centre, 1 = scale point).
pub fn roi_from_detection(d: &Detection, w: f32, h: f32) -> Roi {
    let px = |p: Point| Point::new(p.x * w, p.y * h);
    Roi::from_alignment(px(d.keypoints[0]), px(d.keypoints[1]))
}

/// ROI for the next frame from the auxiliary landmarks 33 (centre) and 34 (scale point).
pub fn roi_from_pose(pose: &Pose) -> Roi {
    Roi::from_alignment(pose.point(lm::AUX_CENTER), pose.point(lm::AUX_SCALE))
}

impl Pipeline {
    /// Load both models from `models_dir`.
    pub fn load(models_dir: &Path, cfg: PipelineConfig) -> Result<Pipeline> {
        Ok(Pipeline {
            cfg,
            detector: Detector::load(&models_dir.join(DETECTOR_FILE))?,
            landmarker: Landmarker::load(&models_dir.join(LANDMARK_FILE))?,
            roi: None,
            last_detection: None,
            pose: Pose::default(),
            filter: LandmarkFilter::new(cfg.smoothing.unwrap_or_default()),
            timings: Timings::default(),
        })
    }

    pub fn set_config(&mut self, cfg: PipelineConfig) {
        self.cfg = cfg;
        self.filter = LandmarkFilter::new(cfg.smoothing.unwrap_or_default());
    }

    /// Forget the tracked ROI, so the next frame runs the detector.
    pub fn reset_tracking(&mut self) {
        self.roi = None;
        self.filter.reset();
    }

    /// The ROI the next frame will use, if tracking.
    pub fn roi(&self) -> Option<Roi> {
        self.roi
    }

    /// The detection from the last frame that ran the detector.
    pub fn last_detection(&self) -> Option<Detection> {
        self.last_detection
    }

    pub fn timings(&self) -> Timings {
        self.timings
    }

    /// Process one frame captured at `t` seconds. Returns the pose, or `None` if nobody is there.
    pub fn process(&mut self, frame: &RgbFrame, t: f64) -> Result<Option<&Pose>> {
        let (w, h) = (frame.width as f32, frame.height as f32);
        self.timings = Timings::default();

        let roi = match self.roi {
            Some(r) if self.cfg.tracking => r,
            _ => {
                let start = Instant::now();
                let det = self.detector.detect(frame)?;
                self.timings.detector_ms = Some(start.elapsed().as_secs_f32() * 1e3);
                self.last_detection = det;
                match det {
                    Some(d) => roi_from_detection(&d, w, h),
                    None => {
                        self.reset_tracking();
                        return Ok(None);
                    }
                }
            }
        };

        let start = Instant::now();
        let score = self.landmarker.run(frame, &roi, &mut self.pose)?;
        self.timings.landmarks_ms = start.elapsed().as_secs_f32() * 1e3;
        if score < MIN_POSE_PRESENCE {
            self.reset_tracking();
            return Ok(None);
        }

        // Next frame's ROI from the auxiliary landmarks, unless it jumped or left the frame.
        let next = roi_from_pose(&self.pose);
        let change = (next.side / roi.side - 1.0).abs();
        self.roi =
            (self.cfg.tracking && next.centre_inside(w, h) && change <= self.cfg.max_side_change)
                .then_some(next);

        if self.cfg.smoothing.is_some() {
            self.filter.apply(t, roi.side, &mut self.pose);
        }
        Ok(Some(&self.pose))
    }
}
