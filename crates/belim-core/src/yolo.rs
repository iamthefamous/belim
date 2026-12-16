//! Posture YOLO trained in `ml/yolo`: a YOLO11n detector whose classes are postures. Optional:
//! it is AGPL-3.0, so it is not shipped, and Belim uses it only when [`YOLO_FILE`] is in the
//! models folder (see `models/NOTICE.md`).
//!
//! Ultralytics ONNX export at `imgsz=[480, 640]`: input `images` [1, 3, 480, 640] NCHW RGB in
//! [0, 1], letterboxed with grey 114; output `output0` [1, 8, 6300], for each candidate box cx,
//! cy, w, h in input pixels and then one sigmoid score per class.

use crate::classifier::{Label, Opinion};
use crate::inference::{OnnxModel, Result};
use crate::types::RgbFrame;
use std::path::Path;

pub const YOLO_FILE: &str = "posture_yolo.onnx";
/// A 4:3 webcam frame fills the input without padding, as in Ultralytics' own `predict`, which
/// the test-set results in `ml/yolo` come from.
pub const YOLO_INPUT_WIDTH: usize = 640;
pub const YOLO_INPUT_HEIGHT: usize = 480;
/// One candidate box per cell of the stride 8, 16 and 32 grids.
const CANDIDATES: usize = {
    let (w, h) = (YOLO_INPUT_WIDTH, YOLO_INPUT_HEIGHT);
    (w / 8) * (h / 8) + (w / 16) * (h / 16) + (w / 32) * (h / 32)
};
/// Class order of the trained model (`names` in its `data.yaml`).
const CLASSES: [Label; 4] = [
    Label::ForwardHead,
    Label::Good,
    Label::HeadDown,
    Label::SideLean,
];
/// Ultralytics' default confidence threshold: with every class below it, YOLO sees nobody.
pub const MIN_SCORE: f32 = 0.25;
const PAD: f32 = 114.0 / 255.0;

pub struct PostureYolo {
    model: OnnxModel,
}

impl PostureYolo {
    pub fn load(path: &Path) -> Result<PostureYolo> {
        let shape = [1, 3, YOLO_INPUT_HEIGHT, YOLO_INPUT_WIDTH];
        Ok(PostureYolo {
            model: OnnxModel::load(path, &shape)?,
        })
    }

    /// YOLO's opinion of `frame`, or `None` if it sees nobody.
    pub fn judge(&mut self, frame: &RgbFrame) -> Result<Option<Opinion>> {
        letterbox(frame, self.model.input_mut());
        self.model.run()?;
        let out = self.model.output(0, (4 + CLASSES.len()) * CANDIDATES)?;
        Ok(opinion(class_maxima(out)))
    }
}

/// Highest score of each class over all candidate boxes. For the best class this is the top
/// box, the one Ultralytics would report first.
fn class_maxima(out: &[f32]) -> [f32; 4] {
    std::array::from_fn(|c| {
        out[(4 + c) * CANDIDATES..(5 + c) * CANDIDATES]
            .iter()
            .fold(0.0, |m: f32, &s| m.max(s))
    })
}

/// The class scores are independent sigmoids, so `good` is the good class's share of their sum.
/// The bad posture named is the bad class with the highest score.
fn opinion(maxima: [f32; 4]) -> Option<Opinion> {
    if maxima.iter().all(|&s| s < MIN_SCORE) {
        return None;
    }
    let scored = || CLASSES.into_iter().zip(maxima);
    let total: f32 = maxima.iter().sum();
    let good = scored()
        .find(|&(l, _)| l == Label::Good)
        .map_or(0.0, |(_, s)| s);
    let worst = scored()
        .filter(|&(l, _)| l.is_bad())
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map_or(Label::ForwardHead, |(l, _)| l);
    Some(Opinion {
        good: good / total,
        worst,
    })
}

/// Ultralytics `LetterBox`: scale to fit keeping the aspect ratio, centre, pad with grey, and
/// resample bilinearly with half-pixel centres as OpenCV's `INTER_LINEAR` does. Writes planar
/// RGB in [0, 1].
fn letterbox(frame: &RgbFrame, out: &mut [f32]) {
    let (iw, ih) = (YOLO_INPUT_WIDTH, YOLO_INPUT_HEIGHT);
    let plane = iw * ih;
    assert_eq!(out.len(), 3 * plane, "input tensor size");
    out.fill(PAD);
    let (w, h) = (frame.width, frame.height);
    if w == 0 || h == 0 {
        return;
    }
    let r = (iw as f32 / w as f32).min(ih as f32 / h as f32);
    let (nw, nh) = (
        ((w as f32 * r).round() as usize).clamp(1, iw),
        ((h as f32 * r).round() as usize).clamp(1, ih),
    );
    let left = ((iw - nw) as f32 / 2.0 - 0.1).round() as usize;
    let top = ((ih - nh) as f32 / 2.0 - 0.1).round() as usize;
    let (sx, sy) = (w as f32 / nw as f32, h as f32 / nh as f32);
    let src = |x: usize, y: usize| &frame.data[(y * w + x) * 3..(y * w + x) * 3 + 3];
    for y in 0..nh {
        let fy = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (h - 1) as f32);
        let (y0, ay) = (fy as usize, fy.fract());
        let y1 = (y0 + 1).min(h - 1);
        for x in 0..nw {
            let fx = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (w - 1) as f32);
            let (x0, ax) = (fx as usize, fx.fract());
            let x1 = (x0 + 1).min(w - 1);
            let (p00, p10, p01, p11) = (src(x0, y0), src(x1, y0), src(x0, y1), src(x1, y1));
            let o = (top + y) * iw + left + x;
            for c in 0..3 {
                let top_row = p00[c] as f32 * (1.0 - ax) + p10[c] as f32 * ax;
                let bottom_row = p01[c] as f32 * (1.0 - ax) + p11[c] as f32 * ax;
                out[c * plane + o] = (top_row * (1.0 - ay) + bottom_row * ay) / 255.0;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PLANE: usize = YOLO_INPUT_WIDTH * YOLO_INPUT_HEIGHT;

    #[test]
    fn letterbox_fits_a_wide_frame_between_grey_bars() {
        let mut frame = RgbFrame::new(1280, 720);
        frame.data.fill(255);
        let mut out = vec![0.0; 3 * PLANE];
        letterbox(&frame, &mut out);
        let at = |c: usize, x: usize, y: usize| out[c * PLANE + y * YOLO_INPUT_WIDTH + x];
        assert_eq!(at(0, 320, 59), PAD, "60 rows of padding above");
        assert_eq!(at(2, 0, 60), 1.0);
        assert_eq!(at(1, 639, 419), 1.0);
        assert_eq!(at(0, 320, 420), PAD, "60 rows of padding below");
    }

    #[test]
    fn letterbox_copies_a_webcam_frame_unchanged() {
        let mut frame = RgbFrame::new(640, 480);
        let p = (479 * 640 + 7) * 3;
        frame.data[p..p + 3].copy_from_slice(&[51, 102, 204]);
        let mut out = vec![0.0; 3 * PLANE];
        letterbox(&frame, &mut out);
        let o = 479 * YOLO_INPUT_WIDTH + 7;
        assert_eq!(
            [out[o], out[PLANE + o], out[2 * PLANE + o]],
            [0.2, 0.4, 0.8]
        );
        assert!(!out.contains(&PAD), "no padding");
    }

    fn output_with(scores: [f32; 4]) -> Vec<f32> {
        let mut out = vec![0.0; 8 * CANDIDATES];
        for (c, s) in scores.into_iter().enumerate() {
            out[(4 + c) * CANDIDATES + 123] = s;
            out[(4 + c) * CANDIDATES + 456] = s / 2.0;
        }
        out
    }

    #[test]
    fn opinion_from_class_scores() {
        let maxima = class_maxima(&output_with([0.6, 0.2, 0.1, 0.1]));
        assert_eq!(maxima, [0.6, 0.2, 0.1, 0.1]);
        let o = opinion(maxima).unwrap();
        assert!((o.good - 0.2).abs() < 1e-6);
        assert_eq!(o.worst, Label::ForwardHead);
        let o = opinion([0.1, 0.7, 0.05, 0.3]).unwrap();
        assert!(o.good > 0.5);
        assert_eq!(o.worst, Label::SideLean);
        assert_eq!(opinion([0.2, 0.1, 0.1, 0.24]), None);
    }

    /// Runs only when the exported model is in `models/`.
    #[test]
    fn runs_the_exported_model() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../models")
            .join(YOLO_FILE);
        if !path.exists() {
            eprintln!("skipped: {} not found", path.display());
            return;
        }
        let img = image::open(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/test_frame_480.png"),
        )
        .unwrap()
        .to_rgb8();
        let mut frame = RgbFrame::new(img.width() as usize, img.height() as usize);
        frame.data.copy_from_slice(img.as_raw());
        let mut yolo = PostureYolo::load(&path).unwrap();
        let start = std::time::Instant::now();
        let o = yolo
            .judge(&frame)
            .unwrap()
            .expect("a person in the test frame");
        eprintln!("{o:?} in {:.0} ms", start.elapsed().as_secs_f64() * 1e3);
        assert!((0.0..=1.0).contains(&o.good));
    }
}
