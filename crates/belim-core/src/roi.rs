//! Rotated square region of interest for the landmark model.
//!
//! MediaPipe (`AlignmentPointsRectsCalculator` + `RectTransformationCalculator`, v0.10.21): the
//! centre is the first alignment point, the box side is twice the distance to the second, the
//! rotation brings the centre→scale vector to 90°, and the square is enlarged by 1.25.

use crate::types::Point;
use std::f32::consts::PI;

/// ROI enlargement used during training.
pub const ROI_SCALE: f32 = 1.25;

/// Rotated square in frame pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Roi {
    pub cx: f32,
    pub cy: f32,
    pub side: f32,
    /// Radians, in [-π, π).
    pub rotation: f32,
}

/// Wrap an angle into [-π, π) (MediaPipe `NormalizeRadians`).
pub fn normalize_radians(a: f32) -> f32 {
    a - 2.0 * PI * ((a + PI) / (2.0 * PI)).floor()
}

impl Roi {
    /// ROI from an alignment pair in frame pixels: `center` (detector keypoint 0 or aux landmark
    /// 33) and `scale` (keypoint 1 or aux landmark 34).
    pub fn from_alignment(center: Point, scale: Point) -> Roi {
        let r = center.dist(scale);
        let rotation =
            normalize_radians(PI / 2.0 - (-(scale.y - center.y)).atan2(scale.x - center.x));
        Roi {
            cx: center.x,
            cy: center.y,
            side: 2.0 * r * ROI_SCALE,
            rotation,
        }
    }

    /// Map a crop coordinate (`nx`, `ny` in -0.5..0.5, crop centre at 0) to frame pixels.
    pub fn to_frame(&self, nx: f32, ny: f32) -> Point {
        let (s, c) = self.rotation.sin_cos();
        Point::new(
            self.cx + self.side * (nx * c - ny * s),
            self.cy + self.side * (nx * s + ny * c),
        )
    }

    /// Whether the centre lies inside a `w` x `h` frame.
    pub fn centre_inside(&self, w: f32, h: f32) -> bool {
        (0.0..w).contains(&self.cx) && (0.0..h).contains(&self.cy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-4
    }

    #[test]
    fn upright_person_has_zero_rotation() {
        // Scale point straight above the centre (body upright): rotation 0.
        let roi = Roi::from_alignment(Point::new(100.0, 200.0), Point::new(100.0, 120.0));
        assert!(close(roi.rotation, 0.0));
        assert!(close(roi.side, 2.0 * 80.0 * 1.25));
    }

    #[test]
    fn plus_and_minus_ninety() {
        // Scale point to the right: the body lies along +x, rotation +90°.
        let r = Roi::from_alignment(Point::new(0.0, 0.0), Point::new(50.0, 0.0));
        assert!(close(r.rotation, PI / 2.0));
        // Scale point to the left: -90°.
        let r = Roi::from_alignment(Point::new(0.0, 0.0), Point::new(-50.0, 0.0));
        assert!(close(r.rotation, -PI / 2.0));
        // Upside down wraps to -π.
        let r = Roi::from_alignment(Point::new(0.0, 0.0), Point::new(0.0, 50.0));
        assert!(close(r.rotation.abs(), PI));
    }

    #[test]
    fn crop_centre_projects_to_roi_centre() {
        let roi = Roi {
            cx: 310.0,
            cy: 220.0,
            side: 300.0,
            rotation: 0.4,
        };
        let p = roi.to_frame(0.0, 0.0);
        assert!(close(p.x, 310.0) && close(p.y, 220.0));
        // The crop's "up" direction maps along the rotated axis; scale point round trip.
        let scale = roi.to_frame(0.0, -0.5 / ROI_SCALE);
        let back = Roi::from_alignment(Point::new(roi.cx, roi.cy), scale);
        assert!(close(back.rotation, roi.rotation));
        assert!(close(back.side, roi.side));
    }

    #[test]
    fn normalize_range() {
        assert!(close(normalize_radians(3.0 * PI), -PI));
        assert!(close(normalize_radians(-PI), -PI));
        assert!(close(normalize_radians(0.5), 0.5));
    }
}
