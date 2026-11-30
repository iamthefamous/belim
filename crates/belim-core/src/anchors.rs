//! SSD anchors for the BlazePose detector (MediaPipe `SsdAnchorsCalculator`).
//!
//! Options from `pose_detection_cpu.pbtxt` (v0.10.21): 5 layers, strides [8, 16, 32, 32, 32],
//! 224x224 input, anchor offset 0.5, aspect ratio 1.0 plus the interpolated one, fixed anchor
//! size. With a fixed size only the centres matter (w = h = 1).

use crate::types::Point;

pub const POSE_INPUT_SIZE: usize = 224;
pub const POSE_STRIDES: [usize; 5] = [8, 16, 32, 32, 32];
pub const POSE_NUM_ANCHORS: usize = 2254;

/// Anchor centres in normalised [0, 1] input coordinates.
pub fn generate(input_size: usize, strides: &[usize], offset: f32) -> Vec<Point> {
    let mut anchors = Vec::new();
    let mut layer = 0;
    while layer < strides.len() {
        // Consecutive layers with the same stride share one feature map.
        let mut last = layer;
        while last < strides.len() && strides[last] == strides[layer] {
            last += 1;
        }
        let per_cell = 2 * (last - layer); // aspect 1.0 + interpolated scale, per layer
        let fm = input_size.div_ceil(strides[layer]);
        for y in 0..fm {
            for x in 0..fm {
                let c = Point::new(
                    (x as f32 + offset) / fm as f32,
                    (y as f32 + offset) / fm as f32,
                );
                anchors.extend(std::iter::repeat_n(c, per_cell));
            }
        }
        layer = last;
    }
    anchors
}

pub fn pose_anchors() -> Vec<Point> {
    generate(POSE_INPUT_SIZE, &POSE_STRIDES, 0.5)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn count_and_ends() {
        let a = pose_anchors();
        assert_eq!(a.len(), POSE_NUM_ANCHORS);
        assert_eq!(a[0], Point::new(0.5 / 28.0, 0.5 / 28.0));
        assert_eq!(a[1], a[0]); // two anchors per stride-8 cell
        assert_eq!(a[2], Point::new(1.5 / 28.0, 0.5 / 28.0));
        // First stride-16 anchor follows the 28x28x2 block.
        assert_eq!(a[28 * 28 * 2], Point::new(0.5 / 14.0, 0.5 / 14.0));
        // Last anchor: centre of the last 7x7 cell, six per cell.
        let last = Point::new(6.5 / 7.0, 6.5 / 7.0);
        assert!(a[POSE_NUM_ANCHORS - 6..].iter().all(|&p| p == last));
    }
}
