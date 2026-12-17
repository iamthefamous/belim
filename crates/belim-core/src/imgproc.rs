//! Image operations for the camera path and the model inputs. No allocation per frame.

use crate::types::RgbFrame;

/// What a sample outside the frame reads as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Border {
    /// Black (MediaPipe `BORDER_ZERO`, used for the detector letterbox).
    Zero,
    /// Nearest edge pixel (MediaPipe's default, used for the landmark crop).
    Replicate,
}

/// A rotated rectangle in frame pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RotatedRect {
    pub cx: f32,
    pub cy: f32,
    pub width: f32,
    pub height: f32,
    pub rotation: f32,
}

/// Warp `rect` of `frame` into an `out_w` x `out_h` NHWC RGB tensor, writing
/// `value * scale + offset` for each channel.
///
/// This matches MediaPipe's OpenCV `ImageToTensor` converter: the rectangle's corners map to the
/// output's outer corners, output pixel (u, v) samples the frame at
/// `corner + (u / out_w) * edge_x + (v / out_h) * edge_y`, and sampling is bilinear with pixel
/// centres at integer coordinates. Like OpenCV warping an 8-bit image, each sample is rounded to
/// a whole value before scaling.
#[allow(clippy::too_many_arguments)]
pub fn warp_into(
    frame: &RgbFrame,
    rect: RotatedRect,
    out_w: usize,
    out_h: usize,
    border: Border,
    scale: f32,
    offset: f32,
    out: &mut [f32],
) {
    assert_eq!(out.len(), out_w * out_h * 3, "output tensor size");
    let (sin, cos) = rect.rotation.sin_cos();
    // Step in frame pixels per output pixel along u and v.
    let du = (
        rect.width * cos / out_w as f32,
        rect.width * sin / out_w as f32,
    );
    let dv = (
        -rect.height * sin / out_h as f32,
        rect.height * cos / out_h as f32,
    );
    // Frame position of output pixel (0, 0): the rectangle's top-left corner.
    let x0 = rect.cx - 0.5 * rect.width * cos + 0.5 * rect.height * sin;
    let y0 = rect.cy - 0.5 * rect.width * sin - 0.5 * rect.height * cos;

    let (w, h) = (frame.width as isize, frame.height as isize);
    let data = &frame.data;
    let fetch = |x: isize, y: isize| -> Option<usize> {
        match border {
            Border::Zero => {
                (x >= 0 && y >= 0 && x < w && y < h).then(|| ((y * w + x) * 3) as usize)
            }
            Border::Replicate => {
                let (x, y) = (x.clamp(0, w - 1), y.clamp(0, h - 1));
                Some(((y * w + x) * 3) as usize)
            }
        }
    };

    for v in 0..out_h {
        let row_x = x0 + v as f32 * dv.0;
        let row_y = y0 + v as f32 * dv.1;
        let out_row = &mut out[v * out_w * 3..(v + 1) * out_w * 3];
        for u in 0..out_w {
            let px = row_x + u as f32 * du.0;
            let py = row_y + u as f32 * du.1;
            let (fx, fy) = (px.floor(), py.floor());
            let (ax, ay) = (px - fx, py - fy);
            let (ix, iy) = (fx as isize, fy as isize);
            let weights = [
                (ix, iy, (1.0 - ax) * (1.0 - ay)),
                (ix + 1, iy, ax * (1.0 - ay)),
                (ix, iy + 1, (1.0 - ax) * ay),
                (ix + 1, iy + 1, ax * ay),
            ];
            let mut acc = [0.0f32; 3];
            for (x, y, wgt) in weights {
                if let Some(p) = fetch(x, y) {
                    acc[0] += wgt * data[p] as f32;
                    acc[1] += wgt * data[p + 1] as f32;
                    acc[2] += wgt * data[p + 2] as f32;
                }
            }
            let o = &mut out_row[u * 3..u * 3 + 3];
            for c in 0..3 {
                // `acc` is never negative, so adding 0.5 and truncating rounds to nearest.
                let value = (acc[c] + 0.5) as u8;
                o[c] = f32::from(value) * scale + offset;
            }
        }
    }
}

/// Convert packed YUYV (YUY2, BT.601 limited range) into `out`, downscaling by an integer
/// `factor` (1 = none) by taking every `factor`-th pixel pair.
pub fn yuyv_to_rgb(src: &[u8], width: usize, height: usize, factor: usize, out: &mut RgbFrame) {
    let factor = factor.max(1);
    let (ow, oh) = (width / factor, height / factor);
    out.resize(ow, oh);
    let stride = width * 2;
    for oy in 0..oh {
        let row = &src[oy * factor * stride..];
        for ox in 0..ow {
            let x = ox * factor;
            let pair = (x / 2) * 4;
            let y = row[pair + if x.is_multiple_of(2) { 0 } else { 2 }] as f32;
            let u = row[pair + 1] as f32 - 128.0;
            let v = row[pair + 3] as f32 - 128.0;
            let c = 1.164 * (y - 16.0);
            let o = (oy * ow + ox) * 3;
            out.data[o] = (c + 1.596 * v).clamp(0.0, 255.0) as u8;
            out.data[o + 1] = (c - 0.392 * u - 0.813 * v).clamp(0.0, 255.0) as u8;
            out.data[o + 2] = (c + 2.017 * u).clamp(0.0, 255.0) as u8;
        }
    }
}

/// Copy packed RGB into `out`, downscaling by an integer `factor`.
pub fn rgb_downscale(src: &[u8], width: usize, height: usize, factor: usize, out: &mut RgbFrame) {
    let factor = factor.max(1);
    let (ow, oh) = (width / factor, height / factor);
    out.resize(ow, oh);
    for oy in 0..oh {
        for ox in 0..ow {
            let s = ((oy * factor) * width + ox * factor) * 3;
            let d = (oy * ow + ox) * 3;
            out.data[d..d + 3].copy_from_slice(&src[s..s + 3]);
        }
    }
}

/// Largest integer factor that keeps the frame at or above `min_w` x `min_h`.
pub fn downscale_factor(width: usize, height: usize, min_w: usize, min_h: usize) -> usize {
    (width / min_w.max(1)).min(height / min_h.max(1)).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: usize, h: usize) -> RgbFrame {
        let mut f = RgbFrame::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let p = (y * w + x) * 3;
                f.data[p] = x as u8;
                f.data[p + 1] = y as u8;
                f.data[p + 2] = 7;
            }
        }
        f
    }

    #[test]
    fn identity_warp_copies_pixels() {
        let f = gradient(8, 6);
        let mut out = vec![0.0; 8 * 6 * 3];
        let rect = RotatedRect {
            cx: 4.0,
            cy: 3.0,
            width: 8.0,
            height: 6.0,
            rotation: 0.0,
        };
        warp_into(&f, rect, 8, 6, Border::Zero, 1.0, 0.0, &mut out);
        // Output (u, v) samples frame (u, v) exactly.
        for v in 0..6 {
            for u in 0..8 {
                let o = (v * 8 + u) * 3;
                assert_eq!(out[o], u as f32);
                assert_eq!(out[o + 1], v as f32);
            }
        }
    }

    #[test]
    fn letterbox_pads_with_zero_border() {
        // A 4x2 frame letterboxed into a square: top and bottom quarters fall outside.
        let mut f = RgbFrame::new(4, 2);
        f.data.fill(255);
        let rect = RotatedRect {
            cx: 2.0,
            cy: 1.0,
            width: 4.0,
            height: 4.0,
            rotation: 0.0,
        };
        let mut out = vec![0.0; 4 * 4 * 3];
        warp_into(&f, rect, 4, 4, Border::Zero, 2.0 / 255.0, -1.0, &mut out);
        assert_eq!(out[0], -1.0); // row 0 samples y = -1: outside, black
        assert!((out[2 * 4 * 3] - 1.0).abs() < 1e-6); // row 2 samples y = 1: inside, white
    }

    #[test]
    fn quarter_turn_rotates_content() {
        let f = gradient(9, 9);
        let rect = RotatedRect {
            cx: 4.5,
            cy: 4.5,
            width: 9.0,
            height: 9.0,
            rotation: std::f32::consts::FRAC_PI_2,
        };
        let mut out = vec![0.0; 9 * 9 * 3];
        warp_into(&f, rect, 9, 9, Border::Replicate, 1.0, 0.0, &mut out);
        // Moving right in the output (u) moves down in the frame (y increases).
        let at = |u: usize, v: usize, c: usize| out[(v * 9 + u) * 3 + c];
        assert!(at(5, 4, 1) > at(3, 4, 1));
        assert!((at(5, 4, 0) - at(3, 4, 0)).abs() < 1e-3);
    }

    #[test]
    fn yuyv_grey_and_downscale() {
        // Mid grey: Y=126, U=V=128 → about 128 in every channel.
        let src = [126u8, 128, 126, 128].repeat(4 * 4 / 2);
        let mut out = RgbFrame::default();
        yuyv_to_rgb(&src, 4, 4, 2, &mut out);
        assert_eq!((out.width, out.height), (2, 2));
        assert!(out.data.iter().all(|&c| (127..=129).contains(&c)));
        assert_eq!(downscale_factor(1280, 960, 640, 480), 2);
        assert_eq!(downscale_factor(1280, 720, 640, 480), 1);
    }
}
