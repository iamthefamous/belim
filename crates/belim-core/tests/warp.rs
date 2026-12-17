//! `warp_into` samples whole grey levels, like OpenCV warping an 8-bit image.

use belim_core::imgproc::{Border, RotatedRect, warp_into};
use belim_core::types::RgbFrame;

fn frame(width: usize, grey: &[u8]) -> RgbFrame {
    let data = grey.iter().flat_map(|&g| [g, g, g]).collect();
    RgbFrame::from_rgb(width, grey.len() / width, data)
}

fn upright(width: f32, height: f32) -> RotatedRect {
    RotatedRect {
        cx: width / 2.0,
        cy: height / 2.0,
        width,
        height,
        rotation: 0.0,
    }
}

#[test]
fn samples_between_two_pixels_round_to_the_nearest_grey_level() {
    let f = frame(2, &[0, 3]);
    let mut out = vec![0.0; 8 * 3];
    warp_into(
        &f,
        upright(2.0, 1.0),
        8,
        1,
        Border::Replicate,
        1.0,
        0.0,
        &mut out,
    );
    let grey: Vec<f32> = out.chunks(3).map(|p| p[0]).collect();
    // Interpolated values before rounding: 0, 0.75, 1.5, 2.25, then 3 from the last pixel on.
    assert_eq!(grey, [0.0, 1.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0]);
}

#[test]
fn scale_and_offset_apply_after_rounding() {
    let f = frame(2, &[0, 255]);
    let mut out = vec![0.0; 4 * 3];
    warp_into(
        &f,
        upright(2.0, 1.0),
        4,
        1,
        Border::Replicate,
        2.0 / 255.0,
        -1.0,
        &mut out,
    );
    // Interpolated values before rounding: 0, 127.5 (rounded up to 128), then 255.
    let want = [-1.0, 128.0 * 2.0 / 255.0 - 1.0, 1.0, 1.0];
    for (got, want) in out.chunks(3).map(|p| p[0]).zip(want) {
        assert!((got - want).abs() < 1e-5, "{got} vs {want}");
    }
}

#[test]
fn a_rotated_warp_of_a_gradient_only_produces_whole_grey_levels() {
    let (w, h) = (40, 30);
    let grey: Vec<u8> = (0..w * h).map(|i| (i * 7 % 256) as u8).collect();
    let f = frame(w, &grey);
    let rect = RotatedRect {
        cx: 20.0,
        cy: 15.0,
        width: 37.3,
        height: 29.1,
        rotation: 0.4,
    };
    let (ow, oh) = (31, 23);
    let mut out = vec![0.0; ow * oh * 3];
    warp_into(
        &f,
        rect,
        ow,
        oh,
        Border::Replicate,
        1.0 / 255.0,
        0.0,
        &mut out,
    );
    for v in &out {
        let level = v * 255.0;
        assert!((level - level.round()).abs() < 1e-3, "{level}");
        assert!((0.0..=255.0).contains(&level.round()));
    }
}

#[test]
fn white_stays_white_after_rounding() {
    let f = frame(4, &[255; 16]);
    let mut out = vec![0.0; 4 * 4 * 3];
    let rect = RotatedRect {
        rotation: 0.7,
        ..upright(4.0, 4.0)
    };
    warp_into(&f, rect, 4, 4, Border::Replicate, 1.0, 0.0, &mut out);
    assert!(out.iter().all(|&v| v == 255.0));
}
