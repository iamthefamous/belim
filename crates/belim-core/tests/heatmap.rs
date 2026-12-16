//! Heatmap refinement of landmarks (MediaPipe `RefineLandmarksFromHeatmap`) at its edges.

use belim_core::landmarks::{HEATMAP_SIZE, decode, refine_from_heatmap};
use belim_core::roi::Roi;
use belim_core::types::{NUM_MODEL_LANDMARKS, Pose};

const CELLS: usize = HEATMAP_SIZE * HEATMAP_SIZE;
const CELL: f32 = 1.0 / HEATMAP_SIZE as f32;

fn heatmap(logit: f32) -> Vec<f32> {
    vec![logit; CELLS * NUM_MODEL_LANDMARKS]
}

fn set(heatmap: &mut [f32], index: usize, col: usize, row: usize, logit: f32) {
    heatmap[(row * HEATMAP_SIZE + col) * NUM_MODEL_LANDMARKS + index] = logit;
}

fn close(a: (f32, f32), b: (f32, f32)) -> bool {
    (a.0 - b.0).abs() < 1e-4 && (a.1 - b.1).abs() < 1e-4
}

#[test]
fn a_peak_in_each_corner_cell_refines_to_that_corner() {
    let last = HEATMAP_SIZE - 1;
    for (col, row) in [(0, 0), (last, 0), (0, last), (last, last)] {
        let mut hm = heatmap(-10.0);
        set(&mut hm, 3, col, row, 10.0);
        let near = |c: usize| (c as f32 + 0.5) * CELL;
        let refined = refine_from_heatmap(&hm, 3, near(col), near(row));
        let want = (col as f32 * CELL, row as f32 * CELL);
        assert!(close(refined, want), "corner ({col}, {row}): {refined:?}");
    }
}

#[test]
fn positions_on_the_edge_of_the_map_are_all_handled() {
    let mut hm = heatmap(-10.0);
    set(&mut hm, 0, 10, 10, 10.0);
    for x in [0.0, 0.5, 1.0 - 1e-6, 1.0] {
        for y in [0.0, 0.5, 1.0 - 1e-6, 1.0] {
            let (rx, ry) = refine_from_heatmap(&hm, 0, x, y);
            assert!(rx.is_finite() && ry.is_finite(), "({x}, {y})");
        }
    }
    assert_eq!(refine_from_heatmap(&hm, 0, 1.0, 0.5), (1.0, 0.5));
}

#[test]
fn a_peak_is_found_up_to_three_cells_from_the_point_and_no_further() {
    let (col, row) = (32, 32);
    let point = ((col as f32 + 0.5) * CELL, (row as f32 + 0.5) * CELL);
    for (dc, dr, found) in [
        (3, 0, true),
        (-3, 0, true),
        (0, 3, true),
        (0, -3, true),
        (3, 3, true),
        (4, 0, false),
        (-4, 0, false),
        (0, 4, false),
        (0, -4, false),
    ] {
        let mut hm = heatmap(-30.0);
        set(&mut hm, 6, (col + dc) as usize, (row + dr) as usize, 10.0);
        let refined = refine_from_heatmap(&hm, 6, point.0, point.1);
        let moved = !close(refined, point);
        assert_eq!(moved, found, "peak {dc}, {dr} cells away: {refined:?}");
    }
}

#[test]
fn the_right_edge_is_not_refined_but_the_bottom_edge_is() {
    let mut hm = heatmap(-30.0);
    set(&mut hm, 1, 63, 32, 10.0);
    set(&mut hm, 1, 32, 63, 10.0);
    assert_eq!(refine_from_heatmap(&hm, 1, 1.0, 0.5), (1.0, 0.5));
    let refined = refine_from_heatmap(&hm, 1, 0.999, 0.5);
    assert!(close(refined, (63.0 * CELL, 0.5)), "{refined:?}");
    let refined = refine_from_heatmap(&hm, 1, 0.5, 1.0);
    assert!(close(refined, (0.5, 63.0 * CELL)), "{refined:?}");
}

#[test]
fn a_heatmap_without_a_confident_cell_changes_nothing() {
    for logit in [-10.0, -1.0, -f32::INFINITY, -1e30] {
        let hm = heatmap(logit);
        for i in 0..=20 {
            let p = i as f32 / 20.0;
            assert_eq!(refine_from_heatmap(&hm, 7, p, 1.0 - p), (p, 1.0 - p));
        }
    }
}

#[test]
fn an_all_zero_heatmap_only_snaps_to_the_cell_grid() {
    let hm = heatmap(0.0);
    let (x, y) = refine_from_heatmap(&hm, 0, 0.51, 0.52);
    assert!(close((x, y), (32.0 * CELL, 33.0 * CELL)), "({x}, {y})");
}

#[test]
fn a_heatmap_of_nan_leaves_landmarks_alone() {
    let hm = heatmap(f32::NAN);
    assert_eq!(refine_from_heatmap(&hm, 4, 0.3, 0.6), (0.3, 0.6));
}

#[test]
fn a_nan_next_to_a_peak_never_produces_a_nan_position() {
    let mut hm = heatmap(-10.0);
    set(&mut hm, 0, 30, 30, 10.0);
    set(&mut hm, 0, 31, 30, f32::NAN);
    let (x, y) = refine_from_heatmap(&hm, 0, 0.48, 0.47);
    assert!(x.is_finite() && y.is_finite(), "({x}, {y})");
}

#[test]
fn an_unusable_landmark_position_does_not_panic() {
    let mut hm = heatmap(-10.0);
    set(&mut hm, 0, 0, 0, 10.0);
    for bad in [f32::NAN, f32::NEG_INFINITY, f32::MIN, 1e9, -1e9] {
        refine_from_heatmap(&hm, 0, bad, 0.5);
        refine_from_heatmap(&hm, 0, 0.5, bad);
        refine_from_heatmap(&hm, 0, bad, bad);
    }
    refine_from_heatmap(&hm, 0, f32::INFINITY, 0.5);
    refine_from_heatmap(&hm, 0, f32::MAX, 0.5);
}

#[test]
fn a_landmark_infinitely_far_below_the_map_does_not_panic() {
    let mut hm = heatmap(-10.0);
    set(&mut hm, 0, 0, 0, 10.0);
    for y in [f32::INFINITY, f32::MAX, 1e18] {
        assert_eq!(refine_from_heatmap(&hm, 0, 0.5, y), (0.5, y));
    }
}

#[test]
fn below_the_map_a_point_is_refined_only_while_its_window_still_reaches_the_last_row() {
    let last = HEATMAP_SIZE - 1;
    let mut hm = heatmap(-10.0);
    set(&mut hm, 0, 0, last, 10.0);
    let x = 0.5 * CELL;
    for row in HEATMAP_SIZE..HEATMAP_SIZE + 8 {
        let y = (row as f32 + 0.5) * CELL;
        let refined = refine_from_heatmap(&hm, 0, x, y);
        if row <= last + 3 {
            assert!(
                close(refined, (0.0, last as f32 * CELL)),
                "row {row}: {refined:?}"
            );
        } else {
            assert_eq!(refined, (x, y), "row {row}");
        }
    }
}

#[test]
fn a_point_just_above_the_map_truncates_to_the_first_row_but_one_further_is_kept() {
    let mut hm = heatmap(-10.0);
    set(&mut hm, 0, 0, 0, 10.0);
    let x = 0.5 * CELL;
    let refined = refine_from_heatmap(&hm, 0, x, -0.5 * CELL);
    assert!(close(refined, (0.0, 0.0)), "{refined:?}");
    let y = -1.5 * CELL;
    assert_eq!(refine_from_heatmap(&hm, 0, x, y), (x, y));
}

#[test]
fn decode_projects_the_refined_position_and_only_for_the_peaked_landmark() {
    let roi = Roi {
        cx: 100.0,
        cy: 100.0,
        side: 200.0,
        rotation: 0.0,
    };
    let mut raw = vec![0.0; NUM_MODEL_LANDMARKS * 5];
    for j in 0..NUM_MODEL_LANDMARKS {
        raw[j * 5] = 128.0;
        raw[j * 5 + 1] = 128.0;
    }
    let mut hm = heatmap(-30.0);
    set(&mut hm, 0, 34, 32, 10.0);
    let world = vec![0.0; NUM_MODEL_LANDMARKS * 3];
    let mut pose = Pose::default();
    decode(&raw, &hm, &world, 0.9, &roi, &mut pose);
    let nose = pose.landmarks[0];
    assert!((nose.x - 106.25).abs() < 1e-3, "x {}", nose.x);
    assert!((nose.y - 100.0).abs() < 1e-3, "y {}", nose.y);
    let other = pose.landmarks[1];
    assert!((other.x - 100.0).abs() < 1e-3 && (other.y - 100.0).abs() < 1e-3);
}
