//! The golden test's reference files from `tools/make_reference.py` have the shape it reads.

use serde_json::Value;
use std::f64::consts::PI;
use std::path::Path;

const WIDTH: f64 = 640.0;
const HEIGHT: f64 = 480.0;

fn read(file: &str) -> Value {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../reference")
        .join(file);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path:?}: {e}"));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path:?}: {e}"))
}

fn check_landmarks(rows: &Value) {
    let rows = rows.as_array().expect("a list of landmarks");
    assert_eq!(rows.len(), 33);
    for row in rows {
        let row = row.as_array().expect("[x, y, z, visibility]");
        assert_eq!(row.len(), 4);
        let [x, y, z, visibility] = [0, 1, 2, 3].map(|i| row[i].as_f64().expect("a number"));
        assert!(x.is_finite() && y.is_finite() && z.is_finite());
        assert!(
            (-1.0..=2.0).contains(&x) && (-1.0..=3.0).contains(&y),
            "{x}, {y}"
        );
        assert!((0.0..=1.0).contains(&visibility), "{visibility}");
    }
}

#[test]
fn the_detector_reference_has_33_normalised_landmarks() {
    check_landmarks(&read("reference_landmarks.json"));
}

#[test]
fn the_tracking_reference_has_33_landmarks_and_the_region_they_came_from() {
    let tracked = read("reference_landmarks_tracking.json");
    check_landmarks(&tracked["landmarks"]);
    let roi = |key: &str| {
        tracked["roi"][key]
            .as_f64()
            .unwrap_or_else(|| panic!("roi.{key}"))
    };
    let side_from_width = roi("width") * WIDTH;
    let side_from_height = roi("height") * HEIGHT;
    assert!(
        (side_from_width - side_from_height).abs() < 0.5,
        "a square region: {side_from_width} px wide, {side_from_height} px high"
    );
    assert!(
        (100.0..=3000.0).contains(&side_from_width),
        "{side_from_width} px"
    );
    assert!((0.0..1.0).contains(&roi("x_center")) && (0.0..1.0).contains(&roi("y_center")));
    assert!((-PI..PI).contains(&roi("rotation")));
}
