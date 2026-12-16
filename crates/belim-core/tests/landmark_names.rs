//! The names printed by `belim image` must line up with the indices the app computes with.

use belim_core::types::{LANDMARK_NAMES, NUM_POSE_LANDMARKS, lm};
use std::collections::HashSet;

#[test]
fn names_match_the_landmark_indices_the_app_uses() {
    for (index, name) in [
        (lm::NOSE, "nose"),
        (lm::LEFT_EYE, "left_eye"),
        (lm::RIGHT_EYE, "right_eye"),
        (lm::LEFT_EAR, "left_ear"),
        (lm::RIGHT_EAR, "right_ear"),
        (lm::LEFT_SHOULDER, "left_shoulder"),
        (lm::RIGHT_SHOULDER, "right_shoulder"),
        (lm::LEFT_WRIST, "left_wrist"),
        (lm::RIGHT_WRIST, "right_wrist"),
    ] {
        assert_eq!(LANDMARK_NAMES[index], name, "index {index}");
    }
}

#[test]
fn there_is_one_distinct_name_per_body_landmark() {
    assert_eq!(LANDMARK_NAMES.len(), NUM_POSE_LANDMARKS);
    let distinct: HashSet<_> = LANDMARK_NAMES.iter().collect();
    assert_eq!(distinct.len(), NUM_POSE_LANDMARKS);
    for name in LANDMARK_NAMES {
        assert!(!name.is_empty() && name.chars().all(|c| c.is_ascii_lowercase() || c == '_'));
    }
}

#[test]
fn the_face_and_body_follow_mediapipes_order() {
    assert!(
        LANDMARK_NAMES[1..4]
            .iter()
            .all(|n| n.starts_with("left_eye"))
    );
    assert!(
        LANDMARK_NAMES[4..7]
            .iter()
            .all(|n| n.starts_with("right_eye"))
    );
    for pair in LANDMARK_NAMES[7..].chunks(2) {
        let [first, second] = pair else {
            panic!("odd landmark count: {pair:?}")
        };
        match first.strip_prefix("left_") {
            Some(rest) => assert_eq!(*second, format!("right_{rest}")),
            None => assert_eq!((*first, *second), ("mouth_left", "mouth_right")),
        }
    }
}
