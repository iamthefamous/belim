//! The guided stretch's repetition counters as the worker feeds them: one observation per
//! frame, with the time it was seen at, including the glitches a webcam produces.

use belim_core::calibration::Baseline;
use belim_core::exercises::{
    ARM_HOLD_S, ArmRaises, Exercise, GuidedStretch, NeckTurns, Observation, RepCounter,
    SHRUG_REFERENCE_S, ShoulderShrugs, StandAndWalk, StretchEvent, WALK_AWAY_S,
};
use belim_core::features::{self, Features, FrameMode, MIN_VISIBILITY};
use belim_core::types::{Landmark, Pose, lm};

const FRAME_S: f64 = 0.25;

fn set(pose: &mut Pose, i: usize, x: f32, y: f32) {
    pose.landmarks[i] = Landmark {
        x,
        y,
        z: 0.0,
        visibility: 1.0,
        presence: 1.0,
    };
}

/// Sitting upright facing the camera, hands at chest height: shoulders 200 px apart at y = 210,
/// ears 100 px above them, wrists 90 px below them. The nose is at y = 120.
fn sitting() -> Pose {
    let mut pose = Pose::default();
    set(&mut pose, lm::NOSE, 320.0, 120.0);
    set(&mut pose, lm::LEFT_EYE, 340.0, 100.0);
    set(&mut pose, lm::RIGHT_EYE, 300.0, 100.0);
    set(&mut pose, lm::LEFT_EAR, 360.0, 110.0);
    set(&mut pose, lm::RIGHT_EAR, 280.0, 110.0);
    set(&mut pose, lm::LEFT_SHOULDER, 420.0, 210.0);
    set(&mut pose, lm::RIGHT_SHOULDER, 220.0, 210.0);
    set(&mut pose, lm::LEFT_WRIST, 400.0, 300.0);
    set(&mut pose, lm::RIGHT_WRIST, 240.0, 300.0);
    pose
}

fn arms_up() -> Pose {
    let mut pose = sitting();
    pose.landmarks[lm::LEFT_WRIST].y = 60.0;
    pose.landmarks[lm::RIGHT_WRIST].y = 60.0;
    pose
}

fn head_turned(offset: f32) -> Pose {
    let mut pose = sitting();
    pose.landmarks[lm::NOSE].x = 320.0 + offset * 200.0;
    pose
}

fn shrugging(rise: f32) -> Pose {
    let mut pose = sitting();
    pose.landmarks[lm::LEFT_SHOULDER].y -= rise * 200.0;
    pose.landmarks[lm::RIGHT_SHOULDER].y -= rise * 200.0;
    pose
}

fn with_visibility(mut pose: Pose, landmarks: &[usize], visibility: f32) -> Pose {
    for &i in landmarks {
        pose.landmarks[i].visibility = visibility;
    }
    pose
}

fn hidden(pose: Pose, landmarks: &[usize]) -> Pose {
    with_visibility(pose, landmarks, 0.2)
}

/// A pose and the features the worker computes from it.
struct Frame {
    pose: Pose,
    features: Features,
}

impl Frame {
    fn of(pose: Pose) -> Frame {
        let features = features::compute(&pose, 640.0);
        Frame { pose, features }
    }

    fn with_features(mut self, change: impl FnOnce(&mut Features)) -> Frame {
        change(&mut self.features);
        self
    }
}

fn observe(frame: Option<&Frame>) -> Observation<'_> {
    match frame {
        Some(f) => Observation::Person {
            pose: &f.pose,
            features: &f.features,
        },
        None => Observation::Nobody,
    }
}

fn see(c: &mut dyn RepCounter, t: f64, frame: Option<&Frame>) -> bool {
    c.update(t, observe(frame))
}

/// Show `frame` (or nobody) every `FRAME_S` from `from` up to but not including `to`. Returns
/// how many frames finished a repetition.
fn show(c: &mut dyn RepCounter, from: f64, to: f64, frame: Option<&Frame>) -> u32 {
    let mut reps = 0;
    let mut t = from;
    while t < to - 1e-9 {
        reps += u32::from(see(c, t, frame));
        t += FRAME_S;
    }
    reps
}

fn sitting_neck_ratio() -> f32 {
    features::compute(&sitting(), 640.0).neck_ratio
}

fn saved_posture() -> Baseline {
    Baseline::from_single(&features::compute(&sitting(), 640.0))
}

#[test]
fn a_single_unclear_frame_breaks_an_arm_raise_hold() {
    let up = Frame::of(arms_up());
    let down = Frame::of(sitting());
    let mut one_hand_lowered = arms_up();
    one_hand_lowered.landmarks[lm::RIGHT_WRIST].y = 300.0;
    let mut hand_at_the_nose = arms_up();
    hand_at_the_nose.landmarks[lm::LEFT_WRIST].y = 120.0;
    let breaks: [(&str, Option<Frame>); 7] = [
        (
            "left wrist hidden",
            Some(Frame::of(hidden(arms_up(), &[lm::LEFT_WRIST]))),
        ),
        (
            "right wrist hidden",
            Some(Frame::of(hidden(arms_up(), &[lm::RIGHT_WRIST]))),
        ),
        (
            "nose hidden",
            Some(Frame::of(hidden(arms_up(), &[lm::NOSE]))),
        ),
        ("one hand lowered", Some(Frame::of(one_hand_lowered))),
        (
            "hand level with the nose",
            Some(Frame::of(hand_at_the_nose)),
        ),
        ("nobody", None),
        (
            "a different pose entirely",
            Some(Frame::of(head_turned(0.4))),
        ),
    ];
    for (what, bad) in &breaks {
        let mut c = ArmRaises::default();
        // Unbroken, 0.0 to 0.75 would be a long enough hold; split in two it is not.
        show(&mut c, 0.0, 0.5, Some(&up));
        see(&mut c, 0.5, bad.as_ref());
        show(&mut c, 0.75, 1.25, Some(&up));
        assert!(!see(&mut c, 1.25, Some(&down)), "{what}: the hold survived");
        assert_eq!(c.reps(), 0, "{what}");
        show(&mut c, 1.5, 2.25, Some(&up));
        assert!(see(&mut c, 2.25, Some(&down)), "{what}: a fresh hold");
        assert_eq!(c.reps(), 1, "{what}");
    }
}

#[test]
fn a_hold_counts_from_half_a_second_and_not_a_hair_before() {
    assert_eq!(ARM_HOLD_S, 0.5);
    let up = Frame::of(arms_up());
    let down = Frame::of(sitting());
    for (held, counts) in [(0.0, false), (0.49, false), (0.5, true), (0.51, true)] {
        let mut c = ArmRaises::default();
        let start = 100.0;
        see(&mut c, start, Some(&up));
        if held > 0.0 {
            see(&mut c, start + held, Some(&up));
        }
        let lowered = see(&mut c, start + held + 0.1, Some(&down));
        assert_eq!(lowered, counts, "held {held} s");
        assert_eq!(c.reps(), u32::from(counts), "held {held} s");
    }
}

#[test]
fn arms_that_stay_up_count_one_repetition_when_they_come_down() {
    let (up, down) = (Frame::of(arms_up()), Frame::of(sitting()));
    let mut c = ArmRaises::default();
    assert_eq!(show(&mut c, 0.0, 60.0, Some(&up)), 0);
    assert_eq!(c.reps(), 0);
    assert_eq!(show(&mut c, 60.0, 120.0, Some(&down)), 1);
    assert_eq!(show(&mut c, 120.0, 180.0, Some(&down)), 0);
    show(&mut c, 180.0, 180.4, Some(&up));
    assert_eq!(show(&mut c, 180.5, 200.0, Some(&down)), 0);
    assert_eq!(c.reps(), 1);
}

#[test]
fn a_glitch_while_the_arms_stay_up_does_not_finish_the_repetition() {
    let up = Frame::of(arms_up());
    let nose_lost = Frame::of(hidden(arms_up(), &[lm::NOSE]));
    let one_wrist_lost = Frame::of(hidden(arms_up(), &[lm::RIGHT_WRIST]));
    let shoulder_lost = Frame::of(hidden(arms_up(), &[lm::LEFT_SHOULDER, lm::RIGHT_WRIST]));
    let mut c = ArmRaises::default();
    show(&mut c, 0.0, 1.0, Some(&up));
    for (i, glitch) in [&nose_lost, &one_wrist_lost, &shoulder_lost]
        .into_iter()
        .enumerate()
    {
        let t = 1.0 + i as f64;
        assert!(!see(&mut c, t, Some(glitch)), "glitch {i}");
        assert!(
            !see(&mut c, t + 0.5, Some(&up)),
            "glitch {i}, arms still up"
        );
    }
    assert_eq!(c.reps(), 0);
    assert!(see(&mut c, 10.0, Some(&Frame::of(sitting()))));
    assert_eq!(c.reps(), 1);
}

#[test]
fn the_nose_and_each_wrist_count_as_seen_from_half_visibility() {
    assert_eq!(MIN_VISIBILITY, 0.5);
    let down = Frame::of(sitting());
    for landmark in [lm::NOSE, lm::LEFT_WRIST, lm::RIGHT_WRIST] {
        for (visibility, held) in [(0.5, true), (0.49, false)] {
            let mut c = ArmRaises::default();
            let up = Frame::of(with_visibility(arms_up(), &[landmark], visibility));
            show(&mut c, 0.0, 1.0, Some(&up));
            see(&mut c, 1.0, Some(&down));
            assert_eq!(
                c.reps(),
                u32::from(held),
                "landmark {landmark} at visibility {visibility}"
            );
        }
    }
}

#[test]
fn a_wrist_is_out_of_view_below_half_visibility_not_at_it() {
    let up = Frame::of(arms_up());
    let mut halfway = sitting();
    for w in [lm::LEFT_WRIST, lm::RIGHT_WRIST] {
        halfway.landmarks[w].y = 170.0;
    }
    for (visibility, lowered) in [(0.5, false), (0.49, true)] {
        let mut c = ArmRaises::default();
        show(&mut c, 0.0, 1.0, Some(&up));
        let seen = Frame::of(with_visibility(
            halfway.clone(),
            &[lm::LEFT_WRIST, lm::RIGHT_WRIST],
            visibility,
        ));
        assert_eq!(
            see(&mut c, 1.0, Some(&seen)),
            lowered,
            "visibility {visibility}"
        );
    }
}

#[test]
fn nan_landmarks_never_count_or_panic_and_the_counter_recovers() {
    let mut c = ArmRaises::default();
    let mut no_nose = arms_up();
    no_nose.landmarks[lm::NOSE].y = f32::NAN;
    show(&mut c, 0.0, 2.0, Some(&Frame::of(no_nose)));
    show(&mut c, 2.0, 3.0, Some(&Frame::of(sitting())));
    assert_eq!(c.reps(), 0);

    show(&mut c, 3.0, 4.0, Some(&Frame::of(arms_up())));
    let mut no_shoulders = sitting();
    for s in [lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER] {
        no_shoulders.landmarks[s].y = f32::NAN;
    }
    show(&mut c, 4.0, 6.0, Some(&Frame::of(no_shoulders)));
    assert_eq!(c.reps(), 0);
    show(&mut c, 6.0, 7.0, Some(&Frame::of(sitting())));
    assert_eq!(c.reps(), 1);
}

#[test]
fn a_run_of_turns_to_one_side_counts_once_however_long() {
    let right = Frame::of(head_turned(0.4));
    let centre = Frame::of(head_turned(0.0));
    let mut c = NeckTurns::default();
    for i in 0..10 {
        let t = f64::from(i) * 2.0;
        show(&mut c, t, t + 1.0, Some(&right));
        show(&mut c, t + 1.0, t + 2.0, Some(&centre));
    }
    assert_eq!(c.reps(), 1);
}

#[test]
fn six_turns_to_one_side_do_not_finish_the_neck_exercise() {
    let mut s = GuidedStretch::new(None);
    s.skip();
    let right = Frame::of(head_turned(0.4));
    let centre = Frame::of(head_turned(0.0));
    for i in 0..12 {
        let t = f64::from(i);
        s.update(t, observe(Some(&right)));
        s.update(t + 0.5, observe(Some(&centre)));
    }
    let p = s.progress().expect("still stretching");
    assert_eq!((p.exercise, p.reps), (Exercise::NeckTurns, 1));
    assert_eq!(s.completed(), 0);
}

#[test]
fn turns_count_when_the_side_changes_whatever_came_before() {
    let right = Frame::of(head_turned(0.4));
    let left = Frame::of(head_turned(-0.4));
    let mut c = NeckTurns::default();
    let sides = [&right, &right, &right, &left, &left, &left, &right, &left];
    let counted: Vec<bool> = sides
        .iter()
        .enumerate()
        .map(|(i, f)| see(&mut c, i as f64, Some(f)))
        .collect();
    assert_eq!(
        counted,
        [true, false, false, true, false, false, true, true]
    );
    assert_eq!(c.reps(), 4);
}

#[test]
fn a_turn_just_over_the_threshold_counts_either_way() {
    let mut c = NeckTurns::default();
    assert!(see(&mut c, 0.0, Some(&Frame::of(head_turned(0.26)))));
    assert!(see(&mut c, 1.0, Some(&Frame::of(head_turned(-0.26)))));
    assert_eq!(c.reps(), 2);
}

#[test]
fn a_nan_lateral_offset_counts_nothing_and_remembers_the_last_side() {
    let nan = Frame::of(head_turned(0.4)).with_features(|f| f.lateral_offset = f32::NAN);
    let right = Frame::of(head_turned(0.4));
    let left = Frame::of(head_turned(-0.4));
    let mut c = NeckTurns::default();
    assert!(!see(&mut c, 0.0, Some(&nan)));
    assert!(see(&mut c, 1.0, Some(&right)));
    assert!(!see(&mut c, 2.0, Some(&nan)));
    assert!(
        !see(&mut c, 3.0, Some(&right)),
        "the same side after a NaN frame"
    );
    assert!(see(&mut c, 4.0, Some(&left)));
    assert_eq!(c.reps(), 2);
}

#[test]
fn a_centre_that_is_not_a_number_is_taken_as_zero() {
    let frames = [0.4, -0.4, 0.4, 0.1, -0.1, -0.3].map(|o| Frame::of(head_turned(o)));
    let count = |centre: Option<f32>| {
        let mut c = NeckTurns::new(centre);
        for (i, f) in frames.iter().enumerate() {
            see(&mut c, i as f64, Some(f));
        }
        c.reps()
    };
    let unbiased = count(None);
    assert_eq!(unbiased, 4);
    for centre in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        assert_eq!(count(Some(centre)), unbiased, "centre {centre}");
    }
}

#[test]
fn a_saved_posture_with_unusable_numbers_is_ignored_by_the_stretch() {
    let mut broken = saved_posture();
    broken.median.lateral_offset = f32::NAN;
    broken.median.neck_ratio = f32::NAN;
    let mut s = GuidedStretch::new(Some(&broken));
    s.skip();
    let (right, left) = (Frame::of(head_turned(0.4)), Frame::of(head_turned(-0.4)));
    for (i, f) in [&right, &left, &right].into_iter().enumerate() {
        s.update(i as f64, observe(Some(f)));
    }
    assert_eq!(s.progress().unwrap().reps, 3);
    s.skip();
    assert_eq!(s.exercise(), Some(Exercise::ShoulderShrugs));
    let (sit, shrug) = (Frame::of(sitting()), Frame::of(shrugging(0.2)));
    for (t, f) in [(0.0, &sit), (0.25, &sit), (0.5, &shrug), (0.75, &sit)] {
        s.update(t, observe(Some(f)));
    }
    s.update(1.0, observe(Some(&sit)));
    assert_eq!(
        s.progress().unwrap().reps,
        0,
        "the reference was still being taken"
    );
    s.update(1.25, observe(Some(&shrug)));
    s.update(1.5, observe(Some(&sit)));
    assert_eq!(s.progress().unwrap().reps, 1);
}

#[test]
fn a_baseline_that_is_not_a_number_leaves_the_reference_to_be_learned() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut c = ShoulderShrugs::new(Some(bad));
        assert_eq!(c.reference(), None, "{bad}");
        let (sit, shrug) = (Frame::of(sitting()), Frame::of(shrugging(0.2)));
        show(&mut c, 0.0, SHRUG_REFERENCE_S, Some(&sit));
        assert_eq!(c.reference(), None, "{bad}: still taking the reference");
        see(&mut c, SHRUG_REFERENCE_S, Some(&sit));
        assert_eq!(c.reference(), Some(sitting_neck_ratio()), "{bad}");
        assert!(!see(&mut c, 1.25, Some(&shrug)));
        assert!(see(&mut c, 1.5, Some(&sit)), "{bad}");
    }
}

#[test]
fn a_zero_baseline_neck_ratio_neither_panics_nor_counts_ordinary_sitting() {
    let mut c = ShoulderShrugs::new(Some(0.0));
    let (sit, shrug) = (Frame::of(sitting()), Frame::of(shrugging(0.2)));
    assert_eq!(
        show(&mut c, 0.0, 30.0, Some(&sit)) + show(&mut c, 30.0, 60.0, Some(&shrug)),
        0
    );
    assert_eq!(c.reps(), 0);
    assert_eq!(c.reference(), Some(0.0));
}

#[test]
fn frames_that_are_not_full_take_no_part_in_taking_the_reference() {
    let sit = Frame::of(sitting());
    let face_only = Frame::of(hidden(shrugging(0.4), &[lm::LEFT_SHOULDER]));
    let uncertain = Frame::of(hidden(shrugging(0.4), &[lm::NOSE]));
    assert_eq!(face_only.features.mode, FrameMode::FaceOnly);
    assert_eq!(uncertain.features.mode, FrameMode::Uncertain);
    let mut c = ShoulderShrugs::new(None);
    see(&mut c, 0.0, Some(&sit));
    for (t, f) in [(0.25, &face_only), (0.5, &uncertain), (0.75, &face_only)] {
        see(&mut c, t, Some(f));
    }
    assert_eq!(c.reference(), None);
    see(&mut c, 1.0, Some(&sit));
    assert_eq!(c.reference(), Some(sitting_neck_ratio()));
    assert_eq!(c.reps(), 0);
}

#[test]
fn the_reference_second_starts_at_the_first_full_frame_not_the_first_frame() {
    let (sit, shrug) = (Frame::of(sitting()), Frame::of(shrugging(0.2)));
    let uncertain = Frame::of(hidden(sitting(), &[lm::LEFT_EYE]));
    let mut c = ShoulderShrugs::new(None);
    assert_eq!(show(&mut c, 0.0, 5.0, Some(&uncertain)), 0);
    assert_eq!(c.reference(), None);
    for (t, f) in [(5.0, &sit), (5.25, &sit), (5.5, &shrug), (5.75, &sit)] {
        assert!(!see(&mut c, t, Some(f)), "{t}: still learning");
        assert_eq!(c.reference(), None);
    }
    see(&mut c, 6.0, Some(&sit));
    assert_eq!(c.reference(), Some(sitting_neck_ratio()));
    assert_eq!(c.reps(), 0);
    assert!(!see(&mut c, 6.25, Some(&shrug)));
    assert!(see(&mut c, 6.5, Some(&sit)));
}

#[test]
fn the_reference_comes_from_few_frames_when_the_camera_is_slow() {
    let sit = Frame::of(sitting());
    let mut c = ShoulderShrugs::new(None);
    see(&mut c, 0.0, Some(&sit));
    assert_eq!(c.reference(), None);
    see(&mut c, 30.0, Some(&sit));
    assert_eq!(c.reference(), Some(sitting_neck_ratio()));
}

#[test]
fn a_neck_ratio_that_is_not_a_number_is_skipped_everywhere() {
    let sit = Frame::of(sitting());
    let shrug = Frame::of(shrugging(0.2));
    let nan = Frame::of(sitting()).with_features(|f| f.neck_ratio = f32::NAN);
    let infinite = Frame::of(sitting()).with_features(|f| f.neck_ratio = f32::INFINITY);

    let mut learning = ShoulderShrugs::new(None);
    see(&mut learning, 0.0, Some(&sit));
    see(&mut learning, 0.25, Some(&nan));
    see(&mut learning, 0.5, Some(&infinite));
    see(&mut learning, 1.0, Some(&sit));
    assert_eq!(learning.reference(), Some(sitting_neck_ratio()));

    let mut c = ShoulderShrugs::new(Some(sitting_neck_ratio()));
    assert!(!see(&mut c, 0.0, Some(&shrug)));
    assert!(
        !see(&mut c, 0.25, Some(&nan)),
        "NaN between the rise and the return"
    );
    assert!(!see(&mut c, 0.5, Some(&infinite)));
    assert!(see(&mut c, 0.75, Some(&sit)));
    assert_eq!(c.reps(), 1);
}

#[test]
fn shoulders_that_stay_up_or_drop_only_part_way_count_once() {
    let mut c = ShoulderShrugs::new(Some(sitting_neck_ratio()));
    let [high, part_way, sit] = [shrugging(0.2), shrugging(0.09), sitting()].map(Frame::of);
    assert_eq!(show(&mut c, 0.0, 30.0, Some(&high)), 0);
    assert_eq!(show(&mut c, 30.0, 31.0, Some(&part_way)), 0);
    assert_eq!(show(&mut c, 31.0, 32.0, Some(&high)), 0);
    assert_eq!(show(&mut c, 32.0, 40.0, Some(&sit)), 1);
    assert_eq!(c.reps(), 1);
}

#[test]
fn a_pose_just_before_the_minute_is_up_starts_the_minute_again() {
    assert_eq!(WALK_AWAY_S, 60.0);
    let sit = Frame::of(sitting());
    let mut c = StandAndWalk::default();
    assert!(!see(&mut c, 0.0, None));
    assert!(!see(&mut c, 30.0, None));
    assert!(!see(&mut c, 59.9, Some(&sit)));
    assert!(!see(&mut c, 60.0, None));
    assert!(!see(&mut c, 119.9, None));
    assert!(see(&mut c, 120.0, None));
    assert_eq!(c.reps(), 1);
}

#[test]
fn the_walk_is_counted_from_the_first_empty_frame_and_at_sixty_seconds_exactly() {
    let sit = Frame::of(sitting());
    for (gap, counts) in [(59.99, false), (60.0, true), (60.01, true)] {
        let mut c = StandAndWalk::default();
        see(&mut c, 0.0, Some(&sit));
        see(&mut c, 5.0, None);
        assert_eq!(see(&mut c, 5.0 + gap, None), counts, "{gap} s away");
    }
}

#[test]
fn the_walk_counts_once_however_often_the_user_comes_and_goes() {
    let sit = Frame::of(sitting());
    let mut c = StandAndWalk::default();
    assert_eq!(show(&mut c, 0.0, 70.0, None), 1);
    assert_eq!(show(&mut c, 70.0, 80.0, Some(&sit)), 0);
    assert_eq!(show(&mut c, 80.0, 300.0, None), 0);
    assert_eq!(c.reps(), 1);
}

#[test]
fn the_stretch_has_four_steps_each_with_its_own_target() {
    let mut s = GuidedStretch::new(None);
    let mut seen = Vec::new();
    while let Some(p) = s.progress() {
        assert_eq!(p.total, 4);
        assert_eq!(p.reps, 0, "{:?} starts at zero", p.exercise);
        assert_eq!(p.target, p.exercise.target());
        assert_eq!(Some(p.exercise), s.exercise());
        seen.push((p.exercise, p.index));
        s.skip();
    }
    assert_eq!(
        seen,
        [
            (Exercise::ArmRaises, 0),
            (Exercise::NeckTurns, 1),
            (Exercise::ShoulderShrugs, 2),
            (Exercise::StandAndWalk, 3),
        ]
    );
}

#[test]
fn skipping_the_last_exercise_finishes_the_stretch_without_counting_it() {
    let mut s = GuidedStretch::new(None);
    for _ in 0..3 {
        s.skip();
    }
    assert_eq!(s.exercise(), Some(Exercise::StandAndWalk));
    assert!(!s.is_finished());
    s.skip();
    assert!(s.is_finished());
    assert_eq!(s.exercise(), None);
    assert_eq!(s.progress(), None);
    assert_eq!(s.completed(), 0);
}

#[test]
fn nothing_counts_after_the_stretch_is_finished() {
    let mut s = GuidedStretch::new(None);
    for _ in 0..4 {
        s.skip();
    }
    let (up, right) = (Frame::of(arms_up()), Frame::of(head_turned(0.4)));
    for t in 0..400 {
        let seen = match t % 3 {
            0 => None,
            1 => Some(&up),
            _ => Some(&right),
        };
        assert_eq!(s.update(f64::from(t), observe(seen)), None);
    }
    s.skip();
    assert!(s.is_finished());
    assert_eq!(s.progress(), None);
    assert_eq!(s.completed(), 0);
}

#[test]
fn the_walk_ends_the_stretch_and_is_reported_once() {
    let mut s = GuidedStretch::new(None);
    for _ in 0..3 {
        s.skip();
    }
    let events: Vec<_> = (0..400)
        .filter_map(|i| s.update(f64::from(i) * 0.5, Observation::Nobody))
        .collect();
    assert_eq!(events, [StretchEvent::ExerciseDone]);
    assert!(s.is_finished());
    assert_eq!(s.completed(), 1);
}

#[test]
fn skipping_throws_away_the_reps_so_far_and_the_next_exercise_starts_clean() {
    let mut s = GuidedStretch::new(None);
    s.skip();
    let (right, left) = (Frame::of(head_turned(0.4)), Frame::of(head_turned(-0.4)));
    for (i, f) in [&right, &left, &right].into_iter().enumerate() {
        s.update(i as f64, observe(Some(f)));
    }
    assert_eq!(s.progress().unwrap().reps, 3);
    s.skip();
    s.skip();
    assert_eq!(s.exercise(), Some(Exercise::StandAndWalk));
    assert_eq!(s.progress().unwrap().reps, 0);
    assert_eq!(s.completed(), 0);
}

#[test]
fn a_one_frame_dropout_of_both_wrists_does_not_end_a_raise_that_is_still_up() {
    let up = Frame::of(arms_up());
    let both_lost = Frame::of(hidden(arms_up(), &[lm::LEFT_WRIST, lm::RIGHT_WRIST]));
    let down = Frame::of(sitting());
    let mut c = ArmRaises::default();
    show(&mut c, 0.0, 1.0, Some(&up));
    for dropout_at in [1.0, 3.0] {
        assert!(
            !see(&mut c, dropout_at, Some(&both_lost)),
            "a rep counted at {dropout_at} s with both hands still above the head"
        );
        show(&mut c, dropout_at + 0.25, dropout_at + 2.0, Some(&up));
    }
    assert!(see(&mut c, 5.0, Some(&down)));
    assert_eq!(c.reps(), 1, "one raise, however the wrists flickered");
}

#[test]
fn sitting_up_straight_after_slouching_is_not_a_shrug() {
    let mut s = GuidedStretch::new(Some(&saved_posture()));
    s.skip();
    s.skip();
    let mut slouching = sitting();
    for i in [
        lm::NOSE,
        lm::LEFT_EYE,
        lm::RIGHT_EYE,
        lm::LEFT_EAR,
        lm::RIGHT_EAR,
    ] {
        slouching.landmarks[i].y += 0.2 * 200.0;
    }
    let (slouched, upright) = (Frame::of(slouching), Frame::of(sitting()));
    assert!(slouched.features.neck_ratio < sitting_neck_ratio() - 0.15);
    for t in 0..8 {
        s.update(f64::from(t) * FRAME_S, observe(Some(&slouched)));
    }
    for t in 8..16 {
        s.update(f64::from(t) * FRAME_S, observe(Some(&upright)));
    }
    assert_eq!(s.progress().unwrap().reps, 0);
}
