//! Guided stretch: a short sequence of exercises, each with a small state machine that counts
//! repetitions from the pose landmarks.
//!
//! Image y grows downwards, so "above" means a smaller y. Nothing here assumes the frame is
//! mirrored or not.

use crate::calibration::{Baseline, median_of};
use crate::features::{Features, FrameMode, MIN_VISIBILITY};
use crate::types::{Pose, lm};

/// Arm raises: both wrists must stay above the nose this long, seconds.
pub const ARM_HOLD_S: f64 = 0.5;
/// Neck turns: `lateral_offset` beyond plus or minus this is a turn to that side.
pub const NECK_TURN_OFFSET: f32 = 0.25;
/// Shoulder shrugs: the shoulders must rise more than this, in shoulder widths S...
pub const SHRUG_RISE: f32 = 0.12;
/// ...then come back to less than this above the reference.
pub const SHRUG_BACK: f32 = 0.06;
/// Shoulder shrugs without a saved baseline: the reference is taken over this long, seconds.
pub const SHRUG_REFERENCE_S: f64 = 1.0;
/// Stand up and walk: nobody in view this long, seconds.
pub const WALK_AWAY_S: f64 = 60.0;

/// What the camera saw in one frame.
#[derive(Clone, Copy, Debug)]
pub enum Observation<'a> {
    /// No pose in the frame.
    Nobody,
    /// A pose and the features computed from it.
    Person {
        pose: &'a Pose,
        features: &'a Features,
    },
}

/// The exercises of the guided stretch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exercise {
    ArmRaises,
    NeckTurns,
    ShoulderShrugs,
    StandAndWalk,
}

impl Exercise {
    /// Every exercise, in the order the guided stretch runs them.
    pub const ALL: [Exercise; 4] = [
        Exercise::ArmRaises,
        Exercise::NeckTurns,
        Exercise::ShoulderShrugs,
        Exercise::StandAndWalk,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Exercise::ArmRaises => "Arm raises",
            Exercise::NeckTurns => "Neck turns",
            Exercise::ShoulderShrugs => "Shoulder shrugs",
            Exercise::StandAndWalk => "Stand up and walk",
        }
    }

    /// What to do, in one line.
    pub fn instruction(self) -> &'static str {
        match self {
            Exercise::ArmRaises => {
                "Raise both hands above your head and hold a moment, then lower them."
            }
            Exercise::NeckTurns => {
                "Turn your head slowly to one side, then to the other, 3 times each side."
            }
            Exercise::ShoulderShrugs => "Lift your shoulders toward your ears, then let them drop.",
            Exercise::StandAndWalk => "Stand up and walk around for a minute.",
        }
    }

    /// Repetitions that complete the exercise. A neck turn is one turn to one side.
    pub fn target(self) -> u32 {
        match self {
            Exercise::ArmRaises => 5,
            Exercise::NeckTurns => 6,
            Exercise::ShoulderShrugs => 5,
            Exercise::StandAndWalk => 1,
        }
    }
}

/// Counts the repetitions of one exercise.
pub trait RepCounter: std::fmt::Debug {
    /// Feed one frame seen at `now` (seconds from the [`crate::clock::Clock`]). Returns whether
    /// it finished a repetition.
    fn update(&mut self, now: f64, seen: Observation) -> bool;
    /// Repetitions done so far.
    fn reps(&self) -> u32;
}

fn visible(pose: &Pose, landmarks: &[usize]) -> bool {
    landmarks.iter().all(|&i| pose.visible(i, MIN_VISIBILITY))
}

/// Arm raises: both wrists above the nose for at least [`ARM_HOLD_S`], then both lowered, is one
/// repetition.
///
/// The hold needs the nose and both wrists clearly visible, and any frame without them breaks
/// it. Lowering needs both shoulders clearly visible, with each wrist either seen below both
/// shoulders or gone from view: hands lowered to the sides leave a desk webcam's picture. A wrist
/// gone from view that the model still places above the nose is a raise that went unclear for a
/// frame, not a lowered one.
#[derive(Debug, Default)]
pub struct ArmRaises {
    reps: u32,
    /// When both wrists were first seen above the nose in the current hold.
    up_since: Option<f64>,
    /// The hold lasted long enough, so lowering the arms finishes the repetition.
    raised: bool,
}

impl ArmRaises {
    const WRISTS: [usize; 2] = [lm::LEFT_WRIST, lm::RIGHT_WRIST];

    fn above_nose(pose: &Pose, wrist: usize) -> bool {
        pose.point(wrist).y < pose.point(lm::NOSE).y
    }

    fn arms_up(pose: &Pose) -> bool {
        visible(pose, &[lm::NOSE, lm::LEFT_WRIST, lm::RIGHT_WRIST])
            && Self::WRISTS.iter().all(|&w| Self::above_nose(pose, w))
    }

    fn arms_down(pose: &Pose) -> bool {
        let shoulders = pose
            .point(lm::LEFT_SHOULDER)
            .y
            .max(pose.point(lm::RIGHT_SHOULDER).y);
        let lowered = |w: usize| {
            if pose.visible(w, MIN_VISIBILITY) {
                pose.point(w).y > shoulders
            } else {
                !Self::above_nose(pose, w)
            }
        };
        visible(pose, &[lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER])
            && Self::WRISTS.iter().all(|&w| lowered(w))
    }
}

impl RepCounter for ArmRaises {
    fn update(&mut self, now: f64, seen: Observation) -> bool {
        let pose = match seen {
            Observation::Person { pose, .. } => Some(pose),
            Observation::Nobody => None,
        };
        if pose.is_some_and(Self::arms_up) {
            let since = *self.up_since.get_or_insert(now);
            self.raised |= now - since >= ARM_HOLD_S;
            return false;
        }
        self.up_since = None;
        if self.raised && pose.is_some_and(Self::arms_down) {
            self.raised = false;
            self.reps += 1;
            return true;
        }
        false
    }

    fn reps(&self) -> u32 {
        self.reps
    }
}

/// Neck turns: `lateral_offset` more than [`NECK_TURN_OFFSET`] from the centre is a turn to
/// that side, and only a turn to the other side from the last one counts. Either side may come
/// first, so a mirrored frame counts the same.
///
/// The centre is the `lateral_offset` of the user's saved good posture, so a camera off to one
/// side does not make one way easier to reach; without one it is 0. Needs the nose and both
/// shoulders clearly visible. The eyes and ears are not needed: a turned head hides one of each.
#[derive(Debug, Default)]
pub struct NeckTurns {
    turns: u32,
    centre: f32,
    /// Whether the last counted turn was to the positive side of the centre.
    last_positive: Option<bool>,
}

impl NeckTurns {
    /// `baseline_lateral_offset` is the `lateral_offset` of the user's saved good posture, if
    /// any.
    pub fn new(baseline_lateral_offset: Option<f32>) -> Self {
        Self {
            centre: baseline_lateral_offset
                .filter(|c| c.is_finite())
                .unwrap_or(0.0),
            ..Self::default()
        }
    }
}

impl RepCounter for NeckTurns {
    fn update(&mut self, _now: f64, seen: Observation) -> bool {
        let Observation::Person { pose, features } = seen else {
            return false;
        };
        let offset = features.lateral_offset - self.centre;
        let turned = offset.abs() > NECK_TURN_OFFSET;
        if !turned || !visible(pose, &[lm::NOSE, lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER]) {
            return false;
        }
        let positive = offset > 0.0;
        if self.last_positive == Some(positive) {
            return false;
        }
        self.last_positive = Some(positive);
        self.turns += 1;
        true
    }

    fn reps(&self) -> u32 {
        self.turns
    }
}

/// Shoulder shrugs: the shoulders rising more than [`SHRUG_RISE`] S above the reference, then
/// coming back to less than [`SHRUG_BACK`] S above it, is one repetition.
///
/// The shoulder height is read from `neck_ratio`, (shoulder_mid.y - ear_mid.y) / S. The ears
/// hold still during a shrug, so a rise of 0.12 S lowers it by 0.12, and sitting a little higher
/// or lower in the picture than before does not matter.
///
/// The reference is the `neck_ratio` of the user's saved good posture. Without one, it is the
/// median over the first [`SHRUG_REFERENCE_S`] of the exercise, counted from the first usable
/// frame; shrugs during that second are not counted. Only frames with the face, an ear and both
/// shoulders clearly visible ([`FrameMode::Full`]) are used.
///
/// Slouching lowers `neck_ratio` as much as a shrug does, by dropping the head rather than
/// raising the shoulders. So the return must be made by the shoulders: from the frame that saw
/// the rise to the one that sees the return, they must come down in the picture further than the
/// ears go up. Sitting up straight after a slouch lifts the ears instead and is not counted.
#[derive(Debug)]
pub struct ShoulderShrugs {
    reps: u32,
    reference: Option<f32>,
    /// Without a saved baseline: when taking the reference ends, and what was seen until then.
    learn_until: Option<f64>,
    samples: Vec<f32>,
    /// Where the shoulders and ears were in the frame that saw the rise.
    raised: Option<Heights>,
}

/// Image y, in pixels, of the middle of the shoulders and of the ears.
#[derive(Clone, Copy, Debug)]
struct Heights {
    shoulders: f32,
    ears: f32,
}

impl Heights {
    fn of(pose: &Pose) -> Self {
        let mid = |a, b| pose.point(a).mid(pose.point(b)).y;
        Self {
            shoulders: mid(lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER),
            ears: mid(lm::LEFT_EAR, lm::RIGHT_EAR),
        }
    }
}

impl ShoulderShrugs {
    /// `baseline_neck_ratio` is the `neck_ratio` of the user's saved good posture, if any.
    pub fn new(baseline_neck_ratio: Option<f32>) -> Self {
        Self {
            reps: 0,
            reference: baseline_neck_ratio.filter(|r| r.is_finite()),
            learn_until: None,
            samples: Vec::new(),
            raised: None,
        }
    }

    /// The reference `neck_ratio`, once known.
    pub fn reference(&self) -> Option<f32> {
        self.reference
    }
}

impl RepCounter for ShoulderShrugs {
    fn update(&mut self, now: f64, seen: Observation) -> bool {
        let Observation::Person { pose, features } = seen else {
            return false;
        };
        let neck = features.neck_ratio;
        if features.mode != FrameMode::Full || !neck.is_finite() {
            return false;
        }
        let reference = match self.reference {
            Some(r) => r,
            None => {
                let until = *self.learn_until.get_or_insert(now + SHRUG_REFERENCE_S);
                if now < until {
                    self.samples.push(neck);
                    return false;
                }
                let r = median_of(&mut self.samples);
                self.samples = Vec::new();
                *self.reference.insert(r)
            }
        };
        let rise = reference - neck;
        let Some(up) = self.raised else {
            if rise > SHRUG_RISE {
                self.raised = Some(Heights::of(pose));
            }
            return false;
        };
        if rise >= SHRUG_BACK {
            return false;
        }
        self.raised = None;
        let back = Heights::of(pose);
        let shoulders_down = back.shoulders - up.shoulders;
        let ears_up = up.ears - back.ears;
        if shoulders_down <= ears_up {
            return false;
        }
        self.reps += 1;
        true
    }

    fn reps(&self) -> u32 {
        self.reps
    }
}

/// Stand up and walk: nobody in view for at least [`WALK_AWAY_S`] is the one repetition. Anyone
/// seen in between starts the wait again.
#[derive(Debug, Default)]
pub struct StandAndWalk {
    away_since: Option<f64>,
    done: bool,
}

impl RepCounter for StandAndWalk {
    fn update(&mut self, now: f64, seen: Observation) -> bool {
        if let Observation::Person { .. } = seen {
            self.away_since = None;
            return false;
        }
        let since = *self.away_since.get_or_insert(now);
        if self.done || now - since < WALK_AWAY_S {
            return false;
        }
        self.done = true;
        true
    }

    fn reps(&self) -> u32 {
        u32::from(self.done)
    }
}

/// Where a guided stretch stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StretchProgress {
    pub exercise: Exercise,
    pub reps: u32,
    pub target: u32,
    /// Position of the exercise in the sequence, from 0, and the number of exercises.
    pub index: usize,
    pub total: usize,
}

/// What one frame changed in a guided stretch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StretchEvent {
    /// A repetition was counted and the exercise goes on.
    Rep,
    /// A repetition was counted and it completed the exercise. The next one has started, or
    /// the stretch is finished.
    ExerciseDone,
}

/// The guided stretch: [`Exercise::ALL`] in order, each until it reaches its target or is
/// skipped.
#[derive(Debug)]
pub struct GuidedStretch {
    /// Index in [`Exercise::ALL`] of the exercise in progress; past the end once finished.
    index: usize,
    counter: Box<dyn RepCounter>,
    completed: usize,
    /// The user's saved good posture, if any.
    good: Option<Features>,
}

fn counter(exercise: Exercise, good: Option<&Features>) -> Box<dyn RepCounter> {
    match exercise {
        Exercise::ArmRaises => Box::<ArmRaises>::default(),
        Exercise::NeckTurns => Box::new(NeckTurns::new(good.map(|f| f.lateral_offset))),
        Exercise::ShoulderShrugs => Box::new(ShoulderShrugs::new(good.map(|f| f.neck_ratio))),
        Exercise::StandAndWalk => Box::<StandAndWalk>::default(),
    }
}

impl GuidedStretch {
    /// `baseline` is the user's saved good posture, if any. Neck turns and shoulder shrugs are
    /// measured from it; see [`NeckTurns`] and [`ShoulderShrugs`].
    pub fn new(baseline: Option<&Baseline>) -> Self {
        let good = baseline.map(|b| b.median);
        Self {
            index: 0,
            counter: counter(Exercise::ALL[0], good.as_ref()),
            completed: 0,
            good,
        }
    }

    /// The exercise in progress, or `None` once the stretch is finished.
    pub fn exercise(&self) -> Option<Exercise> {
        Exercise::ALL.get(self.index).copied()
    }

    /// Progress of the exercise in progress, or `None` once the stretch is finished.
    pub fn progress(&self) -> Option<StretchProgress> {
        self.exercise().map(|exercise| StretchProgress {
            exercise,
            reps: self.counter.reps(),
            target: exercise.target(),
            index: self.index,
            total: Exercise::ALL.len(),
        })
    }

    pub fn is_finished(&self) -> bool {
        self.exercise().is_none()
    }

    /// Exercises done to their target, not counting skipped ones.
    pub fn completed(&self) -> usize {
        self.completed
    }

    /// Move on to the next exercise, or finish the stretch after the last one.
    pub fn skip(&mut self) {
        if self.is_finished() {
            return;
        }
        self.index += 1;
        if let Some(exercise) = self.exercise() {
            self.counter = counter(exercise, self.good.as_ref());
        }
    }

    /// Feed one frame seen at `now` to the exercise in progress.
    pub fn update(&mut self, now: f64, seen: Observation) -> Option<StretchEvent> {
        let exercise = self.exercise()?;
        if !self.counter.update(now, seen) {
            return None;
        }
        if self.counter.reps() < exercise.target() {
            return Some(StretchEvent::Rep);
        }
        self.completed += 1;
        self.skip();
        Some(StretchEvent::ExerciseDone)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{Clock, FakeClock};
    use crate::features;
    use crate::types::Landmark;

    /// 4 frames a second, close to the app's 5, and exact in binary so sums of it are too.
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

    /// Sitting upright facing the camera with the hands at chest height: shoulders 200 px apart
    /// at y = 210, ears 100 px above them, wrists 90 px below them.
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

    /// Head turned so the nose is `offset` shoulder widths from the shoulders' middle. The far
    /// eye and ear are hidden.
    fn head_turned(offset: f32) -> Pose {
        let mut pose = sitting();
        pose.landmarks[lm::NOSE].x = 320.0 + offset * 200.0;
        let (eye, ear) = if offset > 0.0 {
            (lm::LEFT_EYE, lm::LEFT_EAR)
        } else {
            (lm::RIGHT_EYE, lm::RIGHT_EAR)
        };
        pose.landmarks[eye].visibility = 0.1;
        pose.landmarks[ear].visibility = 0.1;
        pose
    }

    /// Shoulders raised by `rise` shoulder widths.
    fn shrugging(rise: f32) -> Pose {
        let mut pose = sitting();
        pose.landmarks[lm::LEFT_SHOULDER].y -= rise * 200.0;
        pose.landmarks[lm::RIGHT_SHOULDER].y -= rise * 200.0;
        pose
    }

    fn mirrored(mut pose: Pose) -> Pose {
        for l in pose.landmarks.iter_mut() {
            l.x = 640.0 - l.x;
        }
        pose
    }

    fn hide(mut pose: Pose, landmarks: &[usize]) -> Pose {
        for &i in landmarks {
            pose.landmarks[i].visibility = 0.2;
        }
        pose
    }

    /// Show `pose` (or nobody) to `c` every frame for `seconds`, starting now. Returns the
    /// repetitions finished meanwhile.
    fn hold(c: &mut dyn RepCounter, clock: &FakeClock, pose: Option<&Pose>, seconds: f64) -> u32 {
        let features = pose.map(|p| features::compute(p, 640.0));
        let seen = match (pose, &features) {
            (Some(pose), Some(features)) => Observation::Person { pose, features },
            _ => Observation::Nobody,
        };
        let end = clock.now() + seconds;
        let mut reps = 0;
        while clock.now() < end - 1e-9 {
            reps += u32::from(c.update(clock.now(), seen));
            clock.advance(FRAME_S);
        }
        reps
    }

    #[test]
    fn exercises_run_in_the_planned_order_with_their_targets() {
        let plan: Vec<_> = Exercise::ALL
            .iter()
            .map(|e| (e.name(), e.target()))
            .collect();
        assert_eq!(
            plan,
            [
                ("Arm raises", 5),
                ("Neck turns", 6),
                ("Shoulder shrugs", 5),
                ("Stand up and walk", 1),
            ]
        );
        for e in Exercise::ALL {
            assert!(!e.instruction().is_empty());
        }
    }

    #[test]
    fn an_arm_raise_held_half_a_second_then_lowered_is_one_rep() {
        let (mut c, clock) = (ArmRaises::default(), FakeClock::default());
        assert_eq!(hold(&mut c, &clock, Some(&sitting()), 1.0), 0);
        assert_eq!(hold(&mut c, &clock, Some(&arms_up()), 0.6), 0);
        assert_eq!(hold(&mut c, &clock, Some(&sitting()), 0.2), 1);
        assert_eq!(hold(&mut c, &clock, Some(&sitting()), 2.0), 0);
        assert_eq!(c.reps(), 1);
    }

    #[test]
    fn five_arm_raises_count_five() {
        let (mut c, clock) = (ArmRaises::default(), FakeClock::default());
        for _ in 0..5 {
            hold(&mut c, &clock, Some(&arms_up()), 1.0);
            hold(&mut c, &clock, Some(&sitting()), 1.0);
        }
        assert_eq!(c.reps(), 5);
    }

    #[test]
    fn a_quick_arm_raise_does_not_count() {
        let (mut c, clock) = (ArmRaises::default(), FakeClock::default());
        for _ in 0..3 {
            hold(&mut c, &clock, Some(&arms_up()), 0.4);
            hold(&mut c, &clock, Some(&sitting()), 0.4);
        }
        assert_eq!(c.reps(), 0);
    }

    #[test]
    fn hands_only_at_the_nose_or_one_hand_up_do_not_count() {
        let (mut c, clock) = (ArmRaises::default(), FakeClock::default());
        let mut one_hand = arms_up();
        one_hand.landmarks[lm::RIGHT_WRIST].y = 300.0;
        let mut at_the_nose = arms_up();
        at_the_nose.landmarks[lm::LEFT_WRIST].y = 120.0;
        at_the_nose.landmarks[lm::RIGHT_WRIST].y = 120.0;
        for pose in [one_hand, at_the_nose] {
            hold(&mut c, &clock, Some(&pose), 2.0);
            hold(&mut c, &clock, Some(&sitting()), 1.0);
        }
        assert_eq!(c.reps(), 0);
    }

    #[test]
    fn low_visibility_wrists_or_nose_never_count_as_raised() {
        for hidden in [lm::LEFT_WRIST, lm::RIGHT_WRIST, lm::NOSE] {
            let (mut c, clock) = (ArmRaises::default(), FakeClock::default());
            hold(&mut c, &clock, Some(&hide(arms_up(), &[hidden])), 2.0);
            hold(&mut c, &clock, Some(&sitting()), 1.0);
            assert_eq!(c.reps(), 0, "landmark {hidden} hidden");
        }
    }

    #[test]
    fn a_hold_broken_by_an_unclear_frame_starts_again() {
        let (mut c, clock) = (ArmRaises::default(), FakeClock::default());
        let unclear = hide(arms_up(), &[lm::LEFT_WRIST]);
        for _ in 0..4 {
            hold(&mut c, &clock, Some(&arms_up()), 0.4);
            hold(&mut c, &clock, Some(&unclear), 0.2);
        }
        hold(&mut c, &clock, Some(&sitting()), 1.0);
        assert_eq!(c.reps(), 0);
    }

    #[test]
    fn lowering_needs_both_shoulders_seen_and_no_wrist_seen_at_or_above_them() {
        let (mut c, clock) = (ArmRaises::default(), FakeClock::default());
        hold(&mut c, &clock, Some(&arms_up()), 1.0);
        let shoulders_unclear = hide(sitting(), &[lm::LEFT_SHOULDER]);
        assert_eq!(hold(&mut c, &clock, Some(&shoulders_unclear), 2.0), 0);
        let gone_and_shoulders_unclear = hide(
            sitting(),
            &[lm::LEFT_WRIST, lm::RIGHT_WRIST, lm::RIGHT_SHOULDER],
        );
        assert_eq!(
            hold(&mut c, &clock, Some(&gone_and_shoulders_unclear), 2.0),
            0
        );
        assert_eq!(hold(&mut c, &clock, None, 2.0), 0);
        let mut at_the_shoulders = hide(sitting(), &[lm::RIGHT_WRIST]);
        at_the_shoulders.landmarks[lm::LEFT_WRIST].y = 200.0;
        assert_eq!(hold(&mut c, &clock, Some(&at_the_shoulders), 2.0), 0);
        assert_eq!(hold(&mut c, &clock, Some(&sitting()), 0.2), 1);
    }

    #[test]
    fn hands_dropped_out_of_view_finish_a_raise_while_the_shoulders_are_seen() {
        let (mut c, clock) = (ArmRaises::default(), FakeClock::default());
        let both_gone = hide(sitting(), &[lm::LEFT_WRIST, lm::RIGHT_WRIST]);
        let one_gone = hide(sitting(), &[lm::RIGHT_WRIST]);
        for lowered in [both_gone, one_gone] {
            hold(&mut c, &clock, Some(&arms_up()), 1.0);
            assert_eq!(hold(&mut c, &clock, Some(&lowered), 0.2), 1);
            assert_eq!(hold(&mut c, &clock, Some(&lowered), 2.0), 0);
        }
        assert_eq!(c.reps(), 2);
    }

    #[test]
    fn hands_out_of_view_without_a_hold_first_count_nothing() {
        let (mut c, clock) = (ArmRaises::default(), FakeClock::default());
        let both_gone = hide(sitting(), &[lm::LEFT_WRIST, lm::RIGHT_WRIST]);
        for _ in 0..3 {
            hold(&mut c, &clock, Some(&arms_up()), 0.4);
            hold(&mut c, &clock, Some(&both_gone), 1.0);
        }
        assert_eq!(c.reps(), 0);
    }

    #[test]
    fn neck_turns_count_each_turn_to_the_other_side() {
        let (mut c, clock) = (NeckTurns::default(), FakeClock::default());
        hold(&mut c, &clock, Some(&sitting()), 1.0);
        assert_eq!(hold(&mut c, &clock, Some(&head_turned(0.35)), 1.0), 1);
        hold(&mut c, &clock, Some(&sitting()), 1.0);
        assert_eq!(
            hold(&mut c, &clock, Some(&head_turned(0.35)), 1.0),
            0,
            "the same side twice"
        );
        assert_eq!(hold(&mut c, &clock, Some(&head_turned(-0.35)), 1.0), 1);
        for _ in 0..2 {
            hold(&mut c, &clock, Some(&head_turned(0.35)), 1.0);
            hold(&mut c, &clock, Some(&head_turned(-0.35)), 1.0);
        }
        assert_eq!(c.reps(), 6);
    }

    #[test]
    fn neck_turns_count_the_same_in_a_mirrored_frame() {
        let (mut plain, mut flipped) = (NeckTurns::default(), NeckTurns::default());
        let clock = FakeClock::default();
        for offset in [0.3, -0.3, 0.3, -0.3, 0.1, -0.3] {
            hold(&mut plain, &clock, Some(&head_turned(offset)), 0.6);
            hold(
                &mut flipped,
                &clock,
                Some(&mirrored(head_turned(offset))),
                0.6,
            );
        }
        assert_eq!(plain.reps(), 4);
        assert_eq!(flipped.reps(), 4);
    }

    #[test]
    fn small_turns_or_unclear_nose_and_shoulders_do_not_count() {
        let (mut c, clock) = (NeckTurns::default(), FakeClock::default());
        for offset in [0.2, -0.2, 0.25, -0.25] {
            hold(&mut c, &clock, Some(&head_turned(offset)), 1.0);
        }
        for hidden in [lm::NOSE, lm::LEFT_SHOULDER, lm::RIGHT_SHOULDER] {
            hold(
                &mut c,
                &clock,
                Some(&hide(head_turned(0.4), &[hidden])),
                1.0,
            );
            hold(
                &mut c,
                &clock,
                Some(&hide(head_turned(-0.4), &[hidden])),
                1.0,
            );
        }
        hold(&mut c, &clock, None, 1.0);
        assert_eq!(c.reps(), 0);
    }

    #[test]
    fn neck_turns_are_measured_from_the_saved_posture() {
        let (mut c, clock) = (NeckTurns::new(Some(0.15)), FakeClock::default());
        for offset in [0.35, -0.05] {
            hold(&mut c, &clock, Some(&head_turned(offset)), 1.0);
        }
        assert_eq!(c.reps(), 0, "0.2 either side of the centre");
        for offset in [0.45, -0.15, 0.45] {
            hold(&mut c, &clock, Some(&head_turned(offset)), 1.0);
        }
        assert_eq!(c.reps(), 3);
        let mut from_zero = NeckTurns::new(None);
        for offset in [0.45, -0.15, 0.45] {
            hold(&mut from_zero, &clock, Some(&head_turned(offset)), 1.0);
        }
        assert_eq!(from_zero.reps(), 1);
    }

    fn baseline_neck_ratio() -> f32 {
        features::compute(&sitting(), 640.0).neck_ratio
    }

    fn saved_posture() -> Baseline {
        Baseline::from_single(&features::compute(&sitting(), 640.0))
    }

    #[test]
    fn a_shrug_above_the_saved_posture_and_back_is_one_rep() {
        let mut c = ShoulderShrugs::new(Some(baseline_neck_ratio()));
        let clock = FakeClock::default();
        assert_eq!(hold(&mut c, &clock, Some(&shrugging(0.15)), 1.0), 0);
        assert_eq!(hold(&mut c, &clock, Some(&shrugging(0.08)), 1.0), 0);
        assert_eq!(hold(&mut c, &clock, Some(&sitting()), 0.2), 1);
        for _ in 0..4 {
            hold(&mut c, &clock, Some(&shrugging(0.15)), 0.4);
            hold(&mut c, &clock, Some(&sitting()), 0.4);
        }
        assert_eq!(c.reps(), 5);
    }

    #[test]
    fn a_small_shrug_or_one_seen_without_the_face_does_not_count() {
        let mut c = ShoulderShrugs::new(Some(baseline_neck_ratio()));
        let clock = FakeClock::default();
        hold(&mut c, &clock, Some(&shrugging(0.1)), 1.0);
        hold(&mut c, &clock, Some(&sitting()), 1.0);
        let face_hidden = hide(shrugging(0.2), &[lm::LEFT_EYE]);
        assert_eq!(
            features::compute(&face_hidden, 640.0).mode,
            FrameMode::Uncertain
        );
        hold(&mut c, &clock, Some(&face_hidden), 1.0);
        hold(&mut c, &clock, Some(&sitting()), 1.0);
        hold(&mut c, &clock, None, 1.0);
        assert_eq!(c.reps(), 0);
    }

    #[test]
    fn without_a_saved_posture_the_first_second_is_the_reference() {
        let mut c = ShoulderShrugs::new(None);
        let clock = FakeClock::default();
        hold(&mut c, &clock, None, 3.0);
        assert_eq!(hold(&mut c, &clock, Some(&shrugging(0.05)), 1.0), 0);
        assert_eq!(c.reference(), None);
        hold(&mut c, &clock, Some(&shrugging(0.05)), 0.2);
        let expected = features::compute(&shrugging(0.05), 640.0).neck_ratio;
        assert!((c.reference().unwrap() - expected).abs() < 1e-6);
        assert_eq!(hold(&mut c, &clock, Some(&shrugging(0.2)), 0.4), 0);
        assert_eq!(hold(&mut c, &clock, Some(&shrugging(0.05)), 0.2), 1);
    }

    #[test]
    fn a_shrug_during_the_first_second_without_a_saved_posture_is_not_counted() {
        let mut c = ShoulderShrugs::new(None);
        let clock = FakeClock::default();
        hold(&mut c, &clock, Some(&sitting()), 0.4);
        hold(&mut c, &clock, Some(&shrugging(0.2)), 0.2);
        hold(&mut c, &clock, Some(&sitting()), 0.4);
        assert_eq!(c.reps(), 0);
        assert_eq!(c.reference(), Some(baseline_neck_ratio()));
    }

    #[test]
    fn a_minute_away_is_the_walk() {
        let (mut c, clock) = (StandAndWalk::default(), FakeClock::default());
        assert_eq!(hold(&mut c, &clock, Some(&sitting()), 5.0), 0);
        assert_eq!(hold(&mut c, &clock, None, 60.0), 0);
        assert_eq!(hold(&mut c, &clock, None, FRAME_S), 1);
        assert_eq!(hold(&mut c, &clock, None, 120.0), 0);
        assert_eq!(c.reps(), 1);
    }

    #[test]
    fn coming_back_before_the_minute_starts_the_walk_again() {
        let (mut c, clock) = (StandAndWalk::default(), FakeClock::default());
        hold(&mut c, &clock, None, 50.0);
        hold(&mut c, &clock, Some(&sitting()), FRAME_S);
        assert_eq!(hold(&mut c, &clock, None, 60.0), 0);
        assert_eq!(hold(&mut c, &clock, None, FRAME_S), 1);
    }

    /// Show `pose` (or nobody) to the stretch every frame for `seconds`.
    fn show(s: &mut GuidedStretch, clock: &FakeClock, pose: Option<&Pose>, seconds: f64) {
        let features = pose.map(|p| features::compute(p, 640.0));
        let seen = match (pose, &features) {
            (Some(pose), Some(features)) => Observation::Person { pose, features },
            _ => Observation::Nobody,
        };
        let end = clock.now() + seconds;
        while clock.now() < end - 1e-9 {
            s.update(clock.now(), seen);
            clock.advance(FRAME_S);
        }
    }

    #[test]
    fn a_guided_stretch_runs_every_exercise_in_order() {
        let mut s = GuidedStretch::new(Some(&saved_posture()));
        let clock = FakeClock::default();
        let first = s.progress().unwrap();
        assert_eq!(
            first,
            StretchProgress {
                exercise: Exercise::ArmRaises,
                reps: 0,
                target: 5,
                index: 0,
                total: 4
            }
        );
        for _ in 0..5 {
            show(&mut s, &clock, Some(&arms_up()), 1.0);
            show(&mut s, &clock, Some(&sitting()), 1.0);
        }
        assert_eq!(s.exercise(), Some(Exercise::NeckTurns));
        for _ in 0..3 {
            show(&mut s, &clock, Some(&head_turned(0.4)), 1.0);
            show(&mut s, &clock, Some(&head_turned(-0.4)), 1.0);
        }
        assert_eq!(s.exercise(), Some(Exercise::ShoulderShrugs));
        for _ in 0..5 {
            show(&mut s, &clock, Some(&shrugging(0.2)), 0.6);
            show(&mut s, &clock, Some(&sitting()), 0.6);
        }
        assert_eq!(s.exercise(), Some(Exercise::StandAndWalk));
        assert!(!s.is_finished());
        show(&mut s, &clock, None, 61.0);
        assert!(s.is_finished());
        assert_eq!(s.progress(), None);
        assert_eq!(s.completed(), 4);
    }

    #[test]
    fn each_rep_is_reported_and_the_last_one_completes_the_exercise() {
        let mut s = GuidedStretch::new(None);
        s.skip();
        let turns = [head_turned(0.4), head_turned(-0.4)];
        let turn_features = turns.each_ref().map(|p| features::compute(p, 640.0));
        let mut events = Vec::new();
        for i in 0..6u32 {
            let side = i as usize % 2;
            let seen = Observation::Person {
                pose: &turns[side],
                features: &turn_features[side],
            };
            events.push(s.update(f64::from(i), seen));
            if i < 5 {
                assert_eq!(s.progress().unwrap().reps, i + 1);
            }
        }
        let mut want = vec![Some(StretchEvent::Rep); 5];
        want.push(Some(StretchEvent::ExerciseDone));
        assert_eq!(events, want);
        assert_eq!(s.exercise(), Some(Exercise::ShoulderShrugs));
        assert_eq!(s.progress().unwrap().reps, 0);
    }

    #[test]
    fn skipping_moves_on_without_completing_and_ends_after_the_last() {
        let mut s = GuidedStretch::new(None);
        for (i, exercise) in Exercise::ALL.into_iter().enumerate() {
            let p = s.progress().unwrap();
            assert_eq!((p.exercise, p.index, p.reps), (exercise, i, 0));
            s.skip();
        }
        assert!(s.is_finished());
        assert_eq!(s.completed(), 0);
        s.skip();
        assert!(s.is_finished());
        assert_eq!(s.update(0.0, Observation::Nobody), None);
    }

    #[test]
    fn the_stretch_measures_neck_turns_from_the_saved_posture() {
        let mut good = saved_posture();
        good.median.lateral_offset = 0.15;
        let mut s = GuidedStretch::new(Some(&good));
        s.skip();
        let clock = FakeClock::default();
        for offset in [0.35, -0.05, 0.45, -0.15] {
            show(&mut s, &clock, Some(&head_turned(offset)), 1.0);
        }
        assert_eq!(s.progress().unwrap().reps, 2);
    }

    #[test]
    fn frames_only_feed_the_exercise_in_progress() {
        let mut s = GuidedStretch::new(Some(&saved_posture()));
        let clock = FakeClock::default();
        for _ in 0..3 {
            show(&mut s, &clock, Some(&head_turned(0.4)), 0.6);
            show(&mut s, &clock, Some(&head_turned(-0.4)), 0.6);
            show(&mut s, &clock, Some(&shrugging(0.2)), 0.6);
            show(&mut s, &clock, Some(&sitting()), 0.6);
        }
        show(&mut s, &clock, None, 120.0);
        assert_eq!(s.progress().unwrap().exercise, Exercise::ArmRaises);
        assert_eq!(s.progress().unwrap().reps, 0);
    }
}
