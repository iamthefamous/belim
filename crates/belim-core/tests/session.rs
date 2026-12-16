//! Break reminders as the app sees them: a clock, presence once a second, and the freeze,
//! snooze, break and settings calls the worker makes in between.

use belim_core::clock::{Clock, FakeClock};
use belim_core::session::{BreakConfig, SessionEvent, SittingTimer};

const MIN: f64 = 60.0;

fn setup() -> (SittingTimer, FakeClock) {
    (
        SittingTimer::new(BreakConfig::default()),
        FakeClock::default(),
    )
}

fn with_interval(min: f64) -> BreakConfig {
    BreakConfig {
        interval_s: min * MIN,
        ..BreakConfig::default()
    }
}

/// Report presence now and then once a second for `seconds`, as the camera loop does.
fn feed(t: &mut SittingTimer, clock: &FakeClock, seconds: f64, present: bool) -> Vec<SessionEvent> {
    let mut events: Vec<_> = t.update(clock.now(), present).into_iter().collect();
    let end = clock.now() + seconds;
    while clock.now() < end {
        clock.advance(1.0);
        events.extend(t.update(clock.now(), present));
    }
    events
}

/// The camera is paused or unavailable for `seconds`.
fn frozen(t: &mut SittingTimer, clock: &FakeClock, seconds: f64) {
    t.freeze(clock.now());
    let end = clock.now() + seconds;
    while clock.now() < end {
        clock.advance(1.0);
        t.freeze(clock.now());
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-6
}

fn due_in(t: &SittingTimer, clock: &FakeClock) -> f64 {
    t.due_in_s(clock.now()).expect("a reminder is scheduled")
}

#[test]
fn freezing_while_a_break_is_due_keeps_it_due_and_delays_the_next_reminder() {
    let (mut t, clock) = setup();
    assert_eq!(feed(&mut t, &clock, 45.0 * MIN, true).len(), 1);
    assert!(t.break_due());
    frozen(&mut t, &clock, 10.0 * MIN);
    assert!(t.break_due());
    assert!(close(due_in(&t, &clock), 45.0 * MIN));
    assert!(t.update(clock.now(), true).is_none(), "no repeat on resume");
    assert!(t.break_due());
    assert!(feed(&mut t, &clock, 45.0 * MIN - 1.0, true).is_empty());
    assert_eq!(feed(&mut t, &clock, 1.0, true).len(), 1);
}

#[test]
fn time_stands_still_while_frozen_however_late_it_is_read() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 20.0 * MIN, true);
    let (sitting, due) = (t.sitting_s(clock.now()), due_in(&t, &clock));
    t.freeze(clock.now());
    for later in [1.0, 60.0, 3600.0] {
        let at = clock.now() + later;
        assert!(close(t.sitting_s(at), sitting));
        assert!(close(t.due_in_s(at).unwrap(), due));
    }
}

#[test]
fn freezing_across_the_interval_boundary_does_not_fire_early() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 44.0 * MIN, true);
    frozen(&mut t, &clock, 30.0 * MIN);
    assert!(!t.break_due());
    assert!(close(due_in(&t, &clock), MIN));
    assert!(t.update(clock.now(), true).is_none());
    assert!(feed(&mut t, &clock, MIN - 1.0, true).is_empty());
    let events = feed(&mut t, &clock, 1.0, true);
    let [SessionEvent::BreakDue { sitting_s }] = events[..] else {
        panic!("expected one reminder, got {events:?}");
    };
    assert!(close(sitting_s, 45.0 * MIN), "{sitting_s} s");
}

#[test]
fn snooze_during_a_freeze_does_not_count_down_until_the_resume() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 45.0 * MIN, true);
    frozen(&mut t, &clock, 5.0 * MIN);
    t.snooze(clock.now());
    assert!(!t.break_due());
    frozen(&mut t, &clock, 20.0 * MIN);
    assert!(close(due_in(&t, &clock), 10.0 * MIN));
    t.update(clock.now(), true);
    assert!(close(due_in(&t, &clock), 10.0 * MIN));
}

#[test]
fn freezing_twice_in_a_row_is_one_freeze() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 10.0 * MIN, true);
    t.freeze(clock.now());
    clock.advance(5.0 * MIN);
    t.freeze(clock.now());
    clock.advance(5.0 * MIN);
    t.update(clock.now(), true);
    assert!(close(t.sitting_s(clock.now()), 10.0 * MIN));
    assert!(close(due_in(&t, &clock), 35.0 * MIN));
}

#[test]
fn every_freeze_is_undone_by_the_update_after_it() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 10.0 * MIN, true);
    frozen(&mut t, &clock, 7.0 * MIN);
    feed(&mut t, &clock, 5.0 * MIN, true);
    frozen(&mut t, &clock, 3.0 * MIN);
    t.update(clock.now(), true);
    assert!(close(t.sitting_s(clock.now()), 15.0 * MIN));
    assert!(close(due_in(&t, &clock), 30.0 * MIN));
}

#[test]
fn freezing_before_anyone_sat_down_changes_nothing() {
    let (mut t, clock) = setup();
    frozen(&mut t, &clock, 10.0 * MIN);
    assert_eq!(t.sitting_s(clock.now()), 0.0);
    assert_eq!(t.due_in_s(clock.now()), None);
    assert!(t.update(clock.now(), true).is_none());
    assert_eq!(t.sitting_s(clock.now()), 0.0);
    assert!(close(due_in(&t, &clock), 45.0 * MIN));
}

#[test]
fn a_break_is_measured_without_the_time_frozen_in_the_middle() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 20.0 * MIN, true);
    assert!(feed(&mut t, &clock, MIN, false).is_empty());
    frozen(&mut t, &clock, 10.0 * MIN);
    let events = feed(&mut t, &clock, 2.0 * MIN, false);
    let [SessionEvent::BreakTaken { length_s, .. }] = events[..] else {
        panic!("expected one break, got {events:?}");
    };
    assert!(close(length_s, 3.0 * MIN), "{length_s} s");
}

#[test]
fn starting_a_break_while_a_reminder_is_due_clears_it() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 45.0 * MIN, true);
    assert!(t.break_due());
    t.start_break(clock.now());
    assert!(!t.break_due());
    assert_eq!(t.due_in_s(clock.now()), None);
    assert_eq!(t.sitting_s(clock.now()), 0.0);
    assert!(
        feed(&mut t, &clock, 45.0 * MIN - 1.0, true).is_empty(),
        "the next reminder is a full interval after the user is seen again"
    );
    assert_eq!(feed(&mut t, &clock, 1.0, true).len(), 1);
}

#[test]
fn starting_a_break_while_frozen_counts_sitting_from_the_resume() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 20.0 * MIN, true);
    frozen(&mut t, &clock, 10.0 * MIN);
    t.start_break(clock.now());
    assert!(t.update(clock.now(), true).is_none());
    assert_eq!(t.sitting_s(clock.now()), 0.0);
    assert!(close(due_in(&t, &clock), 45.0 * MIN));
}

#[test]
fn starting_a_break_with_nobody_sitting_is_harmless() {
    let (mut t, clock) = setup();
    t.start_break(clock.now());
    assert!(!t.break_due());
    assert_eq!(t.due_in_s(clock.now()), None);
    assert!(feed(&mut t, &clock, 10.0, false).is_empty());
    feed(&mut t, &clock, 10.0, true);
    assert!(close(t.sitting_s(clock.now()), 10.0));
}

#[test]
fn a_short_walk_does_not_clear_a_due_reminder() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 45.0 * MIN, true);
    assert!(feed(&mut t, &clock, 2.0 * MIN, false).is_empty());
    feed(&mut t, &clock, 1.0, true);
    assert!(t.break_due());
}

#[test]
fn a_break_taken_while_a_reminder_is_due_clears_it() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 45.0 * MIN, true);
    assert!(t.break_due());
    let events = feed(&mut t, &clock, 3.0 * MIN, false);
    assert!(matches!(events[..], [SessionEvent::BreakTaken { .. }]));
    assert!(!t.break_due());
    assert_eq!(t.due_in_s(clock.now()), None);
}

#[test]
fn a_break_after_a_snooze_starts_everything_over() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 45.0 * MIN, true);
    t.snooze(clock.now());
    let events = feed(&mut t, &clock, 3.0 * MIN, false);
    assert!(matches!(events[..], [SessionEvent::BreakTaken { .. }]));
    assert!(!t.break_due());
    assert_eq!(t.due_in_s(clock.now()), None);
    t.update(clock.now(), true);
    assert!(close(due_in(&t, &clock), 45.0 * MIN));
}

#[test]
fn snooze_only_acts_on_a_reminder_that_has_fired() {
    for sat in 0..=100 {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, f64::from(sat) * MIN, true);
        let before = due_in(&t, &clock);
        assert_eq!(t.break_due(), sat >= 45, "{sat} min");
        t.snooze(clock.now());
        let after = due_in(&t, &clock);
        let expected = if sat >= 45 { 10.0 * MIN } else { before };
        assert!(close(after, expected), "{sat} min: {before} -> {after}");
        assert!(!t.break_due());
    }
}

#[test]
fn interval_off_never_reminds() {
    let mut t = SittingTimer::new(BreakConfig {
        interval_s: f64::INFINITY,
        ..BreakConfig::default()
    });
    let clock = FakeClock::default();
    assert!(feed(&mut t, &clock, 24.0 * 60.0 * MIN, true).is_empty());
    assert!(!t.break_due());
    assert_eq!(t.due_in_s(clock.now()), None);
    assert!(close(t.sitting_s(clock.now()), 24.0 * 60.0 * MIN));
    t.snooze(clock.now());
    assert_eq!(t.due_in_s(clock.now()), None);
    frozen(&mut t, &clock, 60.0 * MIN);
    assert!(t.update(clock.now(), true).is_none());
    assert_eq!(t.due_in_s(clock.now()), None);
    assert!(close(t.sitting_s(clock.now()), 24.0 * 60.0 * MIN));
}

#[test]
fn interval_off_still_counts_breaks_taken() {
    let mut t = SittingTimer::new(BreakConfig {
        interval_s: f64::INFINITY,
        ..BreakConfig::default()
    });
    let clock = FakeClock::default();
    feed(&mut t, &clock, 100.0 * MIN, true);
    let events = feed(&mut t, &clock, 3.0 * MIN, false);
    assert!(matches!(events[..], [SessionEvent::BreakTaken { .. }]));
}

#[test]
fn turning_reminders_on_after_a_long_sit_reminds_at_once() {
    let mut t = SittingTimer::new(BreakConfig {
        interval_s: f64::INFINITY,
        ..BreakConfig::default()
    });
    let clock = FakeClock::default();
    feed(&mut t, &clock, 100.0 * MIN, true);
    t.set_config(with_interval(45.0));
    assert!(!t.break_due());
    let events = feed(&mut t, &clock, 1.0, true);
    let [SessionEvent::BreakDue { sitting_s }] = events[..] else {
        panic!("expected one reminder, got {events:?}");
    };
    assert!(sitting_s >= 100.0 * MIN);
    assert!(t.break_due());
}

#[test]
fn a_shorter_interval_while_a_reminder_is_due_reminds_again_on_the_next_update() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 50.0 * MIN, true);
    assert!(t.break_due());
    t.set_config(with_interval(30.0));
    assert!(!t.break_due());
    assert!(matches!(
        feed(&mut t, &clock, 1.0, true)[..],
        [SessionEvent::BreakDue { .. }]
    ));
    assert!(t.break_due());
}

#[test]
fn changing_the_interval_while_frozen_counts_from_the_resume() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 20.0 * MIN, true);
    frozen(&mut t, &clock, 10.0 * MIN);
    t.set_config(with_interval(30.0));
    assert!(!t.break_due());
    assert!(close(due_in(&t, &clock), 10.0 * MIN));
    assert!(t.update(clock.now(), true).is_none());
    assert!(close(t.sitting_s(clock.now()), 20.0 * MIN));
    assert!(close(due_in(&t, &clock), 10.0 * MIN));
    assert!(feed(&mut t, &clock, 10.0 * MIN - 1.0, true).is_empty());
    assert_eq!(feed(&mut t, &clock, 1.0, true).len(), 1);
}

#[test]
fn an_interval_already_passed_while_frozen_reminds_on_the_resume() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 20.0 * MIN, true);
    frozen(&mut t, &clock, 10.0 * MIN);
    t.set_config(with_interval(15.0));
    assert_eq!(due_in(&t, &clock), 0.0);
    assert!(
        !t.break_due(),
        "nothing is due until the user is seen again"
    );
    let event = t.update(clock.now(), true);
    assert!(matches!(event, Some(SessionEvent::BreakDue { .. })));
    assert!(t.break_due());
}

#[test]
fn changing_the_interval_with_nobody_sitting_is_remembered() {
    let (mut t, clock) = setup();
    t.set_config(with_interval(30.0));
    assert_eq!(t.config().interval_s, 30.0 * MIN);
    assert_eq!(t.due_in_s(clock.now()), None);
    assert!(feed(&mut t, &clock, 30.0 * MIN - 1.0, true).is_empty());
    assert_eq!(feed(&mut t, &clock, 1.0, true).len(), 1);
}

#[test]
fn a_new_interval_after_a_snooze_counts_from_the_start_of_sitting() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 45.0 * MIN, true);
    t.snooze(clock.now());
    t.set_config(with_interval(60.0));
    assert!(close(due_in(&t, &clock), 15.0 * MIN));
    assert!(feed(&mut t, &clock, 15.0 * MIN - 1.0, true).is_empty());
    assert_eq!(feed(&mut t, &clock, 1.0, true).len(), 1);
}

#[test]
fn going_back_to_the_first_interval_is_a_real_change_too() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 10.0 * MIN, true);
    t.set_config(with_interval(60.0));
    assert!(close(due_in(&t, &clock), 50.0 * MIN));
    t.set_config(with_interval(45.0));
    assert!(close(due_in(&t, &clock), 35.0 * MIN));
}

#[test]
fn the_same_interval_keeps_a_due_reminder_due_and_does_not_repeat_it() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 45.0 * MIN, true);
    assert!(t.break_due());
    let due = t.due_in_s(clock.now());
    t.set_config(with_interval(45.0));
    assert!(t.break_due());
    assert_eq!(t.due_in_s(clock.now()), due);
    assert!(feed(&mut t, &clock, 45.0 * MIN - 1.0, true).is_empty());
    assert_eq!(feed(&mut t, &clock, 1.0, true).len(), 1);
}

#[test]
fn changing_only_the_away_length_keeps_a_due_reminder_due() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 45.0 * MIN, true);
    assert!(t.break_due());
    let due = t.due_in_s(clock.now());
    t.set_config(BreakConfig {
        away_reset_s: 10.0 * MIN,
        ..BreakConfig::default()
    });
    assert!(t.break_due());
    assert_eq!(t.due_in_s(clock.now()), due);
    assert!(t.update(clock.now(), true).is_none());
    assert!(t.break_due());
}

#[test]
fn changing_only_the_snooze_length_keeps_a_due_reminder_and_the_next_snooze_uses_it() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 45.0 * MIN, true);
    t.set_config(BreakConfig {
        snooze_s: 5.0 * MIN,
        ..BreakConfig::default()
    });
    assert!(t.break_due());
    t.snooze(clock.now());
    assert!(!t.break_due());
    assert!(close(due_in(&t, &clock), 5.0 * MIN));
}

#[test]
fn a_new_away_length_applies_to_an_absence_already_under_way() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 20.0 * MIN, true);
    assert!(feed(&mut t, &clock, 2.0 * MIN, false).is_empty());
    t.set_config(BreakConfig {
        away_reset_s: 5.0 * MIN,
        ..BreakConfig::default()
    });
    assert!(feed(&mut t, &clock, 3.0 * MIN - 1.0, false).is_empty());
    assert!(matches!(
        feed(&mut t, &clock, 1.0, false)[..],
        [SessionEvent::BreakTaken { .. }]
    ));

    let (mut t, clock) = setup();
    feed(&mut t, &clock, 20.0 * MIN, true);
    assert!(feed(&mut t, &clock, 2.0 * MIN, false).is_empty());
    t.set_config(BreakConfig {
        away_reset_s: MIN,
        ..BreakConfig::default()
    });
    assert!(matches!(
        feed(&mut t, &clock, 1.0, false)[..],
        [SessionEvent::BreakTaken { .. }]
    ));
}

#[test]
fn the_same_interval_with_reminders_off_changes_nothing() {
    let off = BreakConfig {
        interval_s: f64::INFINITY,
        ..BreakConfig::default()
    };
    let mut t = SittingTimer::new(off);
    let clock = FakeClock::default();
    feed(&mut t, &clock, 100.0 * MIN, true);
    t.set_config(off);
    assert_eq!(t.due_in_s(clock.now()), None);
    assert!(!t.break_due());
    assert!(feed(&mut t, &clock, 100.0 * MIN, true).is_empty());
}

#[test]
fn the_same_interval_while_frozen_keeps_the_schedule_and_the_freeze() {
    let (mut t, clock) = setup();
    feed(&mut t, &clock, 20.0 * MIN, true);
    frozen(&mut t, &clock, 10.0 * MIN);
    t.set_config(with_interval(45.0));
    assert!(close(due_in(&t, &clock), 25.0 * MIN));
    assert!(close(t.sitting_s(clock.now()), 20.0 * MIN));
    assert!(t.update(clock.now(), true).is_none());
    assert!(close(due_in(&t, &clock), 25.0 * MIN));
}
