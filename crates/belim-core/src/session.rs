//! Continuous sitting timer and break reminders.

/// An absence that starts this soon after a break started by hand (or a guided stretch) is that
/// break, not a second one, seconds. It leaves time to finish a sentence, save the work and get
/// up. It is fixed rather than derived from `away_reset_s`, which may be set to 2 hours and has
/// nothing to do with how long getting up takes. Someone who sits on for longer and then leaves
/// takes a new break.
pub const MANUAL_BREAK_GRACE_S: f64 = 5.0 * 60.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BreakConfig {
    /// Remind after this much continuous sitting, seconds.
    pub interval_s: f64,
    /// Being away this long counts as a break and resets the timer, seconds.
    pub away_reset_s: f64,
    /// "Snooze" postpones the reminder by this long, seconds.
    pub snooze_s: f64,
}

impl Default for BreakConfig {
    fn default() -> Self {
        Self {
            interval_s: 45.0 * 60.0,
            away_reset_s: 3.0 * 60.0,
            snooze_s: 10.0 * 60.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SessionEvent {
    /// Time for a break; `sitting_s` is the continuous sitting time.
    BreakDue { sitting_s: f64 },
    /// The user was away long enough to count as a break.
    BreakTaken { started: f64, length_s: f64 },
}

#[derive(Debug)]
pub struct SittingTimer {
    cfg: BreakConfig,
    sitting_since: Option<f64>,
    away_since: Option<f64>,
    next_reminder: Option<f64>,
    /// A reminder has fired and the user has neither taken a break nor snoozed it.
    due: bool,
    /// While frozen, time stands still: it counts as neither sitting nor away.
    frozen_since: Option<f64>,
    /// When the last break started by hand began, until an absence long enough to be a break
    /// has followed it.
    manual_break: Option<f64>,
}

impl SittingTimer {
    pub fn new(cfg: BreakConfig) -> Self {
        Self {
            cfg,
            sitting_since: None,
            away_since: None,
            next_reminder: None,
            due: false,
            frozen_since: None,
            manual_break: None,
        }
    }

    /// Use `cfg` from now on. A new interval reschedules the next reminder from the start of
    /// sitting; otherwise the schedule, including a snooze, stays as it is.
    pub fn set_config(&mut self, cfg: BreakConfig) {
        let interval_changed = cfg.interval_s != self.cfg.interval_s;
        self.cfg = cfg;
        if interval_changed && let Some(start) = self.sitting_since {
            self.next_reminder = Some(start + cfg.interval_s);
            // Still due only if the new interval has passed too, and then the next update
            // reminds again.
            self.due = false;
        }
    }

    pub fn config(&self) -> &BreakConfig {
        &self.cfg
    }

    /// `now`, or the moment time stopped while frozen.
    fn clock(&self, now: f64) -> f64 {
        self.frozen_since.map_or(now, |t| t.min(now))
    }

    /// Continuous sitting time at `now`, seconds.
    pub fn sitting_s(&self, now: f64) -> f64 {
        let now = self.clock(now);
        self.sitting_since.map_or(0.0, |t| (now - t).max(0.0))
    }

    /// Seconds until the next break reminder, if the user is sitting and reminders are on.
    pub fn due_in_s(&self, now: f64) -> Option<f64> {
        let now = self.clock(now);
        self.next_reminder
            .map(|t| (t - now).max(0.0))
            .filter(|s| s.is_finite())
    }

    /// Whether a reminder has fired that the user has not yet acted on.
    pub fn break_due(&self) -> bool {
        self.due
    }

    /// Postpone the reminder that is due. Does nothing when no reminder is due, so it never
    /// brings the next reminder forward.
    pub fn snooze(&mut self, now: f64) {
        if self.due {
            self.due = false;
            self.next_reminder = Some(self.clock(now) + self.cfg.snooze_s);
        }
    }

    /// The user started a break by hand (or a guided stretch) at `now`. Sitting starts again
    /// when they are next seen, and an absence that starts within [`MANUAL_BREAK_GRACE_S`] is
    /// this break, not a second one.
    pub fn start_break(&mut self, now: f64) {
        self.sitting_since = None;
        self.away_since = None;
        self.next_reminder = None;
        self.due = false;
        self.manual_break = Some(self.clock(now));
    }

    /// Stop time while it should count as neither sitting nor away: paused, no camera, or a
    /// guided stretch. Lasts until the next [`SittingTimer::update`].
    pub fn freeze(&mut self, now: f64) {
        self.frozen_since.get_or_insert(now);
    }

    /// Resume after a freeze, moving every timestamp on by the frozen time.
    fn thaw(&mut self, now: f64) {
        let Some(since) = self.frozen_since.take() else {
            return;
        };
        let frozen = (now - since).max(0.0);
        for t in [
            &mut self.sitting_since,
            &mut self.away_since,
            &mut self.next_reminder,
            &mut self.manual_break,
        ]
        .into_iter()
        .flatten()
        {
            *t += frozen;
        }
    }

    /// Feed presence at `now`. Returns at most one event.
    pub fn update(&mut self, now: f64, present: bool) -> Option<SessionEvent> {
        self.thaw(now);
        if !present {
            let since = *self.away_since.get_or_insert(now);
            if now - since < self.cfg.away_reset_s {
                return None;
            }
            let manual = self.manual_break.take();
            self.sitting_since.take()?;
            self.next_reminder = None;
            self.due = false;
            if manual.is_some_and(|started| since - started < MANUAL_BREAK_GRACE_S) {
                return None;
            }
            return Some(SessionEvent::BreakTaken {
                started: since,
                length_s: now - since,
            });
        }
        self.away_since = None;
        let start = *self.sitting_since.get_or_insert(now);
        let due = *self
            .next_reminder
            .get_or_insert(start + self.cfg.interval_s);
        if now >= due {
            // Ignored reminders come back after another full interval, not every frame.
            self.next_reminder = Some(now + self.cfg.interval_s);
            self.due = true;
            return Some(SessionEvent::BreakDue {
                sitting_s: now - start,
            });
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::{Clock, FakeClock};

    const MIN: f64 = 60.0;

    /// Default settings: remind after 45 min, away 3 min is a break, snooze 10 min.
    fn setup() -> (SittingTimer, FakeClock) {
        (
            SittingTimer::new(BreakConfig::default()),
            FakeClock::default(),
        )
    }

    /// Report presence now and then once a second for `seconds`, as the camera loop does.
    fn feed(
        t: &mut SittingTimer,
        clock: &FakeClock,
        seconds: f64,
        present: bool,
    ) -> Vec<SessionEvent> {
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

    fn breaks_taken(events: &[SessionEvent]) -> usize {
        events
            .iter()
            .filter(|e| matches!(e, SessionEvent::BreakTaken { .. }))
            .count()
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn reminds_after_the_interval_and_again_after_another() {
        let (mut t, clock) = setup();
        assert!(feed(&mut t, &clock, 45.0 * MIN - 1.0, true).is_empty());
        assert!(!t.break_due());
        let events = feed(&mut t, &clock, 1.0, true);
        assert!(matches!(events[..], [SessionEvent::BreakDue { .. }]));
        assert!(t.break_due());
        assert!(close(t.due_in_s(clock.now()).unwrap(), 45.0 * MIN));
        assert!(feed(&mut t, &clock, 45.0 * MIN - 1.0, true).is_empty());
        assert_eq!(feed(&mut t, &clock, 1.0, true).len(), 1);
    }

    #[test]
    fn away_for_three_minutes_is_a_break() {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, 20.0 * MIN, true);
        assert!(feed(&mut t, &clock, 3.0 * MIN - 1.0, false).is_empty());
        assert_eq!(breaks_taken(&feed(&mut t, &clock, 1.0, false)), 1);
        assert_eq!(t.sitting_s(clock.now()), 0.0);
        feed(&mut t, &clock, 10.0, true);
        assert!(close(t.sitting_s(clock.now()), 10.0));
    }

    #[test]
    fn snooze_before_a_reminder_changes_nothing() {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, 10.0 * MIN, true);
        let due = t.due_in_s(clock.now()).unwrap();
        assert!(due > 30.0 * MIN);
        t.snooze(clock.now());
        assert_eq!(
            t.due_in_s(clock.now()),
            Some(due),
            "snooze moved the reminder"
        );
        assert!(!t.break_due());
    }

    #[test]
    fn snooze_postpones_a_due_reminder_once() {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, 45.0 * MIN, true);
        assert!(t.break_due());
        t.snooze(clock.now());
        assert!(!t.break_due());
        assert!(close(t.due_in_s(clock.now()).unwrap(), 10.0 * MIN));
        feed(&mut t, &clock, 5.0 * MIN, true);
        t.snooze(clock.now());
        assert!(
            close(t.due_in_s(clock.now()).unwrap(), 5.0 * MIN),
            "a second snooze without a new reminder changes nothing"
        );
        assert!(feed(&mut t, &clock, 5.0 * MIN - 1.0, true).is_empty());
        assert_eq!(feed(&mut t, &clock, 1.0, true).len(), 1);
        assert!(t.break_due());
    }

    #[test]
    fn a_taken_break_clears_the_due_reminder() {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, 45.0 * MIN, true);
        assert!(t.break_due());
        assert_eq!(breaks_taken(&feed(&mut t, &clock, 3.0 * MIN, false)), 1);
        assert!(!t.break_due());
        assert_eq!(t.due_in_s(clock.now()), None);
    }

    #[test]
    fn taking_a_break_then_walking_away_counts_once() {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, 20.0 * MIN, true);
        t.start_break(clock.now());
        assert_eq!(t.sitting_s(clock.now()), 0.0);
        assert!(!t.break_due());
        let events = feed(&mut t, &clock, 5.0 * MIN, false);
        assert_eq!(breaks_taken(&events), 0, "the break was already counted");
        feed(&mut t, &clock, 2.0 * MIN, true);
        assert!(close(t.sitting_s(clock.now()), 2.0 * MIN));
    }

    #[test]
    fn staying_in_view_a_little_after_taking_a_break_then_leaving_counts_once() {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, 20.0 * MIN, true);
        t.start_break(clock.now());
        feed(&mut t, &clock, 20.0, true);
        let events = feed(&mut t, &clock, 3.0 * MIN + 30.0, false);
        assert_eq!(breaks_taken(&events), 0, "the break was already counted");
        assert_eq!(t.sitting_s(clock.now()), 0.0);
        feed(&mut t, &clock, MIN, true);
        assert!(close(t.sitting_s(clock.now()), MIN));
    }

    #[test]
    fn sitting_on_after_taking_a_break_then_leaving_is_a_new_break() {
        let (mut t, clock) = setup();
        t.start_break(clock.now());
        feed(&mut t, &clock, 40.0 * MIN, true);
        let events = feed(&mut t, &clock, 3.0 * MIN + 30.0, false);
        assert_eq!(breaks_taken(&events), 1);
    }

    #[test]
    fn only_an_absence_starting_within_the_grace_is_the_manual_break() {
        for (stayed_s, breaks) in [(MANUAL_BREAK_GRACE_S - 1.0, 0), (MANUAL_BREAK_GRACE_S, 1)] {
            let (mut t, clock) = setup();
            t.start_break(clock.now());
            feed(&mut t, &clock, stayed_s, true);
            let events = feed(&mut t, &clock, 3.0 * MIN, false);
            assert_eq!(breaks_taken(&events), breaks, "left after {stayed_s} s");
        }
    }

    #[test]
    fn a_manual_break_covers_only_the_first_absence_after_it() {
        let (mut t, clock) = setup();
        t.start_break(clock.now());
        feed(&mut t, &clock, 10.0, true);
        assert_eq!(breaks_taken(&feed(&mut t, &clock, 3.0 * MIN, false)), 0);
        feed(&mut t, &clock, 30.0, true);
        assert_eq!(breaks_taken(&feed(&mut t, &clock, 3.0 * MIN, false)), 1);
    }

    #[test]
    fn a_manual_break_spent_away_does_not_swallow_the_next_break() {
        let (mut t, clock) = setup();
        t.start_break(clock.now());
        assert_eq!(breaks_taken(&feed(&mut t, &clock, 4.0 * MIN, false)), 0);
        feed(&mut t, &clock, 30.0, true);
        assert_eq!(breaks_taken(&feed(&mut t, &clock, 10.0 * MIN, false)), 1);
    }

    #[test]
    fn time_frozen_after_a_manual_break_does_not_use_up_its_grace() {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, 20.0 * MIN, true);
        t.start_break(clock.now());
        frozen(&mut t, &clock, 10.0 * MIN);
        feed(&mut t, &clock, MIN, true);
        let events = feed(&mut t, &clock, 3.0 * MIN + 30.0, false);
        assert_eq!(breaks_taken(&events), 0);
    }

    #[test]
    fn taking_a_break_without_leaving_restarts_the_timer() {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, 44.0 * MIN, true);
        t.start_break(clock.now());
        assert!(feed(&mut t, &clock, 44.0 * MIN, true).is_empty());
        assert_eq!(feed(&mut t, &clock, 2.0 * MIN, true).len(), 1);
    }

    #[test]
    fn freeze_keeps_sitting_time_and_never_counts_a_break() {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, 20.0 * MIN, true);
        let now = clock.now();
        let (sitting, due) = (t.sitting_s(now), t.due_in_s(now).unwrap());
        frozen(&mut t, &clock, 10.0 * MIN);
        assert!(close(t.sitting_s(clock.now()), sitting));
        assert!(close(t.due_in_s(clock.now()).unwrap(), due));
        assert!(t.update(clock.now(), true).is_none());
        assert!(close(t.sitting_s(clock.now()), sitting));
        assert!(close(t.due_in_s(clock.now()).unwrap(), due));
        assert!(feed(&mut t, &clock, due - 1.0, true).is_empty());
        assert_eq!(feed(&mut t, &clock, 1.0, true).len(), 1);
    }

    #[test]
    fn time_frozen_while_away_does_not_count_towards_a_break() {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, 20.0 * MIN, true);
        assert!(feed(&mut t, &clock, 2.0 * MIN, false).is_empty());
        frozen(&mut t, &clock, 10.0 * MIN);
        assert!(feed(&mut t, &clock, MIN - 1.0, false).is_empty());
        assert_eq!(breaks_taken(&feed(&mut t, &clock, 1.0, false)), 1);
    }

    #[test]
    fn snooze_while_frozen_counts_from_the_resume() {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, 45.0 * MIN, true);
        frozen(&mut t, &clock, 5.0 * MIN);
        t.snooze(clock.now());
        frozen(&mut t, &clock, 20.0 * MIN);
        assert!(feed(&mut t, &clock, 10.0 * MIN - 1.0, true).is_empty());
        assert_eq!(feed(&mut t, &clock, 1.0, true).len(), 1);
    }

    #[test]
    fn the_same_interval_again_keeps_a_snooze() {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, 45.0 * MIN, true);
        t.snooze(clock.now());
        let due = t.due_in_s(clock.now());
        t.set_config(BreakConfig::default());
        t.set_config(BreakConfig {
            snooze_s: 5.0 * MIN,
            ..BreakConfig::default()
        });
        assert_eq!(t.due_in_s(clock.now()), due);
        assert!(feed(&mut t, &clock, 10.0 * MIN - 1.0, true).is_empty());
        assert_eq!(feed(&mut t, &clock, 1.0, true).len(), 1);
    }

    #[test]
    fn longer_interval_clears_a_due_reminder() {
        let (mut t, clock) = setup();
        feed(&mut t, &clock, 45.0 * MIN, true);
        assert!(t.break_due());
        t.set_config(BreakConfig {
            interval_s: 60.0 * MIN,
            ..BreakConfig::default()
        });
        assert!(!t.break_due());
        assert!(close(t.due_in_s(clock.now()).unwrap(), 15.0 * MIN));
        t.set_config(BreakConfig {
            interval_s: f64::INFINITY,
            ..BreakConfig::default()
        });
        assert!(feed(&mut t, &clock, 120.0 * MIN, true).is_empty());
        assert!(!t.break_due());
    }
}
