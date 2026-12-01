//! Continuous sitting timer and break reminders.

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
}

impl SittingTimer {
    pub fn new(cfg: BreakConfig) -> Self {
        Self {
            cfg,
            sitting_since: None,
            away_since: None,
            next_reminder: None,
        }
    }

    pub fn set_config(&mut self, cfg: BreakConfig) {
        self.cfg = cfg;
        if let Some(start) = self.sitting_since {
            self.next_reminder = Some(start + cfg.interval_s);
        }
    }

    pub fn config(&self) -> &BreakConfig {
        &self.cfg
    }

    /// Continuous sitting time at `now`, seconds.
    pub fn sitting_s(&self, now: f64) -> f64 {
        self.sitting_since.map_or(0.0, |t| (now - t).max(0.0))
    }

    /// Seconds until the next break reminder, if the user is sitting and reminders are on.
    pub fn due_in_s(&self, now: f64) -> Option<f64> {
        self.next_reminder
            .map(|t| (t - now).max(0.0))
            .filter(|s| s.is_finite())
    }

    /// Postpone the current reminder.
    pub fn snooze(&mut self, now: f64) {
        self.next_reminder = Some(now + self.cfg.snooze_s);
    }

    /// The user started a break by hand (or a guided stretch): restart the timer.
    pub fn reset(&mut self, now: f64) {
        self.sitting_since = Some(now);
        self.away_since = None;
        self.next_reminder = Some(now + self.cfg.interval_s);
    }

    /// Feed presence at `now`. Returns at most one event.
    pub fn update(&mut self, now: f64, present: bool) -> Option<SessionEvent> {
        if !present {
            let since = *self.away_since.get_or_insert(now);
            if self.sitting_since.is_some() && now - since >= self.cfg.away_reset_s {
                self.sitting_since = None;
                self.next_reminder = None;
                return Some(SessionEvent::BreakTaken {
                    started: since,
                    length_s: now - since,
                });
            }
            return None;
        }
        self.away_since = None;
        let start = *self.sitting_since.get_or_insert(now);
        let due = *self
            .next_reminder
            .get_or_insert(start + self.cfg.interval_s);
        if now >= due {
            // Ignored reminders come back after another full interval, not every frame.
            self.next_reminder = Some(now + self.cfg.interval_s);
            return Some(SessionEvent::BreakDue {
                sitting_s: now - start,
            });
        }
        None
    }
}
