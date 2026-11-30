//! Time source. All timing logic takes seconds from a [`Clock`] so tests can fast-forward.

use std::cell::Cell;
use std::time::Instant;

pub trait Clock {
    /// Monotonic seconds since an arbitrary start.
    fn now(&self) -> f64;
}

/// Real monotonic clock.
#[derive(Debug, Clone, Copy)]
pub struct SystemClock {
    start: Instant,
}

impl Default for SystemClock {
    fn default() -> Self {
        Self {
            start: Instant::now(),
        }
    }
}

impl Clock for SystemClock {
    fn now(&self) -> f64 {
        self.start.elapsed().as_secs_f64()
    }
}

/// Manually advanced clock for tests.
#[derive(Debug, Default)]
pub struct FakeClock {
    t: Cell<f64>,
}

impl FakeClock {
    pub fn advance(&self, seconds: f64) {
        self.t.set(self.t.get() + seconds);
    }
}

impl Clock for FakeClock {
    fn now(&self) -> f64 {
        self.t.get()
    }
}
