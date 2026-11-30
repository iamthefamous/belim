//! One Euro filter for landmark jitter (Casiez et al., CHI 2012).
//!
//! Velocity is measured in ROI sides per second, so the parameters do not depend on resolution.

use crate::types::{NUM_MODEL_LANDMARKS, Pose};
use std::f32::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OneEuroParams {
    /// Cutoff frequency at rest, Hz. Lower = smoother but laggier when still.
    pub min_cutoff: f32,
    /// How fast the cutoff rises with speed. Higher = less lag when moving.
    pub beta: f32,
    /// Cutoff for the velocity estimate, Hz.
    pub d_cutoff: f32,
}

impl Default for OneEuroParams {
    fn default() -> Self {
        Self {
            min_cutoff: 1.0,
            beta: 5.0,
            d_cutoff: 1.0,
        }
    }
}

fn alpha(cutoff: f32, dt: f32) -> f32 {
    let tau = 1.0 / (2.0 * PI * cutoff);
    1.0 / (1.0 + tau / dt)
}

#[derive(Clone, Copy, Debug, Default)]
struct Channel {
    x: f32,
    dx: f32,
}

#[derive(Debug)]
pub struct LandmarkFilter {
    params: OneEuroParams,
    state: [[Channel; 2]; NUM_MODEL_LANDMARKS],
    last_t: Option<f64>,
}

impl LandmarkFilter {
    pub fn new(params: OneEuroParams) -> Self {
        Self {
            params,
            state: [[Channel::default(); 2]; NUM_MODEL_LANDMARKS],
            last_t: None,
        }
    }

    pub fn reset(&mut self) {
        self.last_t = None;
    }

    /// Smooth x and y of every landmark in place. `scale` is the pose size in pixels.
    pub fn apply(&mut self, t: f64, scale: f32, pose: &mut Pose) {
        let p = self.params;
        let Some(last) = self.last_t.filter(|&l| t > l) else {
            for (s, l) in self.state.iter_mut().zip(&pose.landmarks) {
                s[0] = Channel { x: l.x, dx: 0.0 };
                s[1] = Channel { x: l.y, dx: 0.0 };
            }
            self.last_t = Some(t);
            return;
        };
        let dt = (t - last) as f32;
        self.last_t = Some(t);
        let a_d = alpha(p.d_cutoff, dt);
        let scale = scale.max(1.0);
        for (s, l) in self.state.iter_mut().zip(pose.landmarks.iter_mut()) {
            for (ch, v) in s.iter_mut().zip([&mut l.x, &mut l.y]) {
                let dx = (*v - ch.x) / dt;
                ch.dx += a_d * (dx - ch.dx);
                let cutoff = p.min_cutoff + p.beta * ch.dx.abs() / scale;
                ch.x += alpha(cutoff, dt) * (*v - ch.x);
                *v = ch.x;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduces_jitter_and_follows_steps() {
        let mut f = LandmarkFilter::new(OneEuroParams::default());
        let mut pose = Pose::default();
        let mut max_dev: f32 = 0.0;
        for i in 0..50 {
            pose.landmarks[0].x = 100.0 + if i % 2 == 0 { 2.0 } else { -2.0 };
            f.apply(i as f64 * 0.2, 300.0, &mut pose);
            if i > 10 {
                max_dev = max_dev.max((pose.landmarks[0].x - 100.0).abs());
            }
        }
        assert!(max_dev < 1.5, "jitter not reduced: {max_dev}");
        for i in 50..80 {
            pose.landmarks[0].x = 200.0;
            f.apply(i as f64 * 0.2, 300.0, &mut pose);
        }
        assert!(
            (pose.landmarks[0].x - 200.0).abs() < 1.0,
            "step not followed"
        );
    }
}
