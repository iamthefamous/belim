//! Vision, features, classification and timing logic for Belim.
//!
//! This crate has no OS, UI or camera dependencies, so everything here is testable with images
//! and scripted label sequences.

pub mod anchors;
pub mod calibration;
pub mod classifier;
pub mod clock;
pub mod detector;
pub mod exercises;
pub mod features;
pub mod imgproc;
pub mod inference;
pub mod landmarks;
pub mod pipeline;
pub mod roi;
pub mod session;
pub mod smoothing;
pub mod temporal;
pub mod types;
pub mod yolo;

/// Display name of the app. Change it here to rename the app everywhere.
pub const APP_NAME: &str = "Belim";
