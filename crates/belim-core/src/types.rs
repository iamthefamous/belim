//! Shared geometry and pose types.

/// Number of landmarks the BlazePose landmark model outputs (33 pose + 2 auxiliary + 4 unused).
pub const NUM_MODEL_LANDMARKS: usize = 39;
/// Number of real body landmarks (MediaPipe pose topology).
pub const NUM_POSE_LANDMARKS: usize = 33;

/// MediaPipe's names of the body landmarks, by index. "Left" is the person's left.
pub const LANDMARK_NAMES: [&str; NUM_POSE_LANDMARKS] = [
    "nose",
    "left_eye_inner",
    "left_eye",
    "left_eye_outer",
    "right_eye_inner",
    "right_eye",
    "right_eye_outer",
    "left_ear",
    "right_ear",
    "mouth_left",
    "mouth_right",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_pinky",
    "right_pinky",
    "left_index",
    "right_index",
    "left_thumb",
    "right_thumb",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_heel",
    "right_heel",
    "left_foot_index",
    "right_foot_index",
];

/// Landmark indices used by the app. "Left" is the person's left.
pub mod lm {
    pub const NOSE: usize = 0;
    pub const LEFT_EYE: usize = 2;
    pub const RIGHT_EYE: usize = 5;
    pub const LEFT_EAR: usize = 7;
    pub const RIGHT_EAR: usize = 8;
    pub const LEFT_SHOULDER: usize = 11;
    pub const RIGHT_SHOULDER: usize = 12;
    pub const LEFT_WRIST: usize = 15;
    pub const RIGHT_WRIST: usize = 16;
    /// Auxiliary ROI centre point used for tracking.
    pub const AUX_CENTER: usize = 33;
    /// Auxiliary ROI scale point used for tracking.
    pub const AUX_SCALE: usize = 34;
}

/// Skeleton edges drawn by the preview window.
pub const SKELETON: [(usize, usize); 14] = [
    (0, 2),
    (0, 5),
    (2, 7),
    (5, 8),
    (9, 10),
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (7, 8),
];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point {
    pub x: f32,
    pub y: f32,
}

impl Point {
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }

    pub fn dist(self, o: Point) -> f32 {
        (self.x - o.x).hypot(self.y - o.y)
    }

    pub fn mid(self, o: Point) -> Point {
        Point::new((self.x + o.x) * 0.5, (self.y + o.y) * 0.5)
    }
}

/// One landmark in frame pixels. `z` uses the same scale as `x`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Landmark {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub visibility: f32,
    pub presence: f32,
}

impl Landmark {
    pub fn point(&self) -> Point {
        Point::new(self.x, self.y)
    }
}

/// A detected pose: image landmarks in frame pixels and world landmarks in metres
/// (origin between the hips).
#[derive(Clone, Debug, PartialEq)]
pub struct Pose {
    pub landmarks: [Landmark; NUM_MODEL_LANDMARKS],
    pub world: [[f32; 3]; NUM_MODEL_LANDMARKS],
    /// Pose-present score from the landmark model, 0..1.
    pub score: f32,
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            landmarks: [Landmark::default(); NUM_MODEL_LANDMARKS],
            world: [[0.0; 3]; NUM_MODEL_LANDMARKS],
            score: 0.0,
        }
    }
}

impl Pose {
    pub fn point(&self, i: usize) -> Point {
        self.landmarks[i].point()
    }

    pub fn visible(&self, i: usize, min: f32) -> bool {
        self.landmarks[i].visibility >= min
    }
}

/// Packed RGB8 frame. The buffer is reused between frames.
#[derive(Clone, Debug, Default)]
pub struct RgbFrame {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl RgbFrame {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            data: vec![0; width * height * 3],
        }
    }

    /// Resize the frame, reusing the allocation when it is large enough.
    pub fn resize(&mut self, width: usize, height: usize) {
        self.width = width;
        self.height = height;
        self.data.resize(width * height * 3, 0);
    }

    pub fn from_rgb(width: usize, height: usize, data: Vec<u8>) -> Self {
        assert_eq!(data.len(), width * height * 3, "RGB buffer size mismatch");
        Self {
            width,
            height,
            data,
        }
    }
}
