//! Camera discovery and capture into a reused RGB frame. Only the worker thread uses this.

use anyhow::{Context, Result, bail, ensure};
use belim_core::imgproc::{downscale_factor, rgb_downscale, yuyv_to_rgb};
use belim_core::types::RgbFrame;
use nokhwa::Camera;
use nokhwa::utils::{
    ApiBackend, CameraFormat, CameraIndex, FrameFormat, RequestedFormat, RequestedFormatType,
    buf_mjpeg_to_rgb, buf_nv12_to_rgb,
};

/// A camera the user can pick.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CameraEntry {
    pub index: u32,
    pub name: String,
}

/// Pixel formats [`Capture::read`] converts, most preferred first. Uncompressed formats come
/// first because they need no decoding.
const FORMATS: [FrameFormat; 4] = [
    FrameFormat::YUYV,
    FrameFormat::NV12,
    FrameFormat::MJPEG,
    FrameFormat::RAWRGB,
];

/// Frame rate asked of the camera. Frames that are not due for processing are dropped
/// unconverted, which costs almost nothing.
const CAMERA_FPS: u32 = 30;

/// Whether the device node delivers video. One webcam often shows up as two nodes, and the
/// second only carries metadata.
#[cfg(target_os = "linux")]
fn can_capture(index: u32) -> bool {
    v4l::Device::new(index as usize)
        .and_then(|d| d.query_caps())
        .is_ok_and(|c| {
            c.capabilities
                .contains(v4l::capability::Flags::VIDEO_CAPTURE)
        })
}

#[cfg(not(target_os = "linux"))]
fn can_capture(_index: u32) -> bool {
    true
}

/// List the cameras that can be opened, ordered by index.
pub fn list() -> Vec<CameraEntry> {
    let infos = match nokhwa::query(ApiBackend::Auto) {
        Ok(v) => v,
        Err(e) => {
            log::warn!("listing cameras: {e}");
            return Vec::new();
        }
    };
    let mut cameras: Vec<CameraEntry> = infos
        .iter()
        .filter_map(|info| {
            let index = info.index().as_index().ok()?;
            let name = info.human_name();
            // V4L2 often reports "Name: Name".
            let name = match name.split_once(": ") {
                Some((a, b)) if a == b => a.to_string(),
                _ => name,
            };
            can_capture(index).then_some(CameraEntry { index, name })
        })
        .collect();
    cameras.sort_by_key(|c| c.index);
    // Tell cameras with the same name apart.
    let names: Vec<String> = cameras.iter().map(|c| c.name.clone()).collect();
    for c in &mut cameras {
        if names.iter().filter(|n| **n == c.name).count() > 1 {
            c.name = format!("{} #{}", c.name, c.index);
        }
    }
    cameras
}

/// Whether [`Capture::read`] can convert this pixel format.
pub fn is_supported(format: FrameFormat) -> bool {
    FORMATS.contains(&format)
}

/// Open camera `index` without starting the stream.
fn device(index: u32) -> Result<Camera> {
    let any = RequestedFormat::with_formats(RequestedFormatType::None, &FORMATS);
    Camera::new(CameraIndex::Index(index), any).with_context(|| format!("opening camera {index}"))
}

/// Every format camera `index` offers, including ones Belim cannot read.
pub fn formats(index: u32) -> Result<Vec<CameraFormat>> {
    let mut formats = device(index)?
        .compatible_camera_formats()
        .context("reading camera formats")?;
    formats.sort_by_key(|f| (f.format(), f.width(), f.height(), f.frame_rate()));
    Ok(formats)
}

/// Pick the capture format: the smallest size that is at least `width` x `height` (or the
/// largest one if none is), then the preferred pixel format, then the rate closest to
/// [`CAMERA_FPS`].
pub fn choose_format(formats: &[CameraFormat], width: u32, height: u32) -> Option<CameraFormat> {
    formats
        .iter()
        .copied()
        .filter(|f| FORMATS.contains(&f.format()))
        .min_by_key(|f| {
            let area = u64::from(f.width()) * u64::from(f.height());
            let size = if f.width() >= width && f.height() >= height {
                (0, area)
            } else {
                (1, u64::MAX - area)
            };
            let preference = FORMATS.iter().position(|x| *x == f.format());
            (size, preference, f.frame_rate().abs_diff(CAMERA_FPS))
        })
}

/// An open, streaming camera. Dropping it stops the stream and turns the camera light off.
pub struct Capture {
    camera: Camera,
    format: CameraFormat,
    name: String,
    /// Integer downscale applied while converting, for cameras that only offer large frames.
    factor: usize,
    /// Full-size decode target for formats that cannot be converted and downscaled in one pass.
    scratch: Vec<u8>,
}

impl Capture {
    /// Open camera `index` and start streaming at about `width` x `height`.
    pub fn open(index: u32, width: u32, height: u32) -> Result<Capture> {
        let mut camera = device(index)?;
        let formats = camera
            .compatible_camera_formats()
            .context("reading camera formats")?;
        let format =
            choose_format(&formats, width, height).context("camera has no supported format")?;
        camera
            .set_camera_requset(RequestedFormat::with_formats(
                RequestedFormatType::Exact(format),
                &FORMATS,
            ))
            .with_context(|| format!("setting camera format {format}"))?;
        camera.open_stream().context("starting camera stream")?;
        // The camera may not accept the request exactly; trust what it reports.
        let format = camera.camera_format();
        let name = camera.info().human_name();
        log::info!("camera {index} ({name}): {format}");
        Ok(Capture {
            camera,
            format,
            name,
            factor: downscale_factor(
                format.width() as usize,
                format.height() as usize,
                width as usize,
                height as usize,
            ),
            scratch: Vec::new(),
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Wait for the next frame. It is converted into `out` when given, and dropped otherwise.
    pub fn read(&mut self, out: Option<&mut RgbFrame>) -> Result<()> {
        let raw = self.camera.frame_raw().context("reading camera frame")?;
        let Some(out) = out else {
            return Ok(());
        };
        let (w, h) = (self.format.width() as usize, self.format.height() as usize);
        match self.format.format() {
            FrameFormat::YUYV => {
                ensure!(raw.len() >= w * h * 2, "camera frame is too short");
                yuyv_to_rgb(&raw, w, h, self.factor, out);
            }
            FrameFormat::RAWRGB => {
                ensure!(raw.len() >= w * h * 3, "camera frame is too short");
                rgb_downscale(&raw, w, h, self.factor, out);
            }
            format @ (FrameFormat::MJPEG | FrameFormat::NV12) => {
                self.scratch.resize(w * h * 3, 0);
                if format == FrameFormat::MJPEG {
                    buf_mjpeg_to_rgb(&raw, &mut self.scratch, false)?;
                } else {
                    buf_nv12_to_rgb(self.format.resolution(), &raw, &mut self.scratch, false)?;
                }
                rgb_downscale(&self.scratch, w, h, self.factor, out);
            }
            other => bail!("unsupported camera format {other}"),
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn format(w: u32, h: u32, f: FrameFormat, fps: u32) -> CameraFormat {
        CameraFormat::new_from(w, h, f, fps)
    }

    #[test]
    fn prefers_smallest_fitting_size_then_uncompressed_then_30_fps() {
        let formats = [
            format(1280, 720, FrameFormat::YUYV, 10),
            format(640, 480, FrameFormat::MJPEG, 30),
            format(640, 480, FrameFormat::YUYV, 15),
            format(640, 480, FrameFormat::YUYV, 30),
            format(320, 240, FrameFormat::YUYV, 30),
        ];
        assert_eq!(
            choose_format(&formats, 640, 480),
            Some(format(640, 480, FrameFormat::YUYV, 30))
        );
    }

    #[test]
    fn falls_back_to_largest_size_and_skips_unknown_formats() {
        let formats = [
            format(160, 120, FrameFormat::YUYV, 30),
            format(320, 240, FrameFormat::MJPEG, 30),
            format(1920, 1080, FrameFormat::GRAY, 30),
        ];
        assert_eq!(
            choose_format(&formats, 640, 480),
            Some(format(320, 240, FrameFormat::MJPEG, 30))
        );
        assert_eq!(
            choose_format(&[format(640, 480, FrameFormat::GRAY, 30)], 640, 480),
            None
        );
    }

    #[test]
    fn a_format_is_supported_exactly_when_it_can_be_chosen() {
        for f in [
            FrameFormat::YUYV,
            FrameFormat::NV12,
            FrameFormat::MJPEG,
            FrameFormat::RAWRGB,
            FrameFormat::GRAY,
            FrameFormat::RAWBGR,
        ] {
            let chosen = choose_format(&[format(640, 480, f, 30)], 640, 480);
            assert_eq!(chosen.is_some(), is_supported(f), "{f}");
        }
    }

    #[test]
    fn no_formats_means_no_choice() {
        assert_eq!(choose_format(&[], 640, 480), None);
    }

    #[test]
    fn the_closest_frame_rate_to_30_wins_among_equal_formats() {
        let formats = [
            format(640, 480, FrameFormat::YUYV, 5),
            format(640, 480, FrameFormat::YUYV, 24),
            format(640, 480, FrameFormat::YUYV, 60),
        ];
        assert_eq!(
            choose_format(&formats, 640, 480),
            Some(format(640, 480, FrameFormat::YUYV, 24))
        );
    }
}
