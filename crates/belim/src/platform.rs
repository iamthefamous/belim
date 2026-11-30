//! Small OS integrations: opening files, start at login, single instance.

use anyhow::{Context, Result};
use std::fs::File;
use std::path::Path;

/// Reverse-DNS app id (macOS bundle id, Windows AppUserModelID).
pub const APP_ID: &str = "io.github.iamthefamous.belim";

/// Open a file or folder with the OS default handler.
pub fn open_path(path: &Path) {
    #[cfg(target_os = "macos")]
    let cmd = ("open", vec![path.as_os_str().to_owned()]);
    #[cfg(target_os = "windows")]
    let cmd = ("explorer", vec![path.as_os_str().to_owned()]);
    #[cfg(all(unix, not(target_os = "macos")))]
    let cmd = ("xdg-open", vec![path.as_os_str().to_owned()]);
    if let Err(e) = std::process::Command::new(cmd.0).args(cmd.1).spawn() {
        log::warn!("could not open {}: {e}", path.display());
    }
}

/// Holds an exclusive lock on `<data_dir>/belim.lock` for the app's lifetime, so two copies never
/// open the camera at once.
pub struct SingleInstance {
    _file: File,
}

impl SingleInstance {
    pub fn acquire(data_dir: &Path) -> Result<Option<SingleInstance>> {
        std::fs::create_dir_all(data_dir)?;
        let path = data_dir.join("belim.lock");
        let file = File::options()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&path)
            .with_context(|| format!("opening {}", path.display()))?;
        match file.try_lock() {
            Ok(()) => Ok(Some(SingleInstance { _file: file })),
            Err(std::fs::TryLockError::WouldBlock) => Ok(None),
            Err(std::fs::TryLockError::Error(e)) => Err(e.into()),
        }
    }
}

fn auto_launch() -> Result<auto_launch::AutoLaunch> {
    let exe = std::env::current_exe()?;
    let mut b = auto_launch::AutoLaunchBuilder::new();
    b.set_app_name(belim_core::APP_NAME)
        .set_app_path(&exe.to_string_lossy())
        .set_bundle_identifiers(&[APP_ID]);
    Ok(b.build()?)
}

/// Turn start at login on or off. Returns the new state.
pub fn set_start_at_login(on: bool) -> Result<bool> {
    let al = auto_launch()?;
    if on {
        al.enable()?;
    } else if al.is_enabled()? {
        al.disable()?;
    }
    Ok(al.is_enabled()?)
}
