//! Desktop notifications.

use notify_rust::Notification;

/// Show a notification. Failures are logged, never fatal: the tray keeps working without them.
pub fn show(title: &str, body: &str) {
    let mut n = Notification::new();
    n.summary(title)
        .body(body)
        .appname(belim_core::APP_NAME)
        .timeout(notify_rust::Timeout::Milliseconds(8000));
    #[cfg(target_os = "windows")]
    n.app_id(crate::platform::APP_ID);
    #[cfg(all(unix, not(target_os = "macos")))]
    n.icon("belim");
    if let Err(e) = n.show() {
        log::warn!("notification failed: {e}");
    }
}

/// Platform setup that must happen before the first notification.
pub fn init() {
    #[cfg(target_os = "macos")]
    if let Err(e) = notify_rust::set_application(crate::platform::APP_ID) {
        log::warn!("notification app id: {e}");
    }
}
