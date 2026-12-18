//! Native host actions. Dispatch only approved actions on one blocking worker.
//! No model-supplied program names, shell commands, key chords or clipboard.

#[cfg(any(target_os = "macos", test))]
mod ax_policy;
mod controls;
mod desktop_file;
pub use desktop_file::DesktopFile;
mod insertion;
mod lifetime;
mod visual;
mod windows;
pub use controls::{clear_controls, describe_control, prepare_control, summarize_inspection};
pub use controls::{WindowControls, WindowPress};
pub use insertion::{insert_approved, prepare_insertion, Insertion};
pub use lifetime::{process_revoked, revoke_process};
use std::{
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};
pub use visual::VisualScene;
use windows::VisibleWindow;
pub use windows::WindowSession;

struct Guard<'a> {
    cancelled: &'a AtomicBool,
    deadline: Instant,
}

impl Guard<'_> {
    fn check(&self) -> Result<(), String> {
        if self.cancelled.load(Ordering::Acquire) || process_revoked() {
            return Err("Desktop request cancelled".into());
        }
        #[cfg(target_os = "macos")]
        {
            // AX scans can perform thousands of guard checks. Sample the
            // console at most once per 8 ms on each blocking host thread.
            thread_local! {static LAST: std::cell::Cell<Option<Instant>>=const { std::cell::Cell::new(None) };}
            if LAST
                .get()
                .is_none_or(|at| at.elapsed() >= Duration::from_millis(8))
            {
                if let Err(error) = interactive_session() {
                    revoke_process();
                    return Err(error);
                }
                LAST.set(Some(Instant::now()));
            }
        }
        if Instant::now() >= self.deadline {
            return Err("Desktop request timed out. Check the app before retrying".into());
        }
        Ok(())
    }
}

use rt_protocol::{Action, App, Layout};

#[cfg(target_os = "macos")]
#[path = "macos.rs"]
mod platform;
#[cfg(target_os = "linux")]
#[path = "linux/mod.rs"]
mod platform;
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod platform {
    pub(super) fn visible(_: &super::Guard) -> Result<Vec<super::VisibleWindow>, String> {
        available().map(|_| Vec::new())
    }
    pub(super) fn operate_visible(
        _: &super::VisibleWindow,
        _: Option<super::Layout>,
        _: &super::Guard,
    ) -> Result<(), String> {
        available()
    }
    pub fn available() -> Result<(), String> {
        Err("Live control requires macOS or Linux/X11".into())
    }
    pub(super) fn preflight() -> Result<(), String> {
        available()
    }
    pub(super) struct Identity;
    pub(super) fn scan_visible(
        _: &super::VisibleWindow,
        _: &super::Guard,
        _: &mut super::controls::Scan<'_>,
    ) -> Result<(), String> {
        available()
    }
    pub(super) fn press_visible(
        _: &super::VisibleWindow,
        _: &super::controls::Control,
        _: &dyn Fn() -> Result<(), String>,
        _: &super::Guard,
    ) -> Result<(), String> {
        available()
    }
    pub(super) struct Destination;
    pub(super) fn reserve(
        _: super::App,
        _: &std::hash::RandomState,
        _: &super::Guard,
    ) -> Result<Destination, String> {
        available().map(|_| Destination)
    }
    pub(super) fn commit(
        _: super::App,
        _: &str,
        _: Destination,
        _: &std::hash::RandomState,
        _: &super::Guard,
    ) -> Result<(), String> {
        available()
    }
    pub(super) fn press(
        _: super::App,
        _: &super::controls::Control,
        _: &dyn Fn() -> Result<(), String>,
    ) -> Result<(), String> {
        available()
    }
    pub(super) fn scan(
        _: super::App,
        _: &super::Guard,
        _: &mut super::controls::Scan<'_>,
    ) -> Result<(), String> {
        available()
    }
    pub(super) fn execute(_: &super::Action, _: &super::Guard) -> Result<String, String> {
        available().map(|_| String::new())
    }
    pub(super) struct WindowPin;
    pub(super) fn execute_tracked(
        _: &super::Action,
        _: Option<WindowPin>,
        _: &super::Guard,
    ) -> Result<(String, Option<WindowPin>), String> {
        available().map(|_| (String::new(), None))
    }
}

/// Check for a desktop session without prompting for permissions or launching apps.
pub use platform::available;
#[cfg(target_os = "macos")]
pub use platform::interactive_session;

/// Check native session and accessibility availability without launching apps,
/// prompting for permissions, or disclosing any window data.
pub fn accessibility_preflight() -> Result<(), String> {
    available()?;
    platform::preflight()
}

/// Explicit GUI smoke check. Opens or focuses Calculator and reads supported
/// controls, without activating any of them or sending data to a model.
pub fn calculator_smoke() -> Result<String, String> {
    accessibility_preflight()?;
    let app = App::Calculator;
    execute(&Action::OpenApp { app })?;
    let inspected = execute(&Action::InspectUi { app });
    clear_controls();
    let detail = inspected?;
    let data: serde_json::Value = serde_json::from_str(&detail).map_err(|e| e.to_string())?;
    if data["controls"].as_array().is_none_or(|c| c.is_empty()) {
        return Err("Calculator opened but exposed no supported buttons. Check Accessibility access and choose the basic layout.".into());
    }
    Ok(format!(
        "Calculator opened. {} No control activated.",
        summarize_inspection(&detail)
    ))
}

/// Synchronous by design. The caller owns turn cancellation and approval.
pub fn execute(action: &Action) -> Result<String, String> {
    execute_cancellable(action, &AtomicBool::new(false))
}

pub const WINDOW_CHANGED_MESSAGE: &str =
    "I couldn’t verify the same window. Say “List my windows” and choose a window number.";

/// Native identity kept only by the local controller. Neither the planner
/// nor a client can mint, inspect or duplicate these single-use receipts.
pub struct WindowPin {
    issued: Instant,
    target: NativeTarget,
}

// Chrome is a separate signed capability. In particular a Browser receipt
// on macOS belongs to Safari and can never authorize a Chrome follow-up.
enum NativeTarget {
    Named(App, Box<platform::WindowPin>),
    #[cfg(target_os = "macos")]
    Chrome(Box<platform::ChromePin>),
}

impl WindowPin {
    pub fn expired(&self) -> bool {
        self.issued.elapsed() > Duration::from_secs(30)
    }
}

/// Track a named window command under the same guard as its native action.
/// A successful launch with no identifiable window remains a successful
/// launch. Callers must require a receipt for every dependent placement.
pub fn execute_tracked(
    action: &Action,
    prior: Option<WindowPin>,
    cancelled: &AtomicBool,
) -> Result<(String, Option<WindowPin>), String> {
    let guard = action_guard(action, cancelled);
    guard.check()?;
    if prior.as_ref().is_some_and(WindowPin::expired) {
        return Err(WINDOW_CHANGED_MESSAGE.into());
    }
    if let Action::Chrome { mode } = *action {
        if matches!(mode, rt_protocol::ChromeMode::Follow(_)) != prior.is_some() {
            return Err(WINDOW_CHANGED_MESSAGE.into());
        }
        #[cfg(not(target_os = "macos"))]
        return Err("Google Chrome window control requires the Mac app.".into());
        #[cfg(target_os = "macos")]
        {
            let previous = match prior.map(|p| p.target) {
                Some(NativeTarget::Chrome(target)) => Some(*target),
                Some(_) => return Err(WINDOW_CHANGED_MESSAGE.into()),
                None => None,
            };
            clear_controls();
            let (detail, pin) = platform::tracked_chrome(mode, previous, &guard)?;
            guard.check()?;
            return Ok((
                detail,
                pin.map(|target| WindowPin {
                    issued: Instant::now(),
                    target: NativeTarget::Chrome(Box::new(target)),
                }),
            ));
        }
    }
    let app = match *action {
        Action::OpenApp { app } | Action::FocusApp { app } if prior.is_none() => app,
        Action::SnapWindow { app, .. } => app,
        _ => return Err(WINDOW_CHANGED_MESSAGE.into()),
    };
    clear_controls();
    let previous = match prior.map(|p| p.target) {
        Some(NativeTarget::Named(named, target)) if named == app => Some(*target),
        Some(_) => return Err(WINDOW_CHANGED_MESSAGE.into()),
        None => None,
    };
    let (detail, next) = platform::execute_tracked(action, previous, &guard)?;
    guard.check()?;
    Ok((
        detail,
        next.map(|target| WindowPin {
            issued: Instant::now(),
            target: NativeTarget::Named(app, Box::new(target)),
        }),
    ))
}

fn action_guard<'a>(action: &Action, cancelled: &'a AtomicBool) -> Guard<'a> {
    Guard {
        cancelled,
        deadline: Instant::now()
            + Duration::from_secs(if matches!(action, Action::Chrome { .. }) {
                6
            } else {
                3
            }),
    }
}

pub fn execute_cancellable(action: &Action, cancelled: &AtomicBool) -> Result<String, String> {
    let guard = action_guard(action, cancelled);
    guard.check()?;
    match action {
        Action::Look { .. }
        | Action::Point { .. }
        | Action::DesktopFile { .. }
        | Action::ListWindows
        | Action::FocusWindow { .. }
        | Action::MinimizeWindow { .. }
        | Action::PlaceWindow { .. }
        | Action::InspectWindow { .. }
        | Action::PressControl { .. } => {
            return Err("Window commands require a foreground controller.".into())
        }
        Action::InspectUi { app } => return controls::inspect(*app, &guard),
        Action::ActivateControl { app, handle } => return controls::activate(*app, handle, &guard),
        Action::PressNamedControl { .. } => {
            return Err("Select and approve a specific control first.".into())
        }
        Action::DescribeDesktop => (),
        _ => clear_controls(),
    }
    if let Action::TypeText { app, text } = action {
        // Compatibility for callers with their own immediate authorization.
        // Interactive approvals must reserve *before* displaying the prompt.
        insertion::validate(*app, text)?;
        return insert_approved(action, prepare_insertion(*app, cancelled)?, cancelled);
    }
    platform::execute(action, &guard)
}

const APPS: [App; 6] = [
    App::Browser,
    App::Editor,
    App::Calculator,
    App::Files,
    App::Terminal,
    App::Notes,
];

/// No titles, URLs, paths, accessibility contents or untrusted client strings.
fn describe(windows: impl Iterator<Item = App>, active: Option<App>) -> String {
    let focus = active.map_or_else(|| "other or none".into(), |app| format!("{app:?}"));
    format!("{} Foreground {focus}.", describe_windows(windows))
}

fn describe_windows(windows: impl Iterator<Item = App>) -> String {
    let mut seen = Vec::new();
    for app in windows {
        if !seen.contains(&app) {
            seen.push(app);
        }
    }
    format!("Supported windows {seen:?}.")
}

/// Cover all columns including the center column on an odd-width display.
fn span(width: u32, layout: Layout) -> (u32, u32) {
    match layout {
        Layout::Left | Layout::TopLeft | Layout::BottomLeft => (0, width / 2),
        Layout::Right | Layout::TopRight | Layout::BottomRight => (width / 2, width - width / 2),
        Layout::Maximize => (0, width),
    }
}

fn vertical_span(height: u32, layout: Layout) -> (u32, u32) {
    match layout {
        Layout::TopLeft | Layout::TopRight => (0, height / 2),
        Layout::BottomLeft | Layout::BottomRight => (height / 2, height - height / 2),
        Layout::Left | Layout::Right | Layout::Maximize => (0, height),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cancelled_before_os_access() {
        let flag = AtomicBool::new(true);
        for action in [
            Action::DescribeDesktop,
            Action::InspectUi { app: App::Notes },
            Action::OpenApp { app: App::Terminal },
            Action::ActivateControl {
                app: App::Editor,
                handle: "fake".into(),
            },
        ] {
            assert!(execute_cancellable(&action, &flag)
                .unwrap_err()
                .contains("cancelled"));
        }
    }

    #[test]
    fn no_guessed_handles_or_control_characters() {
        assert!(describe_control(App::Editor, &"a".repeat(32)).is_err());
        assert!(execute(&Action::ActivateControl {
            app: App::Browser,
            handle: "forged".into()
        })
        .is_err());
        assert!(!controls::safe_label("abc\n"));
        assert!(!controls::safe_label("foo\u{202e}bar"));
        assert!(!controls::safe_label(&"x".repeat(97)));
        assert_eq!(
            summarize_inspection(r#"{"controls":[{"label":"private"}]}"#),
            "Found 1 supported control."
        );
    }

    #[test]
    fn rejects_unsafe_input_before_any_desktop_access() {
        for app in [App::Terminal, App::Files, App::Calculator, App::Browser] {
            assert!(execute(&Action::TypeText {
                app,
                text: "hello".into()
            })
            .unwrap_err()
            .contains("dictation"));
        }
        for text in ["", "a\t", "b\x1b", "a\r", "a\0", &"x".repeat(4097)] {
            assert!(execute(&Action::TypeText {
                app: App::Editor,
                text: text.into()
            })
            .unwrap_err()
            .contains("plain text"));
        }
    }

    #[test]
    fn odd_layout_has_no_seam() {
        for width in 2..4096 {
            let (x, left) = span(width, Layout::Left);
            let (right, rest) = span(width, Layout::Right);
            assert_eq!((x, left), (0, right));
            assert_eq!((x, right + rest), span(width, Layout::Maximize));
            assert_eq!(span(width, Layout::TopLeft), (x, left));
            assert_eq!(span(width, Layout::BottomLeft), (x, left));
            assert_eq!(span(width, Layout::TopRight), (right, rest));
            assert_eq!(span(width, Layout::BottomRight), (right, rest));
            assert_eq!(vertical_span(width, Layout::TopRight), (x, left));
            assert_eq!(vertical_span(width, Layout::BottomLeft), (right, rest));
            assert_eq!(vertical_span(width, Layout::Right), (0, width));
        }
    }

    #[test]
    fn summary_deduplicates_apps() {
        let list = [App::Browser, App::Editor, App::Browser];
        assert_eq!(
            describe(list.into_iter(), None),
            "Supported windows [Browser, Editor]. Foreground other or none."
        );
    }
}
