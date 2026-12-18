//! Native host actions. Dispatch only approved actions on one blocking worker.
//! No model-supplied program names, shell commands, key chords or clipboard.

use rt_protocol::{Action, App, Layout};

#[cfg(target_os = "macos")]
#[path = "macos.rs"]
mod platform;
#[cfg(target_os = "linux")]
#[path = "linux/mod.rs"]
mod platform;
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod platform {
    pub fn available() -> Result<(), String> {
        Err("Live control requires macOS or Linux/X11".into())
    }
    pub fn execute(_: &super::Action) -> Result<String, String> {
        available().map(|_| String::new())
    }
}

/// Check for a desktop session without prompting for permissions or launching apps.
pub use platform::available;

/// Synchronous by design. The caller owns turn cancellation and approval.
pub fn execute(action: &Action) -> Result<String, String> {
    if let Action::TypeText { app, text } = action {
        if !matches!(app, App::Editor | App::Notes) {
            return Err("Only Editor and Notes accept dictation".into());
        }
        if text.is_empty() || text.len() > 4096 || text.chars().any(|c| c.is_control() && c != '\n')
        {
            return Err("Expected 1–4096 bytes of plain text, with optional newlines".into());
        }
    }
    platform::execute(action)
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
    let mut seen = Vec::new();
    for app in windows {
        if !seen.contains(&app) {
            seen.push(app);
        }
    }
    let focus = active.map_or_else(|| "other or none".into(), |app| format!("{app:?}"));
    format!("Supported windows {seen:?}. Foreground {focus}.")
}

/// Cover all columns including the center column on an odd-width display.
fn span(width: u32, layout: Layout) -> (u32, u32) {
    match layout {
        Layout::Left => (0, width / 2),
        Layout::Right => (width / 2, width - width / 2),
        Layout::Maximize => (0, width),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
