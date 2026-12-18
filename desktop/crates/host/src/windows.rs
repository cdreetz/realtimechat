//! Short-lived window references for a single local controller. The display
//! names are untrusted OS metadata. They never select a program to execute.
use super::{clear_controls, platform, Action, Guard, Layout};
use serde_json::{json, Value};
use std::{
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

const LIFETIME: Duration = Duration::from_secs(30);
const STALE: &str = "That window is no longer available. Say list my windows to refresh.";
const NEED_LIST: &str = "Say list my windows first.";
const AMBIGUOUS: &str = "More than one window matches. Say list my windows, then choose a number.";
const LIMIT: usize = 16;

#[derive(Clone, Debug)]
pub(super) struct VisibleWindow {
    pub id: u32,
    pub pid: u32,
    pub owner: String,
    pub focused: bool,
}

impl VisibleWindow {
    pub(super) fn valid(&self) -> bool {
        self.id != 0 && (1..=i32::MAX as u32).contains(&self.pid) && valid_label(&self.owner)
    }
    fn same_as(&self, other: &Self) -> bool {
        self.id == other.id && self.pid == other.pid && self.owner == other.owner
    }
}

fn valid_label(label: &str) -> bool {
    !label.is_empty()
        && label.len() <= 128
        && label.trim() == label
        && label.chars().any(char::is_alphanumeric)
        && label
            .chars()
            .all(|c| c.is_alphanumeric() || " ._-&+()'’".contains(c))
}

fn normalized(label: &str) -> String {
    label
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn description(layout: Layout) -> &'static str {
    match layout {
        Layout::Left => "the left",
        Layout::Right => "the right",
        Layout::TopLeft => "the top left",
        Layout::TopRight => "the top right",
        Layout::BottomLeft => "the bottom left",
        Layout::BottomRight => "the bottom right",
        Layout::Maximize => "the full work area",
    }
}

#[derive(Clone, Default)]
pub struct WindowSession {
    list: Option<(Instant, Vec<VisibleWindow>)>,
    last: Option<(Instant, VisibleWindow)>,
}

impl WindowSession {
    /// Send only display data to this session's local panel. Numbering is
    /// pinned to the last explicit list, independent of stacking order.
    pub fn rows(&self) -> Value {
        let entries: Vec<_> = self
            .list
            .iter()
            .flat_map(|(_, items)| items)
            .enumerate()
            .map(|(i, window)| {
                json!({
                    "number":i+1, "owner":window.owner, "focused":window.focused,
                })
            })
            .collect();
        json!(entries)
    }

    fn remember_list(&mut self, windows: Vec<VisibleWindow>, now: Instant) -> String {
        let mut result = String::new();
        let mut saved = Vec::new();
        for item in windows {
            let focus = if item.focused { " (focused)" } else { "" };
            let line = format!("{}. {}{}", saved.len() + 1, item.owner, focus);
            // Bound the reply so the engine's 512-character cap never
            // truncates a number or leaves an unshown window addressable.
            if saved.len() >= LIMIT || result.len() + line.len() > 456 {
                result.push_str(" · More windows available by app name.");
                break;
            }
            if !result.is_empty() {
                result.push_str(" · ");
            }
            result.push_str(&line);
            saved.push(item);
        }
        self.last = None;
        self.list = Some((now, saved));
        if result.is_empty() {
            return "No visible app windows found.".into();
        }
        result
    }

    fn resolve<'a>(
        &self,
        name: &str,
        windows: &'a [VisibleWindow],
        now: Instant,
    ) -> Result<&'a VisibleWindow, String> {
        let current = |issued: &Instant| {
            now.checked_duration_since(*issued)
                .is_some_and(|age| age <= LIFETIME)
        };
        let known = if name == "it" {
            let (_, window) = self
                .last
                .as_ref()
                .filter(|(when, _)| current(when))
                .ok_or("Which app should I move?")?;
            window
        } else if let Some(number) = name
            .strip_prefix("window ")
            .filter(|s| s.bytes().all(|b| b.is_ascii_digit()))
        {
            let (_, list) = self
                .list
                .as_ref()
                .filter(|(when, _)| current(when))
                .ok_or(NEED_LIST)?;
            number
                .parse::<usize>()
                .ok()
                .filter(|v| v.to_string() == number)
                .and_then(|v| v.checked_sub(1))
                .and_then(|index| list.get(index))
                .ok_or("Choose a number from the current window list.")?
        } else {
            if !valid_label(name) {
                return Err("Use an app name or a number from the current window list.".into());
            }
            let label = normalized(name);
            let mut matches = windows.iter().filter(|w| normalized(&w.owner) == label);
            let first = matches
                .next()
                .ok_or("No matching visible window. Say list my windows to see available apps.")?;
            if matches.next().is_some() {
                return Err(AMBIGUOUS.into());
            }
            return Ok(first);
        };
        windows
            .iter()
            .find(|w| w.same_as(known))
            .ok_or_else(|| STALE.into())
    }

    fn current(guard: &Guard) -> Result<Vec<VisibleWindow>, String> {
        guard.check()?;
        let mut windows = platform::visible(guard)?;
        guard.check()?;
        windows.retain(VisibleWindow::valid);
        let mut seen = std::collections::HashSet::new();
        if windows.iter().any(|w| !seen.insert(w.id)) {
            return Err("The window list changed. Try again.".into());
        }
        Ok(windows)
    }

    pub fn inspect(
        &self,
        name: &str,
        cancelled: &AtomicBool,
    ) -> Result<super::WindowControls, String> {
        let guard = Guard {
            cancelled,
            deadline: Instant::now() + Duration::from_secs(3),
        };
        let windows = Self::current(&guard)?;
        let window = self.resolve(name, &windows, Instant::now())?;
        super::WindowControls::capture(window, &guard)
    }

    /// Runs under the existing host gate. The controller adopts the new
    /// snapshot only if this operation is still current at completion.
    pub fn execute(
        mut self,
        action: &Action,
        cancelled: &AtomicBool,
    ) -> Result<(String, Self), String> {
        let guard = Guard {
            cancelled,
            deadline: Instant::now() + Duration::from_secs(3),
        };
        guard.check()?;
        if !action.uses_window_session() || action.uses_window_controls() {
            return Err("Not a visible window command.".into());
        }
        clear_controls();
        let windows = Self::current(&guard)?;
        let now = Instant::now();
        let (name, layout) = match action {
            Action::ListWindows => return Ok((self.remember_list(windows, now), self)),
            Action::MinimizeWindow { target } => {
                let window = self.resolve(target, &windows, now)?;
                guard.check()?;
                platform::minimize_visible(window, &guard)?;
                guard.check()?;
                // The old list includes a window that is now hidden. Never
                // let a later pronoun or number resolve against that list.
                return Ok((format!("Minimized {}.", window.owner), Self::default()));
            }
            Action::FocusWindow { target } => (target, None),
            Action::PlaceWindow { target, layout } => (target, Some(*layout)),
            _ => unreachable!(),
        };
        let window = self.resolve(name, &windows, now)?;
        guard.check()?;
        platform::operate_visible(window, layout, &guard)?;
        guard.check()?;
        self.last = Some((Instant::now(), window.clone()));
        let detail = match layout {
            Some(layout) => format!("Moved {} to {}.", window.owner, description(layout)),
            None => format!("Focused {}.", window.owner),
        };
        Ok((detail, self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn item(id: u32, owner: &str) -> VisibleWindow {
        VisibleWindow {
            id,
            pid: 42,
            owner: owner.to_string(),
            focused: id == 11,
        }
    }

    #[test]
    fn numbers_track_identity_across_focus_changes_and_do_not_select_replacements() {
        let now = Instant::now();
        let mut state = WindowSession::default();
        let mut windows = [item(11, "Slack"), item(12, "Slack")];
        state.remember_list(windows.to_vec(), now);
        assert_eq!(
            state.rows(),
            json!([
                {"owner":"Slack","number":1,"focused":true},
                {"owner":"Slack","number":2,"focused":false}
            ])
        );
        windows.reverse();
        windows[0].focused = true;
        windows[1].focused = false;
        assert_eq!(
            state.resolve("slack", &windows, now).unwrap_err(),
            AMBIGUOUS
        );
        assert_eq!(state.resolve("window 2", &windows, now).unwrap().id, 12);
        state.last = Some((now, windows[0].clone()));
        assert_eq!(state.resolve("it", &windows, now).unwrap().id, 12);
        for changed in [
            item(13, "Slack"),
            item(12, "Other"),
            VisibleWindow {
                pid: 99,
                ..item(12, "Slack")
            },
        ] {
            for key in ["window 2", "it"] {
                assert_eq!(
                    state
                        .resolve(key, std::slice::from_ref(&changed), now)
                        .unwrap_err(),
                    STALE
                );
            }
        }
        let expired = now + LIFETIME + Duration::from_millis(1);
        assert!(state.resolve("it", &windows, expired).is_err());
        assert_eq!(
            state.resolve("window 1", &windows, expired).unwrap_err(),
            NEED_LIST
        );
    }

    #[test]
    fn list_bounds_and_exact_owner_validation() {
        let now = Instant::now();
        let mut state = WindowSession::default();
        let windows: Vec<_> = (1..=20).map(|id| item(id, "Example")).collect();
        let detail = state.remember_list(windows.clone(), now);
        assert!(detail.contains("More windows"));
        assert_eq!(state.rows().as_array().unwrap().len(), LIMIT);
        for key in ["window 0", "window 01", "window 17", "window 2000"] {
            assert!(state.resolve(key, &windows, now).is_err());
        }
        let long = (1..=20).map(|id| item(id, &"é".repeat(64))).collect();
        assert!(state.remember_list(long, now).len() < 512);
        assert_eq!(state.rows().as_array().unwrap().len(), 3);
        assert!(state.resolve("window 4", &windows, now).is_err());
        for invalid in [
            "",
            "..",
            " app",
            "app\n",
            "/a/file",
            "app\u{202e}x",
            "<b>app</b>",
        ] {
            assert!(!item(11, invalid).valid());
        }
        let target = [item(21, "Visual Studio Code")];
        assert!(state.resolve("visual  studio code", &target, now).is_ok());
        assert!(state.resolve("code", &target, now).is_err());
    }

    #[test]
    fn cancelled_list_stops_before_platform_access() {
        let error = WindowSession::default()
            .execute(&Action::ListWindows, &AtomicBool::new(true))
            .err();
        assert_eq!(error.as_deref(), Some("Desktop request cancelled"));
    }
}
