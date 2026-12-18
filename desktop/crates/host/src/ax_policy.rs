//! AX ownership rules independent of Apple frameworks, also tested on Linux.
use super::App;
use std::{
    hash::{BuildHasher, RandomState},
    path::Path,
};

/// Only the helper's own packaged launcher can be the controller. A shell
/// parent or another copy of the same bundle must not qualify.
pub(super) fn is_launcher(helper: &Path, parent: &Path) -> bool {
    helper.is_absolute()
        && helper.ends_with("Contents/Helpers/realtime-desktop")
        && helper
            .ancestors()
            .nth(2)
            .is_some_and(|contents| contents.join("MacOS/RealtimeDesktop") == parent)
}

/// Keep the first two distinct owners, even when unsupported. The second
/// can supply context behind our panel but must never satisfy a focus check.
#[derive(Default)]
pub(super) struct Foreground {
    first: Option<(i32, Option<App>)>,
    next: Option<(i32, Option<App>)>,
}

impl Foreground {
    pub(super) fn observe(&mut self, pid: i32, app: Option<App>) {
        if self.first.get_or_insert((pid, app)).0 != pid && self.next.is_none() {
            self.next = Some((pid, app));
        }
    }

    pub(super) fn matches(&self, app: App, expected_pid: Option<i32>) -> bool {
        self.first.is_some_and(|(pid, name)| {
            name == Some(app) && expected_pid.is_none_or(|expected| expected == pid)
        })
    }

    pub(super) fn summary(
        &self,
        windows: impl Iterator<Item = App>,
        launcher: Option<i32>,
    ) -> String {
        if launcher.is_some_and(|pid| self.first == Some((pid, None))) {
            let names = super::describe_windows(windows);
            return match self.next {
                Some((_, Some(app))) => {
                    format!("{names} Foreground controller. {app:?} is directly behind it.")
                }
                _ => format!("{names} Foreground controller."),
            };
        }
        super::describe(windows, self.first.and_then(|(_, app)| app))
    }
}

/// A background app may lack a focused window while the user approves.
/// A failed accessibility read must never redirect an operation to another window.
pub(super) fn select_window<T, E>(
    focused: Result<Option<T>, E>,
    main: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    match focused? {
        Some(window) => Ok(window),
        None => main(),
    }
}

/// AXWindow points through a sheet or drawer to its owning window.
/// AXTopLevelUIElement points at the sheet or drawer itself in that case.
pub(super) fn belongs_to<T: PartialEq>(
    pid: i32,
    owner: i32,
    expected: &T,
    window: &T,
    top_level: &T,
) -> bool {
    pid > 0 && owner == pid && window == expected && top_level == expected
}

/// Only in-window controls with a fixed AXPress action. Keep the native
/// variants distinct so a role change invalidates an existing approval.
pub(super) fn press_role(role: &str) -> Option<&'static str> {
    Some(match role {
        "AXButton" => "button",
        "AXCheckBox" => "checkbox",
        "AXRadioButton" => "radio",
        "AXSwitch" => "switch",
        "AXMenuButton" => "menu button",
        "AXPopUpButton" => "pop-up button",
        _ => return None,
    })
}

/// Prefer the title. An absent or unusable title permits the description,
/// but a failed read could hide a different name. Only a best-effort
/// planner inspection can fall back after that failure.
pub(super) fn button_label<E>(
    strict: bool,
    mut read: impl FnMut(&'static str) -> Result<Option<String>, E>,
) -> Result<Option<String>, E> {
    for key in ["AXTitle", "AXDescription"] {
        match read(key) {
            Ok(Some(label)) if super::controls::safe_label(&label) => return Ok(Some(label)),
            Err(error) if strict => return Err(error),
            _ => (),
        }
    }
    Ok(None)
}

/// Prefer the viewport to the first page of an entire scrolling collection.
/// Only an unsupported attribute permits fallback. An empty viewport and a
/// failed read must never expose controls from the unfiltered children.
pub(super) fn children_for<T, E>(
    role: &str,
    mut load: impl FnMut(&'static str) -> Result<Option<T>, E>,
) -> Result<Option<(&'static str, T)>, E> {
    let keys: &[&str] = match role {
        "AXMenuBar" | "AXMenu" | "AXMenuItem" | "AXMenuBarItem" => return Ok(None),
        "AXTable" | "AXOutline" => &["AXVisibleRows", "AXVisibleChildren", "AXChildren"],
        "AXScrollArea" | "AXList" | "AXBrowser" => &["AXVisibleChildren", "AXChildren"],
        _ => &["AXChildren"],
    };
    for &key in keys {
        if let Some(children) = load(key)? {
            return Ok(Some((key, children)));
        }
    }
    Ok(None)
}

/// A list may recycle its visible views without replacing the AX objects.
/// Keep only a keyed fingerprint of the advertised binding. AXIndex is a
/// row/column attribute, not the position in a clipped visible child list.
pub(super) fn item_binding(
    key: &RandomState,
    role: &str,
    identifier: Option<&str>,
    index: impl FnOnce() -> Result<Option<i64>, String>,
) -> Result<u64, String> {
    let position = match role {
        "AXRow" | "AXColumn" => index()?,
        _ => None,
    };
    Ok(key.hash_one((role, identifier, position)))
}

/// AX reports the primary selection and the complete list in separate
/// calls. A single range in the latter can already be a new selection.
pub(super) fn agreed_caret(first: (isize, isize), latest: (isize, isize)) -> Option<isize> {
    let (location, length) = first;
    (location >= 0 && length == 0 && first == latest).then_some(location)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_parent_in_the_same_bundle_is_the_launcher() {
        let helper = Path::new("/A.app/Contents/Helpers/realtime-desktop");
        let launcher = Path::new("/A.app/Contents/MacOS/RealtimeDesktop");
        assert!(is_launcher(helper, launcher));
        assert!(!is_launcher(helper, Path::new("/bin/zsh")));
        let other = Path::new("/B.app/Contents/MacOS/RealtimeDesktop");
        assert!(!is_launcher(helper, other));
        assert!(!is_launcher(Path::new("/tmp/realtime-desktop"), launcher));
    }

    #[test]
    fn controller_context_does_not_claim_focus() {
        let mut front = Foreground::default();
        let windows = || std::iter::once(App::Editor);
        front.observe(30, None);
        front.observe(30, None);
        front.observe(42, Some(App::Editor));
        assert_eq!(
            front.summary(windows(), Some(30)),
            "Supported windows [Editor]. Foreground controller. Editor is directly behind it."
        );
        assert_eq!(
            front.summary(windows(), Some(31)),
            "Supported windows [Editor]. Foreground other or none."
        );
        assert!(!front.matches(App::Editor, None));
        assert!(!front.matches(App::Editor, Some(42)));

        let mut raised = Foreground::default();
        raised.observe(42, Some(App::Editor));
        raised.observe(30, None);
        assert!(raised.matches(App::Editor, Some(42)));
        assert!(raised.matches(App::Editor, None));
        assert!(!raised.matches(App::Editor, Some(43)));
        assert!(!raised.matches(App::Notes, Some(42)));
        assert_eq!(
            raised.summary(windows(), Some(30)),
            "Supported windows [Editor]. Foreground Editor."
        );
    }

    #[test]
    fn unsupported_window_behind_controller_blocks_a_deeper_hint() {
        let mut front = Foreground::default();
        front.observe(30, None);
        front.observe(31, None);
        front.observe(42, Some(App::Editor));
        assert_eq!(
            front.summary(std::iter::once(App::Editor), Some(30)),
            "Supported windows [Editor]. Foreground controller."
        );
    }

    #[test]
    fn main_window_only_when_focus_is_absent() {
        let main = || Ok::<_, &str>(7);
        assert_eq!(select_window(Ok(Some(3)), main), Ok(3));
        assert_eq!(select_window(Ok(None), main), Ok(7));
        for failure in ["timeout", "invalid element", "access denied"] {
            assert_eq!(select_window(Err(failure), main), Err(failure));
        }
    }

    #[test]
    fn rejects_foreign_owners_other_windows_and_attached_sheets() {
        let (pid, window, sheet) = (42, 1, 2);
        assert!(belongs_to(pid, pid, &window, &window, &window));
        assert!(!belongs_to(pid, 43, &window, &window, &window));
        assert!(!belongs_to(0, 0, &window, &window, &window));
        assert!(!belongs_to(pid, pid, &window, &3, &window));
        assert!(!belongs_to(pid, pid, &window, &window, &sheet));
    }

    #[test]
    fn menu_buttons_are_distinct_from_menu_items_and_other_roles() {
        assert_eq!(press_role("AXMenuButton"), Some("menu button"));
        assert_eq!(press_role("AXPopUpButton"), Some("pop-up button"));
        assert_eq!(press_role("AXSwitch"), Some("switch"));
        for role in ["AXMenuBar", "AXMenu", "AXMenuItem", "AXMenuBarItem"] {
            assert_eq!(press_role(role), None);
            assert_eq!(children_for::<(), ()>(role, |_| panic!()), Ok(None));
        }
        for role in ["AXComboBox", "AXTextField", "AXLink", "AXRow", "AXCell"] {
            assert_eq!(press_role(role), None);
        }
    }

    #[test]
    fn missing_and_unreadable_titles_have_different_fallback_rules() {
        for title in [Ok(None), Ok(Some(String::new())), Err("timeout")] {
            let read = |key| match key {
                "AXTitle" => title.clone(),
                "AXDescription" => Ok(Some("Save".to_owned())),
                _ => unreachable!(),
            };
            let description = Ok(Some("Save".to_owned()));
            assert_eq!(button_label(false, read), description);
            let expected = title.clone().and(description);
            assert_eq!(button_label(true, read), expected);
        }
        assert_eq!(button_label(true, |_| Ok::<_, ()>(None)), Ok(None));
        assert_eq!(
            button_label(true, |key| {
                assert_eq!(key, "AXTitle");
                Ok::<_, ()>(Some("Open".into()))
            }),
            Ok(Some("Open".into()))
        );
    }

    #[test]
    fn visible_collections_never_fall_through_on_empty_or_failed_reads() {
        let children = |key| match key {
            "AXVisibleRows" => Ok::<_, ()>(Some(vec![88])),
            "AXVisibleChildren" => Ok(Some(vec![73])),
            _ => Ok(Some(vec![1])),
        };
        assert_eq!(
            children_for("AXTable", children),
            Ok(Some(("AXVisibleRows", vec![88])))
        );
        assert_eq!(
            children_for("AXList", children),
            Ok(Some(("AXVisibleChildren", vec![73])))
        );
        for result in [Ok(Vec::<u8>::new()), Err("timeout")] {
            let actual = children_for("AXScrollArea", |key| {
                assert_eq!(key, "AXVisibleChildren");
                result.clone().map(Some)
            });
            assert_eq!(actual, result.map(|v| Some(("AXVisibleChildren", v))));
        }
        assert_eq!(
            children_for("AXOutline", |k| Ok::<_, ()>(
                (k == "AXChildren").then_some(1)
            )),
            Ok(Some(("AXChildren", 1)))
        );
    }

    #[test]
    fn retained_view_requires_the_same_item_binding() {
        let key = RandomState::new();
        let group = |id| item_binding(&key, "AXGroup", id, || panic!()).unwrap();
        let original = group(Some("first"));
        assert_eq!(original, group(Some("first")));
        assert_ne!(original, group(Some("second")));
        assert_ne!(original, group(None));
        let row = |i| item_binding(&key, "AXRow", None, || Ok(i)).unwrap();
        assert_ne!(row(None), group(None));
        assert_ne!(row(Some(64)), row(Some(65)));
        assert_ne!(row(Some(64)), row(None));
        assert!(item_binding(&key, "AXRow", None, || Err("timeout".into())).is_err());
    }

    #[test]
    fn one_reported_range_can_still_invalidate_a_caret() {
        // UTF-16 offsets in A🙂B. Reading the list after the primary
        // range can reveal a selected emoji, a selected B or a moved caret.
        assert_eq!(agreed_caret((3, 0), (3, 0)), Some(3));
        assert_eq!(agreed_caret((0, 0), (0, 0)), Some(0));
        for changed in [(1, 2), (3, 1), (1, 0), (-1, 0), (3, -1)] {
            assert_eq!(agreed_caret((3, 0), changed), None);
            assert_eq!(agreed_caret(changed, (3, 0)), None);
        }
        assert_eq!(agreed_caret((1, 2), (1, 2)), None);
        assert_eq!(agreed_caret((-1, 0), (-1, 0)), None);
    }
}
