//! AX ownership rules independent of Apple frameworks, also tested on Linux.
use super::{span, vertical_span, App, Layout};
use std::{
    hash::{BuildHasher, RandomState},
    path::Path,
    time::SystemTime,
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

pub(super) fn bundle(app: App) -> &'static str {
    match app {
        App::Browser => "/Applications/Safari.app",
        App::Editor => "/System/Applications/TextEdit.app",
        App::Calculator => "/System/Applications/Calculator.app",
        App::Files => "/System/Library/CoreServices/Finder.app",
        App::Terminal => "/System/Applications/Utilities/Terminal.app",
        App::Notes => "/System/Applications/Notes.app",
    }
}

/// Require an exact executable inside a known Apple bundle. macOS can
/// expose a system app via either of the App cryptex mount paths.
pub(super) fn identify(path: &str) -> Option<App> {
    let path = path
        .strip_prefix("/System/Cryptexes/App")
        .or_else(|| path.strip_prefix("/System/Volumes/Preboot/Cryptexes/App"))
        .unwrap_or(path);
    let (base, executable) = path.rsplit_once("/Contents/MacOS/")?;
    super::APPS.into_iter().find(|&app| {
        let expected = bundle(app);
        let name = expected
            .rsplit('/')
            .next()
            .unwrap()
            .trim_end_matches(".app");
        (base == expected || (app == App::Browser && base == "/System/Applications/Safari.app"))
            && executable == name
    })
}

/// A valid Accessibility PID is authoritative even if it is not our
/// target. Ask Process Manager only when AX cannot report a process.
pub(super) fn focus_pid(ax: Option<i32>, fallback: impl FnOnce() -> Option<i32>) -> Option<i32> {
    ax.filter(|&pid| pid > 0)
        .or_else(fallback)
        .filter(|&pid| pid > 0)
}

/// Called only after verifying the requested app in front. Launch Services
/// can also restore a running app with no visible window on this Space.
pub(super) fn activation_receipt(
    app: App,
    prior: Option<i32>,
    submitted: SystemTime,
    observed: SystemTime,
    started: impl FnOnce() -> Option<SystemTime>,
) -> String {
    if prior.is_none() && started().is_some_and(|at| submitted < at && at <= observed) {
        format!("Opened {app:?}")
    } else {
        format!("Focused {app:?}")
    }
}

pub(super) const CANNOT_COMPLETE: i32 = -25204;

/// kAXErrorCannotComplete leaves delivery indeterminate. Each operation
/// requires independent, guarded readback. Never replay the write.
pub(super) enum VerifiedWrite {
    Frontmost,
    Position,
    Minimized,
}

impl VerifiedWrite {
    pub(super) fn apply<T>(
        self,
        write: impl FnOnce(&'static str) -> i32,
        readback: impl FnOnce() -> Result<T, String>,
    ) -> Result<T, String> {
        let key = match self {
            Self::Frontmost => "AXFrontmost",
            Self::Position => "AXPosition",
            Self::Minimized => "AXMinimized",
        };
        match write(key) {
            0 | CANNOT_COMPLETE => readback(),
            error => Err(format!("{key} unavailable (Accessibility error {error})")),
        }
    }
}

pub(super) enum Read<T> {
    Value(T),
    Absent,
    Pending,
}

/// WindowServer can publish a window before AppKit registers its owner.
/// Only the name may be pending. A vanished, replaced, or ambiguous row
/// must never start another selection during the same placement.
pub(super) fn placement_registration(
    pinned: &mut Option<u32>,
    expected_pid: i32,
    rows: &[(u32, i32, Frame)],
    name: impl FnOnce() -> Read<String>,
) -> Read<(u32, Frame, String)> {
    let &[(id, pid, frame)] = rows else {
        return Read::Absent;
    };
    if id == 0
        || pid <= 1
        || pid != expected_pid
        || !frame.valid()
        || *pinned.get_or_insert(id) != id
    {
        return Read::Absent;
    }
    match name() {
        Read::Value(owner) => Read::Value((id, frame, owner)),
        Read::Pending => Read::Pending,
        Read::Absent => Read::Absent,
    }
}

/// A timeout is not evidence that the focused window is absent. Retry
/// only the observation, never redirect this read to the main window.
pub(super) fn placement_candidate<T>(
    focused: Read<T>,
    main: impl FnOnce() -> Result<Read<T>, String>,
) -> Result<Option<T>, String> {
    let candidate = match focused {
        Read::Absent => main()?,
        other => other,
    };
    Ok(match candidate {
        Read::Value(window) => Some(window),
        Read::Pending | Read::Absent => None,
    })
}

/// WindowServer z-order can include an inactive floating panel ahead of
/// the app receiving input. Require a visible row for the native focus PID.
pub(super) struct Foreground {
    active: Option<i32>,
    first: Option<(i32, Option<App>)>,
    next: Option<(i32, Option<App>)>,
}

impl Foreground {
    pub(super) fn new(active: Option<i32>) -> Self {
        Self {
            active: active.filter(|&pid| pid > 0),
            first: None,
            next: None,
        }
    }

    pub(super) fn observe(&mut self, pid: i32, app: Option<App>) {
        if self.active == Some(pid) {
            self.first.get_or_insert((pid, app));
        } else if self.first.is_some() && self.next.is_none() {
            self.next = Some((pid, app));
        }
    }

    pub(super) fn matches(&self, app: App, expected_pid: Option<i32>) -> bool {
        self.matched_pid(app, expected_pid).is_some()
    }

    pub(super) fn matched_pid(&self, app: App, expected_pid: Option<i32>) -> Option<i32> {
        self.first.and_then(|(pid, name)| {
            (name == Some(app) && expected_pid.is_none_or(|expected| expected == pid))
                .then_some(pid)
        })
    }

    /// Explain the most recent observation without exposing the name of
    /// the other app that has focus or guessing whether a launch succeeded.
    pub(super) fn focus_error(
        &self,
        app: App,
        expected: Option<i32>,
        visible: &[(App, i32)],
    ) -> String {
        if !visible.iter().any(|(name, _)| *name == app) {
            return format!("I couldn’t find a visible {app:?} window on this Space. Say “List my windows” to check.");
        }
        if expected.is_some_and(|pid| !visible.contains(&(app, pid))) {
            return format!(
                "The original {app:?} window is gone. Say “List my windows” to choose a window."
            );
        }
        if self.active.is_none() {
            return format!("{app:?} is visible. macOS didn’t report keyboard focus. Check Accessibility in Check setup.");
        }
        format!("{app:?} is visible but another app has focus. Try “Focus {app:?}” or “Move {app:?} left.”")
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

/// Global AX coordinates in logical points, measured down from the top
/// of the primary display. Retain fractional points for Retina readback.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Frame {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Frame {
    pub(super) fn valid(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && (1.0..=65536.0).contains(&self.width)
            && (1.0..=65536.0).contains(&self.height)
    }

    /// NSScreen uses a bottom-left origin. The first screen is the
    /// coordinate origin even with another display to the left or above.
    pub(super) fn to_quartz_coordinates(self, display_height: f64) -> Option<Self> {
        let area = Self {
            y: display_height - self.y - self.height,
            ..self
        };
        (area.valid() && area.x >= 0.0 && area.y >= 0.0 && self.y >= 0.0).then_some(area)
    }

    pub(super) fn tile(self, layout: Layout) -> Self {
        let (x, width) = span(self.width as u32, layout);
        let (y, height) = vertical_span(self.height as u32, layout);
        Self {
            x: self.x + f64::from(x),
            y: self.y + f64::from(y),
            width: f64::from(width),
            height: f64::from(height),
        }
    }

    /// Use the actual size after app constraints, including fixed-size
    /// windows which must never receive an AXSize write.
    pub(super) fn anchor(self, window: Self, layout: Layout) -> Option<Self> {
        if !window.valid() || window.width > self.width || window.height > self.height {
            return None;
        }
        let right = matches!(
            layout,
            Layout::Right | Layout::TopRight | Layout::BottomRight
        );
        let bottom = matches!(layout, Layout::BottomLeft | Layout::BottomRight);
        Some(Self {
            x: self.x
                + if right {
                    self.width - window.width
                } else {
                    0.0
                },
            y: self.y
                + if bottom {
                    self.height - window.height
                } else {
                    0.0
                },
            ..window
        })
    }

    pub(super) fn agrees(self, expected: Self) -> bool {
        (self.x - expected.x).abs() <= 1.0
            && (self.y - expected.y).abs() <= 1.0
            && (self.width - expected.width).abs() <= 1.0
            && (self.height - expected.height).abs() <= 1.0
    }

    /// AX objects can remain in a window's child array when scrolled
    /// out of view. Require a usable control center within the viewport.
    pub(super) fn contains_center(self, control: Self) -> bool {
        let x = control.x + control.width / 2.0;
        let y = control.y + control.height / 2.0;
        self.valid()
            && control.valid()
            && (self.x..self.x + self.width).contains(&x)
            && (self.y..self.y + self.height).contains(&y)
    }
}

/// Allow observation to continue during horizontal Spaces animation. Never
/// treat a different size or vertical offset as evidence of a transition.
pub(super) fn placement_ready(ax: Frame, observed: Frame) -> Option<bool> {
    if !ax.valid()
        || !observed.valid()
        || !ax.agrees(Frame {
            x: ax.x,
            ..observed
        })
    {
        return None;
    }
    Some(ax.agrees(observed))
}

/// Window numbers are session-unique. The owner's name is for display and
/// may not substitute for either numeric identifier when resolving a target.
pub(super) fn eligible_owner(pid: i32, helper: u32, launcher: Option<i32>, name: &str) -> bool {
    pid > 1
        && pid as u32 != helper
        && launcher != Some(pid)
        && super::controls::safe_label(name)
        && !name.contains(['/', '\\', ':'])
}

/// AX does not expose a public WindowServer number. Require a unique
/// bidirectional frame match within one owner, even for nearly stacked
/// windows and even if the two have exactly the same title.
pub(super) fn unique_frame<T>(
    target: Frame,
    candidates: impl IntoIterator<Item = (T, Frame)>,
) -> Option<T> {
    let mut selected = None;
    for (key, frame) in candidates {
        if frame.agrees(target) {
            if selected.is_some() {
                return None;
            }
            selected = Some(key);
        }
    }
    selected
}

/// The running executable may be a code-signing clone. This path check
/// only narrows candidates. Verify the running code with Security as well.
pub(super) fn chrome_candidate(path: &str) -> bool {
    if path == "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" {
        return true;
    }
    let Some(root) = path
        .strip_prefix("/private/var/folders/")
        .and_then(|p| p.strip_suffix("/Google Chrome.app.bundle/Contents/MacOS/Google Chrome"))
    else {
        return false;
    };
    let mut parts = root.split('/');
    let component =
        |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_');
    parts.next().is_some_and(component)
        && parts.next().is_some_and(component)
        && parts.next() == Some("X")
        && parts.next() == Some("com.google.Chrome.code_sign_clone")
        && parts
            .next()
            .and_then(|s| s.strip_prefix("code_sign_clone."))
            .is_some_and(component)
        && parts.next().is_none()
}

/// The Command key is implicit in AXMenuItemCmdModifiers. Shift,
/// Option, Control and NoCommand each set a bit. Reject incognito and
/// any reassigned or unavailable shortcut. No keystrokes are generated.
pub(super) fn normal_chrome_window_command(
    key: Option<&str>,
    modifiers: Option<i32>,
    enabled: bool,
) -> bool {
    enabled && modifiers == Some(0) && key.is_some_and(|k| k.eq_ignore_ascii_case("n"))
}

/// Activating Chrome can expose existing windows from another Space. Keep
/// both observations, even when an earlier window is no longer visible. For
/// a second request, the first new window must still be in the latest set.
pub(super) fn extend_chrome_snapshot<T: PartialEq>(
    before: &mut Vec<T>,
    current: Vec<T>,
    required: Option<&T>,
) -> bool {
    if required.is_some_and(|first| !current.contains(first)) {
        return false;
    }
    before.extend(current);
    true
}

/// WindowServer numbers and retained Accessibility objects are independent
/// identities. Require a single addition in each domain. A reordered,
/// unhidden or restored window is still old, even if it now has focus.
pub(super) fn new_window_index<T: PartialEq>(
    before: &[T],
    now: &[T],
) -> Result<Option<usize>, &'static str> {
    let mut fresh = now
        .iter()
        .enumerate()
        .filter(|(_, id)| !before.contains(id));
    let selected = fresh.next().map(|(index, _)| index);
    if fresh.next().is_some() {
        return Err("More than one new Chrome window appeared. Check Chrome before retrying.");
    }
    Ok(selected)
}

/// A window manager can accept a move while enforcing a minimum width.
/// Report a tiled pair only after both distinct windows fit their halves.
pub(super) fn tiled_pair(area: Frame, left: (u32, Frame), right: (u32, Frame)) -> bool {
    left.0 != 0
        && right.0 != 0
        && left.0 != right.0
        && left.1.agrees(area.tile(Layout::Left))
        && right.1.agrees(area.tile(Layout::Right))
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

/// Only a single-window app may rely on AXMainWindow while the panel is
/// active. A reported focus, including a different one, is authoritative.
pub(super) fn selected_object<T: PartialEq>(
    expected: &T,
    focused: Option<T>,
    single: bool,
    main: impl FnOnce() -> Result<T, String>,
) -> Result<bool, String> {
    match focused {
        Some(current) => Ok(current == *expected),
        None if single => Ok(main()? == *expected),
        None => Ok(false),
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

/// General window inspection traverses only native UI containers.
/// Treat document, web, text, menu, link and unknown subtrees as opaque.
pub(super) fn control_container(role: &str) -> bool {
    matches!(
        role,
        "AXWindow"
            | "AXGroup"
            | "AXToolbar"
            | "AXTabGroup"
            | "AXSplitGroup"
            | "AXRadioGroup"
            | "AXLayoutArea"
            | "AXLayoutItem"
            | "AXGrid"
            | "AXScrollArea"
            | "AXTable"
            | "AXOutline"
            | "AXList"
            | "AXBrowser"
            | "AXCell"
            | "AXRow"
            | "AXColumn"
    )
}

pub(super) fn viewport(role: &str) -> bool {
    matches!(
        role,
        "AXScrollArea" | "AXTable" | "AXOutline" | "AXList" | "AXBrowser"
    )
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
    fn placement_waits_for_space_animation_but_refuses_a_different_frame() {
        let ax = Frame {
            x: 306.,
            y: 492.,
            width: 230.,
            height: 408.,
        };
        // Recorded on a 1512-point Mac display. The launch was confirmed
        // before the first two WindowServer samples.
        for x in [1871., 1850., 1400., 317., -60.] {
            assert_eq!(placement_ready(ax, Frame { x, ..ax }), Some(false));
        }
        for x in [306.5, 306.] {
            assert_eq!(placement_ready(ax, Frame { x, ..ax }), Some(true));
        }
        for wrong in [
            Frame { y: 460., ..ax },
            Frame { height: 413., ..ax },
            Frame { x: f64::NAN, ..ax },
        ] {
            assert_eq!(placement_ready(ax, wrong), None);
        }
    }

    #[test]
    fn chrome_allows_standard_or_designated_clone_candidates_only() {
        let clone="/private/var/folders/ab/a12_c3/X/com.google.Chrome.code_sign_clone/code_sign_clone.123abc/Google Chrome.app.bundle/Contents/MacOS/Google Chrome";
        assert!(chrome_candidate(clone));
        assert!(chrome_candidate(
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
        ));
        for bad in [
            clone.replace("ab/", "../"),
            clone.replace(".Chrome.", ".Other."),
            clone.replace("/X/", "/T/"),
            clone.replace("123abc", ""),
            format!("{clone} Helper"),
            clone.replace("ab/", "ab/extra/"),
        ] {
            assert!(!chrome_candidate(&bad));
        }
    }

    #[test]
    fn chrome_creation_requires_the_ordinary_enabled_window_command() {
        assert!(normal_chrome_window_command(Some("N"), Some(0), true));
        for modifier in [None, Some(1), Some(2), Some(4), Some(8), Some(-1)] {
            assert!(!normal_chrome_window_command(Some("N"), modifier, true));
        }
        assert!(!normal_chrome_window_command(Some("N"), Some(0), false));
        assert!(!normal_chrome_window_command(Some("T"), Some(0), true));
    }

    #[test]
    fn chrome_windows_seen_during_activation_precede_the_menu_press() {
        // 1 leaves the active Space, 2 is restored, and 3 becomes visible
        // while resolving the menu. None was created by this command.
        let mut seen = vec![1, 2];
        assert!(extend_chrome_snapshot(&mut seen, vec![2, 3], None));
        assert_eq!(new_window_index(&seen, &[3, 2, 1]), Ok(None));
        assert_eq!(new_window_index(&seen, &[3, 4, 2]), Ok(Some(1)));
        assert!(new_window_index(&seen, &[3, 4, 5]).is_err());
        // Seeing 4 at the start of the second request does not authorize
        // a second press if 4 disappears during activation.
        assert!(extend_chrome_snapshot(&mut seen, vec![2, 4], Some(&4)));
        assert!(!extend_chrome_snapshot(&mut seen, vec![2, 3], Some(&4)));
        assert!(extend_chrome_snapshot(&mut seen, vec![3, 4, 5], Some(&4)));
        assert_eq!(new_window_index(&seen, &[1, 5, 6, 4]), Ok(Some(2)));
    }

    #[test]
    fn chrome_new_window_ignores_stack_order_and_restored_windows() {
        // 7 was minimized and 3 was on another Space when the request began.
        let old = [1, 7, 3];
        assert_eq!(new_window_index(&old, &[7, 1, 3]), Ok(None));
        assert_eq!(new_window_index(&old, &[1, 7]), Ok(None));
        assert_eq!(new_window_index(&old, &[7, 4, 1]), Ok(Some(1)));
        assert_eq!(new_window_index(&[], &[4]), Ok(Some(0)));
        assert!(new_window_index(&old, &[1, 4, 5]).is_err());
        assert!(new_window_index(&old, &[4, 4]).is_err());
        // The second creation must also exclude the first window.
        assert_eq!(new_window_index(&[1, 7, 3, 4], &[4, 7, 5]), Ok(Some(2)));
    }

    #[test]
    fn chrome_pair_requires_distinct_windows_and_both_actual_halves() {
        let area = Frame {
            x: 42.0,
            y: 25.0,
            width: 1441.0,
            height: 870.0,
        };
        let left = area.tile(Layout::Left);
        let right = area.tile(Layout::Right);
        assert!(tiled_pair(area, (1, left), (2, right)));
        assert!(!tiled_pair(area, (1, left), (1, right)));
        assert!(!tiled_pair(area, (1, right), (2, left)));
        assert!(!tiled_pair(
            area,
            (1, left),
            (
                2,
                Frame {
                    width: right.width + 40.0,
                    ..right
                }
            )
        ));
    }

    #[test]
    fn native_focus_is_a_fallback_only_when_ax_has_no_pid() {
        for missing in [None, Some(-1), Some(0)] {
            assert_eq!(focus_pid(missing, || Some(42)), Some(42));
            assert_eq!(focus_pid(missing, || Some(0)), None);
        }
        assert_eq!(focus_pid(Some(99), || panic!("already known")), Some(99));
        let mut front = Foreground::new(focus_pid(Some(99), || Some(42)));
        front.observe(42, Some(App::Calculator));
        assert!(!front.matches(App::Calculator, Some(42)));
        front.observe(99, Some(App::Calculator));
        assert_eq!(front.matched_pid(App::Calculator, None), Some(99));
        assert_eq!(front.matched_pid(App::Calculator, Some(42)), None);
        assert_eq!(front.matched_pid(App::Editor, None), None);
    }

    #[test]
    fn pinned_window_rejects_same_app_focus_swap_and_ambiguous_main() {
        for single in [true, false] {
            assert!(selected_object(&1, Some(1), single, || panic!()).unwrap());
            assert!(!selected_object(&1, Some(2), single, || panic!()).unwrap());
        }
        assert!(!selected_object(&1, None, false, || panic!()).unwrap());
        assert!(selected_object(&1, None, true, || Ok(1)).unwrap());
        assert!(!selected_object(&1, None, true, || Ok(2)).unwrap());
        assert!(selected_object(&1, None, true, || Err("timeout".into())).is_err());
    }

    #[test]
    fn indeterminate_delivery_requires_independent_readback_and_never_replays() {
        for status in [0, CANNOT_COMPLETE] {
            let mut writes = 0;
            let result = VerifiedWrite::Position.apply(
                |key| {
                    writes += 1;
                    assert_eq!(key, "AXPosition");
                    status
                },
                || Ok(42),
            );
            assert_eq!(result, Ok(42));
            assert_eq!(writes, 1);
            let result: Result<(), String> = VerifiedWrite::Minimized.apply(
                |key| {
                    assert_eq!(key, "AXMinimized");
                    writes += 1;
                    status
                },
                || Err("still visible".into()),
            );
            assert_eq!(result.unwrap_err(), "still visible");
            assert_eq!(writes, 2);
            for reason in ["cancelled", "wrong PID", "not focused"] {
                let result: Result<(), String> = VerifiedWrite::Frontmost.apply(
                    |key| {
                        assert_eq!(key, "AXFrontmost");
                        status
                    },
                    || Err(reason.into()),
                );
                assert_eq!(result.unwrap_err(), reason);
            }
        }
        for hard in [-25201, -25202, -25205, -25211, -25212] {
            let result: Result<(), String> = VerifiedWrite::Position.apply(
                |_| hard,
                || panic!("a hard rejection must not be converted into success"),
            );
            assert!(result.is_err());
        }
    }

    #[test]
    fn cold_placement_waits_only_for_registration_of_the_original_single_window() {
        let frame = Frame {
            x: 42.0,
            y: 40.0,
            width: 250.0,
            height: 360.0,
        };
        let row = (17, 41, frame);
        let mut pin = None;
        assert!(matches!(
            placement_registration(&mut pin, 41, &[row], || Read::Pending),
            Read::Pending
        ));
        assert_eq!(pin, Some(17));
        for changed in [
            vec![],
            vec![row, (18, 41, frame)],
            vec![(18, 41, frame)],
            vec![(17, 42, frame)],
            vec![(0, 41, frame)],
        ] {
            let mut original = pin;
            assert!(matches!(
                placement_registration(&mut original, 41, &changed, || panic!("changed row")),
                Read::Absent
            ));
            assert_eq!(original, pin);
        }
        let mut rejected = pin;
        assert!(matches!(
            placement_registration(&mut rejected, 41, &[row], || Read::Absent),
            Read::Absent
        ));
        let registered = || Read::Value("Calculator".to_owned());
        for mut original in [None, pin] {
            let Read::Value((id, current, name)) =
                placement_registration(&mut original, 41, &[row], registered)
            else {
                panic!("single registered window rejected");
            };
            assert_eq!((id, current, name.as_str()), (17, frame, "Calculator"));
        }
    }

    #[test]
    fn cold_window_observation_never_redirects_a_timed_out_focus_query() {
        let main = || Ok(Read::Value(8));
        assert_eq!(placement_candidate(Read::Value(7), main), Ok(Some(7)));
        assert_eq!(placement_candidate(Read::Absent, main), Ok(Some(8)));
        assert_eq!(
            placement_candidate::<i32>(Read::Pending, || panic!("unsafe fallback")),
            Ok(None)
        );
        for unavailable in [Read::Absent, Read::Pending] {
            assert_eq!(
                placement_candidate::<i32>(Read::Absent, || Ok(unavailable)),
                Ok(None)
            );
        }
        assert!(placement_candidate::<i32>(Read::Absent, || Err("invalid".into())).is_err());
    }

    #[test]
    fn window_scan_stays_out_of_documents_and_editable_fields() {
        for role in [
            "AXWebArea",
            "AXDocument",
            "AXLink",
            "AXStaticText",
            "AXTextArea",
            "AXTextField",
            "AXSecureTextField",
            "AXComboBox",
            "AXMenu",
            "AXMenuItem",
            "AXSheet",
            "AXDrawer",
            "AXImage",
            "AXUnknown",
        ] {
            assert!(!control_container(role), "{role}");
            assert_eq!(press_role(role), None, "{role}");
        }
        for role in ["AXWindow", "AXToolbar", "AXGroup", "AXTabGroup"] {
            assert!(control_container(role));
            assert!(!viewport(role));
            assert_eq!(press_role(role), None);
        }
        for role in [
            "AXList",
            "AXScrollArea",
            "AXTable",
            "AXOutline",
            "AXBrowser",
        ] {
            assert!(control_container(role));
            assert!(viewport(role));
        }
    }

    #[test]
    fn viewport_rejects_offscreen_or_empty_controls() {
        let area = Frame {
            x: -400.0,
            y: 50.0,
            width: 400.0,
            height: 100.0,
        };
        let button = Frame {
            x: -340.0,
            y: 80.0,
            width: 64.0,
            height: 20.0,
        };
        assert!(area.contains_center(button));
        assert!(!area.contains_center(Frame { y: 140.0, ..button }));
        assert!(!area.contains_center(Frame { x: -2.0, ..button }));
        assert!(!area.contains_center(Frame {
            width: 0.0,
            ..button
        }));
        assert!(!area.contains_center(Frame {
            height: f64::NAN,
            ..button
        }));
    }

    #[test]
    fn general_owner_rejects_self_launcher_and_private_or_invalid_labels() {
        let accepts = |pid, name: &str| eligible_owner(pid, 20, Some(21), name);
        for pid in [-1, 0, 1, 20, 21] {
            assert!(!accepts(pid, "Sample"));
        }
        for name in [
            "",
            "   ",
            "file:///private/path",
            "C:\\folder",
            "App\nLabel",
            "a\u{202e}b",
        ] {
            assert!(!accepts(22, name));
        }
        assert!(!accepts(22, &"x".repeat(97)));
        assert!(accepts(22, "Notes & Music"));
        assert!(accepts(22, "計算機"));
    }

    #[test]
    fn one_unique_frame_is_required_in_both_directions() {
        let window = Frame {
            x: -1220.0,
            y: 80.0,
            width: 680.0,
            height: 410.0,
        };
        let beside = Frame {
            x: -540.0,
            ..window
        };
        let rounded = Frame {
            x: -1219.5,
            height: 410.5,
            ..window
        };
        assert_eq!(unique_frame(window, [(3, beside), (4, rounded)]), Some(4));
        assert_eq!(unique_frame(window, [(3, beside)]), None);
        assert_eq!(unique_frame(window, [(3, window), (4, window)]), None);
        assert_eq!(unique_frame(window, [(3, rounded), (4, window)]), None);
        // Two CG rows can be distinct yet both plausible matches for a
        // slightly rounded AX frame between them. Verify the inverse too.
        let other = Frame {
            x: -1218.5,
            ..window
        };
        assert_eq!(unique_frame(window, [(3, window), (4, other)]), Some(3));
        assert_eq!(unique_frame(rounded, [(3, window), (4, other)]), None);
    }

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
    fn activation_receipt_only_reports_opened_for_a_new_process() {
        use std::time::{Duration, UNIX_EPOCH};
        let at = |ms| UNIX_EPOCH + Duration::from_millis(ms);
        let app = App::Calculator;
        assert_eq!(
            activation_receipt(app, Some(42), at(20), at(50), || panic!("known running")),
            "Focused Calculator"
        );
        // A hidden app predates this request. Missing or ambiguous birth
        // evidence must also report only the verified focus change.
        for birth in [Some(at(1)), Some(at(20)), None, Some(at(51))] {
            assert_eq!(
                activation_receipt(app, None, at(20), at(50), || birth),
                "Focused Calculator"
            );
        }
        assert_eq!(
            activation_receipt(app, None, at(20), at(50), || Some(at(33))),
            "Opened Calculator"
        );
    }

    #[test]
    fn activation_failure_distinguishes_visibility_identity_and_focus() {
        let app = App::Calculator;
        let mut foreground = Foreground::new(Some(11));
        foreground.observe(11, Some(App::Notes));
        let visible = [(app, 21)];
        assert!(foreground
            .focus_error(app, None, &[])
            .contains("on this Space"));
        assert!(foreground
            .focus_error(app, Some(12), &visible)
            .contains("original"));
        let behind = foreground.focus_error(app, Some(21), &visible);
        assert!(behind.contains("another app") && !behind.contains("Notes"));
        assert!(Foreground::new(None)
            .focus_error(app, None, &visible)
            .contains("didn’t report"));
    }

    #[test]
    fn controller_context_does_not_claim_focus() {
        let mut front = Foreground::new(Some(30));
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

        let mut raised = Foreground::new(Some(42));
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
    fn focus_requires_native_pid_and_visible_verified_owner() {
        for pid in [None, Some(0), Some(30), Some(42), Some(43)] {
            let mut front = Foreground::new(pid);
            front.observe(30, None); // inactive panel above the actual target
            assert!(!front.matches(App::Calculator, None));
            front.observe(42, Some(App::Calculator));
            assert_eq!(front.matches(App::Calculator, Some(42)), pid == Some(42));
            assert_eq!(front.matches(App::Calculator, None), pid == Some(42));
            assert!(!front.matches(App::Calculator, Some(43)));
            assert!(!front.matches(App::Notes, None));
        }
    }

    #[test]
    fn system_executable_identity_does_not_accept_names_or_helper_processes() {
        for (app, file) in [
            (
                App::Calculator,
                "/System/Applications/Calculator.app/Contents/MacOS/Calculator",
            ),
            (
                App::Notes,
                "/System/Applications/Notes.app/Contents/MacOS/Notes",
            ),
            (
                App::Editor,
                "/System/Applications/TextEdit.app/Contents/MacOS/TextEdit",
            ),
            (
                App::Browser,
                "/Applications/Safari.app/Contents/MacOS/Safari",
            ),
            (
                App::Files,
                "/System/Library/CoreServices/Finder.app/Contents/MacOS/Finder",
            ),
            (
                App::Terminal,
                "/System/Applications/Utilities/Terminal.app/Contents/MacOS/Terminal",
            ),
        ] {
            assert_eq!(identify(file), Some(app));
            assert_eq!(identify(&format!("/private/tmp{file}")), None);
            assert_eq!(identify(&format!("{file} Helper")), None);
            assert_eq!(identify(&format!("{file}/../Calculator")), None);
        }
        for mount in [
            "/System/Cryptexes/App",
            "/System/Volumes/Preboot/Cryptexes/App",
        ] {
            let file = format!("{mount}/System/Applications/Safari.app/Contents/MacOS/Safari");
            assert_eq!(identify(&file), Some(App::Browser));
        }
    }

    #[test]
    fn corners_anchor_actual_size_without_obscuring_the_menu_or_dock() {
        let visible = Frame {
            x: 61.0,
            y: 48.0,
            width: 1321.0,
            height: 801.0,
        };
        let area = visible.to_quartz_coordinates(883.0).unwrap();
        assert_eq!(area.y, 34.0);
        let fixed = Frame {
            x: 0.0,
            y: 0.0,
            width: 240.0,
            height: 410.0,
        };
        for (layout, x, y) in [
            (Layout::Left, 61.0, 34.0),
            (Layout::Right, 1142.0, 34.0),
            (Layout::TopLeft, 61.0, 34.0),
            (Layout::TopRight, 1142.0, 34.0),
            (Layout::BottomLeft, 61.0, 425.0),
            (Layout::BottomRight, 1142.0, 425.0),
        ] {
            let goal = area.anchor(fixed, layout).unwrap();
            assert_eq!(goal, Frame { x, y, ..fixed });
            assert!(goal.agrees(Frame { x: x - 0.5, ..goal }));
            assert!(!goal.agrees(Frame { y: y + 5.0, ..goal }));
            assert!(!goal.agrees(Frame {
                width: 230.0,
                ..goal
            }));
            let tile = area.tile(layout);
            assert_eq!(area.anchor(tile, layout), Some(tile));
        }
        assert_eq!(area.tile(Layout::Maximize), area);
        assert_eq!(
            area.tile(Layout::BottomRight),
            Frame {
                x: 721.0,
                y: 434.0,
                width: 661.0,
                height: 401.0,
            }
        );
        assert!(area
            .anchor(
                Frame {
                    width: 1400.0,
                    ..fixed
                },
                Layout::Right
            )
            .is_none());
        assert!(visible.to_quartz_coordinates(800.0).is_none());
        assert!(!Frame {
            height: f64::NAN,
            ..visible
        }
        .valid());
    }

    #[test]
    fn unsupported_window_behind_controller_blocks_a_deeper_hint() {
        let mut front = Foreground::new(Some(30));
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
