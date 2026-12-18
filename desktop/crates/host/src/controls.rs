use super::{platform::Identity, App, Guard};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fs::File,
    io::Read,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Mutex,
    },
    time::{Duration, Instant},
};

pub(super) const LIMIT: usize = 24;
const NODE_LIMIT: usize = 256;
const INCOMPLETE: &str = "Could not check all controls. Narrow the view and try again.";
const LIFETIME: Duration = Duration::from_secs(45);
const STALE: &str = "Control unavailable or changed. Inspect the app again.";
static GENERATION: AtomicU64 = AtomicU64::new(0);
static CACHE: Mutex<Option<Snapshot>> = Mutex::new(None);

/// A controller owns this snapshot exclusively. Neither the model nor a
/// second session receives native identities or stable object references.
pub struct WindowControls {
    window: super::VisibleWindow,
    made: Instant,
    entries: Vec<Control>,
    partial: bool,
}

pub struct WindowPress {
    window: super::VisibleWindow,
    made: Instant,
    item: Control,
}

const EXPIRED: &str = "Controls expired. Inspect the window again.";
const PAGE: usize = 16;

fn shareable(label: &str) -> bool {
    if !safe_label(label) || label.trim() != label {
        return false;
    }
    // Do not use URI, location or email labels as control names. A label
    // can still be sensitive, so the panel shows the actual payload first.
    let lower = label.to_ascii_lowercase();
    !label.contains(['/', '\\', '@'])
        && ![
            "www.",
            "mailto:",
            "file:",
            "data:",
            "javascript:",
            "https:",
            "http:",
        ]
        .iter()
        .any(|prefix| lower.contains(prefix))
}

impl WindowControls {
    pub(super) fn capture(window: &super::VisibleWindow, guard: &Guard) -> Result<Self, String> {
        guard.check()?;
        let mut scan = Scan::numbered();
        super::platform::scan_visible(window, guard, &mut scan)?;
        guard.check()?;
        let mut partial = scan.incomplete;
        let mut entries = scan.finish()?;
        let total = entries.len();
        entries.truncate(PAGE);
        partial |= total != entries.len();
        Ok(Self {
            window: window.clone(),
            made: Instant::now(),
            entries,
            partial,
        })
    }

    pub fn expired(&self) -> bool {
        self.made.elapsed() >= LIFETIME
    }

    pub fn owner(&self) -> &str {
        &self.window.owner
    }

    pub fn summary(&self) -> String {
        let count = self.entries.len();
        if count == 0 {
            return "No supported controls found in this window.".into();
        }
        format!(
            "Found {count} control{} in {}.{} Choose a number within 45 seconds.",
            if count == 1 { "" } else { "s" },
            self.window.owner,
            if self.partial {
                " Some controls were omitted."
            } else {
                ""
            }
        )
    }

    pub fn rows(&self) -> Value {
        Value::Array(
            self.entries
                .iter()
                .enumerate()
                .map(|(i, item)| json!({"number": i + 1, "label": item.label, "role": item.role}))
                .collect(),
        )
    }

    pub fn has_choices(&self) -> bool {
        !self.entries.is_empty() && !self.expired()
    }

    // Consuming the list prevents approval of a sibling after decline,
    // attempted activation, a rejected model choice or a stale index.
    pub fn select(mut self, number: u8) -> Result<WindowPress, String> {
        if self.expired() {
            return Err(EXPIRED.into());
        }
        let index = usize::from(number)
            .checked_sub(1)
            .filter(|&i| i < self.entries.len())
            .ok_or("Choose a control from a fresh inspection.")?;
        Ok(WindowPress {
            window: self.window,
            made: self.made,
            item: self.entries.swap_remove(index),
        })
    }
}

impl WindowPress {
    #[cfg(target_os = "macos")]
    pub(super) fn visual(window: super::VisibleWindow, item: Control) -> Result<Self, String> {
        if !window.valid() || item.role != "button" || !shareable(&item.label) {
            return Err(STALE.into());
        }
        Ok(Self {
            window,
            made: Instant::now(),
            item,
        })
    }

    pub fn description(&self) -> String {
        format!(
            "{} · {} “{}”",
            self.window.owner, self.item.role, self.item.label
        )
    }

    pub fn remaining(&self) -> Duration {
        LIFETIME.saturating_sub(self.made.elapsed())
    }

    pub fn activate(self, cancelled: &AtomicBool) -> Result<String, String> {
        let guard = Guard {
            cancelled,
            deadline: Instant::now() + Duration::from_secs(3),
        };
        let verify = || {
            guard.check()?;
            if self.remaining().is_zero() {
                return Err(EXPIRED.to_owned());
            }
            Ok(())
        };
        verify()?;
        super::platform::press_visible(&self.window, &self.item, &verify, &guard)?;
        Ok(format!(
            "Activated a {} in {}.",
            self.item.role, self.window.owner
        ))
    }
}

pub(super) struct Control<I = Identity> {
    pub label: String,
    pub role: &'static str,
    pub identity: I,
}

struct Name<'a> {
    app: Option<App>,
    label: &'a str,
    role: Option<&'a str>,
}

// Compare as rendered in the panel, retaining the exact label for approval
// and native revalidation. The control number alone cannot distinguish two
// same-named buttons belonging to different rows.
fn button_key(label: &str) -> String {
    label
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// The planner sees a bounded prefix. Local lookup instead streams the
/// supported tree, keeping only its first match until uniqueness is known.
pub(super) struct Scan<'a, I = Identity> {
    items: Vec<Control<I>>,
    name: Option<Name<'a>>,
    duplicate: bool,
    // Numbered inspection only. True means that label was seen twice.
    buttons: Option<HashMap<String, bool>>,
    pub incomplete: bool,
}

impl<'a, I> Scan<'a, I> {
    pub(super) fn new() -> Self {
        Self {
            items: Vec::new(),
            name: None,
            duplicate: false,
            buttons: None,
            incomplete: false,
        }
    }

    fn numbered() -> Self {
        Self {
            buttons: Some(HashMap::new()),
            ..Self::new()
        }
    }

    fn named(app: App, label: &'a str, role: Option<&'a str>) -> Self {
        Self {
            name: Some(Name {
                app: Some(app),
                label,
                role,
            }),
            ..Self::new()
        }
    }

    #[cfg(any(target_os = "macos", test))]
    pub(super) fn visual(app: Option<App>, label: &'a str) -> Result<Self, String> {
        if !shareable(label) {
            return Err("No readable button label.".into());
        }
        Ok(Self {
            name: Some(Name {
                app,
                label,
                role: Some("button"),
            }),
            ..Self::new()
        })
    }

    pub fn requires_complete(&self) -> bool {
        self.name.is_some()
    }

    /// Backends return Ok(None) for an unsupported feature or an ordinary
    /// leaf. A failed read can hide another match. Keep scanning for the
    /// planner, but never approve by name from an incomplete observation.
    pub fn read<T, E>(&mut self, result: Result<T, E>) -> Option<T> {
        self.incomplete |= result.is_err();
        result.ok()
    }

    /// Only construct an identity (including retained native objects) for
    /// a control that will actually be kept. Never cache a second match.
    pub fn offer(&mut self, label: String, role: &'static str, identity: impl FnOnce() -> I) {
        if let Some(name) = &self.name {
            if !safe_label(&label)
                || name.role.is_some_and(|expected| role != expected)
                || !label_matches(name.app, name.label, &label)
            {
                return;
            }
            if !self.items.is_empty() {
                self.duplicate = true;
                return;
            }
        } else if let Some(buttons) = &mut self.buttons {
            // An index and label cannot convey the current state or effect
            // of a switch, checkbox or other stateful control.
            if role != "button" || !shareable(&label) {
                self.incomplete = true;
                return;
            }
            let key = button_key(&label);
            if let Some(repeated) = buttons.get_mut(&key) {
                *repeated = true;
                self.incomplete = true;
                return;
            }
            if self.items.len() >= LIMIT {
                self.incomplete = true;
                return;
            }
            buttons.insert(key, false);
        } else if self.items.len() >= LIMIT {
            self.incomplete = true;
            return;
        }
        self.items.push(Control {
            label,
            role,
            identity: identity(),
        });
    }

    /// Called only with a pending node. Finishing exactly at a limit is
    /// fine if the queue drained. A clipped branch remains clipped even
    /// as inspection continues over the rest of the retained queue.
    pub fn stop_before_node(&mut self, visited: usize, expired: bool) -> bool {
        if self.duplicate {
            return true;
        }
        // Keep checking for duplicate button labels beyond the retained
        // page, within the same node and time limits.
        let page_full = self.name.is_none() && self.buttons.is_none() && self.items.len() >= LIMIT;
        let stop = expired || visited >= NODE_LIMIT || page_full;
        self.incomplete |= stop;
        stop
    }

    pub fn queue_capacity(&mut self, queued: usize, incoming: usize) -> usize {
        let room = NODE_LIMIT.saturating_sub(queued);
        self.incomplete |= incoming > room;
        room
    }

    pub(super) fn finish(mut self) -> Result<Vec<Control<I>>, String> {
        if self.requires_complete() {
            if self.incomplete {
                return Err(INCOMPLETE.into());
            }
            if self.duplicate {
                return Err("More than one control matched. Be more specific.".into());
            }
            if self.items.is_empty() {
                return Err("No matching control found.".into());
            }
        }
        if let Some(buttons) = self.buttons {
            self.items
                .retain(|c| buttons.get(&button_key(&c.label)) == Some(&false));
        }
        Ok(self.items)
    }
}

struct Snapshot {
    generation: u64,
    app: App,
    made: Instant,
    entries: Vec<(String, Control)>,
}

pub(super) fn safe_label(text: &str) -> bool {
    !text.trim().is_empty() && text.len() <= 96 && !text.chars().any(|c| {
        c.is_control() || matches!(c, '\u{200b}'..='\u{200f}' | '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}')
    })
}

pub fn clear_controls() {
    // Never block the session thread or release native objects on it.
    GENERATION.fetch_add(1, Ordering::AcqRel);
}

fn label_matches(app: Option<App>, requested: &str, actual: &str) -> bool {
    let (requested, actual) = (requested.trim(), actual.trim());
    if requested.eq_ignore_ascii_case(actual) {
        return true;
    }
    const DIGITS: [(&str, &str); 10] = [
        ("0", "zero"),
        ("1", "one"),
        ("2", "two"),
        ("3", "three"),
        ("4", "four"),
        ("5", "five"),
        ("6", "six"),
        ("7", "seven"),
        ("8", "eight"),
        ("9", "nine"),
    ];
    app == Some(App::Calculator)
        && DIGITS.iter().any(|&(digit, word)| {
            (requested == digit && actual.eq_ignore_ascii_case(word))
                || (actual == digit && requested.eq_ignore_ascii_case(word))
        })
}

/// Resolve a named control on the blocking host worker. No inspection
/// payload leaves the host. The caller must still request approval for
/// describe_control(app, handle) before activating that exact handle.
pub fn prepare_control(
    app: App,
    label: &str,
    role: Option<&str>,
    cancelled: &AtomicBool,
) -> Result<String, String> {
    let guard = Guard {
        cancelled,
        deadline: Instant::now() + Duration::from_secs(3),
    };
    guard.check()?;
    snapshot(
        app,
        &guard,
        || {
            if !safe_label(label) || role.is_some_and(|r| !safe_label(r)) {
                return Err("Invalid control request.".into());
            }
            let mut scan = Scan::named(app, label, role);
            let result = super::platform::scan(app, &guard, &mut scan);
            guard.check()?;
            result.map_err(|_| {
                "Could not inspect controls. Check accessibility and use one visible window."
            })?;
            scan.finish()
        },
        |entries| match entries {
            [(handle, _)] => Ok(handle.clone()),
            _ => Err(STALE.into()),
        },
    )
}

pub(super) fn inspect(app: App, guard: &Guard) -> Result<String, String> {
    snapshot(
        app,
        guard,
        || {
            let mut scan = Scan::new();
            super::platform::scan(app, guard, &mut scan)?;
            scan.finish()
        },
        |entries| {
            let exposed: Vec<_> = entries
                .iter()
                .map(
                    |(handle, item)| json!({"handle":handle, "role":item.role, "label":item.label}),
                )
                .collect();
            Ok(
                json!({"app":app,"controls":exposed,"expires_seconds":LIFETIME.as_secs()})
                    .to_string(),
            )
        },
    )
}

fn snapshot<T>(
    app: App,
    guard: &Guard,
    scan: impl FnOnce() -> Result<Vec<Control>, String>,
    response: impl FnOnce(&[(String, Control)]) -> Result<T, String>,
) -> Result<T, String> {
    let generation = GENERATION.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
    let mut items = scan()?;
    items.truncate(LIMIT);
    let mut random = File::open("/dev/urandom").map_err(|e| e.to_string())?;
    let mut entries = Vec::new();
    for item in items {
        if !safe_label(&item.label) {
            continue;
        }
        let mut bytes = [0u8; 16];
        random.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        let handle = format!("{:032x}", u128::from_ne_bytes(bytes));
        entries.push((handle, item));
    }
    let reply = response(&entries)?;
    guard.check()?;
    let old = {
        let mut cache = CACHE.lock().map_err(|_| STALE)?;
        if GENERATION.load(Ordering::Acquire) != generation {
            return Err(STALE.into());
        }
        cache.replace(Snapshot {
            generation,
            app,
            made: Instant::now(),
            entries,
        })
    };
    drop(old);
    Ok(reply)
}

fn index(snapshot: &Snapshot, app: App, handle: &str) -> Result<usize, String> {
    if handle.len() != 32
        || app != snapshot.app
        || snapshot.made.elapsed() >= LIFETIME
        || snapshot.generation != GENERATION.load(Ordering::Acquire)
    {
        return Err(STALE.into());
    }
    snapshot
        .entries
        .iter()
        .position(|(k, _)| k == handle)
        .ok_or_else(|| STALE.into())
}

pub fn describe_control(app: App, handle: &str) -> Result<String, String> {
    let cache = CACHE.try_lock().map_err(|_| STALE)?;
    let snapshot = cache.as_ref().ok_or(STALE)?;
    let item = &snapshot.entries[index(snapshot, app, handle)?].1;
    Ok(format!("{app:?} · {} “{}”", item.role, item.label))
}

pub fn summarize_inspection(detail: &str) -> String {
    let count = serde_json::from_str::<Value>(detail)
        .ok()
        .and_then(|v| v.get("controls")?.as_array().map(Vec::len))
        .unwrap_or(0);
    format!(
        "Found {count} supported control{}.",
        if count == 1 { "" } else { "s" }
    )
}

pub(super) fn activate(app: App, handle: &str, guard: &Guard) -> Result<String, String> {
    let (mut snapshot, i) = {
        let mut cache = CACHE.lock().map_err(|_| STALE)?;
        let i = index(cache.as_ref().ok_or(STALE)?, app, handle)?;
        (cache.take().ok_or(STALE)?, i)
    };
    // Consume the entire snapshot even on failure. A retry needs a fresh read.
    let item = snapshot.entries.swap_remove(i).1;
    let verify = || {
        guard.check()?;
        if snapshot.generation != GENERATION.load(Ordering::Acquire)
            || snapshot.made.elapsed() >= LIFETIME
        {
            return Err(STALE.to_string());
        }
        Ok(())
    };
    verify()?;
    super::platform::press(app, &item, &verify)?;
    Ok(format!("Activated a {} in {app:?}", item.role))
}

#[cfg(all(test, target_os = "linux"))]
pub(super) fn modify_test_label(handle: &str) {
    let mut cache = CACHE.lock().unwrap();
    let (_, control) = cache
        .as_mut()
        .unwrap()
        .entries
        .iter_mut()
        .find(|(h, _)| h == handle)
        .unwrap();
    control.label.push_str(" (old)");
}

#[cfg(all(test, target_os = "linux"))]
pub(super) fn expire_test_snapshot() {
    CACHE.lock().unwrap().as_mut().unwrap().made -= LIFETIME;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn private_locations_and_hidden_characters_are_not_control_labels() {
        for name in [
            " /file",
            "https://site",
            "Help WWW.example.org",
            "user@org",
            "A\u{200b}B",
            "C:\\File",
            "MailTo:hello",
            "data:secret",
            "a\nb",
            "   ",
        ] {
            assert!(!shareable(name));
        }
        assert!(shareable("Turn on Wi-Fi"));
    }

    fn unique_match<'a>(
        app: App,
        label: &str,
        role: Option<&str>,
        candidates: impl Iterator<Item = (&'a str, &'static str)>,
    ) -> Result<usize, String> {
        let mut scan = Scan::named(app, label, role);
        for (index, (name, kind)) in candidates.enumerate() {
            if scan.stop_before_node(index, false) {
                break;
            }
            scan.offer(name.into(), kind, || index);
        }
        selected(scan)
    }

    fn selected(scan: Scan<'_, usize>) -> Result<usize, String> {
        let items = scan.finish()?;
        assert_eq!(items.len(), 1);
        Ok(items[0].identity)
    }

    #[test]
    fn visual_button_requires_one_readable_exact_native_match() {
        let mut scan = Scan::visual(None, "Save").unwrap();
        scan.offer("Save".into(), "checkbox", || 1);
        scan.offer("Save as".into(), "button", || 2);
        scan.offer("SAVE".into(), "button", || 3);
        assert_eq!(selected(scan), Ok(3));
        for label in ["", " Save", "Save\n", "mailto:me", "/private", "https://a"] {
            assert!(Scan::<usize>::visual(None, label).is_err());
        }
        let mut scan = Scan::visual(None, "seven").unwrap();
        scan.offer("7".into(), "button", || 1);
        assert!(selected(scan).is_err());
        let mut scan = Scan::visual(Some(App::Calculator), "seven").unwrap();
        scan.offer("7".into(), "button", || 1);
        assert_eq!(selected(scan), Ok(1));
        for duplicate in [false, true] {
            let mut scan = Scan::visual(None, "Save").unwrap();
            scan.offer("Save".into(), "button", || 1);
            if duplicate {
                scan.offer("Save".into(), "button", || 2);
            } else {
                scan.incomplete = true;
            }
            assert!(selected(scan).is_err());
        }
    }

    #[test]
    fn numbered_controls_keep_only_unambiguous_ordinary_buttons() {
        let mut numbered = Scan::numbered();
        let mut planner = Scan::new();
        for role in [
            "checkbox",
            "switch",
            "toggle",
            "radio",
            "menu",
            "menu button",
            "pop-up button",
        ] {
            numbered.offer(role.into(), role, || panic!("retained {role}"));
            planner.offer(role.into(), role, || 1);
            let mut named = Scan::named(App::Editor, role, Some(role));
            named.offer(role.into(), role, || 1);
            assert_eq!(selected(named), Ok(1));
        }
        assert_eq!(planner.finish().unwrap().len(), 7);
        numbered.offer("file:/hidden".into(), "button", || unreachable!());
        numbered.offer("Delete row".into(), "button", || 0);
        for i in 1..LIMIT {
            numbered.offer(format!("Item {i}"), "button", || i);
        }
        assert!(!numbered.stop_before_node(LIMIT + 8, false));
        numbered.offer("Delete  ROW".into(), "button", || unreachable!());
        numbered.offer("Later".into(), "button", || panic!("exceeded the cap"));
        assert!(numbered.stop_before_node(NODE_LIMIT, false));
        let buttons = numbered.finish().unwrap();
        assert_eq!(buttons.len(), LIMIT - 1);
        assert!(buttons.iter().enumerate().all(|(i, c)| c.identity == i + 1));
    }

    #[test]
    fn planner_inspection_still_returns_only_the_first_page() {
        let mut scan = Scan::new();
        for i in 0..LIMIT {
            assert!(!scan.stop_before_node(i, false));
            scan.offer(i.to_string(), "button", || i);
        }
        assert!(!scan.incomplete);
        assert!(scan.stop_before_node(LIMIT, false));
        assert!(scan.incomplete);
        let page = scan.finish().unwrap();
        assert_eq!(page.len(), 24);
        assert!(page.iter().enumerate().all(|(i, c)| i == c.identity));
    }

    #[test]
    fn an_unreadable_branch_invalidates_only_named_lookup() {
        for mut scan in [Scan::named(App::Notes, "File", None), Scan::new()] {
            scan.offer("File".into(), "menu", || 1);
            assert_eq!(scan.read(Ok::<_, ()>(None::<usize>)), Some(None));
            assert!(!scan.incomplete);
            assert_eq!(scan.read(Err::<usize, _>("private error")), None);
            assert!(!scan.stop_before_node(2, false));
            scan.offer("Edit".into(), "menu", || 2);
            if scan.requires_complete() {
                assert_eq!(selected(scan).unwrap_err(), INCOMPLETE);
            } else {
                let items = scan.finish().unwrap();
                assert_eq!(items.len(), 2);
                assert_eq!(items[0].identity, 1);
                assert_eq!(items[1].identity, 2);
            }
        }
    }

    #[test]
    fn named_lookup_retains_only_one_match_even_beyond_the_planner_page() {
        for first in [0, LIMIT, LIMIT + 1] {
            let mut scan = Scan::named(App::Calculator, "seven", Some("button"));
            for i in 0..NODE_LIMIT {
                assert!(!scan.stop_before_node(i, false));
                let (label, role) = if i == first {
                    ("7", "button")
                } else if i.is_multiple_of(2) {
                    ("seven", "menu")
                } else {
                    ("Other", "button")
                };
                scan.offer(label.into(), role, || {
                    assert_eq!(i, first, "built a nonmatching identity");
                    i
                });
                assert!(scan.items.len() <= 1);
            }
            assert_eq!(selected(scan), Ok(first));
        }
    }

    #[test]
    fn late_alias_duplicate_cannot_be_approved_or_retained() {
        for first in [0, LIMIT] {
            let mut scan = Scan::named(App::Calculator, "7", Some("button"));
            for i in 0..LIMIT + 2 {
                assert!(!scan.stop_before_node(i, false));
                let label = if i == first {
                    "seven"
                } else if i == LIMIT + 1 {
                    "7"
                } else {
                    "Other"
                };
                scan.offer(label.into(), "button", || {
                    assert_eq!(i, first);
                    i
                });
            }
            assert_eq!(scan.items.len(), 1);
            assert!(scan.stop_before_node(LIMIT + 2, false));
            assert_eq!(
                selected(scan).unwrap_err(),
                "More than one control matched. Be more specific."
            );
        }
    }

    #[test]
    fn a_single_match_before_the_node_time_or_queue_cutoff_is_inconclusive() {
        let one = || {
            let mut scan = Scan::named(App::Notes, "File", Some("menu"));
            scan.offer("File".into(), "menu", || 0);
            scan
        };
        let mut exact = one();
        assert!(!exact.stop_before_node(NODE_LIMIT - 1, false));
        assert_eq!(exact.queue_capacity(NODE_LIMIT - 1, 1), 1);
        assert_eq!(selected(exact), Ok(0));

        let mut nodes = one();
        assert!(nodes.stop_before_node(NODE_LIMIT, false));
        let mut expired = one();
        assert!(expired.stop_before_node(1, true));
        let mut queue = one();
        assert_eq!(queue.queue_capacity(NODE_LIMIT - 1, 2), 1);
        assert!(!queue.stop_before_node(1, false));
        for partial in [nodes, expired, queue] {
            assert_eq!(selected(partial).unwrap_err(), INCOMPLETE);
        }
    }

    #[test]
    fn named_control_requires_a_unique_exact_label_and_role() {
        let controls = [
            ("Save As", "button"),
            ("  Save ", "menu"),
            ("sAve", "button"),
        ];
        let find = |role| unique_match(App::Editor, " Save ", role, controls.into_iter());
        assert_eq!(find(Some("button")), Ok(2));
        assert_eq!(find(Some("menu")), Ok(1));
        assert!(find(Some("Button")).is_err());
        assert!(find(Some("checkbox")).is_err());
        assert_eq!(
            find(None).unwrap_err(),
            "More than one control matched. Be more specific."
        );
        let duplicate = [("Save", "button"), ("SAVE", "button")];
        assert!(unique_match(App::Editor, "save", Some("button"), duplicate.into_iter()).is_err());
    }

    #[test]
    fn named_control_has_no_fuzzy_or_non_ascii_folding() {
        for (requested, actual) in [
            ("Save", "Save As"),
            ("Save As", "Save  As"),
            ("save", "save…"),
            ("résumé", "RÉSUMÉ"),
            ("Save", "Save\n"),
            ("Save", "\tSave"),
        ] {
            let candidates = [(actual, "button")];
            assert_eq!(
                unique_match(App::Notes, requested, None, candidates.into_iter()).unwrap_err(),
                "No matching control found."
            );
        }
        assert!(label_matches(Some(App::Notes), " résumé ", "Résumé"));
    }

    #[test]
    fn digit_aliases_are_exact_bidirectional_and_calculator_only() {
        let names = [
            "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        ];
        for (i, word) in names.iter().enumerate() {
            let digit = i.to_string();
            assert!(label_matches(Some(App::Calculator), &digit, word));
            assert!(label_matches(
                Some(App::Calculator),
                &word.to_uppercase(),
                &digit
            ));
            assert!(!label_matches(Some(App::Browser), word, &digit));
        }
        for other in ["07", "7.", "seven button", "seventh", "７", "six"] {
            assert!(!label_matches(Some(App::Calculator), "7", other));
        }
        let both = [("7", "button"), (" Seven ", "button")];
        assert!(unique_match(App::Calculator, "seven", None, both.into_iter()).is_err());
    }

    #[test]
    fn named_control_rejects_cancellation_and_unsafe_requests_before_scan() {
        let cancelled = AtomicBool::new(true);
        assert!(prepare_control(App::Calculator, "7", None, &cancelled)
            .unwrap_err()
            .contains("cancelled"));
        let active = AtomicBool::new(false);
        for invalid in ["", " ", "private\n", "\u{202e}private", &"x".repeat(97)] {
            assert_eq!(
                prepare_control(App::Editor, invalid, None, &active).unwrap_err(),
                "Invalid control request."
            );
        }
    }
}
