use super::{platform::Identity, App, Guard};
use serde_json::{json, Value};
use std::{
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

pub(super) struct Control {
    pub label: String,
    pub role: &'static str,
    pub identity: Identity,
}

/// Inspection may return a bounded prefix. A name alone cannot identify
/// a unique target if any of the supported tree was skipped for budget.
pub(super) struct Scan<T = Control> {
    pub items: Vec<T>,
    pub truncated: bool,
}

impl<T> Scan<T> {
    pub fn new() -> Self {
        Self {
            items: Vec::new(),
            truncated: false,
        }
    }

    /// Called only with a pending node. Finishing exactly at a limit is
    /// fine if the queue drained. A clipped branch remains clipped even
    /// as inspection continues over the rest of the retained queue.
    pub fn stop_before_node(&mut self, visited: usize, expired: bool) -> bool {
        let stop = expired || visited >= NODE_LIMIT || self.items.len() >= LIMIT;
        self.truncated |= stop;
        stop
    }

    pub fn queue_capacity(&mut self, queued: usize, incoming: usize) -> usize {
        let room = NODE_LIMIT.saturating_sub(queued);
        self.truncated |= incoming > room;
        room
    }

    fn for_named_lookup(self) -> Result<Vec<T>, String> {
        if self.truncated || self.items.len() > LIMIT {
            return Err(INCOMPLETE.into());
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

fn label_matches(app: App, requested: &str, actual: &str) -> bool {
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
    app == App::Calculator
        && DIGITS.iter().any(|&(digit, word)| {
            (requested == digit && actual.eq_ignore_ascii_case(word))
                || (actual == digit && requested.eq_ignore_ascii_case(word))
        })
}

fn unique_match<'a>(
    app: App,
    label: &str,
    role: Option<&str>,
    candidates: impl Iterator<Item = (&'a str, &'a str)>,
) -> Result<usize, String> {
    let mut found = None;
    for (index, (name, kind)) in candidates.enumerate() {
        if !safe_label(name)
            || role.is_some_and(|expected| kind != expected)
            || !label_matches(app, label, name)
        {
            continue;
        }
        if found.replace(index).is_some() {
            return Err("More than one control matched. Be more specific.".into());
        }
    }
    found.ok_or_else(|| "No matching control found.".into())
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
            let scan = super::platform::scan(app, &guard);
            guard.check()?;
            let mut controls = scan
                .map_err(|_| {
                    "Could not inspect controls. Check accessibility and use one visible window."
                })?
                .for_named_lookup()?;
            let index = unique_match(
                app,
                label,
                role,
                controls.iter().map(|c| (c.label.as_str(), c.role)),
            )?;
            Ok(vec![controls.swap_remove(index)])
        },
        |entries| match entries {
            [(handle, _)] => Ok(handle.clone()),
            _ => Err(STALE.into()),
        },
    )
}

pub(super) fn inspect(
    app: App,
    guard: &Guard,
    scan: impl FnOnce() -> Result<Scan, String>,
) -> Result<String, String> {
    snapshot(
        app,
        guard,
        || Ok(scan()?.items),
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

    fn full_page() -> Scan<(&'static str, &'static str)> {
        let mut scan = Scan::new();
        for i in 0..LIMIT {
            assert!(!scan.stop_before_node(i, false));
            let label = if i == 0 { "File" } else { "Other" };
            scan.items.push((label, "menu"));
        }
        scan
    }

    fn find_file(scan: Scan<(&'static str, &'static str)>) -> Result<usize, String> {
        let entries = scan.for_named_lookup()?;
        unique_match(App::Notes, "File", Some("menu"), entries.into_iter())
    }

    #[test]
    fn exact_limit_is_complete_only_without_another_pending_node() {
        assert_eq!(find_file(full_page()), Ok(0));
        let mut duplicate = full_page();
        duplicate.items[LIMIT - 1] = ("FILE", "menu");
        assert_eq!(
            find_file(duplicate).unwrap_err(),
            "More than one control matched. Be more specific."
        );

        let mut clipped = full_page();
        assert!(clipped.stop_before_node(LIMIT, false));
        // Inspection still sees the original prefix. The next control
        // could be a second File menu, so no name-only approval is safe.
        assert_eq!(clipped.items.len(), LIMIT);
        assert_eq!(find_file(clipped).unwrap_err(), INCOMPLETE);
    }

    #[test]
    fn a_single_match_before_the_node_time_or_queue_cutoff_is_inconclusive() {
        let one = || {
            let mut scan = Scan::new();
            scan.items.push(("File", "menu"));
            scan
        };
        let mut exact = one();
        assert!(!exact.stop_before_node(NODE_LIMIT - 1, false));
        assert_eq!(exact.queue_capacity(NODE_LIMIT - 1, 1), 1);
        assert_eq!(find_file(exact), Ok(0));

        let mut nodes = one();
        assert!(nodes.stop_before_node(NODE_LIMIT, false));
        let mut expired = one();
        assert!(expired.stop_before_node(1, true));
        let mut queue = one();
        assert_eq!(queue.queue_capacity(NODE_LIMIT - 1, 2), 1);
        assert!(!queue.stop_before_node(1, false));
        for partial in [nodes, expired, queue] {
            assert_eq!(find_file(partial).unwrap_err(), INCOMPLETE);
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
        assert!(label_matches(App::Notes, " résumé ", "Résumé"));
    }

    #[test]
    fn digit_aliases_are_exact_bidirectional_and_calculator_only() {
        let names = [
            "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        ];
        for (i, word) in names.iter().enumerate() {
            let digit = i.to_string();
            assert!(label_matches(App::Calculator, &digit, word));
            assert!(label_matches(App::Calculator, &word.to_uppercase(), &digit));
            assert!(!label_matches(App::Browser, word, &digit));
        }
        for other in ["07", "7.", "seven button", "seventh", "７", "six"] {
            assert!(!label_matches(App::Calculator, "7", other));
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
