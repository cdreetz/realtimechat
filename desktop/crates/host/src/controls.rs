use super::{platform::Identity, App, Guard};
use serde_json::{json, Value};
use std::{
    fs::File,
    io::Read,
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
    time::{Duration, Instant},
};

pub(super) const LIMIT: usize = 24;
const LIFETIME: Duration = Duration::from_secs(45);
const STALE: &str = "Control unavailable or changed. Inspect the app again.";
static GENERATION: AtomicU64 = AtomicU64::new(0);
static CACHE: Mutex<Option<Snapshot>> = Mutex::new(None);

pub(super) struct Control {
    pub label: String,
    pub role: &'static str,
    pub identity: Identity,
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

pub(super) fn inspect(
    app: App,
    guard: &Guard,
    scan: impl FnOnce() -> Result<Vec<Control>, String>,
) -> Result<String, String> {
    let generation = GENERATION.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
    let mut items = scan()?;
    items.truncate(LIMIT);
    let mut random = File::open("/dev/urandom").map_err(|e| e.to_string())?;
    let mut entries = Vec::new();
    let mut exposed = Vec::new();
    for item in items {
        if !safe_label(&item.label) {
            continue;
        }
        let mut bytes = [0u8; 16];
        random.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        let handle = format!("{:032x}", u128::from_ne_bytes(bytes));
        exposed.push(json!({"handle":handle, "role":item.role, "label":item.label}));
        entries.push((handle, item));
    }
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
    Ok(json!({"app":app,"controls":exposed,"expires_seconds":LIFETIME.as_secs()}).to_string())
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
