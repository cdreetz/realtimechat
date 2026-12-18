//! A move-only reservation. No IDs, labels or document contents cross the
//! transport boundary. Only the existing host worker handles the native object.
use super::{clear_controls, platform, Action, App, Guard};
use std::{
    hash::RandomState,
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};

pub(super) const MAX_DOCUMENT: i32 = 65_536;
const LIFETIME: Duration = Duration::from_secs(45);
const TIMEOUT: Duration = Duration::from_secs(3);

pub struct Insertion {
    app: App,
    destination: platform::Destination,
    key: RandomState,
    pub(super) expires: Instant,
}

fn supported(app: App) -> Result<(), String> {
    if matches!(app, App::Editor | App::Notes) {
        return Ok(());
    }
    Err("Only Editor and Notes accept dictation".into())
}

pub(super) fn validate(app: App, text: &str) -> Result<(), String> {
    supported(app)?;
    if text.is_empty() || text.len() > 4096 || text.chars().any(|c| c.is_control() && c != '\n') {
        return Err("Expected 1–4096 bytes of plain text, with optional newlines".into());
    }
    Ok(())
}

/// Call on a blocking worker before offering an approval. Native fingerprints
/// are keyed afresh per reservation. Do not surface raw provider/OS errors.
pub fn prepare_insertion(app: App, cancelled: &AtomicBool) -> Result<Insertion, String> {
    let guard = Guard {
        cancelled,
        deadline: Instant::now() + TIMEOUT,
    };
    guard.check()?;
    supported(app)?;
    let key = RandomState::new();
    let destination = platform::reserve(app, &key, &guard);
    guard.check()?;
    let destination = destination.map_err(|_| {
        "Could not verify one writable document. Check accessibility, use a short document and place the caret with no selection."
    })?;
    Ok(Insertion {
        app,
        destination,
        key,
        expires: Instant::now() + LIFETIME,
    })
}

/// Consumes this reservation even when cancelled, stale or unsuccessful.
/// The caller must preserve the exact action the user reviewed.
pub fn insert_approved(
    action: &Action,
    target: Insertion,
    cancelled: &AtomicBool,
) -> Result<String, String> {
    let Action::TypeText { app, text } = action else {
        return Err("Expected a text insertion".into());
    };
    if *app != target.app {
        return Err("Wrong dictation target".into());
    }
    validate(*app, text)?;
    if Instant::now() >= target.expires {
        return Err("Dictation approval expired".into());
    }
    let guard = Guard {
        cancelled,
        deadline: (Instant::now() + TIMEOUT).min(target.expires),
    };
    guard.check()?;
    clear_controls();
    platform::commit(*app, text, target.destination, &target.key, &guard).map_err(|_| {
        "Destination changed or insertion could not be verified. Check the document before retrying."
    })?;
    Ok(format!(
        "Inserted {} characters in {app:?}",
        text.chars().count()
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cancellation_and_app_gates_precede_access() {
        fn sendable<T: Send>() {}
        sendable::<Insertion>();
        assert!(prepare_insertion(App::Terminal, &AtomicBool::new(false)).is_err());
        assert!(prepare_insertion(App::Editor, &AtomicBool::new(true)).is_err());
    }
}
