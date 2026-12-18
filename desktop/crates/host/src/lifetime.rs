//! A helper cannot acquire new desktop authority once its launcher goes away.
//! In particular, dropping a Tokio task does not stop a blocking AX call.
use std::sync::atomic::{AtomicBool, Ordering};

static REVOKED: AtomicBool = AtomicBool::new(false);

/// Terminal even for future operations with fresh per-turn cancellation flags.
pub fn revoke_process() {
    REVOKED.store(true, Ordering::Release);
}

/// Called by the launcher's helper at startup and by every host guard. On
/// macOS the helper may regain CPU before AppKit handles a sleep notification.
pub fn process_revoked() -> bool {
    #[cfg(target_os = "macos")]
    if !REVOKED.load(Ordering::Acquire) && !awake_since_start() {
        revoke_process();
    }
    REVOKED.load(Ordering::Acquire)
}

#[cfg(any(target_os = "macos", test))]
#[derive(Clone, Copy)]
struct Sample {
    before: i128,
    uptime: i128,
    after: i128,
}

#[cfg(any(target_os = "macos", test))]
impl Sample {
    fn still_awake(self, now: Self) -> bool {
        // Compare elapsed times, never the absolute epochs. The continuous
        // measurements bracket uptime. A long preemption during sampling is
        // ambiguous, so fail closed instead of accepting a stale action.
        let continuous = now.after - self.before;
        let awake = now.uptime - self.uptime;
        continuous >= 0 && awake >= 0 && continuous - awake < 50_000_000
    }
}

#[cfg(target_os = "macos")]
fn awake_since_start() -> bool {
    use libc::{clock_gettime, clockid_t, CLOCK_MONOTONIC_RAW, CLOCK_UPTIME_RAW};
    use std::sync::OnceLock;
    static INITIAL: OnceLock<Option<Sample>> = OnceLock::new();

    fn read(id: clockid_t) -> Option<i128> {
        let mut ts = std::mem::MaybeUninit::uninit();
        // SAFETY: clock_gettime writes the entire timespec on success.
        let ts = unsafe {
            if clock_gettime(id, ts.as_mut_ptr()) != 0 {
                return None;
            }
            ts.assume_init()
        };
        Some(i128::from(ts.tv_sec) * 1_000_000_000 + i128::from(ts.tv_nsec))
    }
    fn sample() -> Option<Sample> {
        Some(Sample {
            before: read(CLOCK_MONOTONIC_RAW)?,
            uptime: read(CLOCK_UPTIME_RAW)?,
            after: read(CLOCK_MONOTONIC_RAW)?,
        })
    }
    let start = INITIAL.get_or_init(sample);
    start.is_some_and(|first| sample().is_some_and(|now| first.still_awake(now)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sleep_invalidates_authority_even_if_the_action_deadline_was_paused() {
        let initial = Sample {
            before: 9_000_000_000,
            uptime: 10_000,
            after: 9_000_001_000,
        };
        let day = 86_400_000_000_000;
        let later = Sample {
            before: initial.before + day,
            uptime: initial.uptime + day,
            after: initial.after + day,
        };
        assert!(initial.still_awake(later));
        assert!(!initial.still_awake(Sample {
            uptime: later.uptime - 50_000_000,
            ..later
        }));
        assert!(!initial.still_awake(Sample {
            after: later.after + 1_000_000_000,
            ..later
        }));
    }
}
