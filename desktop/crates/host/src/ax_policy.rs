//! AX ownership rules independent of Apple frameworks, also tested on Linux.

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

#[cfg(test)]
mod tests {
    use super::*;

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
}
