//! Isolated process because revocation cannot be reset for another test.
use rt_host::{execute_cancellable, prepare_insertion, process_revoked, revoke_process};
use rt_protocol::{Action, App};
use std::sync::atomic::AtomicBool;

#[test]
fn new_turns_cannot_undo_launcher_exit() {
    assert!(!process_revoked());
    std::thread::spawn(revoke_process).join().unwrap();
    revoke_process();
    assert!(process_revoked());
    let fresh = AtomicBool::new(false);
    let error = execute_cancellable(&Action::DescribeDesktop, &fresh).unwrap_err();
    assert!(error.contains("cancelled"));
    assert!(matches!(prepare_insertion(App::Editor, &fresh), Err(e) if e.contains("cancelled")));
}
