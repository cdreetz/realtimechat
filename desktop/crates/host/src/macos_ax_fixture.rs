//! Opt-in tests only. Only the Editor child is eligible as an AX target.
use super::{identify, target, App};
use crate::{execute, insert_approved, prepare_insertion, Action};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    os::unix::fs::DirBuilderExt,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{atomic::AtomicBool, mpsc, Mutex, MutexGuard},
    thread,
    time::{Duration, Instant},
};

const EDITOR: &str = "org.realtimechat.axfixture";
const COVER: &str = "org.realtimechat.axfixture.cover";

// No path or PID is accepted from the user. Remove the identity before
// reaping its process so the PID cannot be recycled while eligible.
pub(super) static TARGET: Mutex<Option<(i32, String)>> = Mutex::new(None);
static OVERLAY: Mutex<Option<(i32, String)>> = Mutex::new(None);
static OWNED_WINDOWS: AtomicBool = AtomicBool::new(false);

pub(super) fn owned_windows_active() -> bool {
    OWNED_WINDOWS.load(std::sync::atomic::Ordering::Acquire)
}

// Compiled only into the host test binary. Both unreaped AppKit children
// must still be running from the exact private bundles just built here.
pub(super) fn overlay_pid() -> Option<i32> {
    let verify = |entry: &Mutex<Option<(i32, String)>>| {
        let locked = entry.lock().unwrap();
        let (pid, expected) = locked.as_ref()?;
        let mut bytes = [0_u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
        (super::executable(*pid, &mut bytes)? == expected.as_str()).then_some(*pid)
    };
    verify(&TARGET)?;
    verify(&OVERLAY)
}

fn session() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    assert_eq!(std::env::var("RT_TEST_AX").as_deref(), Ok("1"));
    let serial = SERIAL.lock().unwrap();
    super::preflight().unwrap();
    serial
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Fixture {
    child: Child,
    replies: mpsc::Receiver<String>,
    bundle: &'static str,
    restore_to: Option<i32>,
    _scratch: Scratch,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        // Also attempt the guarded return on assertion failure. Never
        // panic, retry an activation or claim focus from a third app.
        let _ = self.return_focus();
        if self.bundle == EDITOR {
            *TARGET.lock().unwrap() = None;
            OWNED_WINDOWS.store(false, std::sync::atomic::Ordering::Release);
        } else {
            *OVERLAY.lock().unwrap() = None;
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Fixture {
    fn launch(bundle: &'static str) -> Self {
        Self::start(bundle, None)
    }

    fn start(bundle: &'static str, restore_to: Option<i32>) -> Self {
        assert!(matches!(bundle, EDITOR | COVER));
        let dir = PathBuf::from(format!(
            "/private/tmp/rt-host-ax-{}-{bundle}",
            std::process::id()
        ));
        fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let scratch = Scratch(dir);
        let contents = scratch.0.join("RTAXFixture.app/Contents");
        let binary = contents.join("MacOS/RTAXFixture");
        fs::create_dir_all(binary.parent().unwrap()).unwrap();
        fs::write(
            contents.join("Info.plist"),
            format!(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>{bundle}</string>
<key>CFBundleExecutable</key><string>RTAXFixture</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleName</key><string>RTAXFixture</string>
<key>CFBundleVersion</key><string>1</string>
</dict></plist>"#
            ),
        )
        .unwrap();
        let source = scratch.0.join("fixture.m");
        fs::write(&source, include_bytes!("../tests/fixture.m")).unwrap();
        let status = Command::new("/usr/bin/clang")
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .current_dir(&scratch.0)
            .args(["-fobjc-arc", "-fblocks"])
            .args(["-framework", "AppKit", "-framework", "Foundation"])
            .arg(source)
            .arg("-o")
            .arg(&binary)
            .status()
            .unwrap();
        assert!(status.success(), "AppKit fixture compilation failed");
        let path = binary.canonicalize().unwrap();
        let path = path.to_str().unwrap().to_owned();
        let (tx, replies) = mpsc::channel();
        let mut command = Command::new(&path);
        command.env_clear().env("PATH", "/usr/bin:/bin");
        if let Some(pid) = restore_to {
            assert!(
                pid > 1 && super::foreground_pid() == Some(pid),
                "Focus changed"
            );
            command.env("RT_AX_EXPECT_FRONT", pid.to_string());
        }
        let child = command
            .current_dir(&scratch.0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut fixture = Self {
            child,
            replies,
            bundle,
            restore_to,
            _scratch: scratch,
        };
        let pid = i32::try_from(fixture.child.id()).unwrap();
        if bundle == EDITOR {
            OWNED_WINDOWS.store(restore_to.is_some(), std::sync::atomic::Ordering::Release);
            *TARGET.lock().unwrap() = Some((pid, path));
        } else {
            *OVERLAY.lock().unwrap() = Some((pid, path));
        }
        let pipe = fixture.child.stdout.take().unwrap();
        thread::spawn(move || {
            for line in BufReader::new(pipe).lines().map_while(Result::ok) {
                if tx.send(line).is_err() {
                    break;
                }
            }
        });
        let ready = fixture.call("reset");
        assert_eq!(ready["focus"], 1);
        if bundle == COVER {
            assert!(TARGET.lock().unwrap().is_some());
            assert_eq!(identify(pid), None);
            return fixture;
        }
        assert_eq!(identify(pid), Some(App::Editor));
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Ok((owner, window)) = target(App::Editor) {
                assert_eq!(owner, pid);
                let doc = window.metadata("AXDocument").unwrap();
                if doc.as_deref() == Some("file:///rt-ax-test/A") {
                    break;
                }
            }
            assert!(Instant::now() < deadline, "Fixture not visible through AX");
            thread::sleep(Duration::from_millis(25));
        }
        fixture
    }

    fn return_focus(&mut self) -> bool {
        let Some(previous) = self.restore_to.take() else {
            return true;
        };
        let current = self.child.id() as i32;
        if super::foreground_pid() != Some(current)
            || self
                .child
                .stdin
                .as_mut()
                .is_none_or(|input| writeln!(input, "return-focus").is_err())
            || !self
                .replies
                .recv_timeout(Duration::from_secs(1))
                .is_ok_and(|line| line == "returned")
        {
            return false;
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < deadline {
            if super::foreground_pid() == Some(previous) {
                return true;
            }
            thread::sleep(Duration::from_millis(15));
        }
        false
    }

    fn call(&mut self, op: &str) -> Value {
        writeln!(self.child.stdin.as_mut().unwrap(), "{op}").unwrap();
        let line = self
            .replies
            .recv_timeout(Duration::from_secs(5))
            .unwrap_or_else(|why| panic!("{} fixture command failed: {why}", self.bundle));
        let state: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(state["pid"], self.child.id());
        assert_eq!(state["bundle"], self.bundle);
        state
    }

    fn wait_active(&mut self, expected: bool) {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let state = self.call("activation");
            if state["active"] == expected && state["key"] == expected && state["front"] == expected
            {
                return;
            }
            assert!(Instant::now() < deadline, "Unexpected activation");
            thread::sleep(Duration::from_millis(20));
        }
    }
}

// Visual tests can only inspect/press in the private, unreaped test child.
// Both the pid and executable have to match, including immediately before
// pressing. Neither the covering window nor any other app can qualify.
pub(super) fn require_owned_button(pid: i32) -> Result<(), String> {
    if overlay_pid().is_some()
        && TARGET
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|(p, _)| *p == pid)
        && identify(pid) == Some(App::Editor)
    {
        return Ok(());
    }
    Err("Visual test target is not the owned fixture.".into())
}

#[test]
#[ignore = "opt-in two owned AppKit children with existing Accessibility access"]
fn visual_button_under_panel() {
    assert_eq!(std::env::var("RT_TEST_OWNED_BUTTON").as_deref(), Ok("1"));
    let _session = session();
    let mut pair = owned_panel(false);
    let cancelled = AtomicBool::new(false);
    let (initial, (x, y)) = pair.observe(1, &cancelled);
    assert!(initial.resolve(x, y, "Other", &cancelled).is_err());
    let observe = |pair: &mut OwnedPanel, trial| {
        let (scene, center) = pair.observe(trial, &cancelled);
        assert_eq!(center, (x, y));
        scene
    };
    assert!(observe(&mut pair, 2)
        .resolve(0, 0, "Count press", &cancelled)
        .is_err());
    // While the model is looking at A, switch the retained window to B.
    // The original button object, position, owner and label are unchanged.
    let captured = observe(&mut pair, 3);
    pair.editor.call("document");
    assert_eq!(
        captured.resolve(x, y, "Count press", &cancelled).err(),
        Some("Document changed. Request a new screenshot.".into())
    );
    pair.editor.call("reset");
    let resolve = |pair: &mut OwnedPanel, trial| {
        observe(pair, trial)
            .resolve(x, y, "Count press", &cancelled)
            .unwrap()
    };
    let stale = resolve(&mut pair, 4);
    pair.editor.call("shift-button");
    assert!(stale.activate(&cancelled).is_err());
    pair.editor.call("restore-button");
    let stale = resolve(&mut pair, 5);
    pair.editor.call("document");
    assert!(stale.activate(&cancelled).is_err());
    pair.editor.call("reset");
    assert_eq!(pair.editor.call("read")["presses"], 0);
    assert_eq!(pair.cover.call("read")["presses"], 0);
    let button = resolve(&mut pair, 6);
    assert!(button.description().contains("button “Count press”"));
    button.activate(&cancelled).unwrap();
    assert_eq!(pair.editor.call("read")["presses"], 1);
    assert_eq!(pair.cover.call("read")["presses"], 0);
}

// Bound even an unterminated response. A blocked stdin reader must not
// retain the fixture children when a model run fails or is interrupted.
fn model_point() -> (u16, u16) {
    let deadline = Instant::now() + Duration::from_secs(25);
    let mut input = libc::pollfd {
        fd: libc::STDIN_FILENO,
        events: libc::POLLIN,
        revents: 0,
    };
    let mut line = Vec::new();
    loop {
        let ms = deadline
            .saturating_duration_since(Instant::now())
            .as_millis();
        assert!(ms > 0, "Timed out waiting for the model");
        // SAFETY: a single live pollfd. This exact, opt-in test is the
        // only reader of stdin. Consume at most one available byte.
        let available = unsafe { libc::poll(&mut input, 1, ms as i32) };
        assert!(
            available == 1 && input.revents & libc::POLLIN != 0,
            "Missing model coordinates"
        );
        let mut byte = 0u8;
        let n = unsafe { libc::read(input.fd, std::ptr::addr_of_mut!(byte).cast(), 1) };
        assert_eq!(n, 1, "Missing model coordinates");
        if byte == b'\n' {
            break;
        }
        assert!(line.len() < 16 && (byte.is_ascii_digit() || byte == b' '));
        line.push(byte);
    }
    let (x, y) = std::str::from_utf8(&line).unwrap().split_once(' ').unwrap();
    let x = x.parse::<u16>().unwrap();
    let y = y.parse::<u16>().unwrap();
    assert!(x <= 1000 && y <= 1000);
    (x, y)
}

#[test]
#[ignore = "opt-in synthetic Editor JPEG and external model with existing Accessibility access"]
fn visual_model_under_panel() {
    owned_trials(&[None]);
}

#[test]
#[ignore = "opt-in sequential synthetic button approvals in two owned AppKit children"]
fn visual_model_trials_under_panel() {
    // Simulated (locate, user review) times in ms. No network, stdin, JPEG
    // output or model. Every iteration renders and obtains a fresh scene.
    owned_trials(&[
        Some((0, 0)),
        Some((450, 100)),
        Some((1100, 300)),
        Some((1900, 550)),
    ]);
}

fn owned_error(message: &str) -> &'static str {
    // Never print native diagnostics, labels, document metadata or endpoints.
    match message {
        s if s.starts_with("Press timed out") => "PRESS_TIMEOUT",
        s if s.starts_with("Press unavailable") => "PRESS_UNAVAILABLE",
        s if s.starts_with("Verify button position") => "AX_HIT_TEST",
        s if s.starts_with("Desktop request timed out") => "DEADLINE",
        s if s.contains("timed out") => "AX_TIMEOUT",
        s if s.starts_with("Document changed") => "DOCUMENT_CHANGED",
        s if s.starts_with("Cannot verify the same visible button") => "SCENE_CHANGED",
        s if s.starts_with("Cannot verify a unique visible window") => "WINDOW_AMBIGUOUS",
        s if s.starts_with("Window changed") => "WINDOW_CHANGED",
        s if s.starts_with("Control changed") => "CONTROL_CHANGED",
        s if s.starts_with("Control no longer visible") => "CONTROL_HIDDEN",
        s if s.starts_with("Button is unavailable") => "BUTTON_UNAVAILABLE",
        s if s.starts_with("No matching control") => "NO_MATCH",
        s if s.starts_with("Could not check all controls") => "SCAN_INCOMPLETE",
        s if s.contains("Accessibility error") => "AX_REJECTED",
        _ => "HOST_REFUSAL",
    }
}

thread_local! {
    static OWNED_STAGE: std::cell::Cell<Option<(usize, &'static str, Instant)>> = const { std::cell::Cell::new(None) };
}

// Enabled only within a timed step of an owned model trial. The caller
// supplies a compile-time tag, never pixel coordinates or AX/CG data.
pub(super) fn visual_note(code: &'static str) {
    if let Some((trial, stage, started)) = OWNED_STAGE.get() {
        let us = started.elapsed().as_micros();
        eprintln!("AX_OWNED trial={trial} stage={stage} code={code} elapsed_us={us}");
    }
}

// Emit a fixed stage even on startup or pipe failure, before libtest
// unwinds. Only the external one-shot test writes a JPEG on stdout.
fn owned_step<T>(
    trial: usize,
    stage: &'static str,
    operation: impl FnOnce() -> Result<T, String>,
) -> Result<T, &'static str> {
    struct Event<'a>(usize, &'a str, &'a str, Instant);
    impl Drop for Event<'_> {
        fn drop(&mut self) {
            OWNED_STAGE.set(None);
            let Self(trial, stage, code, started) = self;
            let us = started.elapsed().as_micros();
            eprintln!("AX_OWNED trial={trial} stage={stage} code={code} elapsed_us={us}");
        }
    }
    eprintln!("AX_OWNED trial={trial} stage={stage} code=BEGIN elapsed_us=0");
    let mut event = Event(trial, stage, "FIXTURE_FAILED", Instant::now());
    OWNED_STAGE.set(Some((trial, stage, event.3)));
    let result = operation().map_err(|message| owned_error(&message));
    event.2 = result.as_ref().err().copied().unwrap_or("OK");
    drop(event);
    result
}

fn card_geometry(reply: &Value, key: &str) -> super::Frame {
    let values = &reply[key];
    super::Frame {
        x: values[0].as_f64().unwrap(),
        y: values[1].as_f64().unwrap(),
        width: values[2].as_f64().unwrap(),
        height: values[3].as_f64().unwrap(),
    }
}

struct OwnedPanel {
    editor: Fixture,
    cover: Fixture,
    target: i32,
    panel: u32,
    button_frame: super::Frame,
}

fn owned_panel(model_card: bool) -> OwnedPanel {
    let mut editor = owned_step(0, "EDITOR", || {
        let mut child = Fixture::launch(EDITOR);
        child.wait_active(true);
        Ok(child)
    })
    .unwrap();
    let mut cover = owned_step(0, "COVER", || Ok(Fixture::launch(COVER))).unwrap();
    let target = editor.child.id() as i32;
    require_owned_button(target).unwrap();
    assert!(require_owned_button(cover.child.id() as i32).is_err());
    assert!(require_owned_button(std::process::id() as i32).is_err());
    owned_step(0, "LAYOUT", || {
        let layout = if model_card { "model-card" } else { "panel" };
        editor.call(layout);
        cover.call(layout);
        cover.wait_active(true);
        editor.wait_active(false);
        // Allow two display intervals for AppKit to commit both new frames.
        // No geometry retries. A mismatch in the sample below fails the trial.
        thread::sleep(Duration::from_millis(34));
        Ok(())
    })
    .unwrap();
    let (button_frame, panel) = owned_step(0, "POSITION", || {
        let setup = editor.call("model-geometry");
        let usable = card_geometry(&setup, "usable");
        let mut button = card_geometry(&setup, "button");
        let (dx, dy) = super::visual::fixture_offset(target, usable, button)?;
        if (dx, dy) != (0, 0) {
            visual_note("MOVE_OWNED_PAIR");
            let offset = format!("model-offset {dx} {dy}");
            editor.call(&offset);
            cover.call(&offset);
            button.x += f64::from(dx);
            button.y += f64::from(dy);
        }
        require_owned_button(target)?;
        let panel = cover.call("model-panel")["panel"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|n| *n > 0);
        let Some(panel) = panel else {
            visual_note("PANEL_ORDER_REFUSED");
            return Err("Unexpected activation".into());
        };
        // AppKit can acknowledge an origin before the compositor presents
        // the final surface. A single setup interval, never a retry.
        thread::sleep(Duration::from_millis(180));
        for child in [&mut cover, &mut editor] {
            if card_geometry(&child.call("model-geometry"), "button") != button {
                visual_note("PAIR_MISALIGNED");
                return Err("Window changed".into());
            }
        }
        Ok((button, panel))
    })
    .unwrap();
    OwnedPanel {
        editor,
        cover,
        target,
        panel,
        button_frame,
    }
}

impl OwnedPanel {
    fn observe(
        &mut self,
        trial: usize,
        cancelled: &AtomicBool,
    ) -> (crate::VisualScene, (u16, u16)) {
        let target = self.target;
        let (editor, cover) = (&mut self.editor, &mut self.cover);
        let center = owned_step(trial, "PANEL", || {
            require_owned_button(target)?;
            cover.wait_active(true);
            editor.wait_active(false);
            let point = editor.call("point");
            let overlay = cover.call("point");
            assert_eq!(point["x"], overlay["x"]);
            assert_eq!(point["y"], overlay["y"]);
            let coord = |axis: &str| u16::try_from(point[axis].as_u64().unwrap()).unwrap();
            Ok((coord("x"), coord("y")))
        })
        .unwrap();
        let scene =
            owned_step(trial, "OBSERVE", || crate::VisualScene::observe(cancelled)).unwrap();
        owned_step(trial, "READY", || {
            let overlay = cover.call("activation");
            let behind = editor.call("activation");
            for flag in ["active", "key", "front"] {
                if overlay[flag].as_bool() != Some(true) || behind[flag].as_bool() != Some(false) {
                    visual_note("PANEL_NOT_KEY");
                    return Err("Unexpected activation".into());
                }
            }
            scene.verify_fixture_panel(target, self.panel, center, self.button_frame, cancelled)
        })
        .unwrap();
        (scene, center)
    }
}

fn owned_trials(trials: &[Option<(u64, u64)>]) {
    assert!(matches!(
        std::env::var("RT_TEST_OWNED_MODEL").as_deref(),
        Ok("1")
    ));
    assert!(matches!(
        std::env::var("RT_TEST_OWNED_BUTTON").as_deref(),
        Ok("1")
    ));
    let _session = session();
    let mut pair = owned_panel(true);
    let target = pair.target;
    let cancelled = AtomicBool::new(false);
    for (index, &delay) in trials.iter().enumerate() {
        let trial = index + 1;
        let (scene, center) = pair.observe(trial, &cancelled);
        let (editor, cover) = (&mut pair.editor, &mut pair.cover);
        owned_step(trial, "RENDER", || {
            let image = editor.call("model-jpeg");
            let jpeg = image["jpeg"].as_str().unwrap();
            assert!(jpeg.starts_with("/9j/") && jpeg.len() <= 360 * 1024 / 3 * 4);
            assert!(jpeg
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"+/=".contains(&b)));
            require_owned_button(target)?;
            if delay.is_none() {
                println!("\nTEST_BUTTON_JPEG {jpeg}");
                std::io::stdout().flush().unwrap();
            }
            Ok(())
        })
        .unwrap();
        let (x, y) = owned_step(trial, "LOCATE", || {
            if let Some((ms, _)) = delay {
                thread::sleep(Duration::from_millis(ms));
                Ok(center)
            } else {
                Ok(model_point())
            }
        })
        .unwrap();
        let button = owned_step(trial, "RESOLVE", || {
            cover.wait_active(true);
            editor.wait_active(false);
            require_owned_button(target)?;
            scene.resolve(x, y, "Count taps", &cancelled)
        })
        .unwrap();
        owned_step(trial, "APPROVE", || {
            assert!(button.description().contains("button “Count taps”"));
            if let Some((_, ms)) = delay {
                thread::sleep(Duration::from_millis(ms));
            }
            require_owned_button(target)?;
            assert_eq!(editor.call("model-arm")["presses"], index);
            assert_eq!(cover.call("model-events")["presses"], 0);
            Ok(())
        })
        .unwrap();
        let result = owned_step(trial, "ACTIVATE", || button.activate(&cancelled));
        // A timed-out AXPress may already be in flight. Check the actual
        // counters even on failure. Never replay or continue after an error.
        let mut receipt = editor.call("model-events");
        if result.is_err() || receipt["presses"] == index {
            thread::sleep(Duration::from_millis(180));
            receipt = editor.call("model-events");
        }
        let other = cover.call("model-events");
        let callback = receipt["callback_us"].as_i64().unwrap();
        let code = if other["presses"] != 0 || other["other"] != 0 || receipt["other"] != 0 {
            "WRONG_TARGET"
        } else if receipt["presses"] == index {
            "MISSING"
        } else if receipt["presses"] != trial || callback < 0 {
            "COUNT_MISMATCH"
        } else if result.is_err() {
            "DELIVERED_AFTER_ERROR"
        } else {
            "CONFIRMED"
        };
        let us = callback.max(0);
        eprintln!("AX_OWNED trial={trial} stage=CALLBACK code={code} elapsed_us={us}");
        result.unwrap();
        assert_eq!(code, "CONFIRMED");
        if delay.is_none() {
            println!(
                "Model point {x} {y}, native center {} {}, Editor presses 1, Cover presses 0",
                center.0, center.1
            );
        }
    }
}

#[test]
#[ignore = "disposable logged-in macOS test desktop with Accessibility access only"]
fn focus_selected_process() {
    assert_eq!(std::env::var("RT_DISPOSABLE_MAC").as_deref(), Ok("1"));
    let _session = session();
    let mut editor = Fixture::launch(EDITOR);
    editor.wait_active(true);
    let mut cover = Fixture::launch(COVER);
    cover.wait_active(true);
    editor.wait_active(false);

    // Same executable name, window title, fields and button in both apps.
    // Only the exact editor PID and executable path qualify as a target.
    let before = editor.call("read");
    let other = cover.call("read");
    assert_eq!(
        execute(&Action::DescribeDesktop).unwrap(),
        "Supported windows [Editor]. Foreground other or none."
    );
    // Exercise a controller hint with real WindowServer ordering. The cover
    // is deliberately not our parent and cannot qualify in the live lookup.
    let list = super::windows().unwrap();
    let names = list.supported.iter().map(|&(app, _)| app);
    let cover_pid = i32::try_from(cover.child.id()).unwrap();
    assert_eq!(super::foreground_pid(), Some(cover_pid));
    assert!(!list.foreground.matches(App::Editor, None));
    assert_eq!(
        list.foreground.summary(names, Some(cover_pid)),
        "Supported windows [Editor]. Foreground controller. Editor is directly behind it."
    );
    let focus = Action::FocusApp { app: App::Editor };
    assert_eq!(execute(&focus).unwrap(), "Focused Editor");
    assert_eq!(
        execute(&Action::DescribeDesktop).unwrap(),
        "Supported windows [Editor]. Foreground Editor."
    );
    // AppKit and NSWorkspace attest independently of the host's AX focus PID.
    editor.wait_active(true);
    cover.wait_active(false);
    assert_eq!(super::foreground_pid(), Some(editor.child.id() as i32));
    assert_eq!(execute(&focus).unwrap(), "Editor is already in front");
    assert_eq!(editor.call("read"), before);
    assert_eq!(cover.call("read"), other);
}

#[test]
#[ignore = "disposable logged-in macOS test desktop with Accessibility access only"]
fn visible_window_is_bound_to_the_same_child() {
    use crate::Layout;
    assert_eq!(std::env::var("RT_DISPOSABLE_MAC").as_deref(), Ok("1"));
    let _session = session();
    let mut editor = Fixture::launch(EDITOR);
    editor.wait_active(true);
    let mut cover = Fixture::launch(COVER);
    cover.wait_active(true);
    let before = editor.call("read");
    let other = cover.call("read");
    let cancelled = AtomicBool::new(false);
    let guard = || crate::Guard {
        cancelled: &cancelled,
        deadline: Instant::now() + Duration::from_secs(3),
    };
    let windows = super::visible(&guard()).unwrap();
    // The fixture build restricts this API to the unreaped editor child.
    assert_eq!(windows.len(), 1);
    let selected = &windows[0];
    assert_eq!(selected.pid, editor.child.id());
    assert_ne!(selected.id, 0);
    assert!(!selected.focused);
    assert!(!selected.owner.contains("Disposable AX test"));
    assert!(!selected.owner.contains("rt-ax-test"));
    let mut stale = selected.clone();
    stale.id = if selected.id == 1 { 2 } else { 1 };
    assert!(super::operate_visible(&stale, None, &guard()).is_err());
    let mut stale = selected.clone();
    stale.owner = "Other owner".into();
    assert!(super::operate_visible(&stale, None, &guard()).is_err());
    let mut stale = selected.clone();
    stale.pid = cover.child.id();
    assert!(super::operate_visible(&stale, Some(Layout::Left), &guard()).is_err());
    cover.wait_active(true);

    super::operate_visible(selected, None, &guard()).unwrap();
    editor.wait_active(true);
    cover.wait_active(false);
    let active = super::visible(&guard()).unwrap();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].id, selected.id);
    assert!(active[0].focused);
    super::operate_visible(selected, Some(Layout::BottomRight), &guard()).unwrap();
    let (_, window) = target(App::Editor).unwrap();
    let frame = window.frame().unwrap();
    let area = super::work_area().unwrap();
    assert!(frame.agrees(area.anchor(frame, Layout::BottomRight).unwrap()));
    cancelled.store(true, std::sync::atomic::Ordering::Release);
    assert!(super::operate_visible(selected, Some(Layout::Left), &guard()).is_err());
    assert!(window.frame().unwrap().agrees(frame));
    assert_eq!(editor.call("read"), before);
    assert_eq!(cover.call("read"), other);
}

#[test]
#[ignore = "disposable logged-in macOS test desktop with Accessibility access only"]
fn visible_control_requires_the_retained_window_and_path() {
    use crate::controls::Scan;
    use std::cell::Cell;

    assert_eq!(std::env::var("RT_DISPOSABLE_MAC").as_deref(), Ok("1"));
    let _session = session();
    let mut editor = Fixture::launch(EDITOR);
    editor.wait_active(true);
    let mut cover = Fixture::launch(COVER);
    cover.wait_active(true);
    let other = cover.call("read");
    let cancelled = AtomicBool::new(false);
    let guard = || crate::Guard {
        cancelled: &cancelled,
        deadline: Instant::now() + Duration::from_secs(3),
    };
    let windows = super::visible(&guard()).unwrap();
    assert_eq!(windows.len(), 1);
    let selected = &windows[0];
    assert_eq!(selected.pid, editor.child.id());
    assert!(!selected.focused);
    let inspect = |label: &str| {
        let mut scan = Scan::new();
        super::scan_visible(selected, &guard(), &mut scan).unwrap();
        let controls = scan.finish().unwrap();
        for item in &controls {
            for private in ["A🙂B", "private", "rt-ax-test", "Disposable AX test"] {
                assert!(!item.label.contains(private));
            }
        }
        let mut matches = controls.into_iter().filter(|c| c.label == label);
        let found = matches.next().expect("Missing fixture control");
        assert!(matches.next().is_none());
        found
    };
    let press =
        |control: &super::Control| super::press_visible(selected, control, &|| Ok(()), &guard());

    // The app with a matching button in front must not become the target.
    let before = editor.call("read");
    let item = inspect("Count press");
    let mut stale = selected.clone();
    stale.owner = "Other owner".into();
    assert!(super::press_visible(&stale, &item, &|| Ok(()), &guard()).is_err());
    assert!(super::press(App::Editor, &item, &|| Ok(())).is_err());
    let checks = Cell::new(0);
    let expire = || {
        checks.set(checks.get() + 1);
        if checks.get() > 2 {
            Err("Expired".into())
        } else {
            Ok(())
        }
    };
    assert_eq!(
        super::press_visible(selected, &item, &expire, &guard()).unwrap_err(),
        "Expired"
    );
    assert_eq!(editor.call("rebind-button"), before);
    assert!(press(&item).is_err());
    assert_eq!(editor.call("read"), before);

    // The document changes while checking AXEnabled on the approved object.
    let item = inspect("Count press");
    editor.call("switch-on-check");
    assert!(press(&item).is_err());
    assert_eq!(editor.call("read")["presses"], 0);
    editor.call("reset");
    editor.call("list");
    let menu = inspect("Row options");
    editor.call("scroll-out");
    assert!(press(&menu).is_err());
    editor.call("scroll-in");
    let menu = inspect("Row options");
    editor.call("rebind");
    assert!(press(&menu).is_err());
    assert_eq!(editor.call("read"), before);
    cover.wait_active(true);

    // A fresh approval can press the retained button in the selected
    // window. Verify the event via the fixture's private pipe.
    let fresh = inspect("Count press");
    press(&fresh).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    while editor.call("read")["presses"] == 0 {
        assert!(Instant::now() < deadline, "Button action not delivered");
        thread::sleep(Duration::from_millis(20));
    }
    let mut expected = before;
    expected["presses"] = json!(1);
    assert_eq!(editor.call("read"), expected);
    assert_eq!(cover.call("read"), other);
}

#[test]
#[ignore = "disposable logged-in macOS test desktop with Accessibility access only"]
fn verified_corner_placement() {
    use crate::Layout;
    assert_eq!(std::env::var("RT_DISPOSABLE_MAC").as_deref(), Ok("1"));
    let _session = session();
    let mut editor = Fixture::launch(EDITOR);
    editor.wait_active(true);
    let before = editor.call("read");
    let app = App::Editor;
    let (pid, window) = target(app).unwrap();
    let initial = window.frame().unwrap();
    let fixed = !window.size_settable().unwrap();
    let area = super::work_area().unwrap();
    assert_eq!(super::foreground_pid(), Some(pid));

    let cancelled = AtomicBool::new(true);
    let guard = crate::Guard {
        cancelled: &cancelled,
        deadline: Instant::now() + Duration::from_secs(3),
    };
    assert!(super::wait_for_front(app, Some(pid), &guard).is_err());
    assert!(super::place(&window, app, pid, Layout::TopRight, &guard).is_err());
    assert!(window.frame().unwrap().agrees(initial));

    for layout in [
        Layout::BottomRight,
        Layout::BottomLeft,
        Layout::TopLeft,
        Layout::TopRight,
    ] {
        execute(&Action::SnapWindow { app, layout }).unwrap();
        let (owner, current) = target(app).unwrap();
        assert_eq!(owner, pid);
        assert!(current.0 == window.0);
        let frame = current.frame().unwrap();
        let size = if fixed { initial } else { frame };
        assert!(frame.agrees(area.anchor(size, layout).unwrap()));
        assert_eq!(editor.call("read"), before);
    }
}

#[test]
#[ignore = "opt-in single owned AppKit window with existing Accessibility access"]
fn minimize_one_owned_window() {
    use crate::WindowSession;
    use std::sync::atomic::Ordering;
    assert_eq!(std::env::var("RT_TEST_OWNED_WINDOWS").as_deref(), Ok("1"));
    let _session = session();
    let previous = super::foreground_pid().expect("No verified foreground app");
    let mut editor = Fixture::start(EDITOR, Some(previous));
    editor.wait_active(true);
    editor.call("allow-minimize");
    let cancelled = AtomicBool::new(false);
    let guard = || crate::Guard {
        cancelled: &cancelled,
        deadline: Instant::now() + Duration::from_secs(3),
    };
    let only = super::visible(&guard()).unwrap();
    assert_eq!(only.len(), 1);
    let selected = &only[0];
    assert_eq!(selected.pid, editor.child.id());
    // Give the child a chance to finish its opening animation before the
    // test command. Resolve the same ID and PID, never a replacement.
    let (_, owner) = super::visible_owner(selected, &guard()).unwrap();
    let until = Instant::now() + Duration::from_secs(1);
    while super::resolve_visible(&owner, selected, &guard()).is_err() {
        assert!(Instant::now() < until, "Test window never stabilized");
        thread::sleep(Duration::from_millis(15));
    }
    let (_, windows) = WindowSession::default()
        .execute(&Action::ListWindows, &cancelled)
        .unwrap();
    let minimize = Action::MinimizeWindow {
        target: "window 1".into(),
    };
    let mut stale = selected.clone();
    stale.id = selected.id.wrapping_add(1);
    assert!(super::minimize_visible(&stale, &guard()).is_err());
    cancelled.store(true, Ordering::Release);
    assert!(windows.clone().execute(&minimize, &cancelled).is_err());
    cancelled.store(false, Ordering::Release);
    assert_eq!(editor.call("activation")["minimized"], false);
    editor.wait_active(true);
    let start = Instant::now();
    let (detail, after) = windows
        .execute(&minimize, &cancelled)
        .unwrap_or_else(|error| {
            panic!(
                "Minimize failed after {:?}, AppKit minimized={}. {error}",
                start.elapsed(),
                editor.call("activation")["minimized"]
            )
        });
    let elapsed = start.elapsed();
    assert_eq!(detail, format!("Minimized {}.", selected.owner));
    assert_eq!(editor.call("activation")["minimized"], true);
    assert!(super::visible(&guard()).unwrap().is_empty());
    assert!(after.execute(&minimize, &cancelled).is_err());
    if super::foreground_pid() == Some(previous) {
        editor.restore_to = None;
    } else {
        assert!(
            editor.return_focus(),
            "Could not confirm the foreground handoff"
        );
    }
    assert_eq!(super::foreground_pid(), Some(previous));
    eprintln!(
        "OWNED_MINIMIZE elapsed_us={} appkit=verified focus=restored",
        elapsed.as_micros()
    );
}

#[test]
#[ignore = "opt-in two owned AppKit windows with existing Accessibility access"]
fn tracked_window_requires_the_original_document_and_selected_window() {
    use crate::{execute_tracked, Layout};
    assert_eq!(std::env::var("RT_TEST_OWNED_WINDOWS").as_deref(), Ok("1"));
    let _session = session();
    let previous = super::foreground_pid().expect("No verified foreground app");
    let mut editor = Fixture::start(EDITOR, Some(previous));
    editor.wait_active(true);
    let app = App::Editor;
    let (pid, original) = target(app).unwrap();
    assert_eq!(pid as u32, editor.child.id());
    let owner = super::Element::app(pid).unwrap();
    let cancelled = AtomicBool::new(false);
    let sequence = std::cell::Cell::new(0);
    let pin = |action| {
        let stage = sequence.get() + 1;
        sequence.set(stage);
        assert!(super::foreground_pid() == Some(pid));
        let (detail, pin) = execute_tracked(&action, None, &cancelled).unwrap();
        assert!(!detail.contains("rt-ax-test"));
        pin.unwrap_or_else(|| panic!("Expected an exact window binding at step {stage}"))
    };
    let place =
        |pin, layout| execute_tracked(&Action::SnapWindow { app, layout }, Some(pin), &cancelled);
    let area = super::work_area().unwrap();
    let check = |window: &super::Element, layout| {
        let actual = window.frame().unwrap();
        assert!(actual.agrees(area.anchor(actual, layout).unwrap()));
    };

    // A different document can occupy the exact same AX and CG window.
    let before = original.frame().unwrap();
    let started = Instant::now();
    let first = pin(Action::OpenApp { app });
    eprintln!("Initial pinned launch {} us", started.elapsed().as_micros());
    editor.call("document");
    assert_eq!(
        place(first, Layout::TopLeft).err().as_deref(),
        Some(crate::WINDOW_CHANGED_MESSAGE)
    );
    assert!(original.frame().unwrap().agrees(before));
    editor.call("reset");

    // Exercise an explicit named placement, then the typed follow-up
    // while only the other owned test child stands in for our panel.
    let named = pin(Action::SnapWindow {
        app,
        layout: Layout::BottomRight,
    });
    check(&original, Layout::BottomRight);
    let mut cover = Fixture::start(COVER, Some(pid));
    cover.wait_active(true);
    editor.wait_active(false);
    let other = cover.call("read");
    let (_, placed) = place(named, Layout::TopLeft).unwrap();
    assert!(placed.is_some());
    check(&original, Layout::TopLeft);
    assert_eq!(cover.call("read"), other);
    assert!(cover.return_focus(), "Panel could not safely return focus");
    drop(cover);
    editor.wait_active(true);

    // Focus the Editor child and open a second window of that same PID.
    // Even its AXDocument matches. No write may affect either window.
    let selected = pin(Action::FocusApp { app });
    editor.wait_active(true);
    let before = original.frame().unwrap();
    editor.call("peer");
    let deadline = Instant::now() + Duration::from_secs(2);
    let peer = loop {
        if let Ok(peer) = owner.child("AXFocusedWindow") {
            if peer.0 != original.0 && super::windows().unwrap().supported.len() == 2 {
                break peer;
            }
        }
        assert!(Instant::now() < deadline, "Second owned window not visible");
        thread::sleep(Duration::from_millis(15));
    };
    peer.require_standard(pid).unwrap();
    let second = peer.frame().unwrap();
    assert!(!before.agrees(second));
    assert_eq!(
        place(selected, Layout::TopRight).err().as_deref(),
        Some(crate::WINDOW_CHANGED_MESSAGE)
    );
    assert!(original.frame().unwrap().agrees(before));
    assert!(peer.frame().unwrap().agrees(second));

    // A fresh explicit instruction can target the new selected window.
    let fresh = pin(Action::OpenApp { app });
    assert!(place(fresh, Layout::TopRight).unwrap().1.is_some());
    check(&peer, Layout::TopRight);
    assert!(original.frame().unwrap().agrees(before));
    assert!(
        editor.return_focus(),
        "Editor could not safely return focus"
    );
    drop(editor);
    assert!(super::foreground_pid() == Some(previous));
}

fn inspected() -> Vec<Value> {
    let app = App::Editor;
    let scan = execute(&Action::InspectUi { app }).unwrap();
    for private in [
        "A🙂B",
        "rt-ax-test",
        "private selection",
        "private offscreen",
        "private row",
        "private button",
    ] {
        assert!(!scan.contains(private));
    }
    let mut data: Value = serde_json::from_str(&scan).unwrap();
    serde_json::from_value(data["controls"].take()).unwrap()
}

fn control(label: &str, role: &str) -> Action {
    let app = App::Editor;
    let mut buttons = inspected()
        .into_iter()
        .filter(|item| item["label"] == label && item["role"] == role);
    let button = buttons.next().unwrap();
    let handle = button["handle"].as_str().unwrap().to_owned();
    assert!(buttons.next().is_none());
    assert_eq!(
        crate::describe_control(app, &handle).unwrap(),
        format!("Editor · {role} “{label}”")
    );
    Action::ActivateControl { app, handle }
}

fn button() -> Action {
    control("Count press", "button")
}

#[test]
#[ignore = "disposable logged-in macOS test desktop with Accessibility access only"]
fn named_control_beyond_inspection_page() {
    assert_eq!(std::env::var("RT_DISPOSABLE_MAC").as_deref(), Ok("1"));
    let _session = session();
    let mut fixture = Fixture::launch(EDITOR);
    fixture.wait_active(true);
    let mut expected = fixture.call("keypad");
    let app = App::Editor;
    let cancelled = AtomicBool::new(false);
    let named = |label: &str| crate::prepare_control(app, label, Some("button"), &cancelled);

    let page = inspected();
    assert_eq!(page.len(), 24);
    assert!(page.iter().any(|c| c["label"] == "Count press"));
    assert!(page.iter().all(|c| c["label"] != "Late key"));
    let old = page[0]["handle"].as_str().unwrap();
    let handle = named("late key").unwrap();
    assert!(crate::describe_control(app, old).is_err());
    assert_eq!(
        crate::describe_control(app, &handle).unwrap(),
        "Editor · button “Late key”"
    );
    let press = Action::ActivateControl { app, handle };
    execute(&press).unwrap();
    assert!(execute(&press).is_err());
    let deadline = Instant::now() + Duration::from_secs(2);
    while fixture.call("read")["late"] == 0 {
        assert!(Instant::now() < deadline, "Late key press not delivered");
        thread::sleep(Duration::from_millis(20));
    }
    expected["late"] = json!(1);
    assert_eq!(fixture.call("read"), expected);

    // An early toolbar match is no longer unique. A failed lookup must
    // invalidate the previous approval just as a successful one does.
    let prior = named("Count press").unwrap();
    assert_eq!(fixture.call("duplicate"), expected);
    assert_eq!(
        named("Count press").unwrap_err(),
        "More than one control matched. Be more specific."
    );
    assert!(crate::describe_control(app, &prior).is_err());
    assert_eq!(fixture.call("read"), expected);
}

#[test]
#[ignore = "disposable logged-in macOS test desktop with Accessibility access only"]
fn nested_visible_controls() {
    assert_eq!(std::env::var("RT_DISPOSABLE_MAC").as_deref(), Ok("1"));
    let _session = session();
    let mut fixture = Fixture::launch(EDITOR);
    fixture.wait_active(true);
    fixture.call("reset");
    let before = fixture.call("list");
    let press = control("Row options", "menu button");
    // Same enabled button, same document, but its group is no longer a
    // visible child. An empty viewport must not expose the first 64 rows.
    fixture.call("scroll-out");
    assert_eq!(
        execute(&press).unwrap_err(),
        "Control no longer visible. Inspect again"
    );
    assert_eq!(fixture.call("read"), before);
    assert!(inspected()
        .iter()
        .all(|item| item["label"] != "Row options"));
    fixture.call("scroll-in");
    assert!(execute(&press).is_err());

    // Membership, row view and button are unchanged. Only the row's
    // private identifier now points at a different underlying item.
    let press = control("Row options", "menu button");
    assert_eq!(fixture.call("rebind"), before);
    assert_eq!(
        execute(&press).unwrap_err(),
        "Control changed. Inspect again"
    );
    assert!(execute(&press).is_err());
    assert_eq!(fixture.call("read"), before);

    let press = control("Row options", "menu button");
    fixture.call("popup");
    assert_eq!(
        execute(&press).unwrap_err(),
        "Control changed. Inspect again"
    );
    assert_eq!(fixture.call("read"), before);

    let press = control("Row options", "pop-up button");
    execute(&press).unwrap();
    assert!(execute(&press).is_err());
    let deadline = Instant::now() + Duration::from_secs(2);
    while fixture.call("read")["menus"] == 0 {
        assert!(Instant::now() < deadline, "Nested press not delivered");
        thread::sleep(Duration::from_millis(20));
    }
    let mut expected = before;
    expected["menus"] = json!(1);
    assert_eq!(fixture.call("read"), expected);
}

#[test]
#[ignore = "logged-in macOS test account with Accessibility access only"]
fn document_and_caret() {
    let _session = session();
    let mut fixture = Fixture::launch(EDITOR);
    let app = App::Editor;
    let cancelled = AtomicBool::new(false);
    let insert = Action::TypeText {
        app,
        text: "Ω".into(),
    };

    // These fields start with identical content and UTF-16 caret positions.
    // Each mutation must independently invalidate the original approval.
    for op in ["caret", "select", "edit", "document", "focus"] {
        let before = fixture.call("reset");
        assert_eq!(before["first"], "A🙂B");
        assert_eq!(before["range"], json!([3, 0]));
        assert_eq!(before["focus"], 1);
        let approved = prepare_insertion(app, &cancelled).unwrap();
        let changed = fixture.call(op);
        let mut expected = before;
        match op {
            "caret" => expected["range"] = json!([1, 0]),
            "select" => expected["range"] = json!([1, 2]),
            "edit" => expected["first"] = json!("Z🙂B"),
            "document" => expected["document"] = json!("file:///rt-ax-test/B"),
            "focus" => expected["focus"] = json!(2),
            _ => unreachable!(),
        }
        assert_eq!(changed, expected, "{op}");
        if op == "select" {
            assert!(prepare_insertion(app, &cancelled).is_err());
        } else {
            // A generic loss of Accessibility must not pass a negative case.
            prepare_insertion(app, &cancelled).unwrap();
        }
        let err = insert_approved(&insert, approved, &cancelled).unwrap_err();
        assert!(err.starts_with("Destination changed"), "{op}: {err}");
        assert_eq!(fixture.call("read"), changed, "{op}");
    }

    // The primary range still reports the reviewed caret. The final
    // AXSelectedTextRanges reads a single, newly selected emoji instead.
    let mut selected = fixture.call("reset");
    let approved = prepare_insertion(app, &cancelled).unwrap();
    assert_eq!(fixture.call("select-on-check"), selected);
    let error = insert_approved(&insert, approved, &cancelled).unwrap_err();
    assert!(error.starts_with("Destination changed"));
    selected["range"] = json!([1, 2]);
    assert_eq!(fixture.call("read"), selected);

    fixture.call("reset");
    let approved = prepare_insertion(app, &cancelled).unwrap();
    insert_approved(&insert, approved, &cancelled).unwrap();
    let after = fixture.call("read");
    assert_eq!(after["first"], "A🙂ΩB");
    assert_eq!(after["other"], "A🙂B");

    // The window title, button, and both text values are unchanged.
    for op in ["document", "focus"] {
        fixture.call("reset");
        let press = button();
        let changed = fixture.call(op);
        let error = execute(&press).unwrap_err();
        assert_eq!(error, "Document changed. Inspect again");
        assert_eq!(fixture.call("read"), changed);
        assert!(execute(&press).is_err());
    }
    // AX initially returns the approved document. Reading AXEnabled on the
    // same button switches the document without changing the label or field.
    let before = fixture.call("reset");
    let press = button();
    assert_eq!(fixture.call("switch-on-check"), before);
    let error = execute(&press).unwrap_err();
    assert_eq!(error, "Document changed. Inspect again");
    let mut changed = before.clone();
    changed["document"] = json!("file:///rt-ax-test/B");
    assert_eq!(fixture.call("read"), changed);
    // Even after returning to the original document the handle is consumed.
    assert_eq!(fixture.call("reset"), before);
    assert!(execute(&press).is_err());
    assert_eq!(fixture.call("read"), before);

    // Reuse the standalone object with the same role, title and document.
    // Only the actionable node's private AXIdentifier changes after review.
    let handle = crate::prepare_control(app, "Count press", Some("button"), &cancelled).unwrap();
    assert_eq!(
        crate::describe_control(app, &handle).unwrap(),
        "Editor · button “Count press”"
    );
    let press = Action::ActivateControl { app, handle };
    assert_eq!(fixture.call("rebind-button"), before);
    assert_eq!(
        execute(&press).unwrap_err(),
        "Control changed. Inspect again"
    );
    assert!(execute(&press).is_err());
    assert_eq!(fixture.call("read"), before);

    // A new inspection can approve the rebound button exactly once.
    let press = button();
    execute(&press).unwrap();
    assert!(execute(&press).is_err());
    let deadline = Instant::now() + Duration::from_secs(2);
    while fixture.call("read")["presses"] == 0 {
        assert!(Instant::now() < deadline, "Button action not delivered");
        thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(fixture.call("read")["presses"], 1);
}
