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
    _scratch: Scratch,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if self.bundle == EDITOR {
            *TARGET.lock().unwrap() = None;
        } else {
            *OVERLAY.lock().unwrap() = None;
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Fixture {
    fn launch(bundle: &'static str) -> Self {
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
        let child = Command::new(&path)
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .current_dir(&scratch.0)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let mut fixture = Self {
            child,
            replies,
            bundle,
            _scratch: scratch,
        };
        let pid = i32::try_from(fixture.child.id()).unwrap();
        if bundle == EDITOR {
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

    fn call(&mut self, op: &str) -> Value {
        writeln!(self.child.stdin.as_mut().unwrap(), "{op}").unwrap();
        let line = self.replies.recv_timeout(Duration::from_secs(5)).unwrap();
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
            assert!(Instant::now() < deadline, "Unexpected activation {state}");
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
    use crate::VisualScene;

    assert_eq!(std::env::var("RT_TEST_OWNED_BUTTON").as_deref(), Ok("1"));
    let _session = session();
    let mut editor = Fixture::launch(EDITOR);
    editor.wait_active(true);
    let mut cover = Fixture::launch(COVER);
    assert!(require_owned_button(cover.child.id() as i32).is_err());
    assert!(require_owned_button(std::process::id() as i32).is_err());
    cover.call("panel");
    cover.wait_active(true);
    editor.wait_active(false);
    let point = editor.call("point");
    let x = u16::try_from(point["x"].as_u64().unwrap()).unwrap();
    let y = u16::try_from(point["y"].as_u64().unwrap()).unwrap();
    assert_eq!(point["x"], cover.call("point")["x"]);
    assert_eq!(point["y"], cover.call("point")["y"]);
    let cancelled = AtomicBool::new(false);
    let observe = || VisualScene::observe(&cancelled).unwrap();
    assert!(observe().resolve(x, y, "Other", &cancelled).is_err());
    assert!(observe().resolve(0, 0, "Count press", &cancelled).is_err());
    // While the model is looking at A, switch the retained window to B.
    // The original button object, position, owner and label are unchanged.
    let captured = observe();
    editor.call("document");
    assert_eq!(
        captured.resolve(x, y, "Count press", &cancelled).err(),
        Some("Document changed. Request a new screenshot.".into())
    );
    editor.call("reset");
    let resolve = || observe().resolve(x, y, "Count press", &cancelled).unwrap();
    let stale = resolve();
    editor.call("shift-button");
    assert!(stale.activate(&cancelled).is_err());
    editor.call("restore-button");
    let stale = resolve();
    editor.call("document");
    assert!(stale.activate(&cancelled).is_err());
    editor.call("reset");
    assert_eq!(editor.call("read")["presses"], 0);
    assert_eq!(cover.call("read")["presses"], 0);
    let button = resolve();
    assert!(button.description().contains("button “Count press”"));
    button.activate(&cancelled).unwrap();
    assert_eq!(editor.call("read")["presses"], 1);
    assert_eq!(cover.call("read")["presses"], 0);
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
    use crate::VisualScene;

    assert_eq!(std::env::var("RT_TEST_OWNED_MODEL").as_deref(), Ok("1"));
    assert_eq!(std::env::var("RT_TEST_OWNED_BUTTON").as_deref(), Ok("1"));
    let _session = session();
    let mut editor = Fixture::launch(EDITOR);
    editor.wait_active(true);
    let mut cover = Fixture::launch(COVER);
    let target = editor.child.id() as i32;
    require_owned_button(target).unwrap();
    assert!(require_owned_button(cover.child.id() as i32).is_err());
    assert!(require_owned_button(std::process::id() as i32).is_err());
    cover.call("model-card");
    editor.call("model-card");
    cover.wait_active(true);
    editor.wait_active(false);
    let center = editor.call("point");
    let overlay = cover.call("point");
    assert_eq!(center["x"], overlay["x"]);
    assert_eq!(center["y"], overlay["y"]);
    let cancelled = AtomicBool::new(false);
    let scene = VisualScene::observe(&cancelled).unwrap();
    let image = editor.call("model-jpeg");
    let jpeg = image["jpeg"].as_str().unwrap();
    assert!(jpeg.starts_with("/9j/") && jpeg.len() <= 360 * 1024 / 3 * 4);
    assert!(jpeg
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b"+/=".contains(&b)));
    // Keep the single protocol line separate from libtest's progress text.
    require_owned_button(target).unwrap();
    println!("\nTEST_BUTTON_JPEG {jpeg}");
    std::io::stdout().flush().unwrap();
    let (x, y) = model_point();
    cover.wait_active(true);
    editor.wait_active(false);
    require_owned_button(target).unwrap();
    let button = scene.resolve(x, y, "Count taps", &cancelled).unwrap();
    assert!(button.description().contains("button “Count taps”"));
    assert_eq!(editor.call("read")["presses"], 0);
    assert_eq!(cover.call("read")["presses"], 0);
    require_owned_button(target).unwrap();
    button.activate(&cancelled).unwrap();
    assert_eq!(editor.call("read")["presses"], 1);
    assert_eq!(cover.call("read")["presses"], 0);
    println!(
        "Model point {x} {y}, native center {} {}, Editor presses 1, Cover presses 0",
        center["x"], center["y"]
    );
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
