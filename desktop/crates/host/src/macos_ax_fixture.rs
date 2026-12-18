//! Opt-in test only. Only the fixture child is eligible as an AX target.
use super::{identify, target, App};
use crate::{execute, insert_approved, prepare_insertion, Action};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Write},
    os::unix::fs::DirBuilderExt,
    path::PathBuf,
    process::{Child, Command, Stdio},
    sync::{atomic::AtomicBool, mpsc, OnceLock},
    thread,
    time::{Duration, Instant},
};

// Install before any native lookup. No path or PID is accepted from the user.
// The process is reaped only on teardown, so its PID cannot be recycled.
pub(super) static TARGET: OnceLock<(i32, String)> = OnceLock::new();

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Fixture {
    child: Child,
    replies: mpsc::Receiver<String>,
    _scratch: Scratch,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Fixture {
    fn launch() -> Self {
        let dir = PathBuf::from(format!("/private/tmp/rt-host-ax-{}", std::process::id()));
        fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let scratch = Scratch(dir);
        let contents = scratch.0.join("RTAXFixture.app/Contents");
        let binary = contents.join("MacOS/RTAXFixture");
        fs::create_dir_all(binary.parent().unwrap()).unwrap();
        fs::write(
            contents.join("Info.plist"),
            r#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>org.realtimechat.axfixture</string>
<key>CFBundleExecutable</key><string>RTAXFixture</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleName</key><string>RTAXFixture</string>
<key>CFBundleVersion</key><string>1</string>
</dict></plist>"#,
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
            _scratch: scratch,
        };
        let pid = i32::try_from(fixture.child.id()).unwrap();
        TARGET.set((pid, path)).unwrap();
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
        assert_eq!(state["bundle"], "org.realtimechat.axfixture");
        state
    }
}

fn button() -> Action {
    let app = App::Editor;
    let scan = execute(&Action::InspectUi { app }).unwrap();
    assert!(!scan.contains("A🙂B") && !scan.contains("rt-ax-test"));
    let data: Value = serde_json::from_str(&scan).unwrap();
    let mut buttons = data["controls"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["label"] == "Count press" && item["role"] == "button");
    let button = buttons.next().unwrap();
    let handle = button["handle"].as_str().unwrap().to_owned();
    assert!(buttons.next().is_none());
    Action::ActivateControl { app, handle }
}

#[test]
#[ignore = "logged-in macOS test account with Accessibility access only"]
fn document_and_caret() {
    assert_eq!(std::env::var("RT_TEST_AX").as_deref(), Ok("1"));
    super::preflight().unwrap();
    let mut fixture = Fixture::launch();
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
    fixture.call("reset");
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
