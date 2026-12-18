//! Target the document object directly. Global key events could land in a
//! terminal or browser if focus changed while the user approved a proposal.
use super::{safe_label, App, Control, Guard, Result, Window, LIMIT};
use dbus::{
    blocking::{stdintf::org_freedesktop_dbus::Properties, Connection, Proxy},
    Path,
};
use std::{
    fs,
    time::{Duration, Instant},
};

const TIMEOUT: Duration = Duration::from_millis(150);
const ROOT: &str = "/org/a11y/atspi/accessible/root";
const ACCESSIBLE: &str = "org.a11y.atspi.Accessible";
const TEXT: &str = "org.a11y.atspi.Text";
type Node = (String, Path<'static>);

pub(super) fn bus() -> Result<Connection> {
    let session = Connection::new_session()?;
    let broker = session.with_proxy("org.a11y.Bus", "/org/a11y/bus", TIMEOUT);
    let (address,): (String,) = broker.method_call("org.a11y.Bus", "GetAddress", ())?;
    Ok(Connection::new_address(&address)?)
}

fn app_node(conn: &Connection, pid: u32) -> Result<Node> {
    let registry = conn.with_proxy("org.a11y.atspi.Registry", ROOT, TIMEOUT);
    let (apps,): (Vec<Node>,) = registry.method_call(ACCESSIBLE, "GetChildren", ())?;
    let dbus = conn.with_proxy("org.freedesktop.DBus", "/org/freedesktop/DBus", TIMEOUT);
    let deadline = Instant::now() + Duration::from_millis(350);
    for (name, path) in apps.into_iter().take(256) {
        if Instant::now() >= deadline {
            return Err("Accessibility process lookup timed out".into());
        }
        if !name.starts_with(':') {
            continue;
        }
        let id: std::result::Result<(u32,), dbus::Error> = dbus.method_call(
            "org.freedesktop.DBus",
            "GetConnectionUnixProcessID",
            (name.as_str(),),
        );
        if matches!(id, Ok((id,)) if id == pid) {
            return Ok((name, path));
        }
    }
    Err("App has no AT-SPI accessibility tree. Enable accessibility and try again".into())
}

// State indices are defined in atspi-constants.h, AtspiStateType.
const SHOWING: u32 = 1 << 25;
const DOCUMENT: u32 = SHOWING | (1 << 7) | (1 << 8) | (1 << 17); // editable, enabled, multi-line

fn states(node: &Proxy<'_, &Connection>) -> Result<u32> {
    let (bits,): (Vec<u32>,) = node.method_call(ACCESSIBLE, "GetState", ())?;
    Ok(bits.first().copied().unwrap_or_default())
}

fn document(conn: &Connection, pid: u32) -> Result<Node> {
    let (name, root) = app_node(conn, pid)?;
    let mut stack = vec![root];
    let mut target = None;
    let deadline = Instant::now() + Duration::from_millis(300);
    let mut remaining = 512;
    while let Some(path) = stack.pop() {
        if Instant::now() >= deadline || remaining == 0 {
            return Err("Could not disambiguate the document in time".into());
        }
        remaining -= 1;
        let node = conn.with_proxy(name.as_str(), path.clone(), TIMEOUT);
        let state = states(&node)?;
        if state & DOCUMENT == DOCUMENT {
            let (role,): (String,) = node.method_call(ACCESSIBLE, "GetRoleName", ())?;
            if matches!(role.as_str(), "text" | "document text") {
                if target.replace(path).is_some() {
                    return Err("More than one editable document is visible".into());
                }
                continue;
            }
        }
        if &*path != ROOT && state & SHOWING == 0 {
            continue;
        }
        let (children,): (Vec<Node>,) = node.method_call(ACCESSIBLE, "GetChildren", ())?;
        if children.len() + stack.len() > remaining {
            return Err("Editor accessibility tree too large".into());
        }
        for (owner, child) in children {
            if owner == name {
                stack.push(child);
            }
        }
    }
    target
        .map(|path| (name, path))
        .ok_or_else(|| "No unique visible, editable document".into())
}

pub(super) fn insert(app: App, pid: u32, text: &str, guard: &Guard) -> Result<()> {
    let editor = match app {
        App::Notes => "/usr/bin/mousepad",
        App::Editor => "/usr/bin/gedit",
        _ => return Err("Unsupported dictation target".into()),
    };
    if fs::read_link(format!("/proc/{pid}/exe"))? != fs::canonicalize(editor)? {
        return Err("Could not verify editor executable".into());
    }
    let conn = bus()?;
    let (name, path) = document(&conn, pid)?;
    let node = conn.with_proxy(name, path, TIMEOUT);
    let caret: i32 = node.get(TEXT, "CaretOffset")?;
    let (selected,): (i32,) = node.method_call(TEXT, "GetNSelections", ())?;
    if caret < 0 || selected != 0 || states(&node)? & DOCUMENT != DOCUMENT {
        return Err("Place the caret in an editable document with no selection".into());
    }
    guard.check()?;
    let (accepted,): (bool,) = node.method_call(
        "org.a11y.atspi.EditableText",
        "InsertText",
        (caret, text, text.len() as i32),
    )?;
    if !accepted {
        return Err("The editor declined text insertion".into());
    }
    Ok(())
}

const ACTION: &str = "org.a11y.atspi.Action";

#[derive(Eq, PartialEq)]
pub(crate) struct Identity {
    window: Window,
    pid: u32,
    owner: String,
    path: Path<'static>,
    action: String,
    toggled: u32,
}

fn button(
    node: &Proxy<'_, &Connection>,
    bits: u32,
) -> Result<Option<(&'static str, String, String)>> {
    // Never expose editable text, passwords, links, lists or generic custom actions.
    const REQUIRED: u32 = SHOWING | (1 << 8) | (1 << 24); // enabled, sensitive
    if bits & REQUIRED != REQUIRED {
        return Ok(None);
    }
    let (role,): (String,) = node.method_call(ACCESSIBLE, "GetRoleName", ())?;
    let role = match role.as_str() {
        "push button" => "button",
        "toggle button" => "toggle",
        "check box" => "checkbox",
        "radio button" => "radio",
        "menu" => "menu",
        _ => return Ok(None),
    };
    let name: String = node.get(ACCESSIBLE, "Name")?;
    if !safe_label(&name) {
        return Ok(None);
    }
    let Ok((act,)): std::result::Result<(String,), _> =
        node.method_call(ACTION, "GetName", (0i32,))
    else {
        return Ok(None);
    };
    if !matches!(act.as_str(), "click" | "press" | "activate" | "toggle") {
        return Ok(None);
    }
    Ok(Some((role, name, act)))
}

pub(super) fn scan(window: Window, pid: u32, guard: &Guard) -> Result<Vec<Control>> {
    let conn = bus()?;
    let (owner, root) = app_node(&conn, pid)?;
    let mut out = Vec::new();
    let mut queue = std::collections::VecDeque::from([root]);
    let mut visited = std::collections::HashSet::new();
    let deadline = Instant::now() + Duration::from_millis(650);
    while let Some(path) = queue.pop_front() {
        guard.check()?;
        if Instant::now() > deadline || visited.len() >= 256 || out.len() >= LIMIT {
            break;
        }
        if !visited.insert(path.clone()) {
            continue;
        }
        let node = conn.with_proxy(owner.as_str(), path.clone(), TIMEOUT);
        let Ok(bits) = states(&node) else { continue };
        if &*path != ROOT && bits & SHOWING == 0 {
            continue;
        }
        if let Ok(Some((role, label, action))) = button(&node, bits) {
            let identity = Identity {
                window,
                pid,
                owner: owner.clone(),
                path,
                action,
                toggled: bits & ((1 << 4) | (1 << 10) | (1 << 23)),
            };
            out.push(Control {
                label,
                role,
                identity,
            });
            continue;
        }
        let Ok((children,)): std::result::Result<(Vec<Node>,), _> =
            node.method_call(ACCESSIBLE, "GetChildren", ())
        else {
            continue;
        };
        for (name, child) in children
            .into_iter()
            .take(256usize.saturating_sub(queue.len()))
        {
            if name == owner {
                queue.push_back(child);
            }
        }
    }
    Ok(out)
}

pub(super) fn press(
    app: App,
    control: &Control,
    verify: &dyn Fn() -> std::result::Result<(), String>,
) -> Result<()> {
    let id = &control.identity;
    let conn = bus()?;
    let (name, _) = app_node(&conn, id.pid)?;
    if name != id.owner || super::target(app)? != (id.window, id.pid) {
        return Err("The target app changed. Inspect again".into());
    }
    let node = conn.with_proxy(id.owner.as_str(), id.path.clone(), TIMEOUT);
    let bits = states(&node)?;
    let Some((role, label, action)) = button(&node, bits)? else {
        return Err("Control no longer available".into());
    };
    if label != control.label
        || role != control.role
        || action != id.action
        || bits & ((1 << 4) | (1 << 10) | (1 << 23)) != id.toggled
    {
        return Err("The control changed. Inspect again".into());
    }
    verify()?;
    let (done,): (bool,) = node.method_call(ACTION, "DoAction", (0i32,))?;
    if !done {
        return Err("The app declined this control".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Test-only readback. Production never reads text or changes the clipboard.
    #[test]
    #[ignore = "isolated Xvfb session only, via tests/xvfb.sh"]
    fn dictation() -> Result<()> {
        use crate::{execute, Action};
        assert_eq!(std::env::var("RT_HOST_TEST").as_deref(), Ok("1"));
        let app = App::Notes;
        let text = "one, two… 👋\nthree";
        execute(&Action::OpenApp { app })?;
        let display = super::super::Display::connect()?;
        let window = display
            .windows()?
            .into_iter()
            .find(|(_, a)| *a == app)
            .unwrap()
            .0;
        let pid = display.values(
            window,
            display.atoms._NET_WM_PID,
            x11rb::protocol::xproto::AtomEnum::CARDINAL,
        )?[0];
        let conn = bus()?;
        display.ready(
            &Guard {
                cancelled: &std::sync::atomic::AtomicBool::new(false),
                deadline: Instant::now() + Duration::from_secs(2),
            },
            || Ok(document(&conn, pid).is_ok()),
        )?;
        execute(&Action::TypeText {
            app,
            text: text.into(),
        })?;
        let (name, path) = document(&conn, pid)?;
        let node = conn.with_proxy(name, path, TIMEOUT);
        let (value,): (String,) = node.method_call(TEXT, "GetText", (0_i32, -1_i32))?;
        assert_eq!(value, text);
        use crate::{clear_controls, describe_control, summarize_inspection};
        let inspect = || -> Result<String> {
            let detail = execute(&Action::InspectUi { app })?;
            eprintln!("Mousepad {}", summarize_inspection(&detail));
            let parsed: serde_json::Value = serde_json::from_str(&detail)?;
            let entries = parsed["controls"].as_array().unwrap();
            assert!(
                !entries.is_empty(),
                "No controls found in a real Mousepad window"
            );
            assert!(entries.len() <= LIMIT && !detail.contains("one, two"));
            let entry = entries
                .iter()
                .find(|e| e["role"] == "menu")
                .unwrap_or(&entries[0]);
            let handle = entry["handle"].as_str().unwrap().to_owned();
            assert!(describe_control(app, &handle)?.contains(entry["label"].as_str().unwrap()));
            assert!(describe_control(App::Editor, &handle).is_err());
            Ok(handle)
        };
        let stale = inspect()?;
        let handle = inspect()?;
        assert!(execute(&Action::ActivateControl { app, handle: stale }).is_err());
        clear_controls();
        assert!(describe_control(app, &handle).is_err());
        // A stale semantic label is rejected even though the native ID
        // still resolves. No action is sent in either invalid case.
        let changed = inspect()?;
        crate::controls::modify_test_label(&changed);
        assert!(execute(&Action::ActivateControl {
            app,
            handle: changed
        })
        .unwrap_err()
        .contains("changed"));
        let expired = inspect()?;
        crate::controls::expire_test_snapshot();
        assert!(describe_control(app, &expired).is_err());
        assert!(execute(&Action::ActivateControl {
            app,
            handle: expired
        })
        .is_err());
        let click = Action::ActivateControl {
            app,
            handle: inspect()?,
        };
        execute(&click)?;
        assert!(execute(&click).is_err());
        Ok(())
    }
}
