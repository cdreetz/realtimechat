//! Target the document object directly. Global key events could land in a
//! terminal or browser if focus changed while the user approved a proposal.
use super::{App, Result};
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

fn bus() -> Result<Connection> {
    let session = Connection::new_session()?;
    let broker = session.with_proxy("org.a11y.Bus", "/org/a11y/bus", TIMEOUT);
    let (address,): (String,) = broker.method_call("org.a11y.Bus", "GetAddress", ())?;
    Ok(Connection::new_address(&address)?)
}

fn app_node(conn: &Connection, pid: u32) -> Result<Node> {
    let registry = conn.with_proxy("org.a11y.atspi.Registry", ROOT, TIMEOUT);
    let (apps,): (Vec<Node>,) = registry.method_call(ACCESSIBLE, "GetChildren", ())?;
    let dbus = conn.with_proxy("org.freedesktop.DBus", "/org/freedesktop/DBus", TIMEOUT);
    for (name, path) in apps.into_iter().take(256) {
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
    Err("Editor has no AT-SPI accessibility tree. Enable accessibility and try again".into())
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

pub(super) fn insert(app: App, pid: u32, text: &str) -> Result<()> {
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
        display.ready(|| Ok(document(&conn, pid).is_ok()))?;
        execute(&Action::TypeText {
            app,
            text: text.into(),
        })?;
        let (name, path) = document(&conn, pid)?;
        let node = conn.with_proxy(name, path, TIMEOUT);
        let (value,): (String,) = node.method_call(TEXT, "GetText", (0_i32, -1_i32))?;
        assert_eq!(value, text);
        Ok(())
    }
}
