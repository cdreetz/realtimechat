//! Target the document object directly. Global key events could land in a
//! terminal or browser if focus changed while the user approved a proposal.
use super::{safe_label, App, Control, Guard, Result, Scan, VisibleWindow, Window};
use dbus::{
    blocking::{stdintf::org_freedesktop_dbus::Properties, Connection, Proxy},
    Path,
};
use std::{
    hash::{BuildHasher, RandomState},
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

fn app_node(conn: &Connection, pid: u32, unique: bool) -> Result<Node> {
    let registry = conn.with_proxy("org.a11y.atspi.Registry", ROOT, TIMEOUT);
    let (apps,): (Vec<Node>,) = registry.method_call(ACCESSIBLE, "GetChildren", ())?;
    if unique && apps.len() > 256 {
        return Err("Too many accessibility applications".into());
    }
    let dbus = conn.with_proxy("org.freedesktop.DBus", "/org/freedesktop/DBus", TIMEOUT);
    let deadline = Instant::now() + Duration::from_millis(350);
    let mut matched = None;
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
        if unique && id.is_err() {
            return Err("Could not check accessibility owner".into());
        }
        if matches!(id, Ok((id,)) if id == pid) {
            if !unique {
                return Ok((name, path));
            }
            if matched.replace((name, path)).is_some() {
                return Err("Multiple accessibility applications".into());
            }
        }
    }
    matched.ok_or_else(|| {
        "App has no AT-SPI accessibility tree. Enable accessibility and try again".into()
    })
}

// State indices are defined in atspi-constants.h, AtspiStateType.
const SHOWING: u32 = 1 << 25;
const DOCUMENT: u32 = SHOWING | (1 << 7) | (1 << 8) | (1 << 17); // editable, enabled, multi-line

fn states(node: &Proxy<'_, &Connection>) -> Result<u32> {
    let (bits,): (Vec<u32>,) = node.method_call(ACCESSIBLE, "GetState", ())?;
    bits.first()
        .copied()
        .ok_or_else(|| "Missing accessibility state".into())
}

fn document(conn: &Connection, pid: u32) -> Result<Node> {
    document_in(conn, app_node(conn, pid, false)?, None)?
        .ok_or_else(|| "No unique visible, editable document".into())
}

// Only examine object identities and states. For a selected window, an
// optional editable document can change under a persistent toolbar. Also
// prove that a cached control is still reachable through this visible tree.
fn document_in(
    conn: &Connection,
    (name, root): Node,
    required: Option<&Path<'static>>,
) -> Result<Option<Node>> {
    let mut stack = vec![root];
    let mut target = None;
    let mut found = required.is_none();
    let deadline = Instant::now() + Duration::from_millis(300);
    let mut remaining = 512;
    while let Some(path) = stack.pop() {
        if Instant::now() >= deadline || remaining == 0 {
            return Err("Could not disambiguate the document in time".into());
        }
        remaining -= 1;
        let node = conn.with_proxy(name.as_str(), path.clone(), TIMEOUT);
        let state = states(&node)?;
        found |= state & SHOWING != 0 && required == Some(&path);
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
    if !found {
        return Err("Control no longer in the same window".into());
    }
    Ok(target.map(|path| (name, path)))
}

#[derive(PartialEq, Eq)]
pub(crate) struct Destination {
    window: Window,
    pid: u32,
    object: Node,
    caret: i32,
    fingerprint: u64,
}

// Only the fingerprint leaves this function. Include both the legacy and
// UTF-8 caption, even if the application updates just one of them.
fn caption(d: &super::Display, window: Window, key: &RandomState) -> Result<u64> {
    use x11rb::protocol::xproto::{AtomEnum, ConnectionExt};
    let read = |atom: u32| {
        d.conn
            .get_property(false, window, atom, AtomEnum::ANY, 0, 1024)
    };
    let legacy = read(AtomEnum::WM_NAME.into())?;
    let modern = read(d.atoms._NET_WM_NAME)?;
    let (legacy, modern) = (legacy.reply()?, modern.reply()?);
    if legacy.bytes_after > 0 || modern.bytes_after > 0 {
        return Err("Window title too long".into());
    }
    Ok(key.hash_one((legacy.value, modern.value)))
}

fn current(conn: &Connection, app: App, key: &RandomState, guard: &Guard) -> Result<Destination> {
    let (window, pid) = super::target(app)?;
    guard.check()?;
    let object = document(conn, pid)?;
    let node = conn.with_proxy(object.0.as_str(), object.1.clone(), TIMEOUT);
    let count: i32 = node.get(TEXT, "CharacterCount")?;
    if !(0..=crate::insertion::MAX_DOCUMENT).contains(&count) {
        return Err("Document too large".into());
    }
    guard.check()?;
    // Hash the whole bounded field and window caption locally. A character
    // count alone would miss replacement with a same-length document.
    let (value,): (String,) = node.method_call(TEXT, "GetText", (0i32, count))?;
    if value.chars().count() != count as usize {
        return Err("Inconsistent accessible text".into());
    }
    let d = super::Display::connect()?;
    let fingerprint = key.hash_one((&value, caption(&d, window, key)?));
    let caret: i32 = node.get(TEXT, "CaretOffset")?;
    let (selected,): (i32,) = node.method_call(TEXT, "GetNSelections", ())?;
    let bits = states(&node)?;
    // Clicking approval moves global focus. A foreground editor must have
    // this field focused. A background editor still needs a unique document.
    if !(0..=count).contains(&caret)
        || selected != 0
        || bits & DOCUMENT != DOCUMENT
        || (d.active()? == Some(window) && bits & (1 << 12) == 0)
    {
        return Err("Invalid insertion point".into());
    }
    guard.check()?;
    Ok(Destination {
        window,
        pid,
        object,
        caret,
        fingerprint,
    })
}

pub(super) fn reserve(app: App, key: &RandomState, guard: &Guard) -> Result<Destination> {
    current(&bus()?, app, key, guard)
}

pub(super) fn commit(
    app: App,
    text: &str,
    expected: Destination,
    key: &RandomState,
    guard: &Guard,
) -> Result<()> {
    let conn = bus()?;
    if current(&conn, app, key, guard)? != expected {
        return Err("Dictation destination changed".into());
    }
    // Address only the reserved D-Bus owner + object, with the approved
    // offset. A focus change cannot redirect an input event to another app.
    let node = conn.with_proxy(expected.object.0, expected.object.1, TIMEOUT);
    guard.check()?;
    let (accepted,): (bool,) = node.method_call(
        "org.a11y.atspi.EditableText",
        "InsertText",
        (expected.caret, text, text.len() as i32),
    )?;
    if !accepted {
        return Err("Editor declined insertion".into());
    }
    Ok(())
}

const ACTION: &str = "org.a11y.atspi.Action";

#[derive(Clone, Copy)]
pub(super) enum Surface<'a> {
    Known(App),
    Selected(&'a VisibleWindow),
}

impl Surface<'_> {
    fn target(self) -> Result<(Window, u32)> {
        match self {
            Self::Known(app) => super::target(app),
            Self::Selected(target) => Ok((target.id, target.pid)),
        }
    }

    fn root(self, conn: &Connection, pid: u32) -> Result<Node> {
        if matches!(self, Self::Known(_)) {
            return app_node(conn, pid, false);
        }
        // AT-SPI does not guarantee an XID attribute. Never guess which
        // top-level object corresponds to one of several windows.
        let (owner, path) = app_node(conn, pid, true)?;
        let root = conn.with_proxy(owner.as_str(), path, TIMEOUT);
        let (mut children,): (Vec<Node>,) = root.method_call(ACCESSIBLE, "GetChildren", ())?;
        if children.len() != 1 {
            return Err("Expected one accessible window".into());
        }
        let (name, frame) = children.remove(0);
        let node = conn.with_proxy(owner.as_str(), frame.clone(), TIMEOUT);
        let (role,): (String,) = node.method_call(ACCESSIBLE, "GetRoleName", ())?;
        if name != owner
            || !matches!(role.as_str(), "frame" | "dialog" | "window")
            || states(&node)? & SHOWING == 0
        {
            return Err("Expected one visible accessible window".into());
        }
        Ok((name, frame))
    }
}

pub(crate) struct Identity {
    window: Window,
    pid: u32,
    owner: String,
    path: Path<'static>,
    action: String,
    toggled: u32,
    key: RandomState,
    context: u64,
}

// Menus and toolbar buttons can outlive the active tab. Bind the visible
// editor object as well as the caption. No field text is requested here.
fn context(
    conn: &Connection,
    surface: Surface<'_>,
    window: Window,
    pid: u32,
    key: &RandomState,
    required: Option<&Path<'static>>,
) -> Result<(Node, u64)> {
    let root = surface.root(conn, pid)?;
    let field = match surface {
        Surface::Known(App::Editor | App::Notes) => Some(
            document_in(conn, root.clone(), None)
                .ok()
                .flatten()
                .ok_or("Could not verify the active document")?,
        ),
        Surface::Known(_) => None,
        Surface::Selected(_) => document_in(conn, root.clone(), required)?,
    };
    let title = super::Display::connect()
        .and_then(|display| caption(&display, window, key))
        .map_err(|_| "Could not verify the active document")?;
    let signature = key.hash_one((&root, field, title));
    Ok((root, signature))
}

// A widget need not expose a label or the optional Action interface.
// UnknownObject, NoReply and all other read failures are inconclusive.
fn optional<T>(result: std::result::Result<T, dbus::Error>) -> Result<Option<T>> {
    match result {
        Ok(value) => Ok(Some(value)),
        Err(error) => match error.name() {
            Some(
                "org.freedesktop.DBus.Error.UnknownMethod"
                | "org.freedesktop.DBus.Error.UnknownInterface"
                | "org.freedesktop.DBus.Error.UnknownProperty"
                | "org.freedesktop.DBus.Error.NotSupported",
            ) => Ok(None),
            _ => Err("Could not verify the control".into()),
        },
    }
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
    // Use the stable AtspiRole values. The same GTK push button returns
    // "push button" on some desktops and "button" on newer AT-SPI stacks.
    let (role,): (u32,) = node.method_call(ACCESSIBLE, "GetRole", ())?;
    let role = match role {
        43 => "button",
        62 => "toggle",
        7 => "checkbox",
        44 => "radio",
        33 => "menu",
        _ => return Ok(None),
    };
    let Some(name): Option<String> = optional(node.get(ACCESSIBLE, "Name"))? else {
        return Ok(None);
    };
    if !safe_label(&name) {
        return Ok(None);
    }
    let action = node.method_call(ACTION, "GetName", (0i32,));
    let Some((act,)): Option<(String,)> = optional(action)? else {
        return Ok(None);
    };
    if !matches!(act.as_str(), "click" | "press" | "activate" | "toggle") {
        return Ok(None);
    }
    Ok(Some((role, name, act)))
}

pub(super) fn scan(surface: Surface<'_>, guard: &Guard, out: &mut Scan<'_>) -> Result<()> {
    let (window, pid) = surface.target()?;
    let conn = bus()?;
    let key = RandomState::new();
    let ((owner, root), initial) = context(&conn, surface, window, pid, &key, None)?;
    let mut queue = std::collections::VecDeque::from([root]);
    let mut visited = std::collections::HashSet::new();
    let deadline = Instant::now() + Duration::from_millis(650);
    while let Some(path) = queue.pop_front() {
        guard.check()?;
        if out.stop_before_node(visited.len(), Instant::now() >= deadline) {
            break;
        }
        if !visited.insert(path.clone()) {
            continue;
        }
        let node = conn.with_proxy(owner.as_str(), path.clone(), TIMEOUT);
        let Some(bits) = out.read(states(&node)) else {
            continue;
        };
        if &*path != ROOT && bits & SHOWING == 0 {
            continue;
        }
        if let Some(Some((role, label, action))) = out.read(button(&node, bits)) {
            // Applications can report a push button but offer a toggle action.
            if matches!(surface, Surface::Selected(_)) && action == "toggle" {
                out.incomplete = true;
                continue;
            }
            out.offer(label, role, || Identity {
                window,
                pid,
                owner: owner.clone(),
                path,
                action,
                toggled: bits & ((1 << 4) | (1 << 10) | (1 << 23)),
                key: key.clone(),
                context: initial,
            });
            continue;
        }
        // Accessible.GetChildren is required, including on leaves where
        // the result is an empty array. A missing reply is not a leaf.
        let reply = node.method_call(ACCESSIBLE, "GetChildren", ());
        let Some((children,)): Option<(Vec<Node>,)> = out.read(reply) else {
            continue;
        };
        let capacity = out.queue_capacity(queue.len(), children.len());
        for (name, child) in children.into_iter().take(capacity) {
            if name == owner {
                queue.push_back(child);
            }
        }
    }
    guard.check()?;
    if context(&conn, surface, window, pid, &key, None)
        .ok()
        .map(|(_, hash)| hash)
        != Some(initial)
    {
        return Err("Document changed. Inspect again".into());
    }
    Ok(())
}

pub(super) fn press(
    surface: Surface<'_>,
    control: &Control,
    verify: &dyn Fn() -> std::result::Result<(), String>,
) -> Result<()> {
    let id = &control.identity;
    let conn = bus()?;
    let frame = surface.root(&conn, id.pid)?;
    if frame.0 != id.owner || surface.target()? != (id.window, id.pid) {
        return Err("The target app changed. Inspect again".into());
    }
    verify()?;
    let current = context(&conn, surface, id.window, id.pid, &id.key, Some(&id.path));
    if current.ok().map(|(_, hash)| hash) != Some(id.context) {
        return Err("Document changed. Inspect again".into());
    }
    // Re-read semantic details after the potentially slow tree walk.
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
    if matches!(surface, Surface::Selected(_)) && surface.root(&conn, id.pid)? != frame {
        return Err("The accessible window changed after activation".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_interface_absence_does_not_mask_dbus_failure() {
        let failure = |name| optional::<String>(Err(dbus::Error::new_custom(name, "private")));
        for name in [
            "org.freedesktop.DBus.Error.UnknownProperty",
            "org.freedesktop.DBus.Error.UnknownMethod",
            "org.freedesktop.DBus.Error.UnknownInterface",
            "org.freedesktop.DBus.Error.NotSupported",
        ] {
            assert_eq!(failure(name).unwrap(), None);
        }
        for name in [
            "org.freedesktop.DBus.Error.UnknownObject",
            "org.freedesktop.DBus.Error.NoReply",
            "org.freedesktop.DBus.Error.AccessDenied",
            "org.freedesktop.DBus.Error.Disconnected",
        ] {
            assert_eq!(
                failure(name).unwrap_err().to_string(),
                "Could not verify the control"
            );
        }
    }

    // Only tests compare cleartext. The worker caches a private fingerprint.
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
        use crate::{insert_approved, prepare_insertion};
        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let insert = Action::TypeText {
            app,
            text: text.into(),
        };
        let old = prepare_insertion(app, &cancelled)?;
        let reservation = prepare_insertion(app, &cancelled)?;
        insert_approved(&insert, reservation, &cancelled)?;
        assert!(insert_approved(&insert, old, &cancelled).is_err());
        let (name, path) = document(&conn, pid)?;
        let node = conn.with_proxy(name, path, TIMEOUT);
        let (value,): (String,) = node.method_call(TEXT, "GetText", (0_i32, -1_i32))?;
        assert_eq!(value, text);
        let mut expired = prepare_insertion(app, &cancelled)?;
        expired.expires = Instant::now();
        assert!(insert_approved(&insert, expired, &cancelled).is_err());
        let before = prepare_insertion(app, &cancelled)?;
        let (moved,): (bool,) = node.method_call(TEXT, "SetCaretOffset", (2i32,))?;
        assert!(moved);
        assert!(insert_approved(&insert, before, &cancelled).is_err());
        let before = prepare_insertion(app, &cancelled)?;
        let replacement = text.replacen("one", "two", 1);
        let (changed,): (bool,) = node.method_call(
            "org.a11y.atspi.EditableText",
            "SetTextContents",
            (replacement.as_str(),),
        )?;
        assert!(changed);
        let (moved,): (bool,) = node.method_call(TEXT, "SetCaretOffset", (2i32,))?;
        assert!(moved);
        assert!(insert_approved(&insert, before, &cancelled).is_err());
        let (after,): (String,) = node.method_call(TEXT, "GetText", (0i32, -1i32))?;
        assert_eq!(after, replacement);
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
            assert!(entries.len() <= crate::controls::LIMIT && !detail.contains("one, two"));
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
