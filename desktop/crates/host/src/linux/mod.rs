//! EWMH desktop control. One X11 connection per action, with pipelined window lookup.
mod atspi;

use super::{
    controls::{safe_label, Control, Scan},
    Guard,
};
use super::{describe, span, Action, App, Layout, VisibleWindow, APPS};
pub(super) use atspi::{Destination, Identity};
use std::{
    env,
    error::Error,
    path::Path,
    process::{Command, Stdio},
    thread,
    time::{Duration, Instant},
};
use x11rb::{
    connection::Connection,
    errors::ConnectionError,
    protocol::res::{ClientIdMask, ClientIdSpec, ConnectionExt as _},
    protocol::xproto::{
        Atom, AtomEnum, ClientMessageEvent, ConnectionExt, EventMask, GetPropertyReply, MapState,
        Window, WindowClass,
    },
    rust_connection::RustConnection,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

x11rb::atom_manager! {
    Atoms: AtomCookies {
        _NET_CLIENT_LIST_STACKING,
        _NET_ACTIVE_WINDOW,
        _NET_WM_PID,
        _NET_WM_NAME,
        _NET_MOVERESIZE_WINDOW,
        _NET_CURRENT_DESKTOP,
        _NET_WM_DESKTOP,
        _NET_WM_WINDOW_TYPE,
        _NET_WM_WINDOW_TYPE_NORMAL,
        _NET_WM_WINDOW_TYPE_DIALOG,
        _NET_WORKAREA,
        _NET_FRAME_EXTENTS,
        _NET_WM_STATE,
        _NET_WM_STATE_MAXIMIZED_VERT,
        _NET_WM_STATE_MAXIMIZED_HORZ,
    }
}

// Only applications known to this binary can be addressed or launched.
// WM_CLASS is an app hint, never sufficient to authorize text insertion.
fn programs(app: App) -> &'static [&'static str] {
    match app {
        App::Editor => &["/usr/bin/gedit", "/usr/bin/xedit"],
        App::Notes => &["/usr/bin/mousepad"],
        App::Calculator => &["/usr/bin/gnome-calculator", "/usr/bin/xcalc"],
        App::Files => &["/usr/bin/thunar", "/usr/bin/nautilus"],
        App::Terminal => &["/usr/bin/xterm", "/usr/bin/gnome-terminal"],
        App::Browser => &[
            "/usr/bin/firefox",
            "/usr/bin/chromium",
            "/usr/bin/google-chrome",
        ],
    }
}

fn classify(class: &[u8]) -> Option<App> {
    // X11 WM_CLASS is instance\0class\0. Never match titles or partial names.
    let class = class.split(|&byte| byte == 0).nth(1)?;
    APPS.into_iter().find(|&app| {
        programs(app).iter().any(|path| {
            let name = path.rsplit('/').next().unwrap_or_default().as_bytes();
            class.eq_ignore_ascii_case(name)
        })
    })
}

// WM_CLASS is an instance string followed by the application class. The
// first string can be user data. Neither it nor a title is an owner name.
fn owner_name(class: &[u8]) -> Option<&str> {
    let mut fields = class.split(|&byte| byte == 0);
    fields.next()?;
    let owner = fields.next()?;
    if fields.next()? != b""
        || fields.next().is_some()
        || owner.len() > 64
        || !owner.first()?.is_ascii_alphanumeric()
        || owner.ends_with(b" ")
        || !owner
            .iter()
            .all(|b| b.is_ascii_alphanumeric() || b" ._+-".contains(b))
    {
        return None;
    }
    std::str::from_utf8(owner).ok()
}

fn one_value(reply: &GetPropertyReply) -> Option<u32> {
    let mut values = reply.value32()?;
    let value = values.next()?;
    (reply.bytes_after == 0 && values.next().is_none()).then_some(value)
}

fn launch(app: App) -> Result<()> {
    let options = programs(app);
    let bin = options
        .iter()
        .find(|path| Path::new(path).is_file())
        .ok_or_else(|| format!("Install one of {options:?} to open {app:?}"))?;
    // Do not pass provider credentials or agent configuration to child apps.
    let mut command = Command::new(bin);
    command
        .env_clear()
        .env("PATH", "/usr/local/bin:/usr/bin:/bin")
        .current_dir(env::var_os("HOME").unwrap_or_else(|| "/".into()))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    for key in [
        "HOME",
        "USER",
        "LOGNAME",
        "SHELL",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "DISPLAY",
        "XAUTHORITY",
        "DBUS_SESSION_BUS_ADDRESS",
        "XDG_RUNTIME_DIR",
        "XDG_DATA_DIRS",
        "XDG_CURRENT_DESKTOP",
        "XDG_SESSION_TYPE",
        "GTK_MODULES",
    ] {
        if let Some(value) = env::var_os(key) {
            command.env(key, value);
        }
    }
    let mut child = command.spawn()?;
    // Wait independently so long-lived GUI processes never occupy the action lane.
    thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

struct Display {
    conn: RustConnection,
    root: Window,
    atoms: Atoms,
}

impl Display {
    fn connect() -> Result<Self> {
        if env::var("XDG_SESSION_TYPE").is_ok_and(|s| s.eq_ignore_ascii_case("wayland")) {
            return Err("A native X11 session is required, Wayland is unsupported".into());
        }
        let (conn, screen) = x11rb::connect(None)?;
        let root = conn.setup().roots[screen].root;
        let atoms = Atoms::new(&conn)?.reply()?;
        Ok(Self { conn, root, atoms })
    }

    fn values(&self, window: Window, atom: Atom, kind: AtomEnum) -> Result<Vec<u32>> {
        let reply = self
            .conn
            .get_property(false, window, atom, kind, 0, 4096)?
            .reply()?;
        if reply.bytes_after > 0 {
            return Err("Window manager property exceeds safety bound".into());
        }
        Ok(reply.value32().into_iter().flatten().collect())
    }

    fn active(&self) -> Result<Option<Window>> {
        Ok(self
            .values(self.root, self.atoms._NET_ACTIVE_WINDOW, AtomEnum::WINDOW)?
            .first()
            .copied())
    }

    fn stacking(&self) -> Result<Vec<Window>> {
        let reply = self
            .conn
            .get_property(
                false,
                self.root,
                self.atoms._NET_CLIENT_LIST_STACKING,
                AtomEnum::WINDOW,
                0,
                4096,
            )?
            .reply()?;
        let ids = reply
            .value32()
            .ok_or("An EWMH window manager such as Openbox is required")?;
        if reply.bytes_after > 0 {
            return Err("Too many windows to address safely".into());
        }
        Ok(ids.collect())
    }

    fn windows(&self) -> Result<Vec<(Window, App)>> {
        // Queue all requests before awaiting replies. A window can disappear in flight.
        let mut pending = Vec::new();
        for id in self.stacking()? {
            let cookie =
                self.conn
                    .get_property(false, id, AtomEnum::WM_CLASS, AtomEnum::STRING, 0, 128)?;
            pending.push((id, cookie));
        }
        Ok(pending
            .into_iter()
            .rev()
            .filter_map(|(id, cookie)| {
                let class = cookie.reply().ok()?;
                classify(&class.value).map(|app| (id, app))
            })
            .collect())
    }

    fn visible_clients(
        &self,
        only: Option<Window>,
        guard: &Guard,
        require_xres: bool,
    ) -> Result<Vec<VisibleWindow>> {
        guard.check()?;
        let ids = self.stacking()?;
        if ids.len() > 256 {
            // Never resolve a name against a truncated list. A second
            // matching window could be behind the first page.
            return Err("Too many windows to address safely".into());
        }
        let a = &self.atoms;
        let conn = &self.conn;
        let desktop = self.values(self.root, a._NET_CURRENT_DESKTOP, AtomEnum::CARDINAL)?;
        let [current] = desktop.as_slice() else {
            return Err("No current desktop".into());
        };
        let active = self.active()?;
        // Xt applications often omit _NET_WM_PID. X-Resource 1.2 can
        // identify the local owner of an XID independently of client hints.
        let xres = match conn.res_query_version(1, 2) {
            Ok(request) => {
                let version = request.reply()?;
                (version.server_major, version.server_minor) >= (1, 2)
            }
            Err(ConnectionError::UnsupportedExtension) => false,
            Err(e) => return Err(e.into()),
        };
        if require_xres && !xres {
            return Err("X-Resource 1.2 is required for control access".into());
        }
        enum PidSource<S, H> {
            Server(S),
            Hint(H),
        }
        let mut pending = Vec::new();
        for id in ids
            .into_iter()
            .rev()
            .filter(|&id| only.is_none_or(|x| x == id))
        {
            guard.check()?;
            let attrs = conn.get_window_attributes(id)?;
            let desktop =
                conn.get_property(false, id, a._NET_WM_DESKTOP, AtomEnum::CARDINAL, 0, 1)?;
            let kind = conn.get_property(false, id, a._NET_WM_WINDOW_TYPE, AtomEnum::ATOM, 0, 8)?;
            let class =
                conn.get_property(false, id, AtomEnum::WM_CLASS, AtomEnum::STRING, 0, 128)?;
            let pid = if xres {
                PidSource::Server(conn.res_query_client_ids(&[ClientIdSpec {
                    client: id,
                    mask: ClientIdMask::LOCAL_CLIENT_PID,
                }])?)
            } else {
                PidSource::Hint(conn.get_property(
                    false,
                    id,
                    a._NET_WM_PID,
                    AtomEnum::CARDINAL,
                    0,
                    1,
                )?)
            };
            pending.push((id, attrs, desktop, kind, class, pid));
        }

        let mut windows = Vec::new();
        for (id, attrs, desktop, kind, class, pid) in pending {
            guard.check()?;
            let attrs = attrs.reply()?;
            if attrs.map_state != MapState::VIEWABLE
                || attrs.override_redirect
                || attrs.class != WindowClass::INPUT_OUTPUT
                || !one_value(&desktop.reply()?).is_some_and(|d| d == *current || d == u32::MAX)
            {
                continue;
            }
            let kind = kind.reply()?;
            if kind.type_ != 0
                && !kind.value32().and_then(|mut v| v.next()).is_some_and(|t| {
                    t == a._NET_WM_WINDOW_TYPE_NORMAL || t == a._NET_WM_WINDOW_TYPE_DIALOG
                })
            {
                continue;
            }
            let class = class.reply()?;
            if class.format != 8 || class.bytes_after != 0 {
                continue;
            }
            let Some(owner) = owner_name(&class.value) else {
                continue;
            };
            let pid = match pid {
                PidSource::Server(request) => {
                    let reply = request.reply()?;
                    let [client] = reply.ids.as_slice() else {
                        continue;
                    };
                    let [pid] = client.value.as_slice() else {
                        continue;
                    };
                    *pid
                }
                PidSource::Hint(property) => one_value(&property.reply()?).unwrap_or(0),
            };
            if pid > 0 && pid <= i32::MAX as u32 {
                windows.push(VisibleWindow {
                    id,
                    pid,
                    owner: owner.to_owned(),
                    focused: active == Some(id),
                });
            }
        }
        guard.check()?;
        Ok(windows)
    }

    fn verify(&self, target: &VisibleWindow, guard: &Guard) -> Result<()> {
        let current = self.visible_clients(Some(target.id), guard, false)?;
        if !matches!(current.as_slice(), [w] if w.pid == target.pid && w.owner == target.owner) {
            return Err(
                "That window is no longer available. Say list my windows to refresh.".into(),
            );
        }
        Ok(())
    }

    fn send(&self, id: Window, atom: Atom, data: [u32; 5]) -> Result<()> {
        let event = ClientMessageEvent::new(32, id, atom, data);
        self.conn
            .send_event(
                false,
                self.root,
                EventMask::SUBSTRUCTURE_REDIRECT | EventMask::SUBSTRUCTURE_NOTIFY,
                event,
            )?
            .check()?;
        Ok(())
    }

    fn focus(&self, id: Window, guard: &Guard) -> Result<()> {
        // The previous active ID can remain published while a new window is
        // mapping. Queue the request even in that case and verify the result.
        guard.check()?;
        self.send(id, self.atoms._NET_ACTIVE_WINDOW, [2, 0, 0, 0, 0])?;
        self.ready(guard, || Ok(self.active()? == Some(id)))
    }

    fn ready(&self, guard: &Guard, probe: impl FnMut() -> Result<bool>) -> Result<()> {
        self.verify_until(guard, Duration::from_millis(350), probe)
    }

    fn verify_until(
        &self,
        guard: &Guard,
        budget: Duration,
        mut probe: impl FnMut() -> Result<bool>,
    ) -> Result<()> {
        let limit = (Instant::now() + budget).min(guard.deadline);
        loop {
            guard.check()?;
            if probe()? {
                return Ok(());
            }
            if Instant::now() >= limit {
                return Err(
                    "Could not verify the requested window change in time, check the desktop"
                        .into(),
                );
            }
            thread::sleep(Duration::from_millis(5));
        }
    }

    fn snap(
        &self,
        id: Window,
        layout: Layout,
        guard: &Guard,
        target: Option<&VisibleWindow>,
    ) -> Result<()> {
        let a = &self.atoms;
        let index = self
            .values(self.root, a._NET_CURRENT_DESKTOP, AtomEnum::CARDINAL)?
            .first()
            .copied()
            .unwrap_or(0) as usize;
        let areas = self.values(self.root, a._NET_WORKAREA, AtomEnum::CARDINAL)?;
        let [left, top, width, height] = areas
            .as_chunks::<4>()
            .0
            .get(index)
            .ok_or("No desktop work area available")?;
        let (offset, cols) = span(*width, layout);
        let x = left.saturating_add(offset);
        let (down, rows) = super::vertical_span(*height, layout);
        let y = top.saturating_add(down);

        // Unmaximize first, then request exact client dimensions (excluding decorations).
        if let Some(target) = target {
            self.verify(target, guard)?;
        }
        guard.check()?;
        self.send(
            id,
            a._NET_WM_STATE,
            [
                0,
                a._NET_WM_STATE_MAXIMIZED_HORZ,
                a._NET_WM_STATE_MAXIMIZED_VERT,
                2,
                0,
            ],
        )?;
        let frame = self.values(id, a._NET_FRAME_EXTENTS, AtomEnum::CARDINAL)?;
        let (dx, dy, w, h) = match frame.as_slice() {
            [l, r, t, b] => (
                *l,
                *t,
                cols.saturating_sub(*l).saturating_sub(*r),
                rows.saturating_sub(*t).saturating_sub(*b),
            ),
            _ => (0, 0, cols, rows),
        };
        if !(32..=65535).contains(&w) || !(32..=65535).contains(&h) {
            return Err("Invalid desktop dimensions".into());
        }
        // NorthWestGravity, all four fields present, source = pager.
        if let Some(target) = target {
            self.verify(target, guard)?;
        }
        guard.check()?;
        self.send(
            id,
            a._NET_MOVERESIZE_WINDOW,
            [1 | (15 << 8) | (2 << 12), x, y, w, h],
        )?;
        self.ready(guard, || {
            let g = self.conn.get_geometry(id)?.reply()?;
            let p = self
                .conn
                .translate_coordinates(id, self.root, 0, 0)?
                .reply()?;
            // Terminals and some window managers round to a character-cell grid.
            Ok((p.dst_x as i64 - x as i64 - dx as i64).abs() <= 24
                && (p.dst_y as i64 - y as i64 - dy as i64).abs() <= 24
                && u32::from(g.width).abs_diff(w) <= 24
                && u32::from(g.height).abs_diff(h) <= 24)
        })
    }

    fn execute(&self, action: &Action, guard: &Guard) -> Result<String> {
        let windows = self.windows()?;
        let app = match *action {
            Action::Chrome { .. } => {
                return Err("Google Chrome window creation requires the Mac app.".into())
            }
            Action::Look { .. } | Action::DesktopFile { .. } | Action::Point { .. } => {
                unreachable!()
            }
            Action::ActivateControl { .. }
            | Action::PressNamedControl { .. }
            | Action::ListWindows
            | Action::FocusWindow { .. }
            | Action::PlaceWindow { .. }
            | Action::InspectWindow { .. }
            | Action::PressControl { .. }
            | Action::InspectUi { .. } => unreachable!(),
            Action::DescribeDesktop => {
                let active = self.active()?;
                let foreground = windows
                    .iter()
                    .find_map(|&(id, app)| (Some(id) == active).then_some(app));
                return Ok(describe(windows.iter().map(|&(_, app)| app), foreground));
            }
            Action::OpenApp { app }
            | Action::FocusApp { app }
            | Action::SnapWindow { app, .. }
            | Action::TypeText { app, .. } => app,
        };
        let mut matching = windows.iter().filter(|(_, candidate)| *candidate == app);
        let Some(&(id, _)) = matching.next() else {
            if matches!(action, Action::OpenApp { .. }) {
                guard.check()?;
                launch(app)?;
                // Openbox publishes the stacking list before it maps and
                // activates the new client. Returning on list membership alone
                // lets a following focus action race the launch's late focus.
                // A cold process can take longer than focus or geometry
                // changes. Observe immediately and never repeat the launch.
                self.verify_until(guard, Duration::from_millis(1500), || {
                    let Some(active) = self.active()? else {
                        return Ok(false);
                    };
                    if !self.windows()?.contains(&(active, app)) {
                        return Ok(false);
                    }
                    Ok(self.conn.get_window_attributes(active)?.reply()?.map_state
                        == MapState::VIEWABLE)
                })
                .map_err(|_| format!("{app:?} launch requested, no active window verified yet"))?;
                return Ok(format!("Opened {app:?}"));
            }
            return Err(format!("No {app:?} window found").into());
        };
        match action {
            Action::OpenApp { .. } | Action::FocusApp { .. } => {
                self.focus(id, guard)?;
                Ok(format!("Focused {app:?}"))
            }
            Action::SnapWindow { layout, .. } => {
                self.snap(id, *layout, guard, None)?;
                Ok(format!("Placed {app:?} {layout:?}"))
            }
            _ => unreachable!(),
        }
    }
}

pub(super) fn preflight() -> std::result::Result<(), String> {
    atspi::bus()
        .map(|_| ())
        .map_err(|e| format!("AT-SPI unavailable. {e}"))
}

pub fn available() -> std::result::Result<(), String> {
    Display::connect()
        .and_then(|d| d.windows().map(|_| ()))
        .map_err(|e| format!("X11 unavailable. {e}"))
}

pub(super) fn visible(guard: &Guard) -> std::result::Result<Vec<VisibleWindow>, String> {
    guard.check()?;
    let result = Display::connect().and_then(|d| d.visible_clients(None, guard, false));
    guard.check()?;
    result
        .map_err(|_| "Could not verify the visible windows. Say list my windows to refresh.".into())
}

pub(super) fn operate_visible(
    target: &VisibleWindow,
    layout: Option<Layout>,
    guard: &Guard,
) -> std::result::Result<(), String> {
    guard.check()?;
    let result = Display::connect().and_then(|d| {
        if let Some(layout) = layout {
            d.snap(target.id, layout, guard, Some(target))?;
        } else {
            d.verify(target, guard)?;
            d.focus(target.id, guard)?;
        }
        d.verify(target, guard)
    });
    guard.check()?;
    result
        .map_err(|_| "Could not verify that window change. Say list my windows to refresh.".into())
}

pub(super) fn execute(action: &Action, guard: &Guard) -> std::result::Result<String, String> {
    Display::connect()
        .and_then(|d| d.execute(action, guard))
        .map_err(|e| e.to_string())
}

fn target(app: App) -> Result<(Window, u32)> {
    let d = Display::connect()?;
    let ids = d
        .windows()?
        .into_iter()
        .filter_map(|(id, a)| (a == app).then_some(id))
        .collect::<Vec<_>>();
    let [window] = ids.as_slice() else {
        return Err("Keep one target window open".into());
    };
    if d.conn.get_window_attributes(*window)?.reply()?.map_state != MapState::VIEWABLE {
        return Err("Show the target window first".into());
    }
    let pid = d.values(*window, d.atoms._NET_WM_PID, AtomEnum::CARDINAL)?;
    let [pid] = pid.as_slice() else {
        return Err("No verified desktop application PID".into());
    };
    let path = std::fs::read_link(format!("/proc/{pid}/exe"))?;
    if !programs(app)
        .iter()
        .any(|p| std::fs::canonicalize(p).is_ok_and(|exe| exe == path))
    {
        return Err("Unsupported application executable".into());
    }
    Ok((*window, *pid))
}

pub(super) fn reserve(
    app: App,
    key: &std::hash::RandomState,
    guard: &Guard,
) -> std::result::Result<Destination, String> {
    atspi::reserve(app, key, guard).map_err(|e| e.to_string())
}

pub(super) fn commit(
    app: App,
    text: &str,
    expected: Destination,
    key: &std::hash::RandomState,
    guard: &Guard,
) -> std::result::Result<(), String> {
    atspi::commit(app, text, expected, key, guard).map_err(|e| e.to_string())
}

pub(super) fn scan(app: App, guard: &Guard, out: &mut Scan<'_>) -> std::result::Result<(), String> {
    atspi::scan(atspi::Surface::Known(app), guard, out).map_err(|e| e.to_string())
}

pub(super) fn press(
    app: App,
    control: &Control,
    verify: &dyn Fn() -> std::result::Result<(), String>,
) -> std::result::Result<(), String> {
    atspi::press(atspi::Surface::Known(app), control, verify).map_err(|e| e.to_string())
}

// X11 focus can legitimately move to the approval panel. Require one
// viewable window owned by this exact client, independently of focus.
fn verify_visible(target: &VisibleWindow, guard: &Guard) -> std::result::Result<(), String> {
    const CHANGED: &str = "Use one visible window of that app. Inspect it again.";
    guard.check()?;
    let windows = Display::connect()
        .and_then(|d| d.visible_clients(None, guard, true))
        .map_err(|_| CHANGED)?;
    let mut owned = windows.iter().filter(|w| w.pid == target.pid);
    if !owned
        .next()
        .is_some_and(|w| w.id == target.id && w.owner == target.owner)
        || owned.next().is_some()
    {
        return Err(CHANGED.into());
    }
    guard.check()
}

pub(super) fn scan_visible(
    target: &VisibleWindow,
    guard: &Guard,
    out: &mut Scan<'_>,
) -> std::result::Result<(), String> {
    verify_visible(target, guard)?;
    atspi::scan(atspi::Surface::Selected(target), guard, out)
        .map_err(|_| "Could not verify a unique accessible window. Inspect it again.")?;
    verify_visible(target, guard)
}

pub(super) fn press_visible(
    target: &VisibleWindow,
    control: &Control,
    verify: &dyn Fn() -> std::result::Result<(), String>,
    guard: &Guard,
) -> std::result::Result<(), String> {
    let check = || {
        verify_visible(target, guard)?;
        verify()
    };
    check()?;
    atspi::press(atspi::Surface::Selected(target), control, &check)
        .map_err(|_| "Could not confirm that control. Check the window before retrying.")?;
    check().map_err(|_| "Control sent. Check the app before retrying.".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_only_exact_wm_class() {
        assert_eq!(classify(b"foo\0XCalc\0"), Some(App::Calculator));
        assert_eq!(classify(b"gedit\0XTerm\0"), Some(App::Terminal));
        assert_eq!(classify(b"gnome\0org.gnome.Terminal\0"), None);
        assert_eq!(classify(b"xterm"), None);
        assert_eq!(classify(b"foo\0my-GeDiT\0"), None);
    }

    #[test]
    fn window_names_are_classes_without_titles_paths_or_control_characters() {
        assert_eq!(owner_name(b"private title\0XClock\0"), Some("XClock"));
        assert_eq!(owner_name(b"instance\0Code - OSS\0"), Some("Code - OSS"));
        for value in [
            &b"no-class\0"[..],
            b"foo\0\0",
            b"foo\0XClock",
            b"foo\0XClock\0more\0",
            b"foo\0/private/path\0",
            b"foo\0XClock\n\0",
            b"foo\0XClock;foo\0",
            b"foo\0XClock \0",
        ] {
            assert_eq!(owner_name(value), None);
        }
        assert!(owner_name(format!("i\0{}\0", "x".repeat(65)).as_bytes()).is_none());
    }
}
