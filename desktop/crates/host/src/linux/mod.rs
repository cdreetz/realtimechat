//! EWMH desktop control. Only a tracked follow-up retains its original X11 connection.
mod atspi;

use super::{
    controls::{safe_label, Control, Scan},
    Guard,
};
use super::{describe, span, Action, App, Layout, VisibleWindow, APPS, WINDOW_CHANGED_MESSAGE};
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
        Atom, AtomEnum, ChangeWindowAttributesAux, ClientMessageEvent, ConnectionExt, EventMask,
        GetPropertyReply, MapState, Window, WindowClass,
    },
    rust_connection::RustConnection,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

x11rb::atom_manager! {
    Atoms: AtomCookies {
        WM_CHANGE_STATE,
        WM_STATE,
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
    classify_owner(class.split(|&byte| byte == 0).nth(1)?)
}

fn classify_owner(class: &[u8]) -> Option<App> {
    APPS.into_iter().find(|&app| {
        programs(app).iter().any(|path| {
            let name = path.rsplit('/').next().unwrap_or_default().as_bytes();
            class.eq_ignore_ascii_case(name)
        })
    })
}

fn known_executable(app: App, pid: u32) -> Result<bool> {
    let executable = std::fs::read_link(format!("/proc/{pid}/exe"))?;
    Ok(programs(app)
        .iter()
        .any(|p| std::fs::canonicalize(p).is_ok_and(|exe| exe == executable)))
}

// The Linux controller can be a tab in any browser, without a trusted
// panel XID. Minimizing it would hide Stop. Restrict this operation to
// known native applications and the three X11 utilities below. Match the
// actual executable of the X-Resource owner, never WM_CLASS alone.
fn minimize_executable(owner: &str) -> Option<&'static str> {
    APPS.into_iter()
        .filter(|app| *app != App::Browser)
        .flat_map(programs)
        .copied()
        .chain(["/usr/bin/xmessage", "/usr/bin/xeyes", "/usr/bin/xclock"])
        .find(|path| {
            path.rsplit('/')
                .next()
                .is_some_and(|name| name.eq_ignore_ascii_case(owner))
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

fn launch(app: App) -> Result<u32> {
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
    let pid = child.id();
    // Wait independently so long-lived GUI processes never occupy the action lane.
    thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(pid)
}

struct Display {
    conn: RustConnection,
    root: Window,
    atoms: Atoms,
}

// A connection's event selection is attached to one X window's lifetime.
// Destroying and recreating the same XID, even in the same process, loses
// this marker. Nothing is published as a property or shared with the model.
// Only the retained client socket is needed. Drop performs no round trip.
pub(super) struct WindowPin {
    display: Display,
    app: App,
    target: VisibleWindow,
}

impl WindowPin {
    fn verify(&self, guard: &Guard) -> Result<()> {
        let current = self.display.identity(self.app, self.target.id, guard);
        guard.check()?;
        if !current.is_ok_and(|w| w.pid == self.target.pid && w.owner == self.target.owner) {
            return Err(WINDOW_CHANGED_MESSAGE.into());
        }
        Ok(())
    }

    fn place(self, layout: Layout, guard: &Guard) -> Result<(String, Option<Self>)> {
        let moved = self
            .display
            .snap(self.target.id, layout, guard, || self.verify(guard));
        // Also check after an error. A vanished window can interrupt a
        // geometry read and should return the same stale-reference result.
        self.verify(guard)?;
        moved?;
        Ok((format!("Placed {:?} {layout:?}", self.app), Some(self)))
    }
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

    fn watch(&self, id: Window, guard: &Guard) -> Result<()> {
        guard.check()?;
        let events = ChangeWindowAttributesAux::new().event_mask(EventMask::STRUCTURE_NOTIFY);
        self.conn.change_window_attributes(id, &events)?.check()?;
        Ok(())
    }

    fn identity(&self, app: App, id: Window, guard: &Guard) -> Result<VisibleWindow> {
        // Require the local X-Resource owner. A client-provided PID hint
        // cannot establish identity for a later command.
        let mut windows = self.visible_clients(Some(id), guard, true)?;
        let window = windows.pop().ok_or(WINDOW_CHANGED_MESSAGE)?;
        if !windows.is_empty() || classify_owner(window.owner.as_bytes()) != Some(app) {
            return Err(WINDOW_CHANGED_MESSAGE.into());
        }
        if !known_executable(app, window.pid)? {
            return Err(WINDOW_CHANGED_MESSAGE.into());
        }
        // This mask belongs to this connection alone. Never reselect it
        // while using a pin, even when a recreated window has the same ID.
        let attributes = self.conn.get_window_attributes(id)?.reply()?;
        if attributes.map_state != MapState::VIEWABLE
            || attributes.your_event_mask != EventMask::STRUCTURE_NOTIFY
        {
            return Err(WINDOW_CHANGED_MESSAGE.into());
        }
        // Drain structure notifications on the blocking host lane so a
        // receipt renewed by successive moves cannot accumulate a backlog.
        // Refuse an event flood instead of extending the action deadline.
        for _ in 0..256 {
            guard.check()?;
            match self.conn.poll_for_event()? {
                None => return Ok(window),
                Some(x11rb::protocol::Event::DestroyNotify(_)) => break,
                Some(_) => (),
            }
        }
        Err(WINDOW_CHANGED_MESSAGE.into())
    }

    fn pin(self, app: App, id: Window, guard: &Guard) -> Result<WindowPin> {
        let target = self.identity(app, id, guard)?;
        Ok(WindowPin {
            display: self,
            app,
            target,
        })
    }

    fn focused_pin(
        self,
        app: App,
        id: Window,
        launched: Option<u32>,
        guard: &Guard,
    ) -> Result<Option<WindowPin>> {
        // A launcher can hand off to a different process. The focus receipt
        // remains valid but cannot authorize a placement by reference.
        let pin = self
            .pin(app, id, guard)
            .ok()
            .filter(|pin| pin.target.focused && launched.is_none_or(|pid| pin.target.pid == pid));
        guard.check()?;
        Ok(pin)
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

    // ICCCM WM_STATE is exactly two 32-bit words (state, icon window).
    // An unmapped window alone could simply have changed desktops. The
    // per-connection event mask also disappears if the XID is recycled.
    fn watched_state(&self, id: Window) -> Result<(u32, bool)> {
        let atom = self.atoms.WM_STATE;
        let state = self
            .conn
            .get_property(false, id, atom, atom, 0, 2)?
            .reply()?;
        let attrs = self.conn.get_window_attributes(id)?.reply()?;
        if attrs.your_event_mask != EventMask::STRUCTURE_NOTIFY
            || state.type_ != atom
            || state.format != 32
            || state.value_len != 2
            || state.bytes_after != 0
        {
            return Err(WINDOW_CHANGED_MESSAGE.into());
        }
        let state = state
            .value32()
            .and_then(|mut words| words.next())
            .ok_or(WINDOW_CHANGED_MESSAGE)?;
        Ok((state, attrs.map_state == MapState::VIEWABLE))
    }

    fn minimize(&self, target: &VisibleWindow, guard: &Guard) -> Result<()> {
        const NORMAL: u32 = 1;
        const ICONIC: u32 = 3;
        let id = target.id;
        let path = minimize_executable(&target.owner).ok_or(WINDOW_CHANGED_MESSAGE)?;
        self.watch(id, guard)?;
        let current = self.visible_clients(Some(id), guard, true)?;
        if !matches!(current.as_slice(), [w] if w.pid == target.pid && w.owner == target.owner)
            || target.pid == std::process::id()
            || std::fs::read_link(format!("/proc/{}/exe", target.pid))?
                != std::fs::canonicalize(path)?
            || self.watched_state(id)? != (NORMAL, true)
        {
            return Err(WINDOW_CHANGED_MESSAGE.into());
        }
        guard.check()?;
        self.send(id, self.atoms.WM_CHANGE_STATE, [ICONIC, 0, 0, 0, 0])?;
        // A single WM request, no activation, unmap fallback or retry.
        self.verify_until(guard, Duration::from_millis(750), || {
            Ok(self.watched_state(id)? == (ICONIC, false))
        })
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
        verify: impl Fn() -> Result<()>,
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
        verify()?;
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
        verify()?;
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

    fn execute(self, action: &Action, guard: &Guard) -> Result<(String, Option<WindowPin>)> {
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
            | Action::MinimizeWindow { .. }
            | Action::PlaceWindow { .. }
            | Action::InspectWindow { .. }
            | Action::PressControl { .. }
            | Action::InspectUi { .. } => unreachable!(),
            Action::DescribeDesktop => {
                let active = self.active()?;
                let foreground = windows
                    .iter()
                    .find_map(|&(id, app)| (Some(id) == active).then_some(app));
                return Ok((
                    describe(windows.iter().map(|&(_, app)| app), foreground),
                    None,
                ));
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
                let pid = launch(app)?;
                let mut opened = None;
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
                    let visible = self.conn.get_window_attributes(active)?.reply()?.map_state
                        == MapState::VIEWABLE;
                    opened = visible.then_some(active);
                    Ok(visible)
                })
                .map_err(|_| format!("{app:?} launch requested, no active window verified yet"))?;
                let id = opened.ok_or(WINDOW_CHANGED_MESSAGE)?;
                self.watch(id, guard)?;
                let pin = self.focused_pin(app, id, Some(pid), guard)?;
                return Ok((format!("Opened {app:?}"), pin));
            }
            return Err(format!("No {app:?} window found").into());
        };
        match action {
            Action::OpenApp { .. } | Action::FocusApp { .. } => {
                self.watch(id, guard)?;
                self.focus(id, guard)?;
                let pin = self.focused_pin(app, id, None, guard)?;
                Ok((format!("Focused {app:?}"), pin))
            }
            Action::SnapWindow { layout, .. } => {
                self.watch(id, guard)?;
                let pin = self
                    .pin(app, id, guard)
                    .map_err(|_| WINDOW_CHANGED_MESSAGE)?;
                pin.place(*layout, guard)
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
            d.snap(target.id, layout, guard, || d.verify(target, guard))?;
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

pub(super) fn minimize_visible(
    target: &VisibleWindow,
    guard: &Guard,
) -> std::result::Result<(), String> {
    guard.check()?;
    if minimize_executable(&target.owner).is_none() {
        return Err("I can only minimize supported native apps on X11. Browsers may contain the control panel.".into());
    }
    let result = Display::connect().and_then(|d| d.minimize(target, guard));
    guard.check()?;
    result.map_err(|_| "I couldn’t verify minimization. Check the window before retrying.".into())
}

pub(super) fn execute(action: &Action, guard: &Guard) -> std::result::Result<String, String> {
    execute_tracked(action, None, guard).map(|(detail, _)| detail)
}

pub(super) fn execute_tracked(
    action: &Action,
    prior: Option<WindowPin>,
    guard: &Guard,
) -> std::result::Result<(String, Option<WindowPin>), String> {
    guard.check()?;
    let result = match prior {
        Some(pin) => match *action {
            Action::SnapWindow { app, layout } if pin.app == app => pin.place(layout, guard),
            _ => return Err(WINDOW_CHANGED_MESSAGE.into()),
        },
        None => Display::connect().and_then(|d| d.execute(action, guard)),
    };
    guard.check()?;
    result.map_err(|e| e.to_string())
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
    if !known_executable(app, *pid)? {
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
    fn receipt_can_cross_workers_and_a_client_class_alone_is_insufficient() {
        fn require_send<T: Send>() {}
        require_send::<WindowPin>();
        assert!(!known_executable(App::Calculator, std::process::id()).unwrap());
    }

    #[test]
    fn matches_only_exact_wm_class() {
        assert_eq!(classify(b"foo\0XCalc\0"), Some(App::Calculator));
        assert_eq!(classify(b"gedit\0XTerm\0"), Some(App::Terminal));
        assert_eq!(classify(b"gnome\0org.gnome.Terminal\0"), None);
        assert_eq!(classify(b"xterm"), None);
        assert_eq!(classify(b"foo\0my-GeDiT\0"), None);
    }

    #[test]
    fn minimize_excludes_panel_hosts_and_unknown_clients() {
        assert_eq!(minimize_executable("Xmessage"), Some("/usr/bin/xmessage"));
        assert_eq!(minimize_executable("XCalc"), Some("/usr/bin/xcalc"));
        for owner in [
            "Firefox",
            "Chromium",
            "Google-chrome",
            "Realtime Desktop",
            "Other",
        ] {
            assert!(minimize_executable(owner).is_none());
        }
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
