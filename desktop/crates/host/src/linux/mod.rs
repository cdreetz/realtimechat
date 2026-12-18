//! EWMH desktop control. One X11 connection per action, with pipelined window lookup.
mod atspi;

use super::{
    controls::{safe_label, Control, LIMIT},
    Guard,
};
use super::{describe, span, Action, App, Layout, APPS};
pub(super) use atspi::Identity;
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
    protocol::xproto::{
        Atom, AtomEnum, ClientMessageEvent, ConnectionExt, EventMask, MapState, Window,
    },
    rust_connection::RustConnection,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

x11rb::atom_manager! {
    Atoms: AtomCookies {
        _NET_CLIENT_LIST_STACKING,
        _NET_ACTIVE_WINDOW,
        _NET_WM_PID,
        _NET_MOVERESIZE_WINDOW,
        _NET_CURRENT_DESKTOP,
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

    fn windows(&self) -> Result<Vec<(Window, App)>> {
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
        // Queue all requests before awaiting replies. A window can disappear in flight.
        let mut pending = Vec::new();
        for id in ids {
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

    fn ready(&self, guard: &Guard, mut probe: impl FnMut() -> Result<bool>) -> Result<()> {
        let limit = Instant::now() + Duration::from_millis(350);
        while !probe()? {
            guard.check()?;
            if Instant::now() >= limit {
                return Err(
                    "Could not verify the requested window change in time, check the desktop"
                        .into(),
                );
            }
            thread::sleep(Duration::from_millis(5));
        }
        Ok(())
    }

    fn snap(&self, id: Window, layout: Layout, guard: &Guard) -> Result<()> {
        let a = &self.atoms;
        let index = self
            .values(self.root, a._NET_CURRENT_DESKTOP, AtomEnum::CARDINAL)?
            .first()
            .copied()
            .unwrap_or(0) as usize;
        let areas = self.values(self.root, a._NET_WORKAREA, AtomEnum::CARDINAL)?;
        let [left, top, width, height] = areas
            .chunks_exact(4)
            .nth(index)
            .ok_or("No desktop work area available")?
        else {
            unreachable!()
        };
        let (offset, cols) = span(*width, layout);
        let x = left.saturating_add(offset);
        let y = *top;

        // Unmaximize first, then request exact client dimensions (excluding decorations).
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
                height.saturating_sub(*t).saturating_sub(*b),
            ),
            _ => (0, 0, cols, *height),
        };
        if !(32..=65535).contains(&w) || !(32..=65535).contains(&h) {
            return Err("Invalid desktop dimensions".into());
        }
        // NorthWestGravity, all four fields present, source = pager.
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
            Action::ActivateControl { .. } | Action::InspectUi { .. } => unreachable!(),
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
                self.ready(guard, || {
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
                self.snap(id, *layout, guard)?;
                Ok(format!("Placed {app:?} {layout:?}"))
            }
            Action::TypeText { text, .. } => {
                if matching.next().is_some() {
                    return Err("Close other windows of that app before dictating".into());
                }
                let pids = self.values(id, self.atoms._NET_WM_PID, AtomEnum::CARDINAL)?;
                let [pid] = pids.as_slice() else {
                    return Err(
                        "No verified editor PID. Use gedit or Mousepad for dictation".into(),
                    );
                };
                atspi::insert(app, *pid, text, guard)?;
                Ok(format!(
                    "Inserted {} characters in {app:?}",
                    text.chars().count()
                ))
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

pub(super) fn scan(app: App, guard: &Guard) -> std::result::Result<Vec<Control>, String> {
    let (window, pid) = target(app).map_err(|e| e.to_string())?;
    atspi::scan(window, pid, guard).map_err(|e| e.to_string())
}

pub(super) fn press(
    app: App,
    control: &Control,
    verify: &dyn Fn() -> std::result::Result<(), String>,
) -> std::result::Result<(), String> {
    atspi::press(app, control, verify).map_err(|e| e.to_string())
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
}
