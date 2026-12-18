//! Bind a dependent placement to the launch receipt, never to whichever
//! window an app happens to select when the next words arrive.
use super::*;
use crate::WINDOW_CHANGED_MESSAGE;

pub(crate) struct WindowPin {
    app: App,
    pid: i32,
    id: u32,
    // A cold, single-window Calculator can be pinned by its WindowServer
    // number before either AppKit registration or AX publication.
    anchor: Option<Anchor>,
}

struct Anchor {
    target: VisibleWindow,
    window: Element,
    key: RandomState,
    document: Option<u64>,
    field: Option<CFType>,
}

// SAFETY: only retained AXUIElement references and owned immutable data
// cross threads. Ownership moves to one serialized host worker at a time.
unsafe impl Send for WindowPin {}

// Never read titles or text. Keep only a keyed comparison of a document
// attribute. Unsaved editors can change documents without replacing their
// window, so also bind the focused editor when there is no document URL.
fn context(
    app: App,
    owner: &Element,
    window: &Element,
    key: &RandomState,
) -> Result<(Option<u64>, Option<CFType>)> {
    if app == App::Calculator {
        return Ok((None, None));
    }
    let document = window.metadata("AXDocument")?.map(|doc| key.hash_one(doc));
    let field = if document.is_none() && matches!(app, App::Editor | App::Notes) {
        let field = owner.child("AXFocusedUIElement")?;
        field.require_member(window.pid()?, window)?;
        Some(field.0)
    } else {
        None
    };
    Ok((document, field))
}

impl Anchor {
    // A newly opened window can still be animating when AX reports its
    // destination. Keep both original identities and the initial document.
    // Wait only on one surface and one selected AX object. Never switch
    // targets, request focus or issue a position write while waiting.
    fn settle(&self, owner: &Element, expected: Frame, guard: &Guard) -> Result<()> {
        let cutoff = (Instant::now() + Duration::from_millis(120)).min(guard.deadline);
        let pid = self.target.pid as i32;
        loop {
            guard.check()?;
            if foreground_pid() != Some(pid)
                || owner.standard_window(pid)?.0 != self.window.0
                || !self.window.frame()?.agrees(expected)
            {
                return Err(WINDOW_CHANGED.into());
            }
            let mut incomplete = false;
            let windows = owner
                .children("AXWindows", Some(&mut incomplete))?
                .ok_or(WINDOW_CHANGED)?;
            if incomplete || windows.len() != 1 || windows[0].0 != self.window.0 {
                return Err(WINDOW_CHANGED.into());
            }
            let entries = snapshot(guard, Some(self.target.pid))?;
            if entries.len() != 1 {
                return Err(WINDOW_CHANGED.into());
            }
            if selected_frame(&entries, &self.target)?.agrees(expected) {
                return guard.check();
            }
            if Instant::now() >= cutoff {
                return Err(WINDOW_CHANGED.into());
            }
            thread::sleep(
                Duration::from_millis(10).min(cutoff.saturating_duration_since(Instant::now())),
            );
        }
    }

    fn new(app: App, owner: &Element, target: VisibleWindow, window: Element) -> Result<Self> {
        let key = RandomState::new();
        let (document, field) = context(app, owner, &window, &key)?;
        Ok(Self {
            target,
            window,
            key,
            document,
            field,
        })
    }

    fn verify(&self, app: App, owner: &Element, guard: &Guard, after: Option<Frame>) -> Result<()> {
        let pid = self.target.pid as i32;
        verify_mapping(&self.window, &self.target, guard, after, &|entries| {
            // Check both directions of the AX <-> CG mapping again. A
            // newly stacked window must not make a match ambiguous.
            if app == App::Calculator {
                if entries.len() != 1 {
                    return Err(WINDOW_CHANGED.into());
                }
            } else if resolve_in_snapshot(owner, &self.target, guard, entries)?.0 != self.window.0 {
                return Err(WINDOW_CHANGED.into());
            }
            let (document, field) = context(app, owner, &self.window, &self.key)?;
            if document != self.document
                || field != self.field
                || identify(pid) != Some(app)
                || owner.pid()? != pid
                || !ax_policy::selected_object(
                    &self.window.0,
                    owner.optional_attribute("AXFocusedWindow")?,
                    entries.len() == 1,
                    || owner.attribute("AXMainWindow"),
                )?
            {
                return Err(WINDOW_CHANGED.into());
            }
            Ok(())
        })
    }
}

impl WindowPin {
    fn capture(app: App, pid: i32, guard: &Guard) -> Result<Self> {
        guard.check()?;
        preflight()?;
        if identify(pid) != Some(app) {
            return Err(WINDOW_CHANGED.into());
        }
        let (id, anchor) = if app == App::Calculator {
            let rows = native_rows(guard, Some(pid as u32), None)?;
            let &[(id, _, _)] = rows.as_slice() else {
                return Err(WINDOW_CHANGED.into());
            };
            (id, None)
        } else {
            let owner = Element::app(pid)?;
            let window = owner.standard_window(pid)?;
            let entries = snapshot(guard, Some(pid as u32))?;
            let frame = window.frame()?;
            let matched = matching_number(&entries, pid as u32, frame);
            let id = match (matched, entries.as_slice()) {
                (Some(id), _) => id,
                (None, [only]) => only.window.id,
                _ => return Err(WINDOW_CHANGED.into()),
            };
            let target = entries
                .into_iter()
                .find(|row| row.window.id == id)
                .ok_or(WINDOW_CHANGED)?
                .window;
            let anchor = Anchor::new(app, &owner, target, window)?;
            if matched.is_none() {
                anchor.settle(&owner, frame, guard)?;
            }
            anchor.verify(app, &owner, guard, None)?;
            (id, Some(anchor))
        };
        guard.check()?;
        Ok(Self {
            app,
            pid,
            id,
            anchor,
        })
    }

    fn place(&mut self, layout: Layout, dependent: bool, guard: &Guard) -> Result<String> {
        let pid = self.pid;
        if identify(pid) != Some(self.app) {
            return Err(WINDOW_CHANGED.into());
        }
        let owner = Element::app(pid)?;
        if self.app == App::Calculator && self.anchor.is_none() {
            let (target, window) = calculator_window(&owner, pid, Some(self.id), guard)?;
            self.anchor = Some(Anchor::new(self.app, &owner, target, window)?);
        }
        let anchor = self.anchor.as_ref().ok_or(WINDOW_CHANGED)?;
        let verify = |after| {
            if anchor.verify(self.app, &owner, guard, after).is_err() {
                guard.check()?;
                preflight()?;
                return Err(WINDOW_CHANGED.into());
            }
            // The user can type the next instruction into our own panel.
            // Never treat an unrelated foreground app as that panel.
            if dependent {
                let front = foreground_pid().ok_or(WINDOW_CHANGED)?;
                if front != pid && visual::controller().ok() != Some(front) {
                    return Err(WINDOW_CHANGED.into());
                }
            }
            guard.check()
        };
        let result = place_checked(
            &anchor.window,
            layout,
            guard,
            self.app == App::Calculator,
            &format!("{:?}", self.app),
            &verify,
        );
        // A closed AX object can fail the size capability read before
        // the first write guard. Check identity without replaying anything.
        if result.is_err() && dependent {
            guard.check()?;
            preflight()?;
            if anchor.window.require_standard(pid).is_err() {
                return Err(WINDOW_CHANGED.into());
            }
        }
        result
    }
}

pub(crate) fn execute_tracked(
    action: &Action,
    prior: Option<WindowPin>,
    guard: &Guard,
) -> Result<(String, Option<WindowPin>)> {
    guard.check()?;
    let result = dispatch(action, prior, guard);
    guard.check()?;
    result.map_err(|error| {
        if error == WINDOW_CHANGED {
            WINDOW_CHANGED_MESSAGE.into()
        } else {
            error
        }
    })
}

fn dispatch(
    action: &Action,
    prior: Option<WindowPin>,
    guard: &Guard,
) -> Result<(String, Option<WindowPin>)> {
    match *action {
        Action::OpenApp { app } | Action::FocusApp { app } if prior.is_none() => {
            let (message, pid) = activate(app, matches!(action, Action::OpenApp { .. }), guard)?;
            // A launch can be verified even when we cannot uniquely
            // identify its window. Never reinterpret that as permission
            // to choose a window by name on a subsequent dependent move.
            let pin = WindowPin::capture(app, pid, guard)
                .ok()
                .filter(|_| foreground_pid() == Some(pid) && identify(pid) == Some(app));
            Ok((message, pin))
        }
        Action::SnapWindow { app, layout } => {
            let dependent = prior.is_some();
            let mut pin = match prior {
                Some(pin) if pin.app == app => pin,
                Some(_) => return Err(WINDOW_CHANGED.into()),
                None => {
                    let list = windows()?;
                    let mut matches = list.supported.into_iter().filter(|&(a, _)| a == app);
                    let Some((_, pid)) = matches.next() else {
                        return Err(format!("No visible {app:?} window on this Space"));
                    };
                    if matches.any(|(_, other)| other != pid) {
                        return Err(WINDOW_CHANGED.into());
                    }
                    WindowPin::capture(app, pid, guard)?
                }
            };
            let message = pin.place(layout, dependent, guard)?;
            Ok((message, Some(pin)))
        }
        _ => Err(WINDOW_CHANGED.into()),
    }
}
