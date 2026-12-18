//! Resolve a reviewed point against the WindowServer stack and the exact
//! native AX button. No event synthesis and no changes to keyboard focus.
use super::{
    check, copy_window_info, identify, kCGWindowAlpha, kCGWindowBounds, kCGWindowLayer,
    kCGWindowListOptionOnScreenOnly, kCGWindowNumber, kCGWindowOwnerPID, launcher_pid, owned,
    preflight, resolve_in_snapshot, scan_controls, snapshot, visible_owner, CFDictionary, CFNumber,
    CFString, CFStringRef, CFType, CFTypeRef, CGDisplay, CGRect, ControlScope, Duration, Element,
    Frame, Guard, Identity, Instant, RandomState, Result, Scan, Snapshot, TCFType,
};
use crate::{
    visual::policy::{live_helper, Display, Scene, Surface, Target},
    WindowPress,
};
use std::{collections::HashSet, ptr, sync::atomic::AtomicBool};

const CHANGED: &str = "Cannot verify the same visible button. Request a new screenshot.";
const UNAVAILABLE: &str = "Visual buttons require live control in the Mac app.";

pub struct VisualScene {
    scene: Scene,
    documents: Vec<Observed>,
    made: Instant,
}

// Match a retained AX window and its keyed metadata digest across capture,
// inference and scan. No title, document URL or field text is retained.
pub(super) struct Observed {
    id: u32,
    pub(super) window: Element,
    pub(super) key: RandomState,
    pub(super) fingerprint: u64,
}

// SAFETY: as for Identity, the only native reference is a retained immutable
// AXUIElement. Ownership moves between serialized workers, never shared.
unsafe impl Send for Observed {}

fn document(row: &Snapshot, entries: &[Snapshot], guard: &Guard) -> Result<Observed> {
    let target = &row.window;
    #[cfg(test)]
    super::ax_fixture::require_owned_button(target.pid as i32)?;
    let (pid, app) = visible_owner(target, guard)?;
    let window = resolve_in_snapshot(&app, target, guard, entries)?;
    if window.optional_flag("AXProtectedContent")? {
        return Err(CHANGED.into());
    }
    guard.check()?;
    let key = RandomState::new();
    let scope = ControlScope::Selected(target, guard);
    let (fingerprint, _) = super::context(scope, pid, &window, &key)?;
    guard.check()?;
    Ok(Observed {
        id: target.id,
        window,
        key,
        fingerprint,
    })
}

pub(super) struct Hit {
    target: Target,
    button: Frame,
}

fn controller() -> Result<i32> {
    #[cfg(test)]
    if let Some(pid) = super::ax_fixture::overlay_pid() {
        return Ok(pid);
    }
    if !live_helper(std::env::args_os().skip(1)) {
        return Err(UNAVAILABLE.into());
    }
    launcher_pid().ok_or_else(|| UNAVAILABLE.into())
}

fn display() -> Result<Display> {
    let launcher = controller()?;
    let display = CGDisplay::main();
    let rect = display.bounds();
    let bounds = Frame {
        x: rect.origin.x,
        y: rect.origin.y,
        width: rect.size.width,
        height: rect.size.height,
    };
    if display.id == 0 || !bounds.valid() {
        return Err(CHANGED.into());
    }
    Ok(Display {
        id: display.id,
        bounds,
        launcher,
    })
}

// Unlike the list of selectable windows, this must include floating menus,
// agent panels and nonstandard windows. Never use owner names to discard one.
fn scene(guard: &Guard) -> Result<Scene> {
    guard.check()?;
    let screen = display()?;
    preflight()?;
    let list = copy_window_info(kCGWindowListOptionOnScreenOnly, 0).ok_or(CHANGED)?;
    if list.len() > 1024 {
        return Err(CHANGED.into());
    }
    let mut seen = HashSet::new();
    let mut windows = Vec::new();
    for entry in list.iter() {
        guard.check()?;
        // SAFETY: immutable dictionaries are borrowed from the retained
        // WindowServer list. The keys are exported CFString constants.
        let item: CFDictionary<CFString, CFType> =
            unsafe { CFDictionary::wrap_under_get_rule((*entry).cast()) };
        let number = |key: CFStringRef| item.find(key)?.downcast::<CFNumber>();
        let (id, pid, layer, alpha, rect) = unsafe {
            let bounds = item
                .find(kCGWindowBounds)
                .and_then(|v| v.downcast::<CFDictionary>())
                .ok_or(CHANGED)?;
            (
                number(kCGWindowNumber).and_then(|n| n.to_i64()),
                number(kCGWindowOwnerPID).and_then(|n| n.to_i32()),
                number(kCGWindowLayer).and_then(|n| n.to_i32()),
                number(kCGWindowAlpha).and_then(|n| n.to_f64()),
                CGRect::from_dict_representation(&bounds),
            )
        };
        let rect = rect.ok_or(CHANGED)?;
        let alpha = alpha.ok_or(CHANGED)?;
        if alpha == 0.0 || rect.size.width == 0.0 || rect.size.height == 0.0 {
            continue;
        }
        let frame = Frame {
            x: rect.origin.x,
            y: rect.origin.y,
            width: rect.size.width,
            height: rect.size.height,
        };
        let id = u32::try_from(id.ok_or(CHANGED)?).map_err(|_| CHANGED)?;
        if !seen.insert(id) || !frame.valid() || !(0.0..=1.0).contains(&alpha) {
            return Err(CHANGED.into());
        }
        windows.push(Surface {
            id,
            pid: pid.ok_or(CHANGED)?,
            layer: layer.ok_or(CHANGED)?,
            alpha,
            frame,
        });
    }
    if display()? != screen {
        return Err(CHANGED.into());
    }
    guard.check()?;
    Ok(Scene {
        display: screen,
        windows,
    })
}

impl VisualScene {
    pub fn observe(cancelled: &AtomicBool) -> Result<Self> {
        let made = Instant::now();
        let guard = Guard {
            cancelled,
            deadline: made + Duration::from_secs(2),
        };
        let scene = scene(&guard)?;
        // One shared window snapshot, no AX child scans. A slow or unreadable
        // app can only disqualify candidates, never permit an unbound fallback.
        let budget = Guard {
            cancelled,
            deadline: guard
                .deadline
                .min(Instant::now() + Duration::from_millis(300)),
        };
        let entries = snapshot(&budget, None)?;
        let mut documents = Vec::new();
        for row in entries
            .iter()
            .filter(|r| scene.candidate(r.window.id, r.window.pid, r.frame))
            .take(8)
        {
            if budget.check().is_err() {
                break;
            }
            if let Ok(record) = document(row, &entries, &budget) {
                documents.push(record);
            }
        }
        guard.check()?;
        if documents.is_empty() {
            return Err(CHANGED.into());
        }
        Ok(Self {
            scene,
            documents,
            made,
        })
    }

    pub fn resolve(
        self,
        x: u16,
        y: u16,
        label: &str,
        cancelled: &AtomicBool,
    ) -> Result<WindowPress> {
        let guard = Guard {
            cancelled,
            deadline: (Instant::now() + Duration::from_secs(3))
                .min(self.made + Duration::from_secs(90)),
        };
        guard.check()?;
        let target = self.scene.target(x, y).ok_or(CHANGED)?;
        if scene(&guard)?.target(x, y) != Some(target) {
            return Err(CHANGED.into());
        }
        let surface = target.surface;
        let observed = self
            .documents
            .iter()
            .find(|record| record.id == surface.id)
            .ok_or(CHANGED)?;
        #[cfg(test)]
        super::ax_fixture::require_owned_button(surface.pid)?;
        // The compositor must independently agree with the normal verified
        // window path. A menu, sheet or unresolved owner is a hard failure.
        let selected = snapshot(&guard, Some(surface.pid as u32))?
            .into_iter()
            .find(|row| row.window.id == surface.id && row.frame == surface.frame)
            .ok_or(CHANGED)?
            .window;
        let mut scan = Scan::visual(identify(surface.pid), label)?;
        scan_controls(
            ControlScope::Selected(&selected, &guard),
            &guard,
            &mut scan,
            Some(observed),
        )?;
        let mut item = scan.finish()?.pop().ok_or(CHANGED)?;
        let button = item.identity.node.frame()?;
        if !self.scene.clear(target, button) {
            return Err(CHANGED.into());
        }
        let hit = Hit { target, button };
        hit.verify(&item.identity, &guard)?;
        item.identity.visual = Some(hit);
        guard.check()?;
        WindowPress::visual(selected, item)
    }
}

extern "C" {
    fn AXUIElementCopyElementAtPosition(app: CFTypeRef, x: f32, y: f32, out: *mut CFTypeRef)
        -> i32;
}

impl Hit {
    pub(super) fn verify(&self, identity: &Identity, guard: &Guard) -> Result<()> {
        guard.check()?;
        #[cfg(test)]
        super::ax_fixture::require_owned_button(identity.pid)?;
        if identity.pid != self.target.surface.pid
            || identity.selected.as_ref().map(|w| w.id) != Some(self.target.surface.id)
        {
            return Err(CHANGED.into());
        }
        let app = Element::app(identity.pid)?;
        let mut raw = ptr::null();
        // SAFETY: use the target APPLICATION, not AXSystemWide. The
        // latter would hit the controller excluded from the reviewed image.
        // The Copy call transfers one retained AX element on success.
        let status = unsafe {
            AXUIElementCopyElementAtPosition(
                app.0.as_CFTypeRef(),
                self.target.x as f32,
                self.target.y as f32,
                &mut raw,
            )
        };
        check(status, "Verify button position")?;
        let hit = Element::new(owned(raw)?)?;
        if hit.0 != identity.node.0 {
            // Some native buttons expose a single label or icon at the hit.
            // Never search upward across containers or accept another button.
            hit.require_member(identity.pid, &identity.window)?;
            if !matches!(
                hit.metadata("AXRole")?.as_deref(),
                Some("AXStaticText" | "AXImage")
            ) || hit.optional_flag("AXHidden")?
                || hit.optional_flag("AXProtectedContent")?
                || hit.child("AXParent")?.0 != identity.node.0
            {
                return Err(CHANGED.into());
            }
        }
        if identity.node.frame()? != self.button || !scene(guard)?.clear(self.target, self.button) {
            return Err(CHANGED.into());
        }
        guard.check()
    }
}
