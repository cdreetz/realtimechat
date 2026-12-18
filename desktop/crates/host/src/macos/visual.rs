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

// Diagnostic expressions do not exist in the shipped build. Keep every
// Result and refusal unchanged, including error strings and evaluation order.
#[cfg(test)]
macro_rules! tagged {
    ($expr:expr, $code:literal) => {
        ($expr).inspect_err(|_| visual_note($code))
    };
}

#[cfg(not(test))]
macro_rules! tagged {
    ($expr:expr, $code:literal) => {
        $expr
    };
}

#[cfg(test)]
use super::ax_fixture::visual_note;

#[cfg(test)]
fn compare_surface(current: &Scene, target: Target) {
    let expected = target.surface;
    let code = if current.display != target.display {
        "DISPLAY_CHANGED"
    } else if !current.windows.iter().any(|w| w.pid == expected.pid) {
        "TARGET_PID_MISSING"
    } else if let Some(w) = current.windows.iter().find(|w| w.id == expected.id) {
        if w.pid != expected.pid {
            "SURFACE_OWNER_CHANGED"
        } else if w.frame != expected.frame {
            "SURFACE_FRAME_CHANGED"
        } else if w.layer != expected.layer {
            "SURFACE_LAYER_CHANGED"
        } else if w.alpha != expected.alpha {
            "SURFACE_ALPHA_CHANGED"
        } else {
            "SURFACE_UNCHANGED"
        }
    } else {
        "SURFACE_ID_MISSING"
    };
    visual_note(code);
}

#[cfg(test)]
fn obstruction(stack: &Scene, surface: Surface, button: Frame) -> Option<&'static str> {
    for w in &stack.windows {
        if *w == surface {
            return None;
        }
        if w.pid != stack.display.launcher
            && button.x < w.frame.x + w.frame.width
            && w.frame.x < button.x + button.width
            && button.y < w.frame.y + w.frame.height
            && w.frame.y < button.y + button.height
        {
            return Some(if w.pid == surface.pid {
                "EDITOR_OVERLAP"
            } else {
                "UNRELATED_OVERLAP"
            });
        }
    }
    Some("SURFACE_MISSING")
}

// Plan once from WindowServer geometry before rendering or observing.
// Only the two owned windows move. A fixed grid is evaluated in memory,
// never by moving the card to try another location after a refusal.
#[cfg(test)]
pub(super) fn fixture_offset(pid: i32, usable: Frame, button: Frame) -> Result<(i32, i32)> {
    super::ax_fixture::require_owned_button(pid)?;
    let guard = Guard {
        cancelled: &AtomicBool::new(false),
        deadline: Instant::now() + Duration::from_millis(300),
    };
    let stack = scene(&guard)?;
    let rows = snapshot(&guard, Some(pid as u32))?;
    let [row] = rows.as_slice() else {
        visual_note("EDITOR_NOT_UNIQUE");
        return Err(CHANGED.into());
    };
    let surface = *tagged!(
        stack
            .windows
            .iter()
            .find(|w| w.id == row.window.id && w.pid == pid && w.frame == row.frame)
            .ok_or(CHANGED),
        "EDITOR_NOT_STABLE"
    )?;
    if !button.valid() || !usable.valid() || !row.frame.contains_center(button) {
        return Err(CHANGED.into());
    }
    let pad = 8.0;
    let area = Frame {
        x: button.x - pad,
        y: button.y - pad,
        width: button.width + 2.0 * pad,
        height: button.height + 2.0 * pad,
    };
    if let Some(code) = obstruction(&stack, surface, area) {
        visual_note(code);
    }
    let width = usable.width - row.frame.width;
    let height = usable.height - row.frame.height;
    if (0.0..=width).contains(&(row.frame.x - usable.x))
        && (0.0..=height).contains(&(row.frame.y - usable.y))
        && obstruction(&stack, surface, area).is_none()
    {
        return Ok((0, 0));
    }
    let mut best = None;
    for y in 0..=10 {
        for x in 0..=16 {
            let dx = (usable.x + width * f64::from(x) / 16.0 - row.frame.x).round();
            let dy = (usable.y + height * f64::from(y) / 10.0 - row.frame.y).round();
            let left = row.frame.x + dx - usable.x;
            let top = row.frame.y + dy - usable.y;
            if !(0.0..=width).contains(&left) || !(0.0..=height).contains(&top) {
                continue;
            }
            let proposed = Frame {
                x: area.x + dx,
                y: area.y + dy,
                ..area
            };
            if obstruction(&stack, surface, proposed).is_none() {
                let candidate = ((dx * dx + dy * dy) as u64, dx as i32, dy as i32);
                if best.is_none_or(|old| candidate < old) {
                    best = Some(candidate);
                }
            }
        }
    }
    guard.check()?;
    let (_, dx, dy) = tagged!(best.ok_or(CHANGED), "NO_CLEAR_SLOT")?;
    Ok((dx, dy))
}

#[cfg(test)]
fn explain_clear(stack: &Scene, target: Target, button: Frame) {
    compare_surface(stack, target);
    let inside = |frame: Frame| {
        button.x >= frame.x
            && button.y >= frame.y
            && button.x + button.width <= frame.x + frame.width
            && button.y + button.height <= frame.y + frame.height
    };
    if !button.valid() || !inside(stack.display.bounds) || !inside(target.surface.frame) {
        visual_note("BUTTON_OUTSIDE_BOUNDS");
    } else if !(button.x..button.x + button.width).contains(&target.x)
        || !(button.y..button.y + button.height).contains(&target.y)
    {
        visual_note("POINT_OUTSIDE_BUTTON");
    } else if stack.display == target.display && stack.windows.contains(&target.surface) {
        visual_note("BUTTON_OCCLUDED");
        if let Some(code) = obstruction(stack, target.surface, button) {
            visual_note(code);
        }
    }
}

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
    let window = tagged!(
        resolve_in_snapshot(&app, target, guard, entries),
        "OBSERVED_AX_WINDOW"
    )?;
    if window.optional_flag("AXProtectedContent")? {
        #[cfg(test)]
        visual_note("OBSERVED_PROTECTED");
        return Err(CHANGED.into());
    }
    guard.check()?;
    let key = RandomState::new();
    let scope = ControlScope::Selected(target, guard);
    let (fingerprint, _) = tagged!(
        super::context(scope, pid, &window, &key),
        "FINGERPRINT_UNREADABLE"
    )?;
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

pub(super) fn controller() -> Result<i32> {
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
    let list = tagged!(
        copy_window_info(kCGWindowListOptionOnScreenOnly, 0).ok_or(CHANGED),
        "STACK_UNAVAILABLE"
    )?;
    if list.len() > 1024 {
        #[cfg(test)]
        visual_note("STACK_LIMIT");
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
            let bounds = tagged!(
                item.find(kCGWindowBounds)
                    .and_then(|v| v.downcast::<CFDictionary>())
                    .ok_or(CHANGED),
                "STACK_BOUNDS"
            )?;
            (
                number(kCGWindowNumber).and_then(|n| n.to_i64()),
                number(kCGWindowOwnerPID).and_then(|n| n.to_i32()),
                number(kCGWindowLayer).and_then(|n| n.to_i32()),
                number(kCGWindowAlpha).and_then(|n| n.to_f64()),
                CGRect::from_dict_representation(&bounds),
            )
        };
        let rect = tagged!(rect.ok_or(CHANGED), "STACK_RECT")?;
        let alpha = tagged!(alpha.ok_or(CHANGED), "STACK_ALPHA")?;
        if alpha == 0.0 || rect.size.width == 0.0 || rect.size.height == 0.0 {
            continue;
        }
        let frame = Frame {
            x: rect.origin.x,
            y: rect.origin.y,
            width: rect.size.width,
            height: rect.size.height,
        };
        let id = u32::try_from(tagged!(id.ok_or(CHANGED), "STACK_ID")?).map_err(|_| CHANGED)?;
        if !seen.insert(id) || !frame.valid() || !(0.0..=1.0).contains(&alpha) {
            #[cfg(test)]
            visual_note(if !frame.valid() {
                "STACK_INVALID_FRAME"
            } else if !(0.0..=1.0).contains(&alpha) {
                "STACK_INVALID_ALPHA"
            } else {
                "STACK_DUPLICATE_ID"
            });
            return Err(CHANGED.into());
        }
        windows.push(Surface {
            id,
            pid: tagged!(pid.ok_or(CHANGED), "STACK_PID")?,
            layer: tagged!(layer.ok_or(CHANGED), "STACK_LAYER")?,
            alpha,
            frame,
        });
    }
    if display()? != screen {
        #[cfg(test)]
        visual_note("STACK_DISPLAY_CHANGED");
        return Err(CHANGED.into());
    }
    guard.check()?;
    Ok(Scene {
        display: screen,
        windows,
    })
}

impl VisualScene {
    #[cfg(test)]
    pub(super) fn verify_fixture_panel(
        &self,
        pid: i32,
        panel: u32,
        (x, y): (u16, u16),
        button: Frame,
        cancelled: &AtomicBool,
    ) -> Result<()> {
        super::ax_fixture::require_owned_button(pid)?;
        let point = tagged!(self.scene.target(x, y).ok_or(CHANGED), "PANEL_NO_TARGET")?;
        if point.surface.pid != pid {
            visual_note("PANEL_TARGET_OCCLUDED");
            return Err(CHANGED.into());
        }
        let now = scene(&Guard {
            cancelled,
            deadline: Instant::now() + Duration::from_millis(300),
        })?;
        compare_surface(&now, point);
        if now.target(x, y) != Some(point) {
            visual_note("PANEL_NOT_STABLE");
            return Err(CHANGED.into());
        }
        let covers = |w: &Surface| {
            (w.frame.x..w.frame.x + w.frame.width).contains(&point.x)
                && (w.frame.y..w.frame.y + w.frame.height).contains(&point.y)
        };
        for (stack, phase) in [(&self.scene, "PANEL_BASELINE"), (&now, "PANEL_CURRENT")] {
            if !stack.clear(point, button) {
                explain_clear(stack, point, button);
                return Err(CHANGED.into());
            }
            // Compare against the key NSWindow's actual ID, not another
            // auxiliary window belonging to the same fixture process.
            let actual = stack.windows.iter().find(|w| w.id == panel);
            let top = stack.windows.iter().find(|w| covers(w));
            let code = match (actual, top) {
                (None, _) => "PANEL_SURFACE_MISSING",
                (Some(w), _) if w.pid != point.display.launcher => "PANEL_OWNER_CHANGED",
                (Some(w), _) if w.layer != 0 => "PANEL_LAYER_CHANGED",
                (Some(w), _) if w.alpha != 1.0 => "PANEL_NOT_OPAQUE",
                (Some(w), _) if !covers(w) => "PANEL_OFF_POINT",
                (Some(w), _) if w.frame != point.surface.frame => "PANEL_FRAME_MISMATCH",
                (_, None) => "PANEL_NO_TOP_SURFACE",
                (_, Some(w)) if w.id == panel => continue,
                (_, Some(w)) if w.pid == point.display.launcher => "PANEL_AUXILIARY_IN_FRONT",
                (_, Some(w)) if w.id == point.surface.id => "PANEL_BEHIND_EDITOR",
                (_, Some(_)) => "PANEL_OTHER_IN_FRONT",
            };
            visual_note(phase);
            visual_note(code);
            return Err(CHANGED.into());
        }
        Ok(())
    }

    pub fn observe(cancelled: &AtomicBool) -> Result<Self> {
        let made = Instant::now();
        let guard = Guard {
            cancelled,
            deadline: made + Duration::from_secs(2),
        };
        let scene = tagged!(scene(&guard), "BASELINE_STACK")?;
        // One shared window snapshot, no AX child scans. A slow or unreadable
        // app can only disqualify candidates, never permit an unbound fallback.
        let budget = Guard {
            cancelled,
            deadline: guard
                .deadline
                .min(Instant::now() + Duration::from_millis(300)),
        };
        let entries = tagged!(snapshot(&budget, None), "BASELINE_WINDOW_LIST")?;
        let mut documents = Vec::new();
        for row in entries
            .iter()
            .filter(|r| scene.candidate(r.window.id, r.window.pid, r.frame))
            .take(8)
        {
            if budget.check().is_err() {
                #[cfg(test)]
                visual_note("BASELINE_BUDGET");
                break;
            }
            if let Ok(record) = document(row, &entries, &budget) {
                documents.push(record);
            }
        }
        guard.check()?;
        if documents.is_empty() {
            #[cfg(test)]
            visual_note(if entries.is_empty() {
                "TARGET_PID_MISSING"
            } else if entries
                .iter()
                .any(|r| scene.candidate(r.window.id, r.window.pid, r.frame))
            {
                "NO_DOCUMENT_BINDING"
            } else {
                "NO_ELIGIBLE_SURFACE"
            });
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
        let target = tagged!(self.scene.target(x, y).ok_or(CHANGED), "BASELINE_NO_TARGET")?;
        let current = tagged!(scene(&guard), "RESOLVE_STACK")?;
        #[cfg(test)]
        {
            compare_surface(&current, target);
            visual_note(if self.scene.windows == current.windows {
                "STACK_UNCHANGED"
            } else {
                "STACK_CHANGED"
            });
        }
        if current.target(x, y) != Some(target) {
            #[cfg(test)]
            visual_note("POINT_TARGET_CHANGED");
            return Err(CHANGED.into());
        }
        let surface = target.surface;
        let observed = tagged!(
            self.documents
                .iter()
                .find(|record| record.id == surface.id)
                .ok_or(CHANGED),
            "BASELINE_RECORD_MISSING"
        )?;
        #[cfg(test)]
        tagged!(
            super::ax_fixture::require_owned_button(surface.pid),
            "NOT_EDITOR"
        )?;
        // The compositor must independently agree with the normal verified
        // window path. A menu, sheet or unresolved owner is a hard failure.
        let rows = snapshot(&guard, Some(surface.pid as u32))?;
        #[cfg(test)]
        if rows.is_empty() {
            visual_note("TARGET_PID_MISSING");
        }
        let selected = tagged!(
            rows.into_iter()
                .find(|row| row.window.id == surface.id && row.frame == surface.frame)
                .ok_or(CHANGED),
            "VISIBLE_GEOMETRY_CHANGED"
        )?
        .window;
        let mut scan = Scan::visual(identify(surface.pid), label)?;
        let scanned = scan_controls(
            ControlScope::Selected(&selected, &guard),
            &guard,
            &mut scan,
            Some(observed),
        );
        #[cfg(test)]
        if let Err(err) = &scanned {
            visual_note(if err.starts_with("Document changed") {
                "FINGERPRINT_OR_AX_WINDOW_CHANGED"
            } else {
                "AX_SCAN_FAILED"
            });
        }
        scanned?;
        let mut item = tagged!(scan.finish()?.pop().ok_or(CHANGED), "AX_MATCH_EMPTY")?;
        let button = item.identity.node.frame()?;
        if !self.scene.clear(target, button) {
            #[cfg(test)]
            {
                visual_note("BASELINE_NOT_CLEAR");
                explain_clear(&self.scene, target, button);
            }
            return Err(CHANGED.into());
        }
        let hit = Hit { target, button };
        tagged!(hit.verify(&item.identity, &guard), "RESOLVE_HIT_FAILED")?;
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
            #[cfg(test)]
            visual_note("HIT_IDENTITY_MISMATCH");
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
        tagged!(
            check(status, "Verify button position"),
            "AX_HIT_UNAVAILABLE"
        )?;
        let hit = Element::new(tagged!(owned(raw), "AX_HIT_EMPTY")?)?;
        if hit.0 != identity.node.0 {
            // Some native buttons expose a single label or icon at the hit.
            // Never search upward across containers or accept another button.
            tagged!(
                hit.require_member(identity.pid, &identity.window),
                "AX_HIT_OTHER_WINDOW"
            )?;
            if !matches!(
                hit.metadata("AXRole")?.as_deref(),
                Some("AXStaticText" | "AXImage")
            ) || hit.optional_flag("AXHidden")?
                || hit.optional_flag("AXProtectedContent")?
                || hit.child("AXParent")?.0 != identity.node.0
            {
                #[cfg(test)]
                visual_note("AX_HIT_OTHER_ELEMENT");
                return Err(CHANGED.into());
            }
        }
        if identity.node.frame()? != self.button {
            #[cfg(test)]
            visual_note("AX_BUTTON_MOVED");
            return Err(CHANGED.into());
        }
        let current = tagged!(scene(guard), "HIT_STACK")?;
        if !current.clear(self.target, self.button) {
            #[cfg(test)]
            {
                visual_note("CURRENT_NOT_CLEAR");
                explain_clear(&current, self.target, self.button);
            }
            return Err(CHANGED.into());
        }
        guard.check()
    }
}
