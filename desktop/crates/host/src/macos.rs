//! WindowServer for discovery and direct Accessibility messages for changes.
//! These APIs work from the action thread without running a Cocoa event loop.
use super::{
    ax_policy,
    controls::{Control, Scan},
    Guard,
};
use super::{span, Action, App, APPS};
use core_foundation::{
    array::{CFArray, CFArrayRef},
    base::{CFIndex, CFRange, CFType, CFTypeID, CFTypeRef, TCFType},
    boolean::CFBoolean,
    dictionary::CFDictionary,
    number::CFNumber,
    string::{CFString, CFStringRef},
};
use core_graphics::{
    display::CGDisplay,
    geometry::{CGPoint, CGSize},
    window::{
        copy_window_info, kCGWindowLayer, kCGWindowListExcludeDesktopElements,
        kCGWindowListOptionOnScreenOnly, kCGWindowOwnerPID,
    },
};
use std::{
    ffi::c_void,
    hash::{BuildHasher, RandomState},
    process::{Command, Stdio},
    ptr, thread,
    time::{Duration, Instant},
};

#[cfg(test)]
#[path = "macos_ax_fixture.rs"]
mod ax_fixture;

type Result<T> = std::result::Result<T, String>;

fn bundle(app: App) -> &'static str {
    match app {
        App::Browser => "/Applications/Safari.app",
        App::Editor => "/System/Applications/TextEdit.app",
        App::Calculator => "/System/Applications/Calculator.app",
        App::Files => "/System/Library/CoreServices/Finder.app",
        App::Terminal => "/System/Applications/Utilities/Terminal.app",
        App::Notes => "/System/Applications/Notes.app",
    }
}

fn executable(pid: i32, buffer: &mut [u8]) -> Option<&str> {
    // SAFETY: the writable buffer has the advertised capacity.
    let size = unsafe { libc::proc_pidpath(pid, buffer.as_mut_ptr().cast(), buffer.len() as u32) };
    if size <= 0 {
        return None;
    }
    std::str::from_utf8(buffer.get(..size as usize)?)
        .ok()
        .map(|path| path.trim_end_matches('\0'))
}

fn launcher_pid() -> Option<i32> {
    // SAFETY: getppid takes no arguments. Never treat launchd as our panel.
    let pid = unsafe { libc::getppid() };
    if pid <= 1 {
        return None;
    }
    let mut buffer = [0_u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    let parent = std::path::Path::new(executable(pid, &mut buffer)?);
    ax_policy::is_launcher(&std::env::current_exe().ok()?, parent).then_some(pid)
}

fn identify(pid: i32) -> Option<App> {
    let mut buffer = [0_u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    let path = executable(pid, &mut buffer)?;
    // An opted-in AX unit test admits only its own unreaped child.
    #[cfg(test)]
    if let Some((child, expected)) = ax_fixture::TARGET.lock().unwrap().as_ref() {
        return (pid == *child && path == expected.as_str()).then_some(App::Editor);
    }
    // Modern macOS can mount Safari on the system's app cryptex.
    let path = path.strip_prefix("/System/Cryptexes/App").unwrap_or(path);
    let (base, executable) = path.rsplit_once("/Contents/MacOS/")?;
    APPS.into_iter().find(|&app| {
        let expected = bundle(app);
        let name = expected
            .rsplit('/')
            .next()
            .unwrap()
            .trim_end_matches(".app");
        (base == expected || (app == App::Browser && base == "/System/Applications/Safari.app"))
            && executable == name
    })
}

struct WindowList {
    foreground: ax_policy::Foreground,
    supported: Vec<(App, i32)>,
}

fn windows() -> Result<WindowList> {
    let list = copy_window_info(
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
        0,
    )
    .ok_or("No WindowServer session. Run from a logged-in Mac desktop")?;
    let mut supported = Vec::new();
    let mut foreground = ax_policy::Foreground::default();
    for entry in list.iter() {
        // SAFETY: CGWindowListCopyWindowInfo returns a CFArray of dictionaries
        // with CFString keys and CFType values. The array outlives the loop.
        let item: CFDictionary<CFString, CFType> =
            unsafe { CFDictionary::wrap_under_get_rule((*entry).cast()) };
        let number = |key: CFStringRef| item.find(key)?.downcast::<CFNumber>()?.to_i32();
        // SAFETY: immutable framework constants.
        if number(unsafe { kCGWindowLayer }) != Some(0) {
            continue;
        }
        let Some(pid) = number(unsafe { kCGWindowOwnerPID }) else {
            foreground.observe(0, None);
            continue;
        };
        let app = identify(pid);
        foreground.observe(pid, app);
        if let Some(app) = app {
            supported.push((app, pid));
        }
    }
    Ok(WindowList {
        foreground,
        supported,
    })
}

// AXFrontmost and Launch Services can acknowledge a request before the
// window is in front. A queued action must not mistake that for success.
fn wait_for_front(app: App, pid: Option<i32>, guard: &Guard) -> Result<()> {
    let cutoff = Instant::now() + Duration::from_millis(350);
    let mut delay = Duration::from_millis(5);
    while Instant::now() < cutoff {
        guard.check()?;
        if windows()?.foreground.matches(app, pid) {
            return Ok(());
        }
        thread::sleep(delay);
        delay = (delay * 2).min(Duration::from_millis(25));
    }
    Err(format!(
        "Could not verify {app:?} in front. Check the desktop before retrying"
    ))
}

// Launch Services opens only a fixed .app path, with no user arguments.
fn open(app: App, pid: Option<i32>, guard: &Guard) -> Result<String> {
    guard.check()?;
    // Losing AX permission mid-test must never launch a real application.
    #[cfg(test)]
    if ax_fixture::TARGET.lock().unwrap().is_some() {
        return Err("Launch Services disabled for AX fixtures".into());
    }
    let mut child = Command::new("/usr/bin/open")
        .arg(bundle(app))
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| e.to_string())?;
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if let Some(exit) = child.try_wait().map_err(|e| e.to_string())? {
            if !exit.success() {
                return Err(format!("Launch Services could not open {app:?}"));
            }
            wait_for_front(app, pid, guard)?;
            return Ok(format!("Opened {app:?}"));
        }
        if Instant::now() >= deadline || guard.check().is_err() {
            let _ = child.kill();
            let _ = child.wait();
            guard.check()?;
            return Err("Launch Services timed out. Check the desktop before retrying".into());
        }
        thread::sleep(Duration::from_millis(3));
    }
}

pub fn available() -> Result<()> {
    windows().map(|_| ())
}

pub(super) fn execute(action: &Action, guard: &Guard) -> Result<String> {
    let list = windows()?;
    let app = match *action {
        Action::InspectUi { .. }
        | Action::PressNamedControl { .. }
        | Action::ActivateControl { .. } => unreachable!(),
        Action::DescribeDesktop => {
            let apps = list.supported.iter().map(|&(app, _)| app);
            return Ok(list.foreground.summary(apps, launcher_pid()));
        }
        Action::OpenApp { app }
        | Action::FocusApp { app }
        | Action::SnapWindow { app, .. }
        | Action::TypeText { app, .. } => app,
    };
    let mut matching = list.supported.iter().filter(|&&(a, _)| a == app);
    let Some(&(_, pid)) = matching.next() else {
        if matches!(action, Action::OpenApp { .. }) {
            return open(app, None, guard);
        }
        return Err(format!("No visible {app:?} window on this Space"));
    };

    match action {
        Action::FocusApp { .. } | Action::OpenApp { .. } => {
            if list.foreground.matches(app, Some(pid)) {
                return Ok(format!("{app:?} is already in front"));
            }
            // Focus without another process when Accessibility is available.
            if !trusted() {
                return open(app, Some(pid), guard);
            }
            let target = Element::app(pid)?;
            guard.check()?;
            target.set("AXFrontmost", &CFBoolean::true_value())?;
            wait_for_front(app, Some(pid), guard)?;
            Ok(format!("Focused {app:?}"))
        }
        Action::SnapWindow { layout, .. } => {
            let window = Element::app(pid)?.standard_window(pid)?;
            let display = CGDisplay::main().bounds();
            let (offset, width) = span(display.size.width as u32, *layout);
            let position = CGPoint::new(display.origin.x + f64::from(offset), display.origin.y);
            let size = CGSize::new(f64::from(width), display.size.height);
            // Size before moving so the old width cannot clamp right-edge placement.
            // SAFETY: these AXValue tags match CGPoint and CGSize in AXValue.h.
            let size = owned(unsafe { AXValueCreate(2, ptr::from_ref(&size).cast()) })?;
            let point = owned(unsafe { AXValueCreate(1, ptr::from_ref(&position).cast()) })?;
            guard.check()?;
            window.set("AXSize", &size)?;
            guard.check()?;
            window.set("AXPosition", &point)?;
            Ok(format!("Requested {layout:?} placement for {app:?}"))
        }
        _ => unreachable!(),
    }
}

pub(super) fn preflight() -> Result<()> {
    if !trusted() {
        return Err("Accessibility denied. Allow this app or its launcher in System Settings → Privacy & Security → Accessibility, restart it, then retry.".into());
    }
    Ok(())
}

fn trusted() -> bool {
    // SAFETY: no arguments, does not display a permission prompt.
    unsafe { AXIsProcessTrusted() != 0 }
}

fn check(status: i32, operation: &str) -> Result<()> {
    match status {
        0 => Ok(()),
        -25204 => Err(format!(
            "{operation} timed out. Check the window before retrying"
        )),
        _ => Err(format!(
            "{operation} unavailable (Accessibility error {status})"
        )),
    }
}

/// Consume the +1 reference returned by AX Create and Copy calls.
fn owned(value: CFTypeRef) -> Result<CFType> {
    if value.is_null() {
        return Err("Missing Accessibility object".into());
    }
    // SAFETY: private callers supply owned, non-null AX objects.
    Ok(unsafe { CFType::wrap_under_create_rule(value) })
}

#[derive(Clone)]
struct Element(CFType);
impl Element {
    fn app(pid: i32) -> Result<Self> {
        preflight()?;
        // SAFETY: AXUIElementCreateApplication returns an owned AXUIElement.
        Self::new(owned(unsafe { AXUIElementCreateApplication(pid) })?)
    }

    fn new(value: CFType) -> Result<Self> {
        // SAFETY: check the CF runtime type before calling AXUIElement methods.
        if value.type_of() != unsafe { AXUIElementGetTypeID() } {
            return Err("Expected an Accessibility element".into());
        }
        check(
            unsafe { AXUIElementSetMessagingTimeout(value.as_CFTypeRef(), 0.10) },
            "Set timeout",
        )?;
        Ok(Self(value))
    }

    fn attribute(&self, name: &str) -> Result<CFType> {
        self.optional_attribute(name)?
            .ok_or_else(|| format!("{name} unavailable"))
    }

    fn optional_attribute(&self, name: &str) -> Result<Option<CFType>> {
        let mut value = ptr::null();
        let key = CFString::new(name);
        // SAFETY: self is checked by new(), key and output slot outlive the call.
        let status = unsafe {
            AXUIElementCopyAttributeValue(
                self.0.as_CFTypeRef(),
                key.as_concrete_TypeRef(),
                &mut value,
            )
        };
        // Only AttributeUnsupported and NoValue represent absent metadata.
        // A timeout or invalid object must invalidate the observation.
        if matches!(status, -25205 | -25212) {
            return Ok(None);
        }
        check(status, name)?;
        owned(value).map(Some)
    }

    fn metadata(&self, name: &str) -> Result<Option<String>> {
        let Some(raw) = self.optional_attribute(name)? else {
            return Ok(None);
        };
        let text = raw
            .downcast::<CFString>()
            .ok_or("Unexpected window metadata")?;
        if text.char_len() > 4096 {
            return Err("Window metadata too long".into());
        }
        Ok(Some(text.to_string()))
    }

    fn optional_flag(&self, name: &str) -> Result<bool> {
        let Some(value) = self.optional_attribute(name)? else {
            return Ok(false);
        };
        value
            .downcast::<CFBoolean>()
            .map(bool::from)
            .ok_or_else(|| format!("Invalid {name} attribute"))
    }

    fn child(&self, name: &str) -> Result<Self> {
        Self::new(self.attribute(name)?)
    }

    fn pid(&self) -> Result<i32> {
        let mut pid = 0;
        // SAFETY: the element was checked in new() and pid is a writable slot.
        check(
            unsafe { AXUIElementGetPid(self.0.as_CFTypeRef(), &mut pid) },
            "Read element owner",
        )?;
        Ok(pid)
    }

    fn standard_window(&self, pid: i32) -> Result<Self> {
        let value = ax_policy::select_window(self.optional_attribute("AXFocusedWindow"), || {
            self.attribute("AXMainWindow")
        })?;
        let window = Self::new(value)?;
        if window.pid()? != pid
            || window.attribute("AXRole")? != CFString::new("AXWindow").into_CFType()
            || window.attribute("AXSubrole")? != CFString::new("AXStandardWindow").into_CFType()
            || window.attribute("AXMinimized")? != CFBoolean::false_value().into_CFType()
        {
            return Err("The target is not a visible standard window".into());
        }
        Ok(window)
    }

    fn member(&self, pid: i32, window: &Element) -> Result<bool> {
        let owner = self.pid()?;
        if owner != pid {
            return Ok(false);
        }
        let Some(parent) = self.optional_attribute("AXWindow")? else {
            return Ok(false);
        };
        let Some(top) = self.optional_attribute("AXTopLevelUIElement")? else {
            return Ok(false);
        };
        Ok(ax_policy::belongs_to(
            pid,
            owner,
            &window.0,
            &Self::new(parent)?.0,
            &Self::new(top)?.0,
        ))
    }

    fn require_member(&self, pid: i32, window: &Element) -> Result<()> {
        if !self.member(pid, window)? {
            return Err("Element outside the target window".into());
        }
        Ok(())
    }

    fn set(&self, name: &str, value: &impl TCFType) -> Result<()> {
        let key = CFString::new(name);
        // SAFETY: all three references remain valid until the call returns.
        check(
            unsafe {
                AXUIElementSetAttributeValue(
                    self.0.as_CFTypeRef(),
                    key.as_concrete_TypeRef(),
                    value.as_CFTypeRef(),
                )
            },
            name,
        )
    }

    fn decode_range(value: &CFType) -> Result<(CFIndex, CFIndex)> {
        let mut range = CFRange::init(0, 0);
        // SAFETY: check runtime type before decoding kAXValueTypeCFRange (4).
        let decoded = unsafe {
            value.type_of() == AXValueGetTypeID()
                && AXValueGetValue(value.as_CFTypeRef(), 4, ptr::from_mut(&mut range).cast()) != 0
        };
        if !decoded {
            return Err("Cannot verify the text insertion point".into());
        }
        Ok((range.location, range.length))
    }

    fn caret(&self) -> Result<CFIndex> {
        let single = || Self::decode_range(&self.attribute("AXSelectedTextRange")?);
        let first = single()?;
        if let Some(raw) = self.optional_attribute("AXSelectedTextRanges")? {
            let ranges = raw.downcast::<CFArray>().ok_or("Unknown selection")?;
            if ranges.len() > 1 {
                return Err("Clear the selection first".into());
            }
            if let Some(item) = ranges.get(0) {
                if item.is_null() {
                    return Err("Unknown selection".into());
                }
                // SAFETY: AXSelectedTextRanges contains CF objects. Retain
                // the element while its array lives and verify its AX type.
                let value = unsafe { CFType::wrap_under_get_rule(*item) };
                return ax_policy::agreed_caret(first, Self::decode_range(&value)?)
                    .ok_or_else(|| "Selection changed".into());
            }
        }
        // Some editors omit the optional list or return an empty array
        // for an insertion point. Recheck the required primary range.
        ax_policy::agreed_caret(first, single()?).ok_or_else(|| "Selection changed".into())
    }
}

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
    fn AXUIElementGetPid(element: CFTypeRef, pid: *mut i32) -> i32;
    fn AXUIElementCopyAttributeValues(
        element: CFTypeRef,
        key: CFStringRef,
        index: CFIndex,
        count: CFIndex,
        out: *mut CFArrayRef,
    ) -> i32;
    fn AXUIElementCopyActionNames(element: CFTypeRef, out: *mut CFArrayRef) -> i32;
    fn AXUIElementPerformAction(element: CFTypeRef, action: CFStringRef) -> i32;
    fn AXUIElementIsAttributeSettable(
        element: CFTypeRef,
        attribute: CFStringRef,
        out: *mut u8,
    ) -> i32;
    fn AXIsProcessTrusted() -> u8;
    fn AXUIElementGetTypeID() -> CFTypeID;
    fn AXUIElementCreateApplication(pid: i32) -> CFTypeRef;
    fn AXUIElementSetMessagingTimeout(element: CFTypeRef, seconds: f32) -> i32;
    fn AXUIElementCopyAttributeValue(
        element: CFTypeRef,
        key: CFStringRef,
        out: *mut CFTypeRef,
    ) -> i32;
    fn AXUIElementSetAttributeValue(element: CFTypeRef, key: CFStringRef, value: CFTypeRef) -> i32;
    fn AXValueCreate(tag: u32, value: *const c_void) -> CFTypeRef;
    fn AXValueGetTypeID() -> CFTypeID;
    fn AXValueGetValue(value: CFTypeRef, tag: u32, out: *mut c_void) -> u8;
}

// Retained AX elements identify exact remote objects. Repeating a search by
// title could target a replacement control after the user approves.
pub(super) struct Identity {
    pid: i32,
    window: Element,
    node: Element,
    binding: u64,
    checked: Option<i32>,
    path: Vec<VisibleEdge>,
    key: RandomState,
    context: (u64, Option<CFType>),
}

// SAFETY: only retained immutable CoreFoundation values and AXUIElement
// references cross the thread boundary. The application serializes workers.
// No run loop, observer, callback or AppKit view is transferred.
unsafe impl Send for Identity {}

// Keep the exact path starting at a visible collection. A scrolled-out
// row and its nested buttons can remain enabled in the same window.
#[derive(Clone)]
struct VisibleEdge {
    parent: Element,
    binding: u64,
    key: &'static str,
    child: Element,
}

// A toolbar may be retained while a tab or note changes. Check the active
// editor object and a keyed fingerprint of bounded, local window metadata.
fn context(
    app: App,
    pid: i32,
    window: &Element,
    key: &RandomState,
) -> Result<(u64, Option<CFType>)> {
    let field = if matches!(app, App::Editor | App::Notes) {
        let node = Element::app(pid)?.child("AXFocusedUIElement")?;
        node.require_member(pid, window)?;
        Some(node.0)
    } else {
        None
    };
    let title = window.metadata("AXTitle")?;
    let document = window.metadata("AXDocument")?;
    Ok((key.hash_one((title, document)), field))
}

fn target(app: App) -> Result<(i32, Element)> {
    let desktop = windows()?;
    let mut matches = desktop.supported.iter().filter(|(a, _)| *a == app);
    let Some(&(_, pid)) = matches.next() else {
        return Err("No matching window is visible".into());
    };
    if matches.next().is_some() {
        return Err("Keep one visible target window open".into());
    }
    let window = Element::app(pid)?.standard_window(pid)?;
    Ok((pid, window))
}

impl Element {
    fn item_binding(&self, key: &RandomState, role: &str) -> Result<u64> {
        let identifier = self.metadata("AXIdentifier")?;
        ax_policy::item_binding(key, role, identifier.as_deref(), || {
            self.optional_attribute("AXIndex")?
                .map(|value| {
                    value
                        .downcast::<CFNumber>()
                        .and_then(|n| n.to_i64())
                        .ok_or_else(|| "Cannot verify item index".to_string())
                })
                .transpose()
        })
    }

    fn children(
        &self,
        attribute: &str,
        incomplete: Option<&mut bool>,
    ) -> Result<Option<Vec<Element>>> {
        let key = CFString::new(attribute);
        let mut raw = ptr::null();
        // During the scan probe one extra reference to distinguish a full
        // page from a clipped one. Never traverse or expose the 65th child.
        let count = if incomplete.is_some() { 65 } else { 64 };
        // SAFETY: key and element are valid and the output is owned on success.
        let status = unsafe {
            AXUIElementCopyAttributeValues(
                self.0.as_CFTypeRef(),
                key.as_concrete_TypeRef(),
                0,
                count,
                &mut raw,
            )
        };
        if status == -25205 {
            return Ok(None); // AttributeUnsupported
        }
        if status == -25212 {
            return Ok(Some(Vec::new())); // NoValue
        }
        check(status, "Inspect children")?;
        if raw.is_null() {
            return Err("Missing Accessibility children".into());
        }
        // SAFETY: the Create/Copy rule transfers the array and its elements
        // remain alive while the iterator takes its own retained references.
        let array: CFArray = unsafe { CFArray::wrap_under_create_rule(raw) };
        let children: Vec<_> = array
            .iter()
            .take(64)
            .filter_map(|v| {
                if v.is_null() {
                    return None;
                }
                let obj = unsafe { CFType::wrap_under_get_rule(*v) };
                Element::new(obj).ok()
            })
            .collect();
        if let Some(incomplete) = incomplete {
            // Include a clipped page and any unreadable child reference.
            *incomplete |= array.len() as usize != children.len();
        }
        Ok(Some(children))
    }

    fn supports_press(&self) -> Result<bool> {
        let mut raw = ptr::null();
        // SAFETY: AX copies a retained array of CFString action names.
        let status = unsafe { AXUIElementCopyActionNames(self.0.as_CFTypeRef(), &mut raw) };
        if matches!(status, -25206 | -25212) {
            return Ok(false); // ActionUnsupported or NoValue
        }
        check(status, "Read supported actions")?;
        if raw.is_null() {
            return Ok(false);
        }
        let list: CFArray<CFString> = unsafe { CFArray::wrap_under_create_rule(raw) };
        let press = CFString::new("AXPress");
        Ok(list.iter().any(|name| *name == press))
    }

    fn name(&self, key: &str) -> Option<String> {
        self.metadata(key).ok().flatten()
    }

    fn button(
        &self,
        pid: i32,
        window: &Element,
        role: &str,
        strict_label: bool,
    ) -> Result<Option<(String, Option<i32>)>> {
        if !self.member(pid, window)?
            || !self.optional_flag("AXEnabled")?
            || self.optional_flag("AXHidden")?
            || matches!(
                self.metadata("AXSubrole")?.as_deref(),
                Some("AXCloseButton" | "AXMinimizeButton" | "AXZoomButton" | "AXFullScreenButton")
            )
            || !self.supports_press()?
        {
            return Ok(None);
        }
        let Some(label) = ax_policy::button_label(strict_label, |key| self.metadata(key))? else {
            return Ok(None);
        };
        // A menu's AXValue may contain a private selection. Only read
        // numeric or boolean state for controls whose press toggles it.
        let checked = if matches!(role, "checkbox" | "radio" | "switch") {
            let Some(value) = self.optional_attribute("AXValue")? else {
                return Ok(None);
            };
            Some(
                value
                    .downcast::<CFNumber>()
                    .and_then(|n| n.to_i32())
                    .or_else(|| {
                        value
                            .downcast::<CFBoolean>()
                            .map(|b| i32::from(bool::from(b)))
                    })
                    .ok_or("Unable to verify toggle state")?,
            )
        } else {
            None
        };
        Ok(Some((label, checked)))
    }
}

pub(super) fn scan(app: App, guard: &Guard, out: &mut Scan<'_>) -> Result<()> {
    let (pid, window) = target(app)?;
    let key = RandomState::new();
    let initial = context(app, pid, &window, &key)?;
    let mut queue = std::collections::VecDeque::from([(window.clone(), Vec::new())]);
    let deadline = Instant::now() + Duration::from_millis(650);
    for visited in 0.. {
        guard.check()?;
        let Some((node, path)) = queue.pop_front() else {
            break;
        };
        if out.stop_before_node(visited, Instant::now() >= deadline) {
            break;
        }
        let Some(Some(native_role)) = out.read(node.metadata("AXRole")) else {
            continue;
        };
        if let Some(role) = ax_policy::press_role(&native_role) {
            let button = node.button(pid, &window, role, out.requires_complete());
            let Some(Some((label, checked))) = out.read(button) else {
                continue;
            };
            // A standalone button can be rebound without replacing its AX
            // object or changing its label. An absent AXIdentifier is valid.
            let Some(binding) = out.read(node.item_binding(&key, &native_role)) else {
                continue;
            };
            out.offer(label, role, || Identity {
                pid,
                window: window.clone(),
                node,
                binding,
                checked,
                path,
                key: key.clone(),
                context: initial.clone(),
            });
        } else {
            let branch = ax_policy::children_for(&native_role, |k| {
                node.children(k, Some(&mut out.incomplete))
            });
            let Some(Some((attribute, children))) = out.read(branch) else {
                continue;
            };
            if children.is_empty() {
                continue;
            }
            let scoped = attribute != "AXChildren" || !path.is_empty();
            let binding = if scoped {
                if path.len() >= 12 {
                    out.incomplete = true;
                    continue;
                }
                if out.read(node.member(pid, &window)) != Some(true)
                    || out.read(node.optional_flag("AXHidden")) != Some(false)
                {
                    continue;
                }
                let Some(binding) = out.read(node.item_binding(&key, &native_role)) else {
                    continue;
                };
                Some(binding)
            } else {
                None
            };
            let capacity = out.queue_capacity(queue.len(), children.len());
            for child in children.into_iter().take(capacity) {
                let mut branch = path.clone();
                if let Some(binding) = binding {
                    branch.push(VisibleEdge {
                        parent: node.clone(),
                        binding,
                        key: attribute,
                        child: child.clone(),
                    });
                }
                queue.push_back((child, branch));
            }
        }
    }
    guard.check()?;
    if context(app, pid, &window, &key)? != initial {
        return Err("Document changed. Inspect again".into());
    }
    Ok(())
}

impl Identity {
    fn verify_path(&self, verify: &dyn Fn() -> Result<()>) -> Result<()> {
        for edge in &self.path {
            verify()?;
            edge.parent.require_member(self.pid, &self.window)?;
            if edge.parent.optional_flag("AXHidden")?
                || !edge
                    .parent
                    .children(edge.key, None)?
                    .is_some_and(|nodes| nodes.iter().any(|n| n.0 == edge.child.0))
            {
                return Err("Control no longer visible. Inspect again".into());
            }
            let role = edge.parent.metadata("AXRole")?.ok_or("Missing item role")?;
            if edge.parent.item_binding(&self.key, &role)? != edge.binding {
                return Err("Control changed. Inspect again".into());
            }
        }
        Ok(())
    }

    fn verify_target(&self, app: App) -> Result<()> {
        let (pid, window) = target(app)?;
        if pid != self.pid || self.window.0 != window.0 {
            return Err("Window changed. Inspect again".into());
        }
        if context(app, pid, &window, &self.key)? != self.context {
            return Err("Document changed. Inspect again".into());
        }
        Ok(())
    }
}

pub(super) fn press(app: App, control: &Control, verify: &dyn Fn() -> Result<()>) -> Result<()> {
    let id = &control.identity;
    id.verify_target(app)?;
    let native_role = id.node.metadata("AXRole")?.ok_or("Missing control role")?;
    if ax_policy::press_role(&native_role) != Some(control.role) {
        return Err("Control changed. Inspect again".into());
    }
    let (label, checked) = id
        .node
        .button(id.pid, &id.window, control.role, true)?
        .ok_or("Button is unavailable")?;
    if label != control.label || checked != id.checked {
        return Err("Control changed. Inspect again".into());
    }
    let action = CFString::new("AXPress");
    // A retained toolbar can outlive a tab switch during the separate AX
    // reads in button(). Recheck the active document before dispatch, with
    // cancellation and expiration checks on both sides of the last IPCs.
    id.verify_path(verify)?;
    verify()?;
    if id.node.item_binding(&id.key, &native_role)? != id.binding {
        return Err("Control changed. Inspect again".into());
    }
    verify()?;
    id.verify_target(app)?;
    verify()?;
    // SAFETY: dispatch only the fixed action to the retained, rechecked object.
    check(
        unsafe { AXUIElementPerformAction(id.node.0.as_CFTypeRef(), action.as_concrete_TypeRef()) },
        "Press",
    )
}

pub(super) struct Destination {
    pid: i32,
    window: Element,
    field: Element,
    caret: CFIndex,
    fingerprint: u64,
}

// SAFETY: these are retained AXUIElement references. Their access is
// serialized and ownership moves to one worker, as for control identities.
unsafe impl Send for Destination {}

pub(super) fn reserve(app: App, key: &RandomState, guard: &Guard) -> Result<Destination> {
    let (pid, window) = target(app)?;
    let owner = Element::app(pid)?;
    let field = owner.child("AXFocusedUIElement")?;
    field.require_member(pid, &window)?;
    if field.name("AXRole").as_deref() != Some("AXTextArea")
        || field.attribute("AXEnabled")? != CFBoolean::true_value().into_CFType()
        || field.optional_flag("AXProtectedContent")?
        || field.metadata("AXSubrole")?.as_deref() == Some("AXSecureTextField")
    {
        return Err("Expected an editable text area".into());
    }
    let mut writable = 0;
    let selected = CFString::new("AXSelectedText");
    // SAFETY: a checked element, a live CFString and a writable Boolean slot.
    check(
        unsafe {
            AXUIElementIsAttributeSettable(
                field.0.as_CFTypeRef(),
                selected.as_concrete_TypeRef(),
                &mut writable,
            )
        },
        "Check insertion support",
    )?;
    let count = field
        .attribute("AXNumberOfCharacters")?
        .downcast::<CFNumber>()
        .and_then(|v| v.to_i32())
        .ok_or("Unknown text length")?;
    if writable == 0 || !(0..=crate::insertion::MAX_DOCUMENT).contains(&count) {
        return Err("Unsupported document".into());
    }
    guard.check()?;
    let value = field
        .attribute("AXValue")?
        .downcast::<CFString>()
        .ok_or("No document value")?;
    if value.char_len() != count as CFIndex {
        return Err("Inconsistent document length".into());
    }
    // The title and document path help disambiguate tabs in apps that
    // recycle AX objects. Retain only the per-reservation keyed fingerprint.
    let fingerprint = key.hash_one((
        value.to_string(),
        window.metadata("AXTitle")?,
        window.metadata("AXDocument")?,
    ));
    let caret = field.caret()?;
    if caret > value.char_len()
        || identify(pid) != Some(app)
        || owner.child("AXFocusedUIElement")?.0 != field.0
    {
        return Err("Changed destination".into());
    }
    guard.check()?;
    Ok(Destination {
        pid,
        window,
        field,
        caret,
        fingerprint,
    })
}

pub(super) fn commit(
    app: App,
    text: &str,
    expected: Destination,
    key: &RandomState,
    guard: &Guard,
) -> Result<()> {
    let current = reserve(app, key, guard)?;
    if expected.pid != current.pid
        || expected.window.0 != current.window.0
        || expected.field.0 != current.field.0
        || expected.fingerprint != current.fingerprint
        || expected.caret != current.caret
        || expected.field.caret()? != expected.caret
    {
        return Err("Changed destination".into());
    }
    let payload = CFString::new(text);
    guard.check()?;
    expected.field.set("AXSelectedText", &payload)
}
