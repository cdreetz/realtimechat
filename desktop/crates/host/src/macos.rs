//! WindowServer for discovery and direct Accessibility messages for changes.
//! These APIs work from the action thread without running a Cocoa event loop.
use super::{describe, span, Action, App, APPS};
use core_foundation::{
    base::{CFRange, CFType, CFTypeID, CFTypeRef, TCFType},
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
    process::{Command, Stdio},
    ptr, thread,
    time::{Duration, Instant},
};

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

fn identify(pid: i32) -> Option<App> {
    let mut buffer = [0_u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    // SAFETY: the writable buffer has the advertised capacity.
    let size = unsafe { libc::proc_pidpath(pid, buffer.as_mut_ptr().cast(), buffer.len() as u32) };
    if size <= 0 {
        return None;
    }
    let path = std::str::from_utf8(buffer.get(..size as usize)?)
        .ok()?
        .trim_end_matches('\0');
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
    foreground: Option<App>,
    supported: Vec<(App, i32)>,
}

fn windows() -> Result<WindowList> {
    let list = copy_window_info(
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
        0,
    )
    .ok_or("No WindowServer session. Run from a logged-in Mac desktop")?;
    let mut normal = false;
    let mut supported = Vec::new();
    let mut foreground = None;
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
            continue;
        };
        let app = identify(pid);
        if !normal {
            foreground = app;
            normal = true;
        }
        if let Some(app) = app {
            supported.push((app, pid));
        }
    }
    Ok(WindowList {
        foreground,
        supported,
    })
}

// Launch Services opens only a fixed .app path, with no user arguments.
fn open(app: App) -> Result<String> {
    let mut child = Command::new("/usr/bin/open")
        .arg(bundle(app))
        .env_remove("OPENAI_API_KEY")
        .env_remove("RT_CHAT_API_KEY")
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
            // Launch Services can return before the first client window is
            // mapped. Observe it before releasing an immediately queued snap.
            let cutoff = Instant::now() + Duration::from_millis(350);
            let mut delay = Duration::from_millis(5);
            while Instant::now() < cutoff {
                if windows()?.foreground == Some(app) {
                    return Ok(format!("Opened {app:?}"));
                }
                thread::sleep(delay);
                delay = (delay * 2).min(Duration::from_millis(25));
            }
            return Err(format!(
                "{app:?} launch requested, no active window verified yet"
            ));
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            return Err("Launch Services timed out. Check the desktop before retrying".into());
        }
        thread::sleep(Duration::from_millis(3));
    }
}

pub fn available() -> Result<()> {
    windows().map(|_| ())
}

pub(super) fn execute(action: &Action) -> Result<String> {
    let list = windows()?;
    let app = match *action {
        Action::DescribeDesktop => {
            return Ok(describe(
                list.supported.iter().map(|&(app, _)| app),
                list.foreground,
            ));
        }
        Action::OpenApp { app }
        | Action::FocusApp { app }
        | Action::SnapWindow { app, .. }
        | Action::TypeText { app, .. } => app,
    };
    let mut matching = list.supported.iter().filter(|&&(a, _)| a == app);
    let Some(&(_, pid)) = matching.next() else {
        if matches!(action, Action::OpenApp { .. }) {
            return open(app);
        }
        return Err(format!("No visible {app:?} window on this Space"));
    };

    match action {
        Action::FocusApp { .. } | Action::OpenApp { .. } => {
            if list.foreground == Some(app) {
                return Ok(format!("{app:?} is already in front"));
            }
            // Focus without another process when Accessibility is available.
            if !trusted() {
                return open(app);
            }
            Element::app(pid)?.set("AXFrontmost", &CFBoolean::true_value())?;
            Ok(format!("Requested focus for {app:?}"))
        }
        Action::SnapWindow { layout, .. } => {
            let target = Element::app(pid)?;
            let window = target
                .child("AXFocusedWindow")
                .or_else(|_| target.child("AXMainWindow"))?;
            window.require_standard()?;
            let display = CGDisplay::main().bounds();
            let (offset, width) = span(display.size.width as u32, *layout);
            let position = CGPoint::new(display.origin.x + f64::from(offset), display.origin.y);
            let size = CGSize::new(f64::from(width), display.size.height);
            // Size before moving so the old width cannot clamp right-edge placement.
            // SAFETY: these AXValue tags match CGPoint and CGSize in AXValue.h.
            let size = owned(unsafe { AXValueCreate(2, ptr::from_ref(&size).cast()) })?;
            let point = owned(unsafe { AXValueCreate(1, ptr::from_ref(&position).cast()) })?;
            window.set("AXSize", &size)?;
            window.set("AXPosition", &point)?;
            Ok(format!("Requested {layout:?} placement for {app:?}"))
        }
        Action::TypeText { text, .. } => {
            if matching.next().is_some() {
                return Err(
                    "Leave only one visible window of the target app before dictating".into(),
                );
            }
            let target = Element::app(pid)?;
            let window = target.child("AXFocusedWindow")?;
            window.require_standard()?;
            let field = target.child("AXFocusedUIElement")?;
            if field.attribute("AXRole")? != CFString::new("AXTextArea").into_CFType()
                || field.child("AXWindow")?.0 != window.0
                || field.attribute("AXEnabled")? != CFBoolean::true_value().into_CFType()
                || field.has_selection()?
                || identify(pid) != Some(app)
            {
                return Err("Place the caret in the target document with no selection".into());
            }
            // AXSelectedText operates on this specific object, even if focus
            // moves to another application. Never generate a keyboard event.
            field.set("AXSelectedText", &CFString::new(text))?;
            Ok(format!(
                "Inserted {} characters in {app:?}",
                text.chars().count()
            ))
        }
        Action::DescribeDesktop => unreachable!(),
    }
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

struct Element(CFType);
impl Element {
    fn app(pid: i32) -> Result<Self> {
        if !trusted() {
            return Err("Enable Accessibility for this process in System Settings → Privacy & Security → Accessibility".into());
        }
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
        let mut value = ptr::null();
        let key = CFString::new(name);
        // SAFETY: self is checked by new(), key and output slot outlive the call.
        check(
            unsafe {
                AXUIElementCopyAttributeValue(
                    self.0.as_CFTypeRef(),
                    key.as_concrete_TypeRef(),
                    &mut value,
                )
            },
            name,
        )?;
        owned(value)
    }

    fn child(&self, name: &str) -> Result<Self> {
        Self::new(self.attribute(name)?)
    }

    fn require_standard(&self) -> Result<()> {
        if self.attribute("AXSubrole")? != CFString::new("AXStandardWindow").into_CFType()
            || self.attribute("AXMinimized")? != CFBoolean::false_value().into_CFType()
        {
            return Err("The target is not a visible standard window".into());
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

    fn has_selection(&self) -> Result<bool> {
        let value = self.attribute("AXSelectedTextRange")?;
        let mut range = CFRange::init(0, 0);
        // SAFETY: check runtime type before decoding kAXValueTypeCFRange (4).
        let decoded = unsafe {
            value.type_of() == AXValueGetTypeID()
                && AXValueGetValue(value.as_CFTypeRef(), 4, ptr::from_mut(&mut range).cast()) != 0
        };
        if !decoded || range.location < 0 {
            return Err("Cannot verify the text insertion point".into());
        }
        Ok(range.length != 0)
    }
}

#[link(name = "ApplicationServices", kind = "framework")]
extern "C" {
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
