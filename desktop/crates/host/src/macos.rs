//! WindowServer for discovery and direct Accessibility messages for changes.
//! These APIs work from the action thread without running a Cocoa event loop.
use super::{
    ax_policy::{self, bundle, Frame, Read, VerifiedWrite},
    controls::{Control, Scan},
    Action, App, Guard, Layout, VisibleWindow,
};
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
    geometry::{CGPoint, CGRect, CGSize},
    window::{
        copy_window_info, kCGWindowAlpha, kCGWindowBounds, kCGWindowIsOnscreen, kCGWindowLayer,
        kCGWindowListExcludeDesktopElements, kCGWindowListOptionOnScreenOnly, kCGWindowNumber,
        kCGWindowOwnerPID,
    },
};
use std::{
    ffi::c_void,
    hash::{BuildHasher, RandomState},
    process::{Command, Stdio},
    ptr, thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[path = "macos/desktop_file.rs"]
pub(crate) mod desktop_file;

#[cfg(test)]
#[path = "macos_ax_fixture.rs"]
mod ax_fixture;

#[path = "macos/chrome.rs"]
mod chrome;
pub(super) use chrome::{tracked as tracked_chrome, ChromePin};

#[path = "macos/tracked.rs"]
mod tracked;
pub(super) use tracked::{execute_tracked, WindowPin};

#[path = "macos/visual.rs"]
pub(crate) mod visual;

type Result<T> = std::result::Result<T, String>;

pub(super) fn chrome(mode: rt_protocol::ChromeMode, guard: &Guard) -> Result<String> {
    chrome::run(mode, guard)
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
    ax_policy::identify(path)
}

/// Read current keyboard focus directly on this action thread. Cached
/// NSRunningApplication properties can require a main run-loop iteration.
fn foreground_pid() -> Option<i32> {
    let ax = trusted()
        .then(|| {
            // SAFETY: AXUIElementCreateSystemWide hands us an owned element.
            let system = owned(unsafe { AXUIElementCreateSystemWide() }).ok()?;
            Element::new(system)
                .and_then(|system| system.child("AXFocusedApplication"))
                .and_then(|app| app.pid())
                .ok()
        })
        .flatten();
    ax_policy::focus_pid(ax, process_manager_pid)
}

fn process_manager_pid() -> Option<i32> {
    // Open and describe are available before granting Accessibility. Query
    // Process Manager without prompting. Never infer focus from z-order.
    let mut psn = [0_u32; 2];
    let mut pid = 0;
    // SAFETY: ProcessSerialNumber is two UInt32 fields, and pid_t is i32.
    let ok = unsafe { GetFrontProcess(&mut psn) == 0 && GetProcessPID(&psn, &mut pid) == 0 };
    ok.then_some(pid)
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
    let mut foreground = ax_policy::Foreground::new(foreground_pid());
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
fn wait_for_front(app: App, pid: Option<i32>, guard: &Guard) -> Result<i32> {
    let cutoff = (Instant::now() + Duration::from_millis(2500)).min(guard.deadline);
    let mut delay = Duration::from_millis(5);
    loop {
        guard.check()?;
        let list = windows()?;
        guard.check()?;
        if let Some(verified) = list.foreground.matched_pid(app, pid) {
            return Ok(verified);
        }
        if Instant::now() >= cutoff {
            return Err(list.foreground.focus_error(app, pid, &list.supported));
        }
        thread::sleep(delay.min(cutoff.saturating_duration_since(Instant::now())));
        delay = (delay * 2).min(Duration::from_millis(25));
    }
}

// PID birth is used only to describe the result, never to select a target.
// Query just the verified foreground PID without requiring Accessibility.
fn process_started(pid: i32) -> Option<SystemTime> {
    let mut info = std::mem::MaybeUninit::<libc::proc_bsdinfo>::uninit();
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as i32;
    let buffer = info.as_mut_ptr().cast();
    // SAFETY: PROC_PIDTBSDINFO fills a proc_bsdinfo. Read only on a full reply.
    let info = unsafe {
        if libc::proc_pidinfo(pid, libc::PROC_PIDTBSDINFO, 0, buffer, size) != size {
            return None;
        }
        info.assume_init()
    };
    if info.pbi_pid != pid as u32 || info.pbi_start_tvusec >= 1_000_000 {
        return None;
    }
    UNIX_EPOCH
        .checked_add(Duration::from_secs(info.pbi_start_tvsec))?
        .checked_add(Duration::from_micros(info.pbi_start_tvusec))
}

// Launch Services opens only a fixed .app path, with no user arguments.
fn open(app: App, pid: Option<i32>, guard: &Guard) -> Result<(String, i32)> {
    guard.check()?;
    // Losing AX permission mid-test must never launch a real application.
    #[cfg(test)]
    if ax_fixture::TARGET.lock().unwrap().is_some() {
        return Err("Launch Services disabled for AX fixtures".into());
    }
    let submitted = SystemTime::now();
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
            let verified = wait_for_front(app, pid, guard)?;
            let observed = SystemTime::now();
            let message = ax_policy::activation_receipt(app, pid, submitted, observed, || {
                process_started(verified)
            });
            return Ok((message, verified));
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

/// A login can still own a WindowServer connection while the system lock
/// screen has focus. Do not start desktop work for an inactive session.
pub fn interactive_session() -> Result<()> {
    extern "C" {
        fn CGSessionCopyCurrentDictionary() -> core_foundation::dictionary::CFDictionaryRef;
    }
    const LOCKED: &str = "Mac is locked or inactive. Unlock it and start a new session.";
    // SAFETY: Copy returns a retained dictionary, including a nullable
    // result for a process outside a login session. Check CF types first.
    let info: CFDictionary<CFString, CFType> = unsafe {
        let raw = CGSessionCopyCurrentDictionary();
        if raw.is_null() {
            return Err(LOCKED.into());
        }
        CFDictionary::wrap_under_create_rule(raw)
    };
    let flag = |name: &str| {
        info.find(CFString::new(name))
            .map(|value| value.downcast::<CFBoolean>().map(bool::from))
    };
    if flag("kCGSSessionOnConsoleKey") != Some(Some(true))
        || !matches!(flag("CGSSessionScreenIsLocked"), None | Some(Some(false)))
    {
        return Err(LOCKED.into());
    }
    Ok(())
}

pub fn available() -> Result<()> {
    windows().map(|_| ())
}

// Keep the exact PID from the successful focus observation. Never look
// up a new process by app name to bind the dependent placement.
fn activate(app: App, may_open: bool, guard: &Guard) -> Result<(String, i32)> {
    let list = windows()?;
    let Some(&(_, pid)) = list.supported.iter().find(|&&(a, _)| a == app) else {
        if may_open {
            return open(app, None, guard);
        }
        return Err(format!("No visible {app:?} window on this Space"));
    };
    if list.foreground.matches(app, Some(pid)) {
        guard.check()?;
        return Ok((format!("{app:?} is already in front"), pid));
    }
    #[cfg(test)]
    if ax_fixture::owned_windows_active() {
        return Err("Owned window fixture lost focus".into());
    }
    if !trusted() {
        return open(app, Some(pid), guard);
    }
    let target = Element::app(pid)?;
    guard.check()?;
    let verified = VerifiedWrite::Frontmost.apply(
        |key| target.set_status(key, &CFBoolean::true_value()),
        || wait_for_front(app, Some(pid), guard),
    )?;
    Ok((format!("Focused {app:?}"), verified))
}

pub(super) fn execute(action: &Action, guard: &Guard) -> Result<String> {
    let (app, layout) = match *action {
        Action::Chrome { mode } => return chrome(mode, guard),
        Action::Look { .. }
        | Action::Point { .. }
        | Action::DesktopFile { .. }
        | Action::ListWindows
        | Action::FocusWindow { .. }
        | Action::MinimizeWindow { .. }
        | Action::PlaceWindow { .. }
        | Action::InspectWindow { .. }
        | Action::PressControl { .. }
        | Action::InspectUi { .. }
        | Action::PressNamedControl { .. }
        | Action::ActivateControl { .. }
        | Action::TypeText { .. } => unreachable!(),
        Action::DescribeDesktop => {
            let list = windows()?;
            let apps = list.supported.iter().map(|&(app, _)| app);
            return Ok(list.foreground.summary(apps, launcher_pid()));
        }
        Action::OpenApp { app } | Action::FocusApp { app } => {
            return activate(app, matches!(action, Action::OpenApp { .. }), guard)
                .map(|(message, _)| message);
        }
        Action::SnapWindow { app, layout } => (app, layout),
    };
    let list = windows()?;
    let mut matching = list.supported.iter().filter(|&&(a, _)| a == app);
    let Some(&(_, pid)) = matching.next() else {
        return Err(format!("No visible {app:?} window on this Space"));
    };

    let owner = Element::app(pid)?;
    if app == App::Calculator {
        if matching.any(|&(_, other)| other != pid) {
            return Err(WINDOW_CHANGED.into());
        }
        let (target, window) = calculator_window(&owner, pid, None, guard)?;
        return place_checked(&window, layout, guard, true, "Calculator", &|after_write| {
            if identify(pid) != Some(App::Calculator) {
                return Err(WINDOW_CHANGED.into());
            }
            verify_visible(&window, &target, guard, after_write)
        });
    }
    let window = owner.standard_window(pid)?;
    place(&window, app, pid, layout, guard)
}

type Id = *const c_void;
#[link(name = "AppKit", kind = "framework")]
extern "C" {
    #[link_name = "OBJC_CLASS_$_NSScreen"]
    static SCREEN: u8;
    #[link_name = "OBJC_CLASS_$_NSRunningApplication"]
    static RUNNING_APP: u8;
}
#[link(name = "objc")]
extern "C" {
    fn objc_autoreleasePoolPush() -> Id;
    fn objc_autoreleasePoolPop(pool: Id);
    fn sel_registerName(name: *const libc::c_char) -> Id;
    fn objc_msgSend(receiver: Id, selector: Id) -> Id;
    #[cfg(target_arch = "x86_64")]
    fn objc_msgSend_stret(receiver: Id, selector: Id) -> CGRect;
}

/// Never request window titles. Query only the localized application
/// name and exclude agents, status items and background-only processes.
fn application_name(pid: i32) -> Read<String> {
    // SAFETY: +runningApplicationWithProcessIdentifier: takes pid_t,
    // -activationPolicy returns NSInteger, -localizedName returns an
    // NSString (toll-free bridged to CFString). Copy before pool teardown.
    unsafe {
        let running: unsafe extern "C" fn(Id, Id, i32) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        let policy: unsafe extern "C" fn(Id, Id) -> isize =
            std::mem::transmute(objc_msgSend as *const ());
        let pool = objc_autoreleasePoolPush();
        let app = running(
            ptr::addr_of!(RUNNING_APP).cast(),
            sel_registerName(c"runningApplicationWithProcessIdentifier:".as_ptr()),
            pid,
        );
        let mut name = Read::Absent;
        if app.is_null() {
            name = Read::Pending;
        } else if policy(app, sel_registerName(c"activationPolicy".as_ptr())) == 0 {
            let raw = objc_msgSend(app, sel_registerName(c"localizedName".as_ptr()));
            if raw.is_null() {
                name = Read::Pending;
            } else {
                let value = CFString::wrap_under_get_rule(raw.cast());
                if value.char_len() <= 96 {
                    name = Read::Value(value.to_string());
                }
            }
        }
        objc_autoreleasePoolPop(pool);
        name
    }
}

const WINDOW_CHANGED: &str = "Cannot verify a unique visible window. List windows again.";
const TOO_MANY_WINDOWS: &str = "Too many windows to verify. Close some windows and retry.";

struct Snapshot {
    window: VisibleWindow,
    frame: Frame,
}

fn visible_row(
    item: &CFDictionary<CFString, CFType>,
    screens: Option<&[CGRect]>,
) -> Option<(u32, i32, Frame)> {
    let number = |key: CFStringRef| item.find(key)?.downcast::<CFNumber>()?.to_i32();
    // SAFETY: these are immutable CoreGraphics dictionary keys. All values
    // are type checked. Neither a title nor any AX content is queried.
    let (id, pid, rect) = unsafe {
        if number(kCGWindowLayer)? != 0
            || !bool::from(item.find(kCGWindowIsOnscreen)?.downcast::<CFBoolean>()?)
        {
            return None;
        }
        let alpha = item
            .find(kCGWindowAlpha)?
            .downcast::<CFNumber>()?
            .to_f64()?;
        if !(alpha > 0.0 && alpha <= 1.0) {
            return None;
        }
        let bounds = item.find(kCGWindowBounds)?.downcast::<CFDictionary>()?;
        (
            u32::try_from(number(kCGWindowNumber)?).ok()?,
            number(kCGWindowOwnerPID)?,
            CGRect::from_dict_representation(&bounds)?,
        )
    };
    let frame = Frame {
        x: rect.origin.x,
        y: rect.origin.y,
        width: rect.size.width,
        height: rect.size.height,
    };
    (id != 0
        && frame.valid()
        && screens.is_none_or(|all| all.iter().any(|screen| screen.is_intersects(&rect))))
    .then_some((id, pid, frame))
}

fn display_bounds() -> Result<Vec<CGRect>> {
    Ok(CGDisplay::active_displays()
        .map_err(|_| WINDOW_CHANGED)?
        .into_iter()
        .map(|id| CGDisplay::new(id).bounds())
        .collect())
}

/// Collect all eligible windows in front-to-back order. A clipped list
/// must never make an ambiguous name or frame look unique.
fn snapshot(guard: &Guard, only: Option<u32>) -> Result<Vec<Snapshot>> {
    window_rows(guard, only, Some(&display_bounds()?))
}

// During a Space transition the WindowServer may mark a window on-screen
// while its animated frame is still completely outside all display bounds.
// The unfiltered rows can pin an identity, never authorize a write.
fn native_rows(
    guard: &Guard,
    only: Option<u32>,
    screens: Option<&[CGRect]>,
) -> Result<Vec<(u32, i32, Frame)>> {
    guard.check()?;
    let list = copy_window_info(
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
        0,
    )
    .ok_or(WINDOW_CHANGED)?;
    if list.len() > 1024 {
        return Err(TOO_MANY_WINDOWS.into());
    }
    let mut entries = Vec::new();
    for entry in list.iter() {
        guard.check()?;
        // SAFETY: CGWindowListCopyWindowInfo returns dictionaries containing
        // CFString keys and CFType values. The list outlives this lookup.
        let item = unsafe { CFDictionary::wrap_under_get_rule((*entry).cast()) };
        let Some((id, pid, frame)) = visible_row(&item, screens) else {
            continue;
        };
        if pid <= 1 || only.is_some_and(|expected| pid as u32 != expected) {
            continue;
        }
        // Opted-in AX tests may target only their own unreaped child.
        #[cfg(test)]
        if ax_fixture::TARGET
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|(child, _)| *child != pid)
        {
            continue;
        }
        entries.push((id, pid, frame));
    }
    guard.check()?;
    Ok(entries)
}

fn window_rows(
    guard: &Guard,
    only: Option<u32>,
    screens: Option<&[CGRect]>,
) -> Result<Vec<Snapshot>> {
    let helper = std::process::id();
    let launcher = launcher_pid();
    let mut owners = std::collections::HashMap::new();
    let mut entries = Vec::new();
    for (id, pid, frame) in native_rows(guard, only, screens)? {
        guard.check()?;
        let Read::Value(owner) = owners.entry(pid).or_insert_with(|| application_name(pid)) else {
            continue;
        };
        if !ax_policy::eligible_owner(pid, helper, launcher, owner) {
            continue;
        }
        if entries.len() >= 128 {
            return Err(TOO_MANY_WINDOWS.into());
        }
        entries.push(Snapshot {
            window: VisibleWindow {
                id,
                pid: pid as u32,
                owner: owner.clone(),
                focused: false,
            },
            frame,
        });
    }
    guard.check()?;
    Ok(entries)
}

fn matching_number(entries: &[Snapshot], pid: u32, frame: Frame) -> Option<u32> {
    ax_policy::unique_frame(
        frame,
        entries
            .iter()
            .filter(|e| e.window.pid == pid)
            .map(|e| (e.window.id, e.frame)),
    )
}

pub(super) fn visible(guard: &Guard) -> Result<Vec<VisibleWindow>> {
    let mut entries = snapshot(guard, None)?;
    if let Some(pid) = foreground_pid().filter(|&pid| pid > 1) {
        if entries.iter().any(|e| e.window.pid == pid as u32) {
            guard.check()?;
            // AX focus can differ from both the z-order and AXMainWindow.
            // Inaccessible or ambiguous focus stays unmarked.
            let focused = Element::app(pid)
                .and_then(|app| app.child("AXFocusedWindow"))
                .and_then(|window| {
                    window.require_standard(pid)?;
                    window.frame()
                });
            if let Ok(frame) = focused {
                let id = matching_number(&entries, pid as u32, frame);
                for entry in &mut entries {
                    entry.window.focused =
                        entry.window.pid == pid as u32 && Some(entry.window.id) == id;
                }
            }
        }
    }
    guard.check()?;
    Ok(entries.into_iter().map(|e| e.window).collect())
}

fn selected_frame(entries: &[Snapshot], target: &VisibleWindow) -> Result<Frame> {
    let current = entries
        .iter()
        .find(|entry| {
            entry.window.id == target.id
                && entry.window.pid == target.pid
                && entry.window.owner == target.owner
        })
        .ok_or(WINDOW_CHANGED)?;
    if matching_number(entries, target.pid, current.frame) != Some(target.id) {
        return Err(WINDOW_CHANGED.into());
    }
    Ok(current.frame)
}

/// Only the selected process is queried via AX. Never use its focused
/// window as a fallback when multiple standard windows are open.
fn resolve_visible(owner: &Element, target: &VisibleWindow, guard: &Guard) -> Result<Element> {
    let entries = snapshot(guard, Some(target.pid))?;
    resolve_in_snapshot(owner, target, guard, &entries)
}

fn resolve_in_snapshot(
    owner: &Element,
    target: &VisibleWindow,
    guard: &Guard,
    entries: &[Snapshot],
) -> Result<Element> {
    let frame = selected_frame(entries, target)?;
    let mut incomplete = false;
    let windows = owner
        .children("AXWindows", Some(&mut incomplete))?
        .ok_or(WINDOW_CHANGED)?;
    if incomplete {
        return Err(WINDOW_CHANGED.into());
    }
    let mut candidates = Vec::new();
    for window in windows {
        guard.check()?;
        let bounds = window.frame()?;
        candidates.push((window, bounds));
    }
    let window = ax_policy::unique_frame(frame, candidates).ok_or(WINDOW_CHANGED)?;
    window.require_standard(target.pid as i32)?;
    guard.check()?;
    Ok(window)
}

/// Re-read the retained AX object and match it back to the original
/// WindowServer number. A changed title or another same-owner window
/// cannot redirect this operation. Never return owner data in errors.
fn verify_visible(
    window: &Element,
    target: &VisibleWindow,
    guard: &Guard,
    after_write: Option<Frame>,
) -> Result<()> {
    verify_mapping(window, target, guard, after_write, &|_| Ok(()))
}

fn verify_mapping(
    window: &Element,
    target: &VisibleWindow,
    guard: &Guard,
    after_write: Option<Frame>,
    verify_selection: &dyn Fn(&[Snapshot]) -> Result<()>,
) -> Result<()> {
    let cutoff = (Instant::now() + Duration::from_millis(100)).min(guard.deadline);
    loop {
        guard.check()?;
        window.require_standard(target.pid as i32)?;
        let frame = window.frame()?;
        let entries = snapshot(guard, Some(target.pid))?;
        let current = selected_frame(&entries, target)?;
        if after_write.is_some_and(|expected| !expected.agrees(frame)) {
            return Err(WINDOW_CHANGED.into());
        }
        if current.agrees(frame) {
            if matching_number(&entries, target.pid, frame) != Some(target.id) {
                return Err(WINDOW_CHANGED.into());
            }
            verify_selection(&entries)?;
            return guard.check();
        }
        // The compositor may publish our resize or move a frame after AX.
        // Only wait for that exact geometry, never retry a write, a missing
        // or changed ID, an ambiguous match or an initial identity failure.
        if after_write.is_none()
            || entries.iter().any(|e| e.frame.agrees(frame))
            || Instant::now() >= cutoff
        {
            return Err(WINDOW_CHANGED.into());
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn visible_owner(target: &VisibleWindow, guard: &Guard) -> Result<(i32, Element)> {
    guard.check()?;
    let pid = i32::try_from(target.pid).map_err(|_| WINDOW_CHANGED)?;
    if target.id == 0
        || !ax_policy::eligible_owner(pid, std::process::id(), launcher_pid(), &target.owner)
    {
        return Err(WINDOW_CHANGED.into());
    }
    Ok((pid, Element::app(pid)?))
}

/// Minimize the retained window without focusing its app, driving a menu
/// or falling back to a new frontmost window during the Dock animation.
pub(super) fn minimize_visible(target: &VisibleWindow, guard: &Guard) -> Result<()> {
    let (pid, owner) = visible_owner(target, guard)?;
    let window = resolve_visible(&owner, target, guard)?;
    if !window.attribute_settable("AXMinimized")? {
        return Err("This window cannot be minimized.".into());
    }
    verify_visible(&window, target, guard, None)?;
    VerifiedWrite::Minimized.apply(
        |key| window.set_status(key, &CFBoolean::true_value()),
        || {
            let cutoff = (Instant::now() + Duration::from_millis(1500)).min(guard.deadline);
            loop {
                guard.check()?;
                if window.pid()? != pid {
                    return Err(WINDOW_CHANGED.into());
                }
                // AppKit may not answer a 100 ms read during its Dock
                // animation. Only poll the retained element after delivery.
                // Never retry the write or select another window.
                let minimized = || -> Result<bool> {
                    guard.check()?;
                    match window.read_attribute("AXMinimized")? {
                        Read::Pending => Ok(false),
                        Read::Value(value) => Ok(value == CFBoolean::true_value().into_CFType()),
                        Read::Absent => {
                            Err("Could not read back the window’s minimized state.".into())
                        }
                    }
                };
                if minimized()?
                    && !native_rows(guard, Some(target.pid), None)?
                        .iter()
                        .any(|(id, _, _)| *id == target.id)
                    && minimized()?
                {
                    return guard.check();
                }
                if Instant::now() >= cutoff {
                    return Err("Could not verify the minimized window. Check the Dock.".into());
                }
                thread::sleep(Duration::from_millis(15));
            }
        },
    )
}

pub(super) fn operate_visible(
    target: &VisibleWindow,
    layout: Option<Layout>,
    guard: &Guard,
) -> Result<()> {
    let (pid, owner) = visible_owner(target, guard)?;
    let window = resolve_visible(&owner, target, guard)?;
    let verify = |after_write| verify_visible(&window, target, guard, after_write);
    if let Some(layout) = layout {
        let fixed = identify(pid) == Some(App::Calculator);
        place_checked(&window, layout, guard, fixed, "Window", &verify)?;
        return Ok(());
    }

    let action = CFString::new("AXRaise");
    verify(None)?;
    // SAFETY: fixed action on the unique, retained standard window.
    check(
        unsafe { AXUIElementPerformAction(window.0.as_CFTypeRef(), action.as_concrete_TypeRef()) },
        "Raise window",
    )?;
    let confirm = || {
        let cutoff = (Instant::now() + Duration::from_millis(1500)).min(guard.deadline);
        loop {
            guard.check()?;
            if foreground_pid() == Some(pid)
                && matches!(owner.read_attribute("AXFocusedWindow")?, Read::Value(focused) if focused == window.0)
            {
                return verify(None);
            }
            if Instant::now() >= cutoff {
                return Err("Could not verify focus on the selected window.".into());
            }
            thread::sleep(Duration::from_millis(15));
        }
    };
    if foreground_pid() == Some(pid) {
        return confirm();
    }
    verify(None)?;
    VerifiedWrite::Frontmost.apply(
        |key| owner.set_status(key, &CFBoolean::true_value()),
        confirm,
    )
}

/// Read NSScreen's usable bounds in points. The primary screen is the
/// first screen, independent of which display currently holds the panel.
/// No Objective-C object survives this worker's autorelease pool.
fn work_area() -> Result<Frame> {
    let invalid = "Cannot verify the usable desktop area";
    // SAFETY: +screens and -firstObject return objects. On Intel a CGRect
    // uses stret; on arm64 the same message entry point uses the declared
    // return ABI. Both -frame and -visibleFrame have this exact signature.
    let area = unsafe {
        #[cfg(target_arch = "x86_64")]
        let rect = objc_msgSend_stret;
        #[cfg(target_arch = "aarch64")]
        let rect: unsafe extern "C" fn(Id, Id) -> CGRect =
            std::mem::transmute(objc_msgSend as *const ());
        let pool = objc_autoreleasePoolPush();
        let screens = objc_msgSend(
            ptr::addr_of!(SCREEN).cast(),
            sel_registerName(c"screens".as_ptr()),
        );
        let screen = objc_msgSend(screens, sel_registerName(c"firstObject".as_ptr()));
        let area = if screen.is_null() {
            None
        } else {
            let full = rect(screen, sel_registerName(c"frame".as_ptr()));
            let visible = rect(screen, sel_registerName(c"visibleFrame".as_ptr()));
            Frame {
                x: visible.origin.x,
                y: visible.origin.y,
                width: visible.size.width,
                height: visible.size.height,
            }
            .to_quartz_coordinates(full.size.height)
            .filter(|area| area.x + area.width <= full.size.width)
        };
        objc_autoreleasePoolPop(pool);
        area
    };
    area.ok_or_else(|| invalid.into())
}

/// A cold Calculator launch may have an on-Space window before AX exports
/// it. Pin its WindowServer number first. Never switch to a new PID,
/// another window or a different AX object while waiting for readiness.
fn calculator_window(
    owner: &Element,
    pid: i32,
    mut pinned: Option<u32>,
    guard: &Guard,
) -> Result<(VisibleWindow, Element)> {
    let cutoff = (Instant::now() + Duration::from_millis(850)).min(guard.deadline);
    const NOT_READY: &str = "Calculator is visible but its window is not ready. Try again.";
    // The launch receipt proves executable and focus, not that AppKit
    // already publishes the name. Pin a single native ID before asking.
    let mut warming = false;
    let (id, mut observed, name) = loop {
        if warming && Instant::now() >= cutoff {
            return Err(NOT_READY.into());
        }
        let rows = native_rows(guard, Some(pid as u32), None)?;
        match ax_policy::placement_registration(&mut pinned, pid, &rows, || application_name(pid)) {
            Read::Value(_) if warming && foreground_pid() != Some(pid) => {
                return Err(WINDOW_CHANGED.into());
            }
            Read::Value(row) => break row,
            Read::Absent => return Err(WINDOW_CHANGED.into()),
            Read::Pending => {
                warming = true;
                guard.check()?;
                if identify(pid) != Some(App::Calculator)
                    || owner.pid()? != pid
                    || foreground_pid() != Some(pid)
                {
                    return Err(WINDOW_CHANGED.into());
                }
                thread::sleep(
                    Duration::from_millis(15).min(cutoff.saturating_duration_since(Instant::now())),
                );
            }
        }
    };
    if !ax_policy::eligible_owner(pid, std::process::id(), launcher_pid(), &name) {
        return Err(WINDOW_CHANGED.into());
    }
    let target = VisibleWindow {
        id,
        pid: pid as u32,
        owner: name,
        focused: false,
    };
    let mut retained = None;
    loop {
        guard.check()?;
        if identify(pid) != Some(App::Calculator) || owner.pid()? != pid {
            return Err(WINDOW_CHANGED.into());
        }
        if retained.is_none() {
            retained =
                ax_policy::placement_candidate(owner.read_attribute("AXFocusedWindow")?, || {
                    owner.read_attribute("AXMainWindow")
                })?
                .map(Element::new)
                .transpose()?;
        }
        if let Some(window) = &retained {
            window.require_standard(pid)?;
            guard.check()?;
            if let Some(frame) = window.read_frame()? {
                // AX already reports the final position while the compositor
                // slides this window into view. Wait for agreement on the
                // pinned pair. place_checked still performs a fresh, strictly
                // on-display verification before the sole position write.
                if !ax_policy::placement_ready(frame, observed).ok_or(WINDOW_CHANGED)? {
                    if foreground_pid() != Some(pid) {
                        return Err(WINDOW_CHANGED.into());
                    }
                } else {
                    return Ok((target, window.clone()));
                }
            }
        }
        if Instant::now() >= cutoff {
            return Err(NOT_READY.into());
        }
        thread::sleep(Duration::from_millis(15));
        let current = window_rows(guard, Some(pid as u32), None)?;
        if current.len() != 1 {
            return Err(WINDOW_CHANGED.into());
        }
        observed = selected_frame(&current, &target)?;
    }
}

fn place(window: &Element, app: App, pid: i32, layout: Layout, guard: &Guard) -> Result<String> {
    let result = place_checked(
        window,
        layout,
        guard,
        app == App::Calculator,
        &format!("{app:?}"),
        &|_| Ok(()),
    )?;
    if identify(pid) != Some(app) || window.pid()? != pid {
        return Err("Window owner changed during placement".into());
    }
    guard.check()?;
    Ok(result)
}

fn place_checked(
    window: &Element,
    layout: Layout,
    guard: &Guard,
    preserve_size: bool,
    name: &str,
    verify: &dyn Fn(Option<Frame>) -> Result<()>,
) -> Result<String> {
    guard.check()?;
    let placement = match layout {
        Layout::Left => "on the left",
        Layout::Right => "on the right",
        Layout::TopLeft => "in the top left",
        Layout::TopRight => "in the top right",
        Layout::BottomLeft => "in the bottom left",
        Layout::BottomRight => "in the bottom right",
        Layout::Maximize => "across the work area",
    };
    let area = work_area()?;
    let tile = area.tile(layout);
    let fixed = preserve_size || !window.size_settable()?;
    if fixed && layout == Layout::Maximize {
        return Err(format!(
            "{name} has a fixed-size window and cannot be maximized"
        ));
    }
    if !fixed {
        let size = CGSize::new(tile.width, tile.height);
        // SAFETY: kAXValueTypeCGSize is 2 in AXValue.h.
        let size = owned(unsafe { AXValueCreate(2, ptr::from_ref(&size).cast()) })?;
        verify(None)?;
        guard.check()?;
        window.set("AXSize", &size)?;
    }
    // Some apps enforce a minimum size or a grid of character cells.
    // Read their actual dimensions before anchoring the outer edge.
    guard.check()?;
    let actual = window.frame()?;
    let goal = area
        .anchor(actual, layout)
        .ok_or("Window is too large for the usable desktop area")?;
    let position = CGPoint::new(goal.x, goal.y);
    // SAFETY: kAXValueTypeCGPoint is 1 in AXValue.h.
    let point = owned(unsafe { AXValueCreate(1, ptr::from_ref(&position).cast()) })?;
    verify((!fixed).then_some(actual))?;
    guard.check()?;
    VerifiedWrite::Position.apply(
        |key| window.set_status(key, &point),
        || {
            let cutoff = (Instant::now() + Duration::from_millis(500)).min(guard.deadline);
            loop {
                guard.check()?;
                if window
                    .read_frame()?
                    .is_some_and(|actual| actual.agrees(goal))
                {
                    verify(Some(goal))?;
                    guard.check()?;
                    break;
                }
                if Instant::now() >= cutoff {
                    return Err(format!("Could not verify {name} {placement}."));
                }
                thread::sleep(Duration::from_millis(15));
            }
            let suffix = if fixed {
                " without resizing"
            } else if !goal.agrees(tile) {
                " at the app's supported size"
            } else {
                ""
            };
            Ok(format!("Placed {name} {placement}{suffix}."))
        },
    )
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
        ax_policy::CANNOT_COMPLETE => Err(format!(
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
    fn frame(&self) -> Result<Frame> {
        self.read_frame()?
            .ok_or_else(|| "Cannot verify the window frame".into())
    }

    fn read_frame(&self) -> Result<Option<Frame>> {
        let Read::Value(point) = self.read_attribute("AXPosition")? else {
            return Ok(None);
        };
        let Read::Value(size) = self.read_attribute("AXSize")? else {
            return Ok(None);
        };
        let mut origin = CGPoint::new(0.0, 0.0);
        let mut extent = CGSize::new(0.0, 0.0);
        // SAFETY: verify both CF types. AXValueGetValue checks the requested
        // tag before writing to a matching CGPoint or CGSize output slot.
        let decoded = unsafe {
            point.type_of() == AXValueGetTypeID()
                && size.type_of() == AXValueGetTypeID()
                && AXValueGetValue(point.as_CFTypeRef(), 1, ptr::from_mut(&mut origin).cast()) != 0
                && AXValueGetValue(size.as_CFTypeRef(), 2, ptr::from_mut(&mut extent).cast()) != 0
        };
        let frame = Frame {
            x: origin.x,
            y: origin.y,
            width: extent.width,
            height: extent.height,
        };
        if !decoded || !frame.valid() {
            return Err("Cannot verify the window frame".into());
        }
        Ok(Some(frame))
    }

    fn size_settable(&self) -> Result<bool> {
        self.attribute_settable("AXSize")
    }

    fn attribute_settable(&self, name: &str) -> Result<bool> {
        let mut writable = 0;
        let key = CFString::new(name);
        // SAFETY: a checked AX element and live input/output slots.
        let status = unsafe {
            AXUIElementIsAttributeSettable(
                self.0.as_CFTypeRef(),
                key.as_concrete_TypeRef(),
                &mut writable,
            )
        };
        if status == -25205 {
            return Ok(false);
        }
        check(status, "Check window attribute support")?;
        Ok(writable != 0)
    }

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
        match self.read_attribute(name)? {
            Read::Value(value) => Ok(Some(value)),
            Read::Absent => Ok(None),
            Read::Pending => Err(format!(
                "{name} timed out. Check the window before retrying"
            )),
        }
    }

    fn read_attribute(&self, name: &str) -> Result<Read<CFType>> {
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
        // Only explicitly bounded readback paths can wait on Pending.
        if matches!(status, -25205 | -25212) {
            return Ok(Read::Absent);
        }
        if status == ax_policy::CANNOT_COMPLETE {
            return Ok(Read::Pending);
        }
        check(status, name)?;
        owned(value).map(Read::Value)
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
        window.require_standard(pid)?;
        Ok(window)
    }

    fn require_standard(&self, pid: i32) -> Result<()> {
        if self.pid()? != pid
            || self.attribute("AXRole")? != CFString::new("AXWindow").into_CFType()
            || self.attribute("AXSubrole")? != CFString::new("AXStandardWindow").into_CFType()
            || self.attribute("AXMinimized")? != CFBoolean::false_value().into_CFType()
        {
            return Err("The target is not a visible standard window".into());
        }
        Ok(())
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
        check(self.set_status(name, value), name)
    }

    fn set_status(&self, name: &str, value: &impl TCFType) -> i32 {
        let key = CFString::new(name);
        // SAFETY: all three references remain valid until the call returns.
        unsafe {
            AXUIElementSetAttributeValue(
                self.0.as_CFTypeRef(),
                key.as_concrete_TypeRef(),
                value.as_CFTypeRef(),
            )
        }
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
    fn GetFrontProcess(psn: *mut [u32; 2]) -> i16;
    fn GetProcessPID(psn: *const [u32; 2], pid: *mut i32) -> i32;
    fn AXUIElementCreateSystemWide() -> CFTypeRef;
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
    selected: Option<VisibleWindow>,
    window: Element,
    node: Element,
    binding: u64,
    checked: Option<i32>,
    path: Vec<VisibleEdge>,
    key: RandomState,
    context: (u64, Option<CFType>),
    visual: Option<visual::Hit>,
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
    viewport: Option<Frame>,
}

#[derive(Clone, Copy)]
enum ControlScope<'a> {
    Builtin(App),
    Selected(&'a VisibleWindow, &'a Guard<'a>),
}

impl<'a> ControlScope<'a> {
    fn selected(self) -> Option<&'a VisibleWindow> {
        match self {
            Self::Builtin(_) => None,
            Self::Selected(selected, _) => Some(selected),
        }
    }

    fn resolve(self) -> Result<(i32, Element)> {
        match self {
            Self::Builtin(app) => target(app),
            Self::Selected(selected, guard) => {
                let (pid, owner) = visible_owner(selected, guard)?;
                let window = resolve_visible(&owner, selected, guard)?;
                verify_visible(&window, selected, guard, None)?;
                Ok((pid, window))
            }
        }
    }
}

struct ControlArea {
    window: Frame,
    screens: Vec<CGRect>,
}

impl ControlArea {
    fn new(window: &Element) -> Result<Self> {
        Ok(Self {
            window: window.frame()?,
            screens: display_bounds()?,
        })
    }

    fn contains(&self, button: Frame) -> bool {
        let center = CGPoint::new(
            button.x + button.width / 2.0,
            button.y + button.height / 2.0,
        );
        self.window.contains_center(button) && self.screens.iter().any(|s| s.contains(&center))
    }
}

// A toolbar may be retained while a tab or note changes. Check the active
// editor object and a keyed fingerprint of bounded, local window metadata.
fn context(
    scope: ControlScope<'_>,
    pid: i32,
    window: &Element,
    key: &RandomState,
) -> Result<(u64, Option<CFType>)> {
    // A selected window may be in the background. An application-wide
    // focused field could belong to an entirely different document.
    let field = if matches!(scope, ControlScope::Builtin(App::Editor | App::Notes)) {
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
    scan_controls(ControlScope::Builtin(app), guard, out, None)
}

pub(super) fn scan_visible(
    target: &VisibleWindow,
    guard: &Guard,
    out: &mut Scan<'_>,
) -> Result<()> {
    scan_controls(ControlScope::Selected(target, guard), guard, out, None)
}

fn scan_controls(
    scope: ControlScope<'_>,
    guard: &Guard,
    out: &mut Scan<'_>,
    observed: Option<&visual::Observed>,
) -> Result<()> {
    guard.check()?;
    let (pid, window) = scope.resolve()?;
    let selected = scope.selected();
    let area = selected.map(|_| ControlArea::new(&window)).transpose()?;
    let key = observed.map(|o| o.key.clone()).unwrap_or_default();
    let initial = context(scope, pid, &window, &key)?;
    if observed.is_some_and(|o| o.window.0 != window.0 || o.fingerprint != initial.0) {
        return Err("Document changed. Request a new screenshot.".into());
    }
    let mut queue = std::collections::VecDeque::from([(window.clone(), Vec::<VisibleEdge>::new())]);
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
        let is_root = node.0 == window.0;
        if selected.is_some() {
            if ax_policy::press_role(&native_role).is_none()
                && !ax_policy::control_container(&native_role)
            {
                continue;
            }
            if is_root != (native_role == "AXWindow")
                || out.read(node.optional_flag("AXProtectedContent")) != Some(false)
            {
                continue;
            }
        }
        if let Some(role) = ax_policy::press_role(&native_role) {
            if let Some(area) = &area {
                let Some(bounds) = out.read(node.frame()) else {
                    continue;
                };
                if !area.contains(bounds)
                    || path
                        .iter()
                        .filter_map(|e| e.viewport)
                        .any(|frame| !frame.contains_center(bounds))
                {
                    continue;
                }
            }
            let button = node.button(
                pid,
                &window,
                role,
                selected.is_some() || out.requires_complete(),
            );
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
                selected: selected.cloned(),
                window: window.clone(),
                node,
                binding,
                checked,
                path,
                key: key.clone(),
                context: initial.clone(),
                visual: None,
            });
        } else {
            // For arbitrary targets, pin the full path from the selected
            // root, not just the suffix below a scrolling collection.
            if selected.is_some()
                && ((!is_root && out.read(node.member(pid, &window)) != Some(true))
                    || out.read(node.optional_flag("AXHidden")) != Some(false))
            {
                continue;
            }
            let viewport = if selected.is_some() && ax_policy::viewport(&native_role) {
                let Some(bounds) = out.read(node.frame()) else {
                    continue;
                };
                Some(bounds)
            } else {
                None
            };
            let branch = ax_policy::children_for(&native_role, |k| {
                node.children(k, Some(&mut out.incomplete))
            });
            let Some(Some((attribute, children))) = out.read(branch) else {
                continue;
            };
            if children.is_empty() {
                continue;
            }
            let scoped = selected.is_some() || attribute != "AXChildren" || !path.is_empty();
            let binding = if scoped {
                if path.len() >= 12 {
                    out.incomplete = true;
                    continue;
                }
                if selected.is_none()
                    && (out.read(node.member(pid, &window)) != Some(true)
                        || out.read(node.optional_flag("AXHidden")) != Some(false))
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
                        viewport,
                    });
                }
                queue.push_back((child, branch));
            }
        }
    }
    guard.check()?;
    if context(scope, pid, &window, &key)? != initial {
        return Err("Document changed. Inspect again".into());
    }
    if let Some(selected) = selected {
        verify_visible(&window, selected, guard, None)?;
    }
    guard.check()
}

impl Identity {
    fn verify_path(&self, verify: &dyn Fn() -> Result<()>) -> Result<()> {
        let button = if self.selected.is_some() {
            let bounds = self.node.frame()?;
            if self
                .path
                .first()
                .is_none_or(|edge| edge.parent.0 != self.window.0)
                || self
                    .path
                    .last()
                    .is_none_or(|edge| edge.child.0 != self.node.0)
                || !ControlArea::new(&self.window)?.contains(bounds)
                || self.node.optional_flag("AXProtectedContent")?
            {
                return Err("Control no longer visible. Inspect again".into());
            }
            Some(bounds)
        } else {
            None
        };
        for edge in &self.path {
            verify()?;
            if edge.parent.0 != self.window.0 {
                edge.parent.require_member(self.pid, &self.window)?;
            }
            if edge.parent.optional_flag("AXHidden")? {
                return Err("Control no longer visible. Inspect again".into());
            }
            let role = edge.parent.metadata("AXRole")?.ok_or("Missing item role")?;
            if edge.parent.item_binding(&self.key, &role)? != edge.binding {
                return Err("Control changed. Inspect again".into());
            }
            if let Some(bounds) = button {
                if !ax_policy::control_container(&role)
                    || edge.parent.optional_flag("AXProtectedContent")?
                    || (ax_policy::viewport(&role) && !edge.parent.frame()?.contains_center(bounds))
                {
                    return Err("Control no longer visible. Inspect again".into());
                }
            }
            // An app can start publishing a filtered viewport after the
            // first scan. Do not reuse a now-unfiltered AXChildren list.
            let branch = ax_policy::children_for(&role, |k| edge.parent.children(k, None))?;
            if !branch.is_some_and(|(key, nodes)| {
                key == edge.key && nodes.iter().any(|n| n.0 == edge.child.0)
            }) {
                return Err("Control no longer visible. Inspect again".into());
            }
        }
        Ok(())
    }

    fn verify_target(&self, scope: ControlScope<'_>) -> Result<()> {
        match (&self.selected, scope.selected()) {
            (None, None) => (),
            (Some(a), Some(b)) if a.id == b.id && a.pid == b.pid && a.owner == b.owner => (),
            _ => return Err(WINDOW_CHANGED.into()),
        }
        let (pid, window) = scope.resolve()?;
        if pid != self.pid || self.window.0 != window.0 {
            return Err("Window changed. Inspect again".into());
        }
        if context(scope, pid, &window, &self.key)? != self.context {
            return Err("Document changed. Inspect again".into());
        }
        Ok(())
    }
}

pub(super) fn press(app: App, control: &Control, verify: &dyn Fn() -> Result<()>) -> Result<()> {
    press_control(ControlScope::Builtin(app), control, verify)
}

pub(super) fn press_visible(
    target: &VisibleWindow,
    control: &Control,
    verify: &dyn Fn() -> Result<()>,
    guard: &Guard,
) -> Result<()> {
    let check = || {
        guard.check()?;
        verify()?;
        guard.check()
    };
    press_control(ControlScope::Selected(target, guard), control, &check)
}

fn press_control(
    scope: ControlScope<'_>,
    control: &Control,
    verify: &dyn Fn() -> Result<()>,
) -> Result<()> {
    let id = &control.identity;
    verify()?;
    id.verify_target(scope)?;
    verify()?;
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
    id.verify_target(scope)?;
    verify()?;
    if let Some(hit) = &id.visual {
        let ControlScope::Selected(_, guard) = scope else {
            return Err(WINDOW_CHANGED.into());
        };
        hit.verify(id, guard)?;
        verify()?;
    }
    // An AppKit button can invoke its callback immediately but acknowledge
    // AXPress after the highlight animation (~100 ms). Only extend the
    // acknowledgement budget on this consumed node, after all AX reads.
    // SAFETY: the retained AX element is valid for the duration of this call.
    let node = id.node.0.as_CFTypeRef();
    check(
        unsafe { AXUIElementSetMessagingTimeout(node, 0.25) },
        "Set press timeout",
    )?;
    verify()?;
    // SAFETY: dispatch exactly once to the retained, rechecked object.
    let status = unsafe { AXUIElementPerformAction(node, action.as_concrete_TypeRef()) };
    if status == ax_policy::CANNOT_COMPLETE {
        return Err("Press timed out. The button may already have been pressed. Check the app before retrying.".into());
    }
    check(status, "Press")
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

#[test]
fn activation_receipt_can_read_the_current_process_start_without_ax() {
    let started = process_started(std::process::id() as i32).expect("own kernel start time");
    assert!(started > UNIX_EPOCH && started <= SystemTime::now());
}
