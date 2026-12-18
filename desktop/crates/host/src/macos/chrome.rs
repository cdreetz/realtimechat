//! The only launch target and arguments are fixed here. No Apple Events,
//! global shortcuts, user URLs, tab inspection or window titles.
use super::*;
use rt_protocol::ChromeMode;
use std::path::Path;

const APP: &str = "/Applications/Google Chrome.app";
const BINARY: &str = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const CHANGED: &str = "Cannot verify the new Chrome window. Check Chrome before retrying.";
const INSTALL: &str = "Install Google Chrome in Applications, then try again.";
const MULTIPLE: &str = "Use one running copy of Google Chrome in Applications.";

#[link(name = "Security", kind = "framework")]
extern "C" {
    static kSecGuestAttributePid: CFStringRef;
    fn SecStaticCodeCreateWithPath(url: CFTypeRef, flags: u32, code: *mut CFTypeRef) -> i32;
    fn SecStaticCodeCheckValidity(code: CFTypeRef, flags: u32, requirement: CFTypeRef) -> i32;
    fn SecCodeCopyGuestWithAttributes(
        host: CFTypeRef,
        attributes: CFTypeRef,
        flags: u32,
        guest: *mut CFTypeRef,
    ) -> i32;
    fn SecRequirementCreateWithString(
        text: CFStringRef,
        flags: u32,
        requirement: *mut CFTypeRef,
    ) -> i32;
    fn SecCodeCheckValidity(code: CFTypeRef, flags: u32, requirement: CFTypeRef) -> i32;
}

fn chrome_requirement() -> Option<CFType> {
    let condition = CFString::new(
        r#"identifier "com.google.Chrome" and anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] exists and certificate leaf[field.1.2.840.113635.100.6.1.13] exists and certificate leaf[subject.OU] = EQHXZ8M8AV"#,
    );
    // SAFETY: the condition is a live CFString, a successful Create
    // returns a retained requirement and ownership transfers to CFType.
    unsafe {
        let mut requirement = ptr::null();
        if SecRequirementCreateWithString(condition.as_concrete_TypeRef(), 0, &mut requirement) != 0
            || requirement.is_null()
        {
            return None;
        }
        Some(CFType::wrap_under_create_rule(requirement))
    }
}

fn installed_chrome() -> bool {
    let Some(url) = core_foundation::url::CFURL::from_path(APP, true) else {
        return false;
    };
    let Some(requirement) = chrome_requirement() else {
        return false;
    };
    // Check the executable, signing identity and sealed Info.plist just
    // before launch. Avoid hashing all of Chrome's resources on every open.
    const SKIP_RESOURCES: u32 = 1 << 2; // kSecCSDoNotValidateResources
                                        // SAFETY: owned URL and requirement remain live through the call.
                                        // Create transfers one reference, released automatically by CFType.
    unsafe {
        let mut code = ptr::null();
        if SecStaticCodeCreateWithPath(url.as_CFTypeRef(), 0, &mut code) != 0 || code.is_null() {
            return false;
        }
        let code = CFType::wrap_under_create_rule(code);
        SecStaticCodeCheckValidity(
            code.as_CFTypeRef(),
            SKIP_RESOURCES,
            requirement.as_CFTypeRef(),
        ) == 0
    }
}

fn is_chrome(pid: i32) -> bool {
    let mut buffer = [0_u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    if pid <= 1 || !executable(pid, &mut buffer).is_some_and(ax_policy::chrome_candidate) {
        return false;
    }
    // Chrome can execute from a per-user code-signing clone. A matching
    // filename alone could identify an unrelated process in that folder.
    let Some(requirement) = chrome_requirement() else {
        return false;
    };
    // SAFETY: the PID key is an immutable Security framework constant.
    // Both Create/Copy calls return owned CF objects on success, held
    // through the validation call and released on every exit path.
    unsafe {
        let key = CFString::wrap_under_get_rule(kSecGuestAttributePid);
        let attrs = CFDictionary::from_CFType_pairs(&[(key, CFNumber::from(pid))]);
        let mut guest = ptr::null();
        if SecCodeCopyGuestWithAttributes(ptr::null(), attrs.as_CFTypeRef(), 0, &mut guest) != 0
            || guest.is_null()
        {
            return false;
        }
        let guest = CFType::wrap_under_create_rule(guest);
        SecCodeCheckValidity(guest.as_CFTypeRef(), 0, requirement.as_CFTypeRef()) == 0
    }
}

/// A running browser can have *no* visible windows. Discover it before
/// launching so we can retain even minimized or hidden AX objects.
fn running() -> Result<Option<i32>> {
    let bundle = CFString::new("com.google.Chrome");
    // SAFETY: +runningApplicationsWithBundleIdentifier: takes NSString *
    // (toll-free bridged CFString) and returns NSArray *. Read the scalar
    // values inside the pool. No object escapes this function.
    let pid = unsafe {
        let lookup: unsafe extern "C" fn(Id, Id, Id) -> Id =
            std::mem::transmute(objc_msgSend as *const ());
        let count: unsafe extern "C" fn(Id, Id) -> usize =
            std::mem::transmute(objc_msgSend as *const ());
        let process: unsafe extern "C" fn(Id, Id) -> i32 =
            std::mem::transmute(objc_msgSend as *const ());
        let pool = objc_autoreleasePoolPush();
        let apps = lookup(
            ptr::addr_of!(RUNNING_APP).cast(),
            sel_registerName(c"runningApplicationsWithBundleIdentifier:".as_ptr()),
            bundle.as_CFTypeRef(),
        );
        let found = if apps.is_null() {
            Err(MULTIPLE)
        } else {
            match count(apps, sel_registerName(c"count".as_ptr())) {
                0 => Ok(None),
                1 => {
                    let app = objc_msgSend(apps, sel_registerName(c"firstObject".as_ptr()));
                    Ok(Some(process(
                        app,
                        sel_registerName(c"processIdentifier".as_ptr()),
                    )))
                }
                _ => Err(MULTIPLE),
            }
        };
        objc_autoreleasePoolPop(pool);
        found?
    };
    if pid.is_some_and(|pid| !is_chrome(pid)) {
        return Err(
            "Could not verify the running Google Chrome installation and signature.".into(),
        );
    }
    Ok(pid)
}

fn launch(new: bool, guard: &Guard) -> Result<()> {
    guard.check()?;
    if !installed_chrome() {
        return Err("Cannot verify the installed Google Chrome signature.".into());
    }
    let mut open = Command::new("/usr/bin/open");
    if new {
        // Launch Services forwards --args only to a new process. Chrome's
        // single-instance handoff requests a new, ordinary window in
        // an existing profile. Exit status is never proof of creation.
        // Sending a URL can be handled as a tab in an existing window.
        // There is no navigation request, only a window request.
        open.args(["-n", "-a", APP, "--args", "--new-window"]);
    } else {
        open.arg(APP);
    }
    guard.check()?;
    let mut child = open
        .env_clear()
        .env("PATH", "/usr/bin:/bin")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| "Could not start Launch Services for Chrome.")?;
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return guard.check(),
            Ok(Some(_)) => return Err("Launch Services could not open Google Chrome.".into()),
            Ok(None) if guard.check().is_ok() && Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(4));
            }
            _ => {
                // Reap only the open utility. Never kill or close Chrome.
                let _ = child.kill();
                let _ = child.wait();
                guard.check()?;
                return Err("Launch Services timed out. Check Chrome before retrying.".into());
            }
        }
    }
}

fn in_front(expected: Option<i32>, guard: &Guard) -> Result<bool> {
    guard.check()?;
    let Some(pid) = foreground_pid() else {
        return Ok(false);
    };
    if expected.is_some_and(|expected| expected != pid) || !is_chrome(pid) {
        return Ok(false);
    }
    Ok(!snapshot(guard, Some(pid as u32))?.is_empty())
}

fn ax_windows(app: &Element) -> Result<Vec<CFType>> {
    let mut clipped = false;
    let windows = app
        .children("AXWindows", Some(&mut clipped))?
        .ok_or(CHANGED)?;
    if clipped {
        return Err(TOO_MANY_WINDOWS.into());
    }
    Ok(windows.into_iter().map(|window| window.0).collect())
}

struct Before {
    pid: Option<i32>,
    ids: Vec<u32>,
    windows: Vec<CFType>,
}

fn all_window_ids(guard: &Guard) -> Result<Vec<u32>> {
    guard.check()?;
    // No OnScreenOnly flag. Include every Space and minimized windows.
    // Keep only opaque numbers. An incomplete list cannot prove novelty.
    let entries = copy_window_info(kCGWindowListExcludeDesktopElements, 0).ok_or(CHANGED)?;
    if entries.len() > 8192 {
        return Err(TOO_MANY_WINDOWS.into());
    }
    let mut ids = Vec::with_capacity(entries.len() as usize);
    for entry in entries.iter() {
        // SAFETY: WindowServer supplies dictionaries and the immutable
        // window-number key. Check the value type before reading it.
        let id = unsafe {
            let row: CFDictionary<CFString, CFType> =
                CFDictionary::wrap_under_get_rule((*entry).cast());
            let number = row.find(kCGWindowNumber).ok_or(CHANGED)?;
            number.downcast::<CFNumber>().and_then(|n| n.to_i32())
        };
        ids.push(u32::try_from(id.ok_or(CHANGED)?).map_err(|_| CHANGED)?);
    }
    guard.check()?;
    Ok(ids)
}

// Launch Services can create a window without Accessibility. A
// limited session never gets a target it can move or edit. Require one
// new front window of the signed browser, stable across two observations.
// Neither the old visible set nor a previously minimized ID can qualify.
fn new_untiled_window(expected: Option<i32>, guard: &Guard) -> Result<String> {
    let before = all_window_ids(guard)?;
    launch(true, guard)?;
    let deadline = (Instant::now() + Duration::from_millis(3000)).min(guard.deadline);
    let mut seen = None;
    let mut diagnostic = "Chrome did not take focus.";
    loop {
        guard.check()?;
        let mut current = None;
        if let Some(pid) =
            foreground_pid().filter(|p| expected.is_none_or(|old| *p == old) && is_chrome(*p))
        {
            let rows = snapshot(guard, Some(pid as u32))?;
            // Tiny floating overlays can precede the main browser in the
            // normal layer. They never count as a browser window.
            let ids: Vec<_> = rows
                .iter()
                .filter(|r| r.frame.width >= 320. && r.frame.height >= 180.)
                .map(|r| r.window.id)
                .collect();
            diagnostic = match ax_policy::new_window_index(&before, &ids)? {
                Some(0) => {
                    current = Some((pid, ids[0]));
                    "The new Chrome window did not remain visible."
                }
                Some(_) => "A new Chrome window appeared behind another window.",
                None if ids.is_empty() => "No visible Chrome window was large enough to verify.",
                None => "Only existing Chrome windows were visible.",
            };
        }
        if current.is_some() && current == seen {
            guard.check()?;
            return Ok("Opened a new Google Chrome window.".into());
        }
        seen = current;
        if Instant::now() >= deadline {
            return Err(format!("{diagnostic} Check Chrome before retrying."));
        }
        thread::sleep(Duration::from_millis(30));
    }
}

impl Before {
    fn capture(pid: Option<i32>, guard: &Guard) -> Result<Self> {
        guard.check()?;
        let windows = match pid {
            Some(pid) if is_chrome(pid) => ax_windows(&Element::app(pid)?)?,
            Some(_) => return Err(CHANGED.into()),
            None => Vec::new(),
        };
        let ids = all_window_ids(guard)?;
        Ok(Self { pid, ids, windows })
    }

    fn before_second(self, first: &Fresh, guard: &Guard) -> Result<Self> {
        let mut next = Self::capture(Some(first.pid), guard)?;
        if !next.ids.contains(&first.id) || !next.windows.contains(&first.window.0) {
            return Err(CHANGED.into());
        }
        // A window that disappeared between snapshots (e.g. another
        // Space) must never become eligible for the second placement.
        next.ids.extend(self.ids);
        next.windows.extend(self.windows);
        Ok(next)
    }

    fn fresh(&self, guard: &Guard) -> Result<Option<Fresh>> {
        guard.check()?;
        let Some(pid) = foreground_pid() else {
            return Ok(None);
        };
        if self.pid.is_some_and(|expected| expected != pid) || !is_chrome(pid) {
            return Ok(None);
        }
        let rows = snapshot(guard, Some(pid as u32))?;
        let ids: Vec<_> = rows.iter().map(|row| row.window.id).collect();
        let Some(index) = ax_policy::new_window_index(&self.ids, &ids)? else {
            return Ok(None);
        };
        let row = &rows[index];
        let owner = Element::app(pid)?;
        let Read::Value(focused) = owner.read_attribute("AXFocusedWindow")? else {
            return Ok(None);
        };
        let windows = ax_windows(&owner)?;
        let Some(index) = ax_policy::new_window_index(&self.windows, &windows)? else {
            return Ok(None);
        };
        if windows[index] != focused {
            return Ok(None);
        }
        let window = Element::new(focused)?;
        window.require_standard(pid)?;
        if window.optional_flag("AXModal")? || window.optional_flag("AXFullScreen")? {
            return Err(CHANGED.into());
        }
        if !window
            .read_frame()?
            .is_some_and(|frame| frame.agrees(row.frame))
        {
            return Ok(None);
        }
        guard.check()?;
        Ok(Some(Fresh {
            window,
            pid,
            id: row.window.id,
        }))
    }
}

struct Fresh {
    window: Element,
    pid: i32,
    id: u32,
}

impl Fresh {
    /// Once both identities are pinned, an older window can occupy the
    /// exact same rectangle. Never resolve a new target by frame or focus.
    fn check(&self, guard: &Guard, expected: Option<Frame>) -> Result<Frame> {
        let cutoff = (Instant::now() + Duration::from_millis(100)).min(guard.deadline);
        loop {
            guard.check()?;
            if !is_chrome(self.pid) {
                return Err(CHANGED.into());
            }
            self.window.require_standard(self.pid)?;
            let frame = self.window.frame()?;
            if expected.is_some_and(|goal| !goal.agrees(frame)) {
                return Err(CHANGED.into());
            }
            let rows = snapshot(guard, Some(self.pid as u32))?;
            let current = rows
                .iter()
                .find(|row| row.window.id == self.id)
                .ok_or(CHANGED)?;
            if current.frame.agrees(frame) {
                guard.check()?;
                return Ok(frame);
            }
            if expected.is_none() || Instant::now() >= cutoff {
                return Err(CHANGED.into());
            }
            thread::sleep(Duration::from_millis(10));
        }
    }

    fn tile(&self, layout: Layout, guard: &Guard) -> Result<()> {
        place_checked(&self.window, layout, guard, false, "Chrome", &|expected| {
            self.check(guard, expected).map(|_| ())
        })?;
        Ok(())
    }
}

fn create(before: &Before, guard: &Guard) -> Result<Fresh> {
    launch(true, guard)?;
    let cutoff = (Instant::now() + Duration::from_millis(2500)).min(guard.deadline);
    loop {
        if let Some(window) = before.fresh(guard)? {
            return Ok(window);
        }
        if Instant::now() >= cutoff {
            return Err(CHANGED.into());
        }
        thread::sleep(Duration::from_millis(15));
    }
}

pub(super) fn run(mode: ChromeMode, guard: &Guard) -> Result<String> {
    guard.check()?;
    #[cfg(test)]
    if ax_fixture::TARGET.lock().unwrap().is_some() {
        return Err("Launch Services disabled for AX fixtures".into());
    }
    let path = Path::new(BINARY);
    if !path.is_file() || !path.canonicalize().is_ok_and(|resolved| resolved == path) {
        return Err(INSTALL.into());
    }
    let pid = running()?;
    let pair = match mode {
        ChromeMode::Open => {
            if in_front(pid, guard)? {
                return Ok("Google Chrome is already in front.".into());
            }
            launch(false, guard)?;
            let cutoff = (Instant::now() + Duration::from_millis(2500)).min(guard.deadline);
            while !in_front(pid, guard)? {
                if Instant::now() >= cutoff {
                    return Err(
                        "Could not verify Chrome in front. Check Chrome before retrying.".into(),
                    );
                }
                thread::sleep(Duration::from_millis(15));
            }
            return Ok("Google Chrome is in front.".into());
        }
        ChromeMode::NewWindow if !trusted() => return new_untiled_window(pid, guard),
        ChromeMode::NewWindow => false,
        ChromeMode::Pair => true,
    };
    preflight()?;
    let before = Before::capture(pid, guard)?;
    let left = create(&before, guard)?;
    left.check(guard, None)?;
    if !pair {
        return Ok("Opened a new Google Chrome window.".into());
    }
    let right = create(&before.before_second(&left, guard)?, guard)?;
    // Validate both fresh windows before changing either. Never close a
    // window on partial failure or replay a creation after a timeout.
    left.check(guard, None)?;
    right.check(guard, None)?;
    if !left.window.size_settable()? || !right.window.size_settable()? {
        return Err("The new Chrome windows cannot be resized.".into());
    }
    left.tile(Layout::Left, guard)?;
    right.tile(Layout::Right, guard)?;
    let area = work_area()?;
    let left = (left.id, left.check(guard, None)?);
    let right = (right.id, right.check(guard, None)?);
    if !ax_policy::tiled_pair(area, left, right) {
        return Err(
            "Chrome opened two windows but could not fit both halves. Check their sizes.".into(),
        );
    }
    guard.check()?;
    Ok("Opened two new Google Chrome windows, one on each side.".into())
}
