//! The only launch target and arguments are fixed here. No Apple Events,
//! global shortcuts, user URLs, tab inspection or window titles.
use super::*;
use crate::WINDOW_CHANGED_MESSAGE;
use rt_protocol::ChromeMode;
use std::path::Path;

const APP: &str = "/Applications/Google Chrome.app";
const BINARY: &str = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
const CHANGED: &str = "Cannot verify the new Chrome window. Check Chrome before retrying.";
const PAIR_CHANGED: &str =
    "Chrome’s windows or focus changed. Check Chrome for new windows before retrying.";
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

// Guard::check can itself enter WindowServer to sample the login session.
// Recheck Stop after that work, at submission. A request already delivered
// to the OS cannot be recalled. Never retry a launch or an AX press.
fn submit_once<T>(guard: &Guard, submit: impl FnOnce() -> Result<T>) -> Result<T> {
    guard.check()?;
    if crate::process_revoked() || guard.cancelled.load(std::sync::atomic::Ordering::Acquire) {
        return Err("Desktop request cancelled".into());
    }
    submit()
}

fn launch(new: bool, guard: &Guard) -> Result<()> {
    guard.check()?;
    if !installed_chrome() {
        return Err("Cannot verify the installed Google Chrome signature.".into());
    }
    let mut open = Command::new("/usr/bin/open");
    if new {
        // Cold start only. The caller checks for one new, standard
        // Chrome window and rejects ambiguous session restoration.
        // Never switch strategies if another launch raced the snapshot.
        guard.check()?;
        if running()?.is_some() {
            return Err(CHANGED.into());
        }
        open.args(["-a", APP, "--args", "--new-window", "about:blank"]);
    } else {
        open.arg(APP);
    }
    open.env_clear()
        .env("PATH", "/usr/bin:/bin")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let mut child = submit_once(guard, || {
        open.spawn()
            .map_err(|_| "Could not start Launch Services for Chrome.".into())
    })?;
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

fn in_front(expected: Option<i32>, guard: &Guard) -> Result<Option<i32>> {
    guard.check()?;
    let Some(pid) = foreground_pid() else {
        return Ok(None);
    };
    if expected.is_some_and(|expected| expected != pid) || !is_chrome(pid) {
        return Ok(None);
    }
    Ok((!snapshot(guard, Some(pid as u32))?.is_empty()).then_some(pid))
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

// Quartz and AX can publish the new window on different frames. Once an
// addition is observed, losing it must end this request. A later window
// created by someone else can also look new against the initial snapshot.
#[derive(Default)]
struct Pending {
    surface: Option<(i32, u32)>,
    window: Option<CFType>,
}

fn retain_first<T: Clone + PartialEq>(first: &mut Option<T>, current: Option<&T>) -> Result<()> {
    if first.is_none() {
        *first = current.cloned();
    } else if first.as_ref() != current {
        return Err(CHANGED.into());
    }
    Ok(())
}

fn all_window_ids(guard: &Guard) -> Result<Vec<u32>> {
    guard.check()?;
    // No OnScreenOnly flag. Include every Space and minimized windows.
    // Ask Quartz for IDs directly. Neither snapshot needs to construct
    // window metadata dictionaries for every other app in the session.
    let entries = core_graphics::window::create_window_list(kCGWindowListExcludeDesktopElements, 0)
        .ok_or(CHANGED)?;
    if entries.len() > 8192 {
        return Err(TOO_MANY_WINDOWS.into());
    }
    let ids: Vec<_> = entries.iter().map(|id| *id).collect();
    if ids.is_empty() || ids.contains(&0) {
        return Err(CHANGED.into());
    }
    guard.check()?;
    Ok(ids)
}

const MENU: &str =
    "Could not verify Chrome’s File → New Window command. Check Chrome and its menu language.";

// Search the signed browser's native File menu. Web content and arbitrary
// user text are never action targets.
fn menu_child(
    parent: &Element,
    pid: i32,
    role: &str,
    title: Option<&str>,
    guard: &Guard,
) -> Result<Element> {
    guard.check()?;
    let mut clipped = false;
    let children = parent
        .children("AXChildren", Some(&mut clipped))?
        .ok_or(MENU)?;
    if clipped {
        return Err(MENU.into());
    }
    let mut selected = None;
    for child in children {
        guard.check()?;
        if child.pid()? != pid || child.metadata("AXRole")?.as_deref() != Some(role) {
            continue;
        }
        if let Some(wanted) = title {
            if child.metadata("AXTitle")?.as_deref() != Some(wanted) {
                continue;
            }
        }
        if selected.is_some() {
            return Err(MENU.into());
        }
        selected = Some(child);
    }
    selected.ok_or_else(|| MENU.into())
}

fn new_window_command(owner: &Element, pid: i32, guard: &Guard) -> Result<Element> {
    guard.check()?;
    let bar = owner.child("AXMenuBar")?;
    if bar.pid()? != pid || bar.metadata("AXRole")?.as_deref() != Some("AXMenuBar") {
        return Err(MENU.into());
    }
    let file = menu_child(&bar, pid, "AXMenuBarItem", Some("File"), guard)?;
    let menu = menu_child(&file, pid, "AXMenu", None, guard)?;
    let item = menu_child(&menu, pid, "AXMenuItem", Some("New Window"), guard)?;
    guard.check()?;
    let modifiers = item
        .attribute("AXMenuItemCmdModifiers")?
        .downcast::<CFNumber>()
        .and_then(|v| v.to_i32());
    let key = item.metadata("AXMenuItemCmdChar")?;
    if !ax_policy::normal_chrome_window_command(
        key.as_deref(),
        modifiers,
        item.optional_flag("AXEnabled")?,
    ) || !item.supports_press()?
    {
        return Err(MENU.into());
    }
    Ok(item)
}

// The request may initially bring Chrome forward. Once the first window
// exists, losing focus must end the pair, never initiate another activation.
fn needs_activation(pid: i32, front: Option<i32>, first_pid: Option<i32>) -> Result<bool> {
    if first_pid.is_some_and(|first| first != pid || front != Some(pid)) {
        return Err(PAIR_CHANGED.into());
    }
    Ok(front != Some(pid))
}

fn request_window(
    pid: i32,
    before: &mut Before,
    first: Option<&ChromePin>,
    guard: &Guard,
) -> Result<()> {
    guard.check()?;
    if !is_chrome(pid) {
        return Err(CHANGED.into());
    }
    let owner = Element::app(pid)?;
    if needs_activation(pid, foreground_pid(), first.map(|w| w.pid))? {
        submit_once(guard, || {
            VerifiedWrite::Frontmost.apply(
                |key| owner.set_status(key, &CFBoolean::true_value()),
                || {
                    let until = (Instant::now() + Duration::from_millis(800)).min(guard.deadline);
                    while foreground_pid() != Some(pid) {
                        guard.check()?;
                        if Instant::now() >= until {
                            return Err("Chrome did not take focus.".into());
                        }
                        thread::sleep(Duration::from_millis(15));
                    }
                    guard.check()
                },
            )
        })?;
    }
    let item = new_window_command(&owner, pid, guard)?;
    let press = CFString::new("AXPress");
    // Do not repeat a press after timeout or use a menu item that has
    // been replaced while focus, role or shortcut metadata was checked.
    if new_window_command(&owner, pid, guard)?.0 != item.0 {
        return Err(MENU.into());
    }
    // Changing Spaces, unminimizing and resolving menus can all happen
    // after the initial snapshot. Exclude everything present before AXPress.
    before.observe(&owner, first, guard)?;
    if let Some(left) = first {
        // The user may have selected another Chrome window during menu
        // discovery. Require the exact new window, not just the app's PID.
        left.verify_selection(Selection::Opened, guard, None)?;
    } else if !is_chrome(pid) || foreground_pid() != Some(pid) {
        return Err(MENU.into());
    }
    submit_once(guard, || {
        // SAFETY: both references are owned through this synchronous call.
        check(
            unsafe { AXUIElementPerformAction(item.0.as_CFTypeRef(), press.as_concrete_TypeRef()) },
            "Request new Chrome window",
        )
    })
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

    fn observe(&mut self, owner: &Element, first: Option<&ChromePin>, guard: &Guard) -> Result<()> {
        guard.check()?;
        if !ax_policy::extend_chrome_snapshot(
            &mut self.windows,
            ax_windows(owner)?,
            first.map(|w| &w.window.0),
        ) || !ax_policy::extend_chrome_snapshot(
            &mut self.ids,
            all_window_ids(guard)?,
            first.map(|w| &w.id),
        ) {
            return Err(CHANGED.into());
        }
        Ok(())
    }

    fn fresh(
        &self,
        pending: &mut Pending,
        guard: &Guard,
        second: bool,
    ) -> Result<Option<ChromePin>> {
        guard.check()?;
        let Some(pid) = foreground_pid()
            .filter(|&pid| self.pid.is_none_or(|expected| expected == pid) && is_chrome(pid))
        else {
            if second {
                return Err(PAIR_CHANGED.into());
            }
            retain_first(&mut pending.surface, None)?;
            return Ok(None);
        };
        let rows = snapshot(guard, Some(pid as u32))?;
        let ids: Vec<_> = rows.iter().map(|row| row.window.id).collect();
        let candidate = ax_policy::new_window_index(&self.ids, &ids)?.map(|i| &rows[i]);
        let surface = candidate.map(|row| (pid, row.window.id));
        retain_first(&mut pending.surface, surface.as_ref())?;
        let Some(row) = candidate else {
            return Ok(None);
        };
        let owner = Element::app(pid)?;
        let Read::Value(focused) = owner.read_attribute("AXFocusedWindow")? else {
            return Ok(None);
        };
        guard.check()?;
        let windows = ax_windows(&owner)?;
        let window = ax_policy::new_window_index(&self.windows, &windows)?.map(|i| &windows[i]);
        retain_first(&mut pending.window, window)?;
        if window != Some(&focused) {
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
        Ok(Some(ChromePin {
            window,
            pid,
            id: row.window.id,
        }))
    }
}

pub(crate) struct ChromePin {
    window: Element,
    pid: i32,
    id: u32,
}

// SAFETY: only an owned AXUIElement and scalar IDs cross threads. The
// controller transfers ownership to one serialized native worker at a time.
unsafe impl Send for ChromePin {}

#[derive(Clone, Copy)]
enum Selection {
    Opened,
    Named,
    Follow,
}

impl Selection {
    fn permits(self, pid: i32, front: i32, controller: impl FnOnce() -> Option<i32>) -> bool {
        pid > 1
            && front > 1
            && (pid == front
                || match self {
                    Self::Opened => false,
                    // An explicit named move does not raise a background window.
                    Self::Named => true,
                    Self::Follow => controller() == Some(front),
                })
    }
}

impl ChromePin {
    /// Existing windows have no creation evidence. Require a unique match
    /// in both directions before retaining the selected AX object and ID.
    fn existing(pid: i32, selection: Selection, guard: &Guard) -> Result<Self> {
        guard.check()?;
        if !is_chrome(pid) {
            return Err(WINDOW_CHANGED_MESSAGE.into());
        }
        let owner = Element::app(pid)?;
        let window = owner.standard_window(pid)?;
        let entries = snapshot(guard, Some(pid as u32))?;
        let id =
            matching_number(&entries, pid as u32, window.frame()?).ok_or(WINDOW_CHANGED_MESSAGE)?;
        let target = entries
            .iter()
            .find(|e| e.window.id == id)
            .ok_or(WINDOW_CHANGED_MESSAGE)?;
        if resolve_in_snapshot(&owner, &target.window, guard, &entries)?.0 != window.0 {
            return Err(WINDOW_CHANGED_MESSAGE.into());
        }
        let pin = Self { window, pid, id };
        pin.selected(selection, guard, None)?;
        Ok(pin)
    }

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
            if self.window.optional_flag("AXModal")? || self.window.optional_flag("AXFullScreen")? {
                return Err(CHANGED.into());
            }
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

    fn selected(&self, selection: Selection, guard: &Guard, expected: Option<Frame>) -> Result<()> {
        if self.verify_selection(selection, guard, expected).is_err() {
            guard.check()?;
            preflight()?;
            return Err(WINDOW_CHANGED_MESSAGE.into());
        }
        Ok(())
    }

    fn verify_selection(
        &self,
        selection: Selection,
        guard: &Guard,
        expected: Option<Frame>,
    ) -> Result<()> {
        self.check(guard, expected)?;
        let owner = Element::app(self.pid)?;
        let windows = ax_windows(&owner)?;
        let focused = owner.optional_attribute("AXFocusedWindow")?;
        let fallback = focused.is_none();
        if owner.pid()? != self.pid
            || windows.iter().filter(|w| **w == self.window.0).count() != 1
            || !ax_policy::selected_object(&self.window.0, focused, windows.len() == 1, || {
                owner.attribute("AXMainWindow")
            })?
        {
            return Err(WINDOW_CHANGED_MESSAGE.into());
        }
        // Check the frontmost app after the AX reads. Only an inactive,
        // single-window browser can rely on its main-window fallback.
        let front = foreground_pid().ok_or(WINDOW_CHANGED_MESSAGE)?;
        if (fallback && front == self.pid)
            || !selection.permits(self.pid, front, || visual::controller().ok())
        {
            return Err(WINDOW_CHANGED_MESSAGE.into());
        }
        guard.check()
    }

    fn place(&self, layout: Layout, selection: Selection, guard: &Guard) -> Result<String> {
        let verify = |expected| self.selected(selection, guard, expected);
        // Reject a stale follow-up before even querying resize support.
        // Recheck immediately before both writes and after readback.
        if matches!(selection, Selection::Follow) {
            verify(None)?;
        }
        place_checked(&self.window, layout, guard, false, "Google Chrome", &verify)
    }
}

fn create(before: &mut Before, first: Option<&ChromePin>, guard: &Guard) -> Result<ChromePin> {
    match before.pid {
        Some(pid) => request_window(pid, before, first, guard)?,
        None if first.is_some() => return Err(PAIR_CHANGED.into()),
        None => launch(true, guard)?,
    }
    let cutoff = (Instant::now() + Duration::from_millis(2500)).min(guard.deadline);
    let mut pending = Pending::default();
    loop {
        if let Some(window) = before.fresh(&mut pending, guard, first.is_some())? {
            return Ok(window);
        }
        guard.check()?;
        if Instant::now() >= cutoff {
            return Err(CHANGED.into());
        }
        thread::sleep(Duration::from_millis(15));
    }
}

fn installation(guard: &Guard) -> Result<()> {
    guard.check()?;
    #[cfg(test)]
    if ax_fixture::TARGET.lock().unwrap().is_some() {
        return Err("Launch Services disabled for AX fixtures".into());
    }
    let path = Path::new(BINARY);
    if !path.is_file() || !path.canonicalize().is_ok_and(|resolved| resolved == path) {
        return Err(INSTALL.into());
    }
    guard.check()
}

fn open_chrome(pid: Option<i32>, guard: &Guard) -> Result<(String, i32)> {
    if let Some(front) = in_front(pid, guard)? {
        return Ok(("Google Chrome is already in front.".into(), front));
    }
    launch(false, guard)?;
    let cutoff = (Instant::now() + Duration::from_millis(2500)).min(guard.deadline);
    loop {
        if let Some(front) = in_front(pid, guard)? {
            return Ok(("Google Chrome is in front.".into(), front));
        }
        if Instant::now() >= cutoff {
            return Err("Could not verify Chrome in front. Check Chrome before retrying.".into());
        }
        thread::sleep(Duration::from_millis(15));
    }
}

fn pair_selected<T: PartialEq>(
    pid: i32,
    front: Option<i32>,
    windows: &[T],
    focused: Option<&T>,
    left: &T,
    right: &T,
) -> bool {
    pid > 1
        && front == Some(pid)
        && left != right
        && focused == Some(right)
        && [left, right]
            .into_iter()
            .all(|pin| windows.iter().filter(|window| *window == pin).count() == 1)
}

fn pair(mut before: Before, left: ChromePin, guard: &Guard) -> Result<String> {
    before.pid = Some(left.pid);
    let owner = Element::app(left.pid)?;
    before.observe(&owner, Some(&left), guard)?;
    let right = create(&mut before, Some(&left), guard)?;
    if left.pid != right.pid || left.id == right.id || left.id == 0 || right.id == 0 {
        return Err(PAIR_CHANGED.into());
    }
    // Moving the first window does not require raising it. The second must
    // remain selected, and both pins must still be visible and unique, at
    // every write and readback. Never close a window after partial failure.
    let verify = |l, r| -> Result<(Frame, Frame)> {
        let frames = (left.check(guard, l)?, right.check(guard, r)?);
        let windows = ax_windows(&owner)?;
        let focused = owner.optional_attribute("AXFocusedWindow")?;
        if owner.pid()? != left.pid
            || !pair_selected(
                left.pid,
                foreground_pid(),
                &windows,
                focused.as_ref(),
                &left.window.0,
                &right.window.0,
            )
        {
            return Err(PAIR_CHANGED.into());
        }
        guard.check()?;
        Ok(frames)
    };
    let (initial_left, initial_right) = verify(None, None)?;
    if !left.window.size_settable()? || !right.window.size_settable()? {
        return Err("The new Chrome windows cannot be resized.".into());
    }
    let left_goal = work_area()?.tile(Layout::Left);
    place_checked(
        &left.window,
        Layout::Left,
        guard,
        false,
        "Chrome",
        &|goal| verify(Some(goal.unwrap_or(initial_left)), Some(initial_right)).map(|_| ()),
    )?;
    place_checked(
        &right.window,
        Layout::Right,
        guard,
        false,
        "Chrome",
        &|goal| verify(Some(left_goal), Some(goal.unwrap_or(initial_right))).map(|_| ()),
    )?;
    let (l, r) = verify(None, None)?;
    if !ax_policy::tiled_pair(work_area()?, (left.id, l), (right.id, r)) {
        return Err(
            "Chrome opened two windows but could not fit both halves. Check their sizes.".into(),
        );
    }
    guard.check()?;
    Ok("Opened two new Google Chrome windows, one on each side.".into())
}

pub(super) fn run(mode: ChromeMode, guard: &Guard) -> Result<String> {
    if mode == ChromeMode::Open {
        // Launch-only sessions never request a window binding or require AX.
        installation(guard)?;
        return open_chrome(running()?, guard).map(|(message, _)| message);
    }
    tracked(mode, None, guard).map(|(message, _)| message)
}

pub(crate) fn tracked(
    mode: ChromeMode,
    prior: Option<ChromePin>,
    guard: &Guard,
) -> Result<(String, Option<ChromePin>)> {
    guard.check()?;
    if matches!(mode, ChromeMode::Follow(_)) != prior.is_some() {
        return Err(WINDOW_CHANGED_MESSAGE.into());
    }
    installation(guard)?;
    if mode != ChromeMode::Open {
        preflight()?;
    }
    let result = dispatch(mode, prior, guard);
    guard.check()?;
    result
}

fn dispatch(
    mode: ChromeMode,
    prior: Option<ChromePin>,
    guard: &Guard,
) -> Result<(String, Option<ChromePin>)> {
    match mode {
        ChromeMode::Follow(layout) => {
            // Do not search by app, AX focus or rectangle to replace a
            // missing target. Only the original object can receive writes.
            let pin = prior.ok_or(WINDOW_CHANGED_MESSAGE)?;
            let message = pin.place(layout, Selection::Follow, guard)?;
            Ok((message, Some(pin)))
        }
        ChromeMode::Place(layout) => {
            let pid = running()?.ok_or("No visible Google Chrome window on this Space.")?;
            let pin = ChromePin::existing(pid, Selection::Named, guard)?;
            let message = pin.place(layout, Selection::Named, guard)?;
            Ok((message, Some(pin)))
        }
        ChromeMode::Open | ChromeMode::OpenAt(_) => {
            let (message, pid) = open_chrome(running()?, guard)?;
            let current = ChromePin::existing(pid, Selection::Opened, guard);
            if let ChromeMode::OpenAt(layout) = mode {
                let pin = current?;
                let placed = pin.place(layout, Selection::Opened, guard)?;
                Ok((format!("{message} {placed}"), Some(pin)))
            } else {
                // A verified app launch remains valid if no precise window
                // can be selected. It cannot authorize a follow-up.
                Ok((message, current.ok()))
            }
        }
        ChromeMode::NewWindow | ChromeMode::NewWindowAt(_) | ChromeMode::Pair => {
            let mut before = Before::capture(running()?, guard)?;
            let new = create(&mut before, None, guard)?;
            new.check(guard, None)?;
            if mode == ChromeMode::Pair {
                return pair(before, new, guard).map(|message| (message, None));
            }
            let message = "Opened a new Google Chrome window.";
            if let ChromeMode::NewWindowAt(layout) = mode {
                let placed = new.place(layout, Selection::Opened, guard)?;
                Ok((format!("{message} {placed}"), Some(new)))
            } else {
                let focused = new.selected(Selection::Opened, guard, None).is_ok();
                Ok((message.into(), focused.then_some(new)))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_before_submission_never_issues_a_window_request() {
        let cancelled = std::sync::atomic::AtomicBool::new(true);
        let guard = Guard {
            cancelled: &cancelled,
            deadline: Instant::now() + Duration::from_secs(1),
        };
        let result: Result<()> = submit_once(&guard, || panic!("request after Stop"));
        assert!(result.is_err());
    }

    #[test]
    fn chrome_readiness_never_rebinds_to_a_later_addition() {
        let before = [3, 4];
        let mut surface = None;
        let mut ax = None;
        retain_first(&mut surface, None).unwrap();
        retain_first(&mut surface, Some(&(42, 5))).unwrap();
        retain_first(&mut ax, None).unwrap();
        retain_first(&mut surface, Some(&(42, 5))).unwrap();
        retain_first(&mut ax, Some(&"first")).unwrap();
        retain_first(&mut ax, Some(&"first")).unwrap();

        // A replacement by itself looks new against the original list.
        let later = [3, 4, 6];
        let index = ax_policy::new_window_index(&before, &later)
            .unwrap()
            .unwrap();
        assert!(retain_first(&mut surface, Some(&(42, later[index]))).is_err());
        assert!(retain_first(&mut surface, Some(&(43, 5))).is_err());
        assert!(retain_first(&mut surface, None).is_err());
        assert!(retain_first(&mut ax, Some(&"replacement")).is_err());
        assert!(retain_first(&mut ax, None).is_err());
        assert_eq!(surface, Some((42, 5)));
        assert_eq!(ax, Some("first"));
    }

    #[test]
    fn chrome_follow_accepts_only_chrome_or_its_verified_controller_in_front() {
        fn send<T: Send>() {}
        send::<ChromePin>();
        assert!(Selection::Follow.permits(42, 42, || panic!()));
        assert!(Selection::Follow.permits(42, 43, || Some(43)));
        assert!(!Selection::Follow.permits(42, 43, || Some(44)));
        assert!(!Selection::Follow.permits(42, 43, || None));
        assert!(!Selection::Follow.permits(42, 0, || Some(0)));
        assert!(!Selection::Opened.permits(42, 43, || Some(43)));
        assert!(Selection::Named.permits(42, 43, || panic!()));
    }

    #[test]
    fn chrome_pair_never_reactivates_after_first_window() {
        assert_eq!(needs_activation(42, Some(43), None), Ok(true));
        assert_eq!(needs_activation(42, Some(42), None), Ok(false));
        assert_eq!(needs_activation(42, Some(42), Some(42)), Ok(false));
        for lost in [None, Some(0), Some(43)] {
            assert!(needs_activation(42, lost, Some(42)).is_err());
        }
        assert!(needs_activation(43, Some(43), Some(42)).is_err());
    }

    #[test]
    fn chrome_pair_requires_both_pins_and_exact_second_window_focus() {
        let windows = [3, 2, 1]; // right, left, older window
        let check = |front, focused: Option<u32>, rows: &[u32]| {
            pair_selected(42, front, rows, focused.as_ref(), &2, &3)
        };
        assert!(check(Some(42), Some(3), &windows));
        assert!(check(Some(42), Some(3), &[1, 2, 3]));
        for lost in [None, Some(0), Some(43)] {
            assert!(!check(lost, Some(3), &windows));
        }
        for changed in [None, Some(1), Some(2), Some(4)] {
            assert!(!check(Some(42), changed, &windows));
        }
        for changed in [&[3, 1][..], &[2, 1], &[3, 2, 2], &[3, 3, 2]] {
            assert!(!check(Some(42), Some(3), changed));
        }
        assert!(!pair_selected(42, Some(42), &[3], Some(&3), &3, &3));
    }
}
