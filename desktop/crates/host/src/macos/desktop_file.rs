//! Read only Finder's desktop icon metadata. Never click a screen coordinate,
//! activate an icon through Finder, or ask Launch Services for a default app.
use super::{
    copy_window_info, identify, kCGWindowListOptionOnScreenOnly, kCGWindowOwnerPID, owned,
    preflight, App, CFBoolean, CFDictionary, CFNumber, CFString, CFStringRef, CFType, CFTypeRef,
    CGDisplay, Command, Duration, Element, Frame, Guard, Instant, Result, Stdio, TCFType,
};
use crate::desktop_file::policy::{icon_items, nearest, stamp, viewer, Stamp, Viewer, UNSAFE};
use core_foundation::url::{
    kCFURLIsAliasFileKey, CFURLCreateFilePathURL, CFURLCreateFileReferenceURL, CFURLRef, CFURL,
};
use rt_protocol::Corner;
use std::{
    ffi::{CStr, OsStr},
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    ptr,
    sync::atomic::AtomicBool,
    thread,
};

const NO_DESKTOP: &str = "Could not verify Finder desktop icons. Show desktop icons and try again.";
const CHANGED: &str = "The desktop icon or file changed. Ask again to review it.";
const ACCESS: &str = "Cannot verify the file. Check Desktop Folder access in Privacy & Security.";
const TIMEOUT: Duration = Duration::from_secs(3);

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    fn CFURLIsFileReferenceURL(url: CFURLRef) -> u8;
    fn CFURLCopyResourcePropertyForKey(
        url: CFURLRef,
        key: CFStringRef,
        value: *mut CFTypeRef,
        error: *mut *const std::ffi::c_void,
    ) -> u8;
}

fn desktop() -> Result<PathBuf> {
    // Do not use an inherited HOME or a caller-supplied directory.
    let mut buffer = [0_i8; 16384];
    let mut account = std::mem::MaybeUninit::<libc::passwd>::uninit();
    let mut result = ptr::null_mut();
    // SAFETY: the passwd and backing storage live through the copy. Only use
    // the record when getpwuid_r returned our initialized output pointer.
    let home = unsafe {
        let status = libc::getpwuid_r(
            libc::getuid(),
            account.as_mut_ptr(),
            buffer.as_mut_ptr(),
            buffer.len(),
            &mut result,
        );
        if status != 0 || result != account.as_mut_ptr() || (*result).pw_dir.is_null() {
            return Err(ACCESS.into());
        }
        OsStr::from_bytes(CStr::from_ptr((*result).pw_dir).to_bytes())
    };
    let path = Path::new(home).join("Desktop");
    if !path.is_absolute() || path.canonicalize().map_err(|_| ACCESS)? != path {
        return Err(ACCESS.into());
    }
    Ok(path)
}

fn finder(guard: &Guard) -> Result<i32> {
    // Include desktop elements so Finder need not have a browser window open.
    let list = copy_window_info(kCGWindowListOptionOnScreenOnly, 0).ok_or(NO_DESKTOP)?;
    if list.len() > 1024 {
        return Err(NO_DESKTOP.into());
    }
    let mut owners = std::collections::HashSet::new();
    let mut pid = None;
    for entry in list.iter() {
        guard.check()?;
        // SAFETY: WindowServer supplies dictionaries of CF objects and an
        // immutable PID key. No window name or document title is requested.
        let row: CFDictionary<CFString, CFType> =
            unsafe { CFDictionary::wrap_under_get_rule((*entry).cast()) };
        let Some(owner) = row
            .find(unsafe { kCGWindowOwnerPID })
            .and_then(|n| n.downcast::<CFNumber>())
            .and_then(|n| n.to_i32())
        else {
            continue;
        };
        if owner > 1
            && owners.insert(owner)
            && identify(owner) == Some(App::Files)
            && pid.replace(owner).is_some()
        {
            return Err(NO_DESKTOP.into());
        }
    }
    pid.ok_or_else(|| NO_DESKTOP.into())
}

fn children(element: &Element) -> Result<Vec<Element>> {
    let mut clipped = false;
    let items = element
        .children("AXChildren", Some(&mut clipped))?
        .ok_or(NO_DESKTOP)?;
    if clipped {
        return Err("Too many desktop items to verify the nearest icon.".into());
    }
    Ok(items)
}

#[test]
#[ignore = "local Finder desktop with one supported file at the upper right"]
fn finder_desktop_readback() {
    let cancelled = AtomicBool::new(false);
    let guard = Guard {
        cancelled: &cancelled,
        deadline: Instant::now() + TIMEOUT,
    };
    // Perform both checks used by review, but never print the name, open
    // the item or invoke a viewer.
    let first = resolve(Corner::TopRight, &guard).unwrap();
    let second = resolve(Corner::TopRight, &guard).unwrap();
    assert!(first == second);
}

fn icon(pid: i32, corner: Corner, screen: Frame, guard: &Guard) -> Result<(Element, Frame)> {
    let finder = Element::app(pid)?;
    let mut area = None;
    // Only a direct Finder application child can be the desktop. Never
    // traverse AXWindows, including icon views in open Finder windows.
    for child in children(&finder)? {
        guard.check()?;
        if child.metadata("AXRole")?.as_deref() == Some("AXScrollArea") {
            if area.is_some() || child.pid()? != pid {
                return Err(NO_DESKTOP.into());
            }
            area = Some(child);
        }
    }
    let area = area.ok_or(NO_DESKTOP)?;
    let mut icons = icon_items(
        children(&area)?,
        |item| {
            guard.check()?;
            if item.pid()? != pid {
                return Err(NO_DESKTOP.into());
            }
            item.metadata("AXRole")?.ok_or_else(|| NO_DESKTOP.into())
        },
        |group| {
            guard.check()?;
            children(group)
        },
    )?;
    let mut frames = Vec::with_capacity(icons.len());
    for item in &icons {
        guard.check()?;
        // A missed frame could be the nearest icon. Fail the entire lookup.
        frames.push(item.frame()?);
    }
    let index = nearest(corner, screen, &frames)?;
    Ok((icons.swap_remove(index), frames[index]))
}

fn icon_path(item: &Element, root: &Path) -> Result<PathBuf> {
    // A hidden extension or stack can make a display label coincide with a
    // different file. Never construct a path from AXTitle.
    let url = item
        .optional_attribute("AXURL")?
        .and_then(|v| v.downcast::<CFURL>())
        .ok_or("Finder did not provide a file URL for that icon.")?;
    let text = url.get_string().to_string();
    if !(text.starts_with("file:///") || text.starts_with("file://localhost/"))
        || text.contains(['?', '#'])
    {
        return Err(UNSAFE.into());
    }
    // SAFETY: AXURL was type checked. A file reference URL needs the current
    // path of its resource. A missing resource cannot use an earlier path.
    let url = if unsafe { CFURLIsFileReferenceURL(url.as_concrete_TypeRef()) } != 0 {
        let raw = unsafe {
            CFURLCreateFilePathURL(ptr::null(), url.as_concrete_TypeRef(), ptr::null_mut())
        };
        if raw.is_null() {
            return Err(CHANGED.into());
        }
        // SAFETY: a non-null Create result transfers ownership.
        unsafe { CFURL::wrap_under_create_rule(raw) }
    } else {
        url
    };
    let path = url.to_path().ok_or(UNSAFE)?;
    if path.parent() != Some(root) {
        return Err(UNSAFE.into());
    }
    // A known extension can be hidden, but an unrelated title is not valid.
    if let Some(label) = item.metadata("AXTitle")?.filter(|s| !s.is_empty()) {
        let shown = Some(OsStr::new(&label));
        if path.file_name() != shown && path.file_stem() != shown {
            return Err(UNSAFE.into());
        }
    }
    Ok(path)
}

fn reference(path: &Path) -> Result<String> {
    let url = CFURL::from_path(path, false).ok_or(ACCESS)?;
    let mut alias = ptr::null();
    // SAFETY: fresh file URL, immutable CF resource key, owned output property
    // with verified CFBoolean type. Reject Finder aliases even with .txt names.
    let ok = unsafe {
        CFURLCopyResourcePropertyForKey(
            url.as_concrete_TypeRef(),
            kCFURLIsAliasFileKey,
            &mut alias,
            ptr::null_mut(),
        )
    };
    if ok == 0 || owned(alias)?.downcast::<CFBoolean>().map(bool::from) != Some(false) {
        return Err(UNSAFE.into());
    }
    // SAFETY: the returned reference URL is owned and the error is optional.
    // Address the inode, so a rename over the path during Launch Services
    // handoff cannot substitute the replacement file.
    let raw = unsafe {
        CFURLCreateFileReferenceURL(ptr::null(), url.as_concrete_TypeRef(), ptr::null_mut())
    };
    if raw.is_null() {
        return Err(ACCESS.into());
    }
    let reference = unsafe { CFURL::wrap_under_create_rule(raw) };
    let id = reference.get_string().to_string();
    if !id.starts_with("file:///.file/id=") && !id.starts_with("file://localhost/.file/id=") {
        return Err(UNSAFE.into());
    }
    Ok(id)
}

#[derive(PartialEq)]
struct Binding {
    finder: i32,
    display: u32,
    screen: Frame,
    icon: Frame,
    path: PathBuf,
    name: String,
    viewer: Viewer,
    stamp: Stamp,
    reference: String,
}

fn resolve(corner: Corner, guard: &Guard) -> Result<Binding> {
    guard.check()?;
    preflight()?;
    let pid = finder(guard)?;
    let display = CGDisplay::main();
    let bounds = display.bounds();
    let screen = Frame {
        x: bounds.origin.x,
        y: bounds.origin.y,
        width: bounds.size.width,
        height: bounds.size.height,
    };
    let (item, frame) = icon(pid, corner, screen, guard)?;
    guard.check()?;
    let root = desktop()?;
    let path = icon_path(&item, &root)?;
    let name = path.file_name().and_then(OsStr::to_str).ok_or(UNSAFE)?;
    let viewer = viewer(name).ok_or(UNSAFE)?;
    let first = stamp(&root, &path)?;
    let reference = reference(&path)?;
    guard.check()?;
    if item.frame()? != frame
        || icon_path(&item, &root)? != path
        || identify(pid) != Some(App::Files)
        || stamp(&root, &path)? != first
    {
        return Err(CHANGED.into());
    }
    guard.check()?;
    Ok(Binding {
        finder: pid,
        display: display.id,
        screen,
        icon: frame,
        name: name.into(),
        path,
        viewer,
        stamp: first,
        reference,
    })
}

pub struct DesktopFile {
    corner: Corner,
    target: Binding,
    expires: Instant,
}

impl DesktopFile {
    pub fn reserve(corner: Corner, cancelled: &AtomicBool) -> Result<Self> {
        let guard = Guard {
            cancelled,
            deadline: Instant::now() + TIMEOUT,
        };
        Ok(Self {
            corner,
            target: resolve(corner, &guard)?,
            expires: Instant::now() + Duration::from_secs(45),
        })
    }

    pub fn description(&self) -> String {
        let corner = match self.corner {
            Corner::TopLeft => "top left",
            Corner::TopRight => "top right",
            Corner::BottomLeft => "bottom left",
            Corner::BottomRight => "bottom right",
        };
        format!(
            "Open “{}” from the {corner} of the main Desktop in {:?}?",
            self.target.name, self.target.viewer
        )
    }

    pub fn open(self, cancelled: &AtomicBool) -> Result<String> {
        let guard = Guard {
            cancelled,
            deadline: self.expires.min(Instant::now() + TIMEOUT),
        };
        if resolve(self.corner, &guard)? != self.target {
            return Err(CHANGED.into());
        }
        let app = match self.target.viewer {
            Viewer::TextEdit => "/System/Applications/TextEdit.app",
            Viewer::Preview => "/System/Applications/Preview.app",
        };
        guard.check()?;
        let mut child = Command::new("/usr/bin/open")
            .args(["-a", app, &self.target.reference])
            .env_clear()
            .env("PATH", "/usr/bin:/bin")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|_| "Could not start Launch Services.")?;
        loop {
            if let Some(exit) = child
                .try_wait()
                .map_err(|_| "Check the viewer before retrying.")?
            {
                return if exit.success() {
                    Ok(format!(
                        "Sent the desktop file to {:?}.",
                        self.target.viewer
                    ))
                } else {
                    Err("Launch Services could not open that desktop file.".into())
                };
            }
            if guard.check().is_err() {
                let _ = child.kill();
                let _ = child.wait();
                return Err("Open interrupted. Check the viewer before retrying.".into());
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
}
