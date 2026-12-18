//! One reviewed, short-lived Finder icon. No file content or path reaches a model.
#[cfg(target_os = "macos")]
pub use crate::platform::desktop_file::DesktopFile;

#[cfg(not(target_os = "macos"))]
pub struct DesktopFile {
    _private: (),
}

#[cfg(not(target_os = "macos"))]
impl DesktopFile {
    pub fn reserve(
        _: rt_protocol::Corner,
        _: &std::sync::atomic::AtomicBool,
    ) -> Result<Self, String> {
        Err("Opening a desktop icon requires Finder on macOS.".into())
    }

    pub fn description(&self) -> String {
        "Desktop icons require Finder on macOS.".into()
    }

    pub fn open(self, _: &std::sync::atomic::AtomicBool) -> Result<String, String> {
        Err(self.description())
    }
}

#[cfg(any(target_os = "macos", test))]
pub(crate) mod policy {
    use crate::ax_policy::Frame;
    use rt_protocol::Corner;
    use std::{fs, os::unix::fs::MetadataExt, path::Path};

    pub(crate) const UNSAFE: &str =
        "Choose a local, non-executable text file, image or PDF directly on the Desktop.";

    /// Finder can place the icons directly in its desktop scroll area or
    /// inside a single group that fills that area. Never descend into an
    /// arbitrary subtree or ignore a possible competing icon.
    pub(crate) fn icon_items<T>(
        entries: Vec<T>,
        role: impl Fn(&T) -> Result<String, String>,
        expand: impl Fn(&T) -> Result<Vec<T>, String>,
    ) -> Result<Vec<T>, String> {
        const INVALID: &str = "Could not verify Finder’s desktop icon layout.";
        let mut icons = Vec::new();
        let mut group = None;
        for item in entries {
            match role(&item)?.as_str() {
                "AXScrollBar" => (),
                "AXImage" => icons.push(item),
                "AXGroup" if group.is_none() => group = Some(item),
                _ => return Err(INVALID.into()),
            }
        }
        if let Some(group) = group {
            if !icons.is_empty() {
                return Err(INVALID.into());
            }
            for item in expand(&group)? {
                if role(&item)? != "AXImage" {
                    return Err(INVALID.into());
                }
                icons.push(item);
            }
        }
        Ok(icons)
    }

    // Select first, validate the file second. A folder, volume, application or
    // stack nearest the corner must never silently redirect to a different file.
    pub(crate) fn nearest(
        corner: Corner,
        screen: Frame,
        icons: &[Frame],
    ) -> Result<usize, &'static str> {
        const UNKNOWN: &str = "Could not verify Finder desktop icon positions.";
        if !screen.valid() {
            return Err(UNKNOWN);
        }
        let mut best = None;
        let mut closest = f64::INFINITY;
        let mut second = f64::INFINITY;
        for (index, frame) in icons.iter().enumerate() {
            if !frame.valid() {
                return Err(UNKNOWN);
            }
            let x = frame.x + frame.width / 2.0 - screen.x;
            let y = frame.y + frame.height / 2.0 - screen.y;
            let dx = match corner {
                Corner::TopLeft | Corner::BottomLeft => x,
                Corner::TopRight | Corner::BottomRight => screen.width - x,
            };
            let dy = match corner {
                Corner::TopLeft | Corner::TopRight => y,
                Corner::BottomLeft | Corner::BottomRight => screen.height - y,
            };
            if !(0.0..screen.width / 2.0).contains(&dx) || !(0.0..screen.height / 2.0).contains(&dy)
            {
                continue;
            }
            let distance = dx.hypot(dy);
            if distance < closest {
                second = closest;
                closest = distance;
                best = Some(index);
            } else {
                second = second.min(distance);
            }
        }
        let index = best.ok_or("No desktop icon in that corner of the main display.")?;
        if second - closest <= 4.0 {
            return Err("Two desktop icons are nearly tied. Move one and try again.");
        }
        Ok(index)
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(crate) enum Viewer {
        TextEdit,
        Preview,
    }

    pub(crate) fn viewer(name: &str) -> Option<Viewer> {
        if name.starts_with(['.', '-'])
            || name.contains(['/', '\\', ':', '“', '”', '"'])
            || !crate::controls::safe_label(name)
            || name.trim() != name
            || name
                .chars()
                .any(|c| !c.is_alphanumeric() && !" \u{202f}\u{a0}_-.,()[]+&'’".contains(c))
        {
            return None;
        }
        match name.rsplit_once('.')?.1.to_ascii_lowercase().as_str() {
            "txt" | "md" | "log" | "csv" | "json" => Some(Viewer::TextEdit),
            "pdf" | "png" | "jpg" | "jpeg" | "tiff" | "tif" | "heic" | "gif" => {
                Some(Viewer::Preview)
            }
            _ => None,
        }
    }

    #[derive(Debug, PartialEq, Eq)]
    pub(crate) struct Stamp {
        device: u64,
        inode: u64,
        bytes: u64,
        changed: (i64, i64),
        modified: (i64, i64),
    }

    pub(crate) fn stamp(root: &Path, path: &Path) -> Result<Stamp, &'static str> {
        let name = path.file_name().and_then(|n| n.to_str()).ok_or(UNSAFE)?;
        if viewer(name).is_none()
            || !root.is_absolute()
            || root.join(name).as_os_str() != path.as_os_str()
            || fs::canonicalize(root).map_err(|_| UNSAFE)?.as_os_str() != root.as_os_str()
        {
            return Err(UNSAFE);
        }
        let meta = fs::symlink_metadata(path).map_err(|_| UNSAFE)?;
        if !meta.is_file() || meta.mode() & 0o111 != 0 || meta.nlink() != 1 {
            return Err(UNSAFE);
        }
        Ok(Stamp {
            device: meta.dev(),
            inode: meta.ino(),
            bytes: meta.len(),
            changed: (meta.ctime(), meta.ctime_nsec()),
            modified: (meta.mtime(), meta.mtime_nsec()),
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::os::unix::fs::{symlink, PermissionsExt};

        fn icon(x: f64, y: f64) -> Frame {
            Frame {
                x: x - 25.0,
                y: y - 25.0,
                width: 50.0,
                height: 50.0,
            }
        }

        #[test]
        fn finder_accepts_only_one_complete_icon_layer() {
            let role = |name: &&str| Ok(name.to_string());
            let images = vec!["AXImage"; 3];
            let desktop = vec!["AXScrollBar", "AXGroup"];
            let result = icon_items(desktop.clone(), role, |_| Ok(images.clone())).unwrap();
            assert_eq!(result, images);
            assert_eq!(
                icon_items(images.clone(), role, |_| unreachable!()).unwrap(),
                images
            );
            for invalid in [
                vec!["AXGroup", "AXGroup"],
                vec!["AXImage", "AXGroup"],
                vec!["AXGroup", "AXImage"],
                vec!["AXWindow"],
                vec!["AXImage", "AXButton"],
            ] {
                assert!(icon_items(invalid, role, |_| unreachable!()).is_err());
            }
            for invalid in ["AXGroup", "AXWindow", "AXScrollArea", "AXButton"] {
                assert!(
                    icon_items(desktop.clone(), role, |_| Ok(vec!["AXImage", invalid])).is_err()
                );
            }
            assert!(icon_items(desktop, role, |_| Err("clipped".into())).is_err());
            assert!(
                icon_items(images, |_| Err("changed owner".into()), |_| unreachable!()).is_err()
            );
        }

        #[test]
        fn main_screen_quadrants_are_spatial_and_unambiguous() {
            let screen = Frame {
                x: 0.0,
                y: 0.0,
                width: 1100.0,
                height: 700.0,
            };
            let icons = [
                icon(1030.0, 55.0),
                icon(80.0, 650.0),
                icon(1000.0, 650.0),
                icon(70.0, 60.0),
                icon(850.0, 50.0),
                icon(1120.0, 10.0),
            ];
            for (i, corner) in [
                Corner::TopRight,
                Corner::BottomLeft,
                Corner::BottomRight,
                Corner::TopLeft,
            ]
            .into_iter()
            .enumerate()
            {
                assert_eq!(nearest(corner, screen, &icons), Ok(i));
            }
            let tie = [icon(50.0, 140.0), icon(141.0, 50.0)];
            assert!(nearest(Corner::TopLeft, screen, &tie).is_err());
            assert!(nearest(Corner::TopRight, screen, &tie).is_err());
            assert!(nearest(Corner::TopLeft, screen, &[icon(f64::NAN, 1.0)]).is_err());
        }

        #[test]
        fn filenames_never_choose_an_arbitrary_handler() {
            assert_eq!(viewer("Notes (2).TXT"), Some(Viewer::TextEdit));
            assert_eq!(viewer("Picture 1.heic"), Some(Viewer::Preview));
            assert_eq!(
                viewer("Screenshot 2026-12-18 at 1.23.45\u{202f}PM.png"),
                Some(Viewer::Preview)
            );
            assert_eq!(viewer("Photo\u{a0}123.jpg"), Some(Viewer::Preview));
            for name in [
                "\u{202f}secret.txt",
                "report.pdf.app",
                "file.command",
                "launch.webloc",
                "shell.sh",
                ".secret.txt",
                "../image.jpg",
                "a:b.txt",
                "a\u{202e}fdp.txt",
                "a\nb.txt",
                "a.txt ",
            ] {
                assert_eq!(viewer(name), None);
            }
        }

        #[test]
        fn file_metadata_rejects_links_wrong_directory_execution_and_replacement() {
            let root = std::env::temp_dir()
                .canonicalize()
                .unwrap()
                .join(format!("rt-icon-{}", std::process::id()));
            fs::create_dir(&root).unwrap();
            let path = root.join("item.txt");
            let other = root.join("new.txt");
            fs::write(&path, b"").unwrap();
            let first = stamp(&root, &path).unwrap();
            assert!(stamp(root.parent().unwrap(), &path).is_err());
            fs::write(&other, b"").unwrap();
            fs::rename(&other, &path).unwrap();
            assert_ne!(stamp(&root, &path).unwrap(), first);
            symlink(&path, &other).unwrap();
            assert!(stamp(&root, &other).is_err());
            fs::remove_file(&other).unwrap();
            fs::hard_link(&path, &other).unwrap();
            assert!(stamp(&root, &path).is_err());
            fs::remove_file(&other).unwrap();
            fs::set_permissions(&path, fs::Permissions::from_mode(0o700)).unwrap();
            assert!(stamp(&root, &path).is_err());
            fs::remove_file(path).unwrap();
            fs::remove_dir(root).unwrap();
        }
    }
}
