//! A point can identify a native button for review. It can never be clicked.
#[cfg(target_os = "macos")]
pub use crate::platform::visual::VisualScene;

#[cfg(not(target_os = "macos"))]
pub struct VisualScene {
    _private: (),
}

#[cfg(not(target_os = "macos"))]
impl VisualScene {
    const UNAVAILABLE: &str = "Visual buttons require live control in the Mac app.";

    pub fn observe(_: &std::sync::atomic::AtomicBool) -> Result<Self, String> {
        Err(Self::UNAVAILABLE.into())
    }

    pub fn resolve(
        self,
        _: u16,
        _: u16,
        _: &str,
        _: &std::sync::atomic::AtomicBool,
    ) -> Result<crate::WindowPress, String> {
        Err(Self::UNAVAILABLE.into())
    }
}

#[cfg(any(target_os = "macos", test))]
pub(crate) mod policy {
    use crate::ax_policy::Frame;
    use std::ffi::OsStr;

    pub(crate) fn live_helper(args: impl Iterator<Item = impl AsRef<OsStr>>) -> bool {
        let mut live = false;
        let mut launcher = false;
        for argument in args {
            let arg = argument.as_ref();
            if arg == "--launch-only" {
                return false;
            }
            live |= arg == "--live";
            launcher |= arg == "--launcher";
        }
        live && launcher
    }

    // Keep every potentially occluding surface, including panels that
    // would be filtered out of the ordinary window list. Frontmost first.
    #[derive(Clone, Copy, PartialEq, Debug)]
    pub(crate) struct Surface {
        pub id: u32,
        pub pid: i32,
        pub layer: i32,
        pub alpha: f64,
        pub frame: Frame,
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    pub(crate) struct Display {
        pub id: u32,
        pub bounds: Frame,
        pub launcher: i32,
    }

    pub(crate) struct Scene {
        pub display: Display,
        pub windows: Vec<Surface>,
    }

    #[derive(Clone, Copy, PartialEq, Debug)]
    pub(crate) struct Target {
        pub display: Display,
        pub surface: Surface,
        pub x: f64,
        pub y: f64,
    }

    fn contains(frame: Frame, x: f64, y: f64) -> bool {
        (frame.x..frame.x + frame.width).contains(&x)
            && (frame.y..frame.y + frame.height).contains(&y)
    }

    fn encloses(outer: Frame, inner: Frame) -> bool {
        inner.x >= outer.x
            && inner.y >= outer.y
            && inner.x + inner.width <= outer.x + outer.width
            && inner.y + inner.height <= outer.y + outer.height
    }

    fn overlaps(a: Frame, b: Frame) -> bool {
        a.x < b.x + b.width && b.x < a.x + a.width && a.y < b.y + b.height && b.y < a.y + a.height
    }

    impl Scene {
        /// Filter the ordinary visible-window list before requesting AX metadata.
        /// Actual point and button occlusion are checked separately at resolve.
        pub(crate) fn candidate(&self, id: u32, pid: u32, frame: Frame) -> bool {
            if !overlaps(self.display.bounds, frame) {
                return false;
            }
            for surface in &self.windows {
                if surface.pid == self.display.launcher {
                    continue;
                }
                if surface.id == id {
                    return surface.pid > 1
                        && surface.pid as u32 == pid
                        && surface.layer == 0
                        && surface.alpha == 1.0
                        && surface.frame == frame;
                }
                if encloses(surface.frame, frame) {
                    return false;
                }
            }
            false
        }

        pub(crate) fn target(&self, x: u16, y: u16) -> Option<Target> {
            let display = self.display;
            let frame = display.bounds;
            if display.id == 0 || display.launcher <= 1 || !frame.valid() || x > 1000 || y > 1000 {
                return None;
            }
            // Quartz and AX both use logical points from the main display's
            // upper left. Never multiply a reviewed JPEG coordinate by Retina scale.
            let x = frame.x + (frame.width * f64::from(x) / 1000.0).min(frame.width - 0.5);
            let y = frame.y + (frame.height * f64::from(y) / 1000.0).min(frame.height - 0.5);
            let surface = *self
                .windows
                .iter()
                .find(|w| w.pid != display.launcher && contains(w.frame, x, y))?;
            // Never skip the frontmost match to find a usable window behind it.
            if surface.id == 0
                || surface.pid <= 1
                || surface.layer != 0
                || surface.alpha != 1.0
                || !surface.frame.valid()
                || self.windows.iter().filter(|w| w.id == surface.id).count() != 1
            {
                return None;
            }
            Some(Target {
                display,
                surface,
                x,
                y,
            })
        }

        /// A partly obscured button is not a safe match even when the
        /// specific predicted point is clear. Only our own verified overlay
        /// was omitted by the screen capture.
        pub(crate) fn clear(&self, target: Target, button: Frame) -> bool {
            if self.display != target.display
                || !button.valid()
                || !encloses(self.display.bounds, button)
                || !encloses(target.surface.frame, button)
                || !contains(button, target.x, target.y)
            {
                return false;
            }
            for window in &self.windows {
                if *window == target.surface {
                    return true;
                }
                if window.pid != self.display.launcher && overlaps(button, window.frame) {
                    return false;
                }
            }
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::policy::*;
    use crate::ax_policy::Frame;

    fn frame(x: f64, y: f64, width: f64, height: f64) -> Frame {
        Frame {
            x,
            y,
            width,
            height,
        }
    }

    fn scene() -> Scene {
        let bounds = frame(0., 0., 1440., 900.);
        let overlay = Surface {
            id: 31,
            pid: 111,
            layer: 0,
            alpha: 1.,
            frame: bounds,
        };
        let calculator = Surface {
            id: 32,
            pid: 222,
            frame: frame(700., 270., 360., 500.),
            ..overlay
        };
        Scene {
            display: Display {
                id: 4,
                launcher: overlay.pid,
                bounds,
            },
            windows: vec![overlay, calculator],
        }
    }

    #[test]
    fn metadata_candidates_must_match_the_visible_stack_under_the_launcher() {
        let mut stack = scene();
        let button_host = stack.windows[1];
        assert!(stack.candidate(32, 222, button_host.frame));
        assert!(!stack.candidate(32, 333, button_host.frame));
        assert!(!stack.candidate(31, 111, stack.display.bounds));
        stack.windows[0].pid = 444;
        assert!(!stack.candidate(32, 222, button_host.frame));
        stack.windows[1].frame.x = 2000.;
        assert!(!stack.candidate(32, 222, stack.windows[1].frame));
    }

    #[test]
    fn only_full_control_under_a_launcher_can_observe() {
        fn send<T: Send>() {}
        send::<super::VisualScene>();
        send::<crate::WindowPress>();
        assert!(live_helper(["--launcher", "--live"].iter()));
        for args in [
            vec!["--launcher"],
            vec!["--live"],
            vec!["--launcher", "--launch-only"],
            vec!["--launcher", "--launch-only", "--live"],
        ] {
            assert!(!live_helper(args.iter()));
        }
        #[cfg(not(target_os = "macos"))]
        assert!(super::VisualScene::observe(&false.into()).is_err());
    }

    #[test]
    fn full_panel_can_cover_an_exact_button_but_other_surfaces_cannot() {
        let mut scene = scene();
        let target = scene.target(550, 500).unwrap();
        let button = frame(770., 430., 44., 40.);
        assert_eq!((target.x, target.y, target.surface.pid), (792., 450., 222));
        assert!(scene.clear(target, button));
        assert!(scene.target(1001, 500).is_none());
        assert!(scene.target(0, 500).is_none());
        assert!(!scene.clear(target, frame(800., 430., 44., 40.)));
        assert!(!scene.clear(target, frame(620., 430., 200., 40.)));
        let popup = Surface {
            id: 77,
            pid: 333,
            layer: 25,
            alpha: 0.8,
            frame: frame(805., 420., 60., 50.),
        };
        scene.windows.insert(1, popup);
        assert_eq!(scene.target(550, 500), Some(target));
        assert!(!scene.clear(target, button));
        scene.windows[1].frame.x = 780.;
        assert!(scene.target(550, 500).is_none());
        scene.windows[1].layer = 0;
        scene.windows[1].alpha = 1.;
        assert_ne!(scene.target(550, 500), Some(target));
        assert!(!scene.clear(target, button));
    }

    #[test]
    fn display_and_window_changes_invalidate_a_point() {
        let original = scene();
        let pin = original.target(550, 500).unwrap();
        for change in 0..7 {
            let mut next = scene();
            match change {
                0 => next.display.id += 1,
                1 => next.display.bounds.width += 50.,
                2 => next.display.launcher += 1,
                3 => next.windows[1].id += 1,
                4 => next.windows[1].pid += 1,
                5 => next.windows[1].frame.y += 1.,
                _ => next.windows[1].frame.width += 1.,
            }
            assert_ne!(next.target(550, 500), Some(pin));
            assert!(!next.clear(pin, frame(770., 430., 44., 40.)));
        }
    }
}
