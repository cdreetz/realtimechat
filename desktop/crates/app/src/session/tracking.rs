//! A scheduler receipt names the successful operation. Only this controller
//! can resolve it to a private host identity. Never look up a window by app
//! name when the command was derived from an earlier operation.
use super::{Action, Event, Ordering, Session};
use rt_engine::WindowSource;
use rt_protocol::App;

#[derive(Clone, Copy)]
pub(super) enum Target {
    Direct,
    Follow(Option<WindowSource>),
}

pub(super) fn app(action: &Action) -> Option<App> {
    match *action {
        Action::OpenApp { app } | Action::FocusApp { app } | Action::SnapWindow { app, .. } => {
            Some(app)
        }
        _ => None,
    }
}

pub(super) struct Pins<T>(Vec<(App, WindowSource, T)>);

impl<T> Default for Pins<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> Pins<T> {
    fn record(&mut self, app: App, source: WindowSource, pin: Option<T>) {
        // Keep at most one receipt per supported app, including when a
        // successful launch could not yet identify its window.
        self.0.retain(|(a, key, _)| *a != app && *key != source);
        if let Some(pin) = pin {
            self.0.push((app, source, pin));
        }
    }

    pub(super) fn claim(
        &mut self,
        action: &Action,
        target: Target,
    ) -> Result<Option<T>, &'static str> {
        match (action, target) {
            (_, Target::Direct) => Ok(None),
            (Action::SnapWindow { app, .. }, Target::Follow(Some(source))) => {
                let index = self
                    .0
                    .iter()
                    .position(|(a, key, _)| a == app && *key == source)
                    .ok_or(rt_host::WINDOW_CHANGED_MESSAGE)?;
                Ok(Some(self.0.swap_remove(index).2))
            }
            _ => Err(rt_host::WINDOW_CHANGED_MESSAGE),
        }
    }
}

impl Pins<rt_host::WindowPin> {
    pub(super) fn expire(&mut self) {
        self.0.retain(|(_, _, p)| !p.expired());
    }
}

impl Session {
    pub(super) fn tracked_result(
        &mut self,
        id: u64,
        detail: String,
        pin: Option<rt_host::WindowPin>,
    ) {
        if !self.cfg.live || self.cfg.limited || !self.controller_live() || self.stop_pending() {
            return;
        }
        // A verified operation may have been adopted while native I/O was
        // in flight. Choose the receipt namespace at delivery, not spawn.
        let (op, source) = if let Some(op) = self.parallel.as_ref().filter(|op| op.id == id) {
            (op, WindowSource::Parallel(op.wire_id))
        } else if let Some(op) = self.active.as_ref().filter(|op| op.id == id) {
            (op, WindowSource::Foreground(id))
        } else {
            return;
        };
        let Some(app) = app(&op.action) else { return };
        if op.cancelled.load(Ordering::Acquire) || op.work.is_none() {
            return;
        }
        self.pins.record(app, source, pin);
        // Install the receipt first. The existing completion path can
        // synchronously schedule the next step before returning.
        self.handle(Event::Host {
            id,
            result: Ok(detail),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rt_protocol::Layout;

    #[test]
    fn native_targets_are_bound_to_source_lane_and_app_and_spent_once() {
        let mut pins = Pins::default();
        let left = |app| Action::SnapWindow {
            app,
            layout: Layout::Left,
        };
        let key = WindowSource::Foreground(7);
        let parallel = WindowSource::Parallel(7);
        let follow = Target::Follow(Some(key));
        pins.record(App::Editor, key, Some(101));
        pins.record(App::Calculator, parallel, Some(202));
        assert!(pins
            .claim(&left(App::Editor), Target::Follow(None))
            .is_err());
        assert!(pins
            .claim(&left(App::Editor), Target::Follow(Some(parallel)))
            .is_err());
        assert!(pins.claim(&left(App::Calculator), follow).is_err());
        assert!(pins
            .claim(&Action::OpenApp { app: App::Editor }, follow)
            .is_err());
        assert_eq!(pins.claim(&left(App::Editor), Target::Direct), Ok(None));
        assert_eq!(pins.claim(&left(App::Editor), follow), Ok(Some(101)));
        assert!(pins.claim(&left(App::Editor), follow).is_err());
        assert_eq!(
            pins.claim(&left(App::Calculator), Target::Follow(Some(parallel))),
            Ok(Some(202))
        );
    }

    #[test]
    fn a_new_receipt_retires_the_old_target_even_if_native_identity_is_missing() {
        let mut pins = Pins::default();
        let action = Action::SnapWindow {
            app: App::Editor,
            layout: Layout::Left,
        };
        let key = WindowSource::Foreground;
        pins.record(App::Editor, key(1), Some(10));
        pins.record(App::Editor, key(2), Some(20));
        assert!(pins.claim(&action, Target::Follow(Some(key(1)))).is_err());
        pins.record(App::Editor, key(3), None);
        for i in 1..=3 {
            assert_eq!(
                pins.claim(&action, Target::Follow(Some(key(i)))),
                Err(rt_host::WINDOW_CHANGED_MESSAGE)
            );
        }
    }
}
