//! Keep an explicit launch and its dependent placement out of the planner.
//! Only the conversation can be replaced by the next question. The host
//! serializes mutations and Stop still owns both halves.
use super::*;
use crate::parallel;
use rt_protocol::{App, Layout};

impl Session {
    pub(super) fn route_overlap(&mut self, text: &str, done: bool, visual: bool) -> bool {
        if text.len() > rt_engine::MAX_INPUT_BYTES
            || self.engine.is_dictation(text)
            || rt_engine::stop_phrase(text).is_some()
        {
            return false;
        }
        // This exact split can include a layout such as "side by side on
        // my screen". Its question still has to pass the independent filter.
        if done {
            if let Some((steps, question)) = parallel::plan(text) {
                self.start_sequence(steps);
                self.turn.results.clear();
                if self.cfg.chat.is_some() {
                    self.turn.input.clone_from(&question);
                    self.turn.question_only = true;
                    self.drive(Input::IndependentQuestion { text: question });
                } else {
                    self.turn.local = Some(local::Query::OfflineQuestion);
                    self.drive(Input::LocalQuestion);
                }
                return true;
            }
        }
        if visual || !parallel::mixed(text) {
            return false;
        }
        self.turn.withhold_speculation = !done;
        if parallel::feedback(text) {
            return false;
        }
        if done {
            self.turn.results.clear();
            self.turn.local = Some(local::Query::ClarifyDesktop);
            self.drive(Input::LocalQuestion);
        } else {
            // Cancel obsolete chat speculation. A matching early launch may
            // already be on the host. Preserve it only when the literal first
            // clause still validates. Don't submit the question fragment.
            let prefix = self
                .active
                .as_ref()
                .filter(|op| op.early && op.work.is_some())
                .and_then(|op| {
                    if text.len() > 384 || text.contains(char::is_control) {
                        return None;
                    }
                    let lower = text.to_ascii_lowercase();
                    let words: Vec<_> = lower
                        .split(|c: char| !c.is_alphanumeric() && !matches!(c, '\'' | '’'))
                        .filter(|word| !word.is_empty())
                        .collect();
                    if rt_engine::retracts_or_reports(&words)
                        || words.iter().any(|w| {
                            !matches!(*w, "explain" | "how" | "would")
                                && rt_engine::blocks_command(w)
                        })
                    {
                        return None;
                    }
                    parallel::clauses(text)
                        .filter_map(|p| {
                            let steps = parallel::desktop(p.first)?;
                            steps.contains(&op.action).then_some(p.first)
                        })
                        .last()
                })
                .unwrap_or_default();
            self.drive(Input::Transcript {
                text: prefix.to_owned(),
                is_final: false,
            });
        }
        true
    }

    pub(super) fn start_sequence(&mut self, steps: Vec<Action>) {
        if !self.controller_live() || self.stop_pending() {
            return;
        }
        let Some(done) = self.engine.confirmed_prefix(&steps) else {
            self.error(
                "The earlier window request changed or failed. Check the app before trying again.",
            );
            return;
        };
        if done == steps.len() {
            // The final can arrive after both early receipts. Preserve the
            // host's original timestamp and never launch the app again.
            self.engine.bind_parallel_window(&steps, None);
            return;
        }
        // Only adopt a host operation from this turn. A launch detached by
        // an earlier turn may be for the same app and must never qualify.
        let previous = self.parallel.as_ref().map(|op| op.wire_id);
        self.dispatch_sequence(&steps, done);
        if let Some(op) = &self.parallel {
            if Some(op.wire_id) != previous
                && op.action == steps[done]
                && op.work.is_some()
                && !op.cancelled.load(Ordering::Acquire)
            {
                self.engine.bind_parallel_window(&steps, Some(op.wire_id));
            }
        }
    }

    fn dispatch_sequence(&mut self, steps: &[Action], done: usize) {
        let [Action::OpenApp { app }, Action::SnapWindow {
            app: target,
            layout,
        }] = steps
        else {
            if let [action] = steps {
                self.start_parallel(action.clone());
            }
            return;
        };
        if app != target {
            return;
        }
        let next = &steps[done];
        let after = (done == 0).then_some((*app, *layout));
        if self.parallel.is_none()
            && !self.cfg.limited
            && self.active.as_ref().is_some_and(|op| {
                op.early
                    && op.work.is_some()
                    && op.action == *next
                    && !op.cancelled.load(Ordering::Acquire)
            })
        {
            self.parallel = self.active.take();
            self.parallel.as_mut().unwrap().placement = after;
            return;
        }
        self.spawn_parallel(next.clone(), false, after, true);
    }

    // A new conversation while a confirmed placement is still running
    // must not strand the window between launch and movement. Never adopt
    // an approval, uncertain transcript, provider request or other app.
    pub(super) fn adopt_placement(&mut self) {
        if self.cfg.limited
            || !self.turn.finalized
            || self.parallel.is_some()
            || self.stop_pending()
            || self.turn.question_only
        {
            return;
        }
        let Some(op) = self
            .active
            .as_ref()
            .filter(|op| op.work.is_some() && !op.cancelled.load(Ordering::Acquire))
        else {
            return;
        };
        let text = self.turn.input.trim();
        let text = text.strip_suffix(['.', '!']).unwrap_or(text);
        let Some((app, layout)) = rt_engine::launch_placement(text) else {
            return;
        };
        let after = match op.action {
            Action::OpenApp { app: a } if a == app => Some((app, layout)),
            Action::SnapWindow { app: a, layout: l } if a == app && l == layout => None,
            _ => return,
        };
        self.parallel = self.active.take();
        self.parallel.as_mut().unwrap().placement = after;
    }

    pub(super) fn place_after_launch(&mut self, app: App, layout: Layout) {
        // No pending receipt or approval may be replaced by a follow-up.
        // Don't attribute a previous question's first action to a newer turn.
        self.spawn_parallel(Action::SnapWindow { app, layout }, false, None, false);
    }
}
