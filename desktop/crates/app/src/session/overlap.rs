//! Keep an explicit launch and its dependent placement out of the planner.
//! Only the conversation can be replaced by the next question. The host
//! serializes mutations and Stop still owns both halves.
use super::*;
use crate::parallel;
use rt_protocol::{App, Layout};

const MOVE_CHANGED: &str = "The earlier move may already have happened. Check the window, then ask again with the app name and position.";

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
            // Never bind a mismatched receipt. Committing the independent
            // question retires the previous turn and any unfinished move.
            // Keep this notice separate from the answer and chat history.
            if self.cfg.live && !self.cfg.limited && self.engine.attempted_placement() {
                self.error(MOVE_CHANGED);
                if self.turn.voice && self.tts && self.controller_live() && !self.stop_pending() {
                    self.speak(MOVE_CHANGED.to_owned());
                }
            } else {
                self.error(
                    "The earlier window request changed or failed. Check the app before trying again.",
                );
            }
            return;
        };
        if done == steps.len() {
            // The final can arrive after both early receipts. Preserve the
            // host's original timestamp and never launch the app again.
            self.engine.bind_parallel_window(&steps, None);
            return;
        }
        if let ([Action::Chrome { mode }], Some(early)) =
            (steps.as_slice(), &self.turn.early_chrome)
        {
            if *mode == early.mode {
                // The verified launch might have returned during speech.
                // Never dispatch it again or bind an unrelated launch.
                self.engine.bind_parallel_window(&steps, Some(early.wire));
                return;
            }
            if early.mode != rt_protocol::ChromeMode::Open {
                self.error(chrome::CHANGED);
                return;
            }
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
        let source = if done == 1 {
            self.engine.confirmed_window_source(*app)
        } else {
            None
        };
        self.spawn_parallel(next.clone(), false, after, true, source);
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

    pub(super) fn place_after_launch(&mut self, app: App, layout: Layout, wire: u64) {
        // No pending receipt or approval may be replaced by a follow-up.
        // Don't attribute a previous question's first action to a newer turn.
        self.spawn_parallel(
            Action::SnapWindow { app, layout },
            false,
            None,
            false,
            Some(rt_engine::WindowSource::Parallel(wire)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::post, Json, Router};

    #[tokio::test]
    async fn revised_spoken_placement_warns_once_without_replaying_or_binding_the_move() {
        const ANSWER: &str = "Masses attract.";
        let frame: Vec<u8> = (0..FRAME_SAMPLES)
            .flat_map(|i| if i % 48 < 24 { 3000i16 } else { -3000i16 }.to_le_bytes())
            .collect();
        for (state, side) in [
            ("confirmed", "right"),
            ("inflight", "right"),
            ("withdrawn", "right"),
            ("confirmed", "left"),
            ("inflight", "left"),
        ] {
            let changed = side != "left";
            let cfg = crate::transport_tests::fixture_with_mode(true, false, true, false).await;
            // No real host calls. Inject receipts and the isolated answer
            // before yielding to any of the session's spawned workers.
            cfg.lifetime.host.close();
            let (tx, _events) = mpsc::channel(16);
            let (out, mut messages) = mpsc::channel(128);
            let mut s = Session::new(cfg, tx, out);
            s.tts = false;
            let (sender, _pcm) = mpsc::channel(64);
            s.mic = Some(Worker {
                sender,
                task: tokio::spawn(std::future::pending()),
            });
            for _ in 0..12 {
                s.frame(&frame);
            }
            let (sender, mut spoken) = mpsc::channel(16);
            s.speech = Some(SpeechWorker::new(Worker {
                sender,
                task: tokio::spawn(std::future::pending()),
            }));
            s.tts = true;
            s.transcript("Open Calculator.".into(), false);
            s.transcript("Open Calculator and".into(), false);
            let receipt = |id| Event::Host {
                id,
                result: Ok("Private receipt".into()),
            };
            s.handle(receipt(s.active.as_ref().unwrap().id));
            for _ in 0..3 {
                for _ in 0..10 {
                    s.frame(&frame);
                }
                s.clock -= Duration::from_millis(200);
                s.handle(Event::PrivatePartial {
                    generation: s.asr_generation,
                    text: "Open Calculator and move it left.".into(),
                    decoded_samples: s.vad.segment_samples(),
                });
            }
            let movement = s.active.as_ref().unwrap();
            assert!(movement.early);
            assert_eq!(
                movement.action,
                Action::SnapWindow {
                    app: App::Calculator,
                    layout: Layout::Left,
                }
            );
            let id = movement.id;
            let flag = movement.cancelled.clone();
            match state {
                "confirmed" => s.handle(receipt(id)),
                "withdrawn" => s.transcript("Open Calculator and move it.".into(), false),
                _ => {}
            }
            s.transcript(
                format!("Open Calculator and move it {side} and explain gravity."),
                true,
            );
            assert!(s.active.is_none() && s.turn.question_only);
            assert_eq!(s.turn.input, "explain gravity.");
            assert_eq!(s.parallel.is_some(), !changed && state == "inflight");
            if changed {
                assert!(flag.load(Ordering::Acquire));
                assert_eq!(spoken.try_recv().unwrap(), MOVE_CHANGED);
            }
            assert!(spoken.try_recv().is_err());
            let plan = s.plan.as_ref().unwrap().0;
            s.handle(Event::Model(Input::ModelText {
                id: plan,
                text: ANSWER.into(),
            }));
            s.handle(Event::Model(Input::ModelDone {
                id: plan,
                calls: vec![],
            }));
            // Only an unchanged, adopted move can supply a late receipt.
            s.handle(receipt(id));
            assert_eq!(s.engine.stats().actions, 2);
            assert_eq!(s.engine.stats().rounds, 1);
            assert_eq!(s.turn.output, ANSWER);
            assert_eq!(spoken.try_recv().unwrap(), ANSWER);
            assert_eq!(s.history.len(), 2);
            assert_eq!(s.history[0]["content"], "explain gravity.");
            assert_eq!(s.history[1]["content"], ANSWER);
            let mut notices = 0;
            while let Ok(Message::Text(raw)) = messages.try_recv() {
                let item: Value = serde_json::from_str(&raw).unwrap();
                if item["type"] == "error" {
                    assert_eq!(item["message"], MOVE_CHANGED);
                    notices += 1;
                }
            }
            assert_eq!(notices, usize::from(changed));
            if changed {
                s.client(Client::Text {
                    text: "Move it to the top right.".into(),
                    done: true,
                });
                assert!(s.turn.output.contains("Which app should I move?"));
                assert!(s.active.is_none() && s.parallel.is_none() && s.plan.is_none());
                assert_eq!(s.engine.stats().actions, 2);
            }
        }
    }

    #[tokio::test]
    async fn paired_voice_questions_reach_chat_once_while_the_launch_is_held() {
        const QUESTIONS: &str = "What is gravity and why is the sky blue?";
        const ANSWER: &str = "Masses attract. Air scatters blue light.";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let planner = model::Planner::fixture(format!("http://{address}/chat"));
        let (requests, mut observed) = mpsc::channel(4);
        let app = Router::new().route(
            "/chat",
            post(move |Json(body): Json<Value>| async move {
                requests.send(body).await.unwrap();
                let delta = json!({"content":ANSWER});
                let frame = json!({"choices":[{"delta":delta,"finish_reason":"stop"}]});
                (
                    [("content-type", "text/event-stream")],
                    format!("data: {frame}\n\ndata: [DONE]\n\n"),
                )
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let cfg =
            crate::transport_tests::fixture_with_planner(false, false, true, false, Some(planner))
                .await;
        // Permanently consume this fixture's only host permit. The launch
        // cannot reach a native API, even if an assertion unwinds the test.
        cfg.lifetime.host.acquire().await.unwrap().forget();
        assert_eq!(cfg.lifetime.host.available_permits(), 0);
        let (tx, mut events) = mpsc::channel(16);
        let (out, _messages) = mpsc::channel(64);
        let mut s = Session::new(cfg, tx, out);
        s.history = vec![
            json!({"role":"user","content":"private history"}),
            json!({"role":"assistant","content":"prior result"}),
        ];

        let command = format!("Open Calculator and move it left and {QUESTIONS}");
        s.drive(Input::SpeechStart);
        s.turn.voice = true;
        s.engine.mark_voice();
        s.transcript(command.clone(), false);
        s.clock -= Duration::from_secs(1);
        s.drive(Input::Tick);
        assert!(s.plan.is_none() && s.active.is_none() && s.parallel.is_none());
        s.transcript(command, true);
        let launch = s.parallel.as_ref().unwrap();
        let app = App::Calculator;
        assert_eq!(launch.action, Action::OpenApp { app });
        assert_eq!(launch.placement, Some((App::Calculator, Layout::Left)));
        let id = launch.id;
        tokio::time::timeout(Duration::from_secs(3), async {
            while s.history.len() == 2 {
                s.handle(events.recv().await.unwrap());
            }
        })
        .await
        .unwrap();
        assert_eq!(s.parallel.as_ref().unwrap().id, id);
        assert_eq!(s.history[2]["content"], QUESTIONS);
        assert_eq!(s.history[3]["content"], ANSWER);
        assert_eq!(
            observed.try_recv().unwrap(),
            json!({"model":"fixture","stream":true,"max_completion_tokens":768,
                   "messages":model::conversation(&[], QUESTIONS)})
        );

        s.client(Client::Stop);
        s.client(Client::Text {
            text: "Open Calculator and what is gravity and what is my password?".into(),
            done: true,
        });
        assert!(s.turn.output.contains("separately"));
        assert!(s.active.is_none() && s.parallel.is_none() && s.plan.is_none());
        assert_eq!(s.history.len(), 4);
        assert_eq!(s.engine.stats().speculations, 0);
        assert_eq!(s.engine.stats().rounds, 1);
        assert!(observed.try_recv().is_err());
        server.abort();
    }
}
