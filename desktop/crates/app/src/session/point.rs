//! Visual button presses are one engine operation with three independent,
//! single-use decisions. Recognition can propose a native target, never
//! authorize a press. No screenshot or control identity enters history.
use super::*;

#[derive(Default)]
pub(super) enum Stage {
    #[default]
    Capture,
    Reading,
    Share(Box<Snapshot>),
    Locating,
    Press(Box<Target>),
    Activating,
}

pub enum Review {
    Share(Box<Snapshot>),
    Press(Box<Target>),
}

pub struct Snapshot {
    jpeg: String,
    #[cfg(not(test))]
    scene: rt_host::VisualScene,
}

#[cfg(not(test))]
pub type Target = rt_host::WindowPress;

impl Stage {
    pub(super) fn expired(&self) -> bool {
        matches!(self, Self::Press(target) if target.remaining().is_zero())
    }

    pub(super) fn is_press(&self) -> bool {
        matches!(self, Self::Press(_) | Self::Activating)
    }

    pub(super) fn take_target(&mut self) -> Option<Box<Target>> {
        if matches!(self, Self::Press(_)) {
            if let Self::Press(target) = std::mem::replace(self, Self::Activating) {
                return Some(target);
            }
        }
        None
    }
}

struct Job {
    flag: Arc<AtomicBool>,
    heartbeat: Arc<Heartbeat>,
    gate: Arc<tokio::sync::Semaphore>,
}

impl Job {
    fn check(&self) -> Result<(), String> {
        if self.flag.load(Ordering::Acquire) || self.heartbeat.expired() {
            return Err("Cancelled.".into());
        }
        Ok(())
    }

    // Serialize native lookup and snapshot metadata with other host calls,
    // without holding the desktop permit across approval or inference.
    async fn native<T: Send + 'static>(
        &self,
        work: impl FnOnce(&AtomicBool) -> Result<T, String> + Send + 'static,
    ) -> Result<T, String> {
        self.check()?;
        let permit = self
            .gate
            .clone()
            .try_acquire_owned()
            .map_err(|_| "Desktop busy. Try again.")?;
        let flag = self.flag.clone();
        let pulse = self.heartbeat.clone();
        let task = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            if flag.load(Ordering::Acquire) || pulse.expired() {
                return Err("Cancelled.".into());
            }
            work(&flag)
        });
        let result = tokio::time::timeout(Duration::from_secs(5), task)
            .await
            .map_err(|_| "Timed out checking the desktop.")?
            .map_err(|_| "Desktop lookup failed.")??;
        self.check()?;
        Ok(result)
    }

    async fn capture(&self) -> Result<Review, String> {
        #[cfg(not(test))]
        let scene = self.native(rt_host::VisualScene::observe).await?;
        self.check()?;
        #[cfg(not(test))]
        let jpeg = crate::vision::capture_button().await?;
        #[cfg(test)]
        let jpeg = test_card();
        self.check()?;
        Ok(Review::Share(Box::new(Snapshot {
            jpeg,
            #[cfg(not(test))]
            scene,
        })))
    }

    async fn locate(
        &self,
        planner: model::Planner,
        question: String,
        frame: Snapshot,
    ) -> Result<Review, String> {
        self.check()?;
        let (x, y, label) = planner.point(question.clone(), frame.jpeg).await?;
        if !rt_engine::point_label_matches(&question, &label) {
            return Err("The visible label didn’t match your request. Nothing was pressed.".into());
        }
        let press = self
            .native(move |flag| {
                #[cfg(not(test))]
                return frame.scene.resolve(x, y, &label, flag);
                #[cfg(test)]
                Target::resolve(x, y, &label, flag)
            })
            .await?;
        Ok(Review::Press(Box::new(press)))
    }
}

impl Session {
    pub(super) fn point_consent(&self) -> Result<String, String> {
        if !self.cfg.remote
            || !self
                .cfg
                .chat
                .as_ref()
                .is_some_and(model::Planner::can_point)
        {
            return Err("Choose the private vision server and check its connection before locating a button. Nothing was captured.".into());
        }
        #[cfg(not(test))]
        if !self.cfg.screen_review() {
            return Err("Button location needs Screen Recording in the Mac app. Open Check setup, allow access and reopen this copy.".into());
        }
        Ok("Capture the main display once for local review? You decide separately whether to share it and whether to press the matched button.".into())
    }

    pub(super) fn advance_point(&mut self) {
        if !self.cfg.live || self.cfg.limited || self.stop_pending() || !self.controller_live() {
            return;
        }
        #[cfg(all(target_os = "macos", not(test)))]
        if let Err(error) = rt_host::interactive_session() {
            return self.finish_action(Err(error), true);
        }
        let Some(planner) = self.cfg.chat.clone().filter(model::Planner::can_point) else {
            return self.finish_action(Err("Private vision is unavailable.".into()), false);
        };
        let Some(op) = &mut self.active else { return };
        let Action::Point { question } = &op.action else {
            return;
        };
        if op.work.is_some() || op.cancelled.load(Ordering::Acquire) || op.expired() {
            return;
        }
        let job = Job {
            flag: op.cancelled.clone(),
            heartbeat: self.heartbeat.clone(),
            gate: self.cfg.lifetime.host.clone(),
        };
        let snapshot = match op.point {
            Stage::Press(_) => return self.dispatch(),
            Stage::Capture => {
                op.point = Stage::Reading;
                None
            }
            Stage::Share(_) => {
                let Stage::Share(frame) = std::mem::replace(&mut op.point, Stage::Locating) else {
                    unreachable!()
                };
                Some(frame)
            }
            _ => return,
        };
        let locating = snapshot.is_some();
        let question = question.clone();
        let wire_id = op.wire_id;
        let tx = self.tx.clone();
        op.work = Some(self.cfg.lifetime.spawn(async move {
            let result = match snapshot {
                None => job.capture().await,
                Some(frame) => job.locate(planner, question, *frame).await,
            };
            let _ = tx.send(Event::Point { wire_id, result }).await;
        }));
        let update = op.update(
            "running",
            if locating {
                "Matching a visible button."
            } else {
                "Preparing a local preview."
            },
        );
        self.emit(update);
        if locating {
            self.metric("Model start");
        }
    }

    pub(super) fn review_point(&mut self, wire_id: u64, result: Result<Review, String>) {
        if !self.cfg.live || self.cfg.limited || self.stop_pending() || !self.controller_live() {
            return;
        }
        let Some(op) = self.active.as_mut().filter(|op| {
            op.wire_id == wire_id
                && op.work.is_some()
                && matches!(op.action, Action::Point { .. })
                && !op.cancelled.load(Ordering::Acquire)
        }) else {
            return;
        };
        let (stage, receipt) = match (result, &op.point) {
            (Err(e), _) => return self.finish_action(Err(e), false),
            (Ok(Review::Share(frame)), Stage::Reading) => (Stage::Share(frame), "Ready to review."),
            (Ok(Review::Press(press)), Stage::Locating) => {
                (Stage::Press(press), "Matched a native button.")
            }
            _ => return,
        };
        let Some(next) = Operation::next_wire_id() else {
            return self.disconnect();
        };
        let done = op.update("done", receipt);
        op.point = stage;
        op.work = None;
        op.wire_id = next;
        op.start = Instant::now();
        let update = match &op.point {
            Stage::Share(frame) => {
                let Some(planner) = self.cfg.chat.as_ref().filter(|p| p.can_point()) else {
                    return self.finish_action(Err("Private vision unavailable.".into()), false);
                };
                let mut approval = op.update("approval",&format!("Share this image and request once with {}? You’ll review the matched button before any press.",planner.image_destination()));
                approval["frame"] = json!(&frame.jpeg);
                approval
            }
            Stage::Press(target) => {
                let mut approval = op.update("approval", &target.description());
                approval["remaining_ms"] = json!(target.remaining().as_millis());
                approval
            }
            _ => unreachable!(),
        };
        self.emit(done);
        self.emit(update);
    }
}

// The test executable never captures a display or presses a real button.
#[cfg(test)]
fn test_card() -> String {
    use base64::{engine::general_purpose::STANDARD, Engine as _};
    format!(
        "data:image/jpeg;base64,{}",
        STANDARD.encode(include_bytes!("../../../../tests/fixtures/point-card.jpg"))
    )
}
#[cfg(test)]
pub struct Target(Instant);
#[cfg(test)]
impl Target {
    fn resolve(x: u16, y: u16, label: &str, flag: &AtomicBool) -> Result<Self, String> {
        if flag.load(Ordering::Acquire)
            || !(650..850).contains(&x)
            || !(195..305).contains(&y)
            || label != "Start timer"
        {
            return Err("Button mismatch.".into());
        }
        Ok(Self(Instant::now()))
    }
    fn description(&self) -> String {
        "Workshop clock · button “Start timer”".into()
    }
    pub(super) fn remaining(&self) -> Duration {
        Duration::from_secs(45).saturating_sub(self.0.elapsed())
    }
    pub(super) fn activate(self, flag: &AtomicBool) -> Result<String, String> {
        if flag.load(Ordering::Acquire) || self.remaining().is_zero() {
            return Err("Cancelled.".into());
        }
        Ok("Fixture activated.".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{routing::post, Json, Router};

    const PROMPT: &str = "Click the blue button on my screen.";
    const LOCATION: &str = r#"{"point_2d":[750,250],"label":"Start timer"}"#;

    type Events = mpsc::Receiver<Event>;

    async fn setup(
        limited: bool,
        answer: &'static str,
    ) -> (
        Session,
        Events,
        mpsc::Receiver<Message>,
        mpsc::Receiver<Value>,
    ) {
        let (requests, incoming) = mpsc::channel(4);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let app = Router::new().route(
            "/v1/chat/completions",
            post(move |Json(body): Json<Value>| {
                let tx = requests.clone();
                async move {
                    tx.send(body).await.unwrap();
                    let chunk =
                        json!({"choices":[{"delta":{"content":answer},"finish_reason":"stop"}]});
                    format!("data: {chunk}\n\ndata: [DONE]\n\n")
                }
            }),
        );
        tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let server = crate::remote::Server::parse(
            &url,
            "synthetic-test-secret".into(),
            "qwen".into(),
            false,
        )
        .unwrap();
        let planner =
            model::Planner::via_gateway(&server, Some("prime-vision-small-en-v1")).unwrap();
        let cfg =
            crate::transport_tests::fixture_with_planner(true, false, true, limited, Some(planner))
                .await;
        let (tx, events) = mpsc::channel(64);
        let (outbound, out) = mpsc::channel(128);
        (Session::new(cfg, tx, outbound), events, out, incoming)
    }

    fn send(s: &mut Session, text: &str) {
        s.client(Client::Text {
            text: text.into(),
            done: true,
        });
    }
    fn approve(s: &mut Session, id: u64) {
        s.client(Client::Approve { id, allow: true });
    }
    fn pending(s: &Session) -> u64 {
        let op = s.active.as_ref().expect("expected a decision");
        assert!(op.work.is_none() && matches!(op.action, Action::Point { .. }));
        op.wire_id
    }
    async fn next(events: &mut Events) -> Event {
        tokio::time::timeout(Duration::from_secs(3), events.recv())
            .await
            .unwrap()
            .unwrap()
    }
    async fn reviewed(s: &mut Session, events: &mut Events) -> (u64, u64) {
        let one = pending(s);
        approve(s, one);
        s.handle(next(events).await);
        let two = pending(s);
        assert_ne!(one, two);
        assert!(matches!(s.active.as_ref().unwrap().point, Stage::Share(_)));
        approve(s, one);
        assert_eq!(two, pending(s));
        (one, two)
    }

    #[tokio::test]
    #[ignore = "Requires the authenticated private GPU tunnel and the synthetic timer card"]
    async fn private_gpu_point_reviews() {
        let server = crate::remote::Server::from_env(false).unwrap().unwrap();
        assert!(server.base.starts_with("http://127.0.0.1:") && server.model == "qwen");
        let planner = model::Planner::remote(&server).unwrap();
        assert!(planner.can_point());
        let cfg =
            crate::transport_tests::fixture_with_planner(true, false, true, false, Some(planner))
                .await;
        let (tx, mut rx) = mpsc::channel(64);
        let (outbound, mut out) = mpsc::channel(128);
        let mut s = Session::new(cfg, tx, outbound);
        send(&mut s, PROMPT);
        let (capture, share) = reviewed(&mut s, &mut rx).await;
        let start = Instant::now();
        approve(&mut s, share);
        s.handle(
            tokio::time::timeout(Duration::from_secs(25), rx.recv())
                .await
                .unwrap()
                .unwrap(),
        );
        let press = pending(&s);
        assert!(matches!(s.active.as_ref().unwrap().point, Stage::Press(_)));
        let elapsed = start.elapsed().as_millis();
        for stale in [capture, share] {
            assert_ne!(stale, press);
            approve(&mut s, stale);
            assert_eq!(press, pending(&s));
        }
        approve(&mut s, press);
        approve(&mut s, press);
        s.handle(next(&mut rx).await);
        assert!(s.active.is_none() && s.history.is_empty() && s.turn.results.is_empty());
        let mut success = 0;
        while let Ok(Message::Text(raw)) = out.try_recv() {
            let row: Value = serde_json::from_str(&raw).unwrap();
            if row["id"] == press && row["status"] == "done" {
                assert_eq!(row["detail"], "Fixture activated.");
                success += 1;
            }
        }
        assert_eq!(success, 1);
        println!("review_ms={elapsed} decisions=3 simulated_presses={success}");
    }

    #[tokio::test]
    async fn point_requires_three_single_use_reviews_and_keeps_the_image_private() {
        let (mut s, mut rx, mut out, mut requests) = setup(false, LOCATION).await;
        send(&mut s, PROMPT);
        let (capture, share) = reviewed(&mut s, &mut rx).await;
        assert!(requests.try_recv().is_err());
        approve(&mut s, share);
        approve(&mut s, share);
        s.handle(next(&mut rx).await);
        let body = requests.try_recv().unwrap();
        assert_eq!(body["rt_private_vision"], true);
        assert!(body.get("tools").is_none());
        assert_eq!(body["messages"].as_array().unwrap().len(), 2);
        let prompt = &body["messages"][1]["content"];
        assert!(prompt[1]["image_url"]["url"] == test_card());
        assert_eq!(prompt[0]["text"], PROMPT);
        let press = pending(&s);
        assert_ne!(press, share);
        assert_ne!(press, capture);
        for old in [share, capture] {
            approve(&mut s, old);
            assert_eq!(press, pending(&s));
        }
        assert!(s.active.as_ref().unwrap().point.is_press());
        assert!(s.turn.output.is_empty());
        approve(&mut s, press);
        approve(&mut s, press);
        s.handle(next(&mut rx).await);
        assert!(s.active.is_none() && s.history.is_empty() && s.turn.results.is_empty());
        assert!(rx.try_recv().is_err() && requests.try_recv().is_err());
        let mut ids = Vec::new();
        let mut success = 0;
        while let Ok(Message::Text(raw)) = out.try_recv() {
            let row: Value = serde_json::from_str(&raw).unwrap();
            if row["status"] == "approval" {
                ids.push(row["id"].as_u64().unwrap());
            }
            if row["id"] == press && row["status"] == "done" {
                assert_eq!(row["action"]["kind"], "press_visual");
                assert_eq!(row["detail"], "Fixture activated.");
                success += 1;
            }
            assert_eq!(
                raw.contains("data:image/"),
                row["id"] == share && row["status"] == "approval"
            );
            assert!(!raw.contains("point_2d"));
        }
        assert_eq!(ids, vec![capture, share, press]);
        assert_eq!(success, 1);
    }

    #[tokio::test]
    async fn point_mismatch_refusal_and_unavailable_mode_cannot_create_a_press() {
        for (prompt, answer) in [
            ("Click the Pause button on my screen.", LOCATION),
            (PROMPT, r#"{"point_2d":[99,98],"label":"Start timer"}"#),
            (PROMPT, r#"{"point_2d":[750,250],"label":"Delete"}"#),
            (PROMPT, r#"{"point_2d":[750,250],"label":"Another button"}"#),
            ("Click the green button on my screen.", LOCATION),
            ("Click the purple button on my screen.", LOCATION),
        ] {
            let (mut s, mut rx, mut out, _requests) = setup(false, answer).await;
            send(&mut s, prompt);
            let (_, share) = reviewed(&mut s, &mut rx).await;
            approve(&mut s, share);
            s.handle(next(&mut rx).await);
            assert!(s.active.is_none() && s.history.is_empty() && s.turn.results.is_empty());
            while let Ok(Message::Text(raw)) = out.try_recv() {
                assert!(!raw.contains("press_visual") && !raw.contains("Fixture activated"));
            }
        }
        let (mut s, mut rx, _out, mut requests) = setup(true, LOCATION).await;
        send(&mut s, PROMPT);
        assert!(s.active.is_none() && rx.try_recv().is_err() && requests.try_recv().is_err());
    }

    #[tokio::test]
    async fn point_stop_and_decline_invalidate_capture_share_and_activation() {
        for at in 0..5 {
            for stop in [true, false] {
                if !stop && at % 2 == 1 {
                    continue;
                }
                let (mut s, mut rx, mut out, mut requests) = setup(false, LOCATION).await;
                send(&mut s, PROMPT);
                let mut id = pending(&s);
                let mut held = None;
                for step in 0..at {
                    if step % 2 == 0 {
                        approve(&mut s, id);
                        held = Some(next(&mut rx).await);
                    } else {
                        s.handle(held.take().unwrap());
                        id = pending(&s);
                    }
                }
                if stop {
                    s.client(Client::Stop)
                } else {
                    s.client(Client::Approve { id, allow: false })
                }
                if let Some(late) = held {
                    s.handle(late)
                }
                approve(&mut s, id);
                assert!(s.active.is_none() && s.history.is_empty() && s.turn.results.is_empty());
                assert_eq!(requests.try_recv().is_ok(), at >= 3);
                while let Ok(Message::Text(raw)) = out.try_recv() {
                    assert!(!raw.contains("Fixture activated"));
                }
            }
        }
    }

    #[tokio::test]
    async fn point_cannot_trigger_a_split_task_tab_or_forecast() {
        for text in [
            "Click the blue button on my screen and check the weather in Austin.",
            "Open Chrome and click the blue button on my screen.",
            "Click the blue button on my screen and find the latest email from Jeff.",
        ] {
            let (mut s, mut rx, _out, mut requests) = setup(false, LOCATION).await;
            send(&mut s, text);
            assert!(s.active.is_none() && s.parallel.is_none() && s.mail.is_none());
            assert!(s.plan.is_none() && s.turn.forecast.is_none() && s.history.is_empty());
            assert!(rx.try_recv().is_err() && requests.try_recv().is_err());
        }
    }
}
