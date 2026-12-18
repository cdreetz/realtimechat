//! Early creation needs evidence of continued speech on the private link.
//! The launch and its placement are one host operation. A revised placement
//! must never create a second window or adopt the first window by name.

use super::*;
use crate::parallel::ChromeLead;
use rt_protocol::ChromeMode;

pub(super) const CHANGED: &str =
    "The window request changed. Chrome may already have opened. Check Chrome before asking again.";

pub(super) struct Observation {
    mode: ChromeMode,
    lead: ChromeLead,
    voiced_ms: usize,
    samples: usize,
}

impl Session {
    pub(super) fn confirm_new_window(
        &mut self,
        candidate: Option<(ChromeMode, ChromeLead)>,
    ) -> Option<ChromeMode> {
        // Consume every previous observation, including when this hypothesis
        // has no audio cursor, arrived after a pause or changed the target.
        let previous = self.turn.new_window_lead.take();
        let (mode, lead) = candidate?;
        if !self.cfg.remote
            || self.cfg.limited
            || (self.cfg.live && !cfg!(target_os = "macos"))
            || self.mic.is_none()
            || self.recovery.link != SpeechLink::Active
            || self.turn.waiting.is_some()
            || !self.turn.voice
            || self.turn.typed
            || self.turn.finalized
        {
            return None;
        }
        let samples = self.turn.decode_cutoff?;
        let voiced_ms = self.vad.active_decode_ms(samples)?;
        // Do not count a short clipped fragment as an entire multi-word
        // creation clause. Never join observations across long decode gaps.
        if samples < 24_000 || voiced_ms < 600 {
            return None;
        }
        if let Some(before) = previous {
            if samples <= before.samples || voiced_ms <= before.voiced_ms {
                return None;
            }
            if mode == before.mode
                && samples - before.samples <= 24_000 * 3 / 4
                && voiced_ms - before.voiced_ms >= 60
                && lead.extends(&before.lead)
            {
                return Some(mode);
            }
        }
        self.turn.new_window_lead = Some(Observation {
            mode,
            lead,
            voiced_ms,
            samples,
        });
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rt_protocol::Layout;

    const START: &str = "Open a new Chrome window on the left and explain gravity";
    const MORE: &str = "Open a new Chrome window on the left and explain gravity on Earth";
    const CHROME: &str = "Open a new Chrome window on the left.";
    const OTHER: &str = "Open a new Chrome window on the right and explain gravity on Earth";

    fn feed(s: &mut Session, frames: usize) {
        let frame: Vec<u8> = (0..FRAME_SAMPLES)
            .flat_map(|i| if i % 48 < 24 { 3000i16 } else { -3000i16 }.to_le_bytes())
            .collect();
        for _ in 0..frames {
            s.frame(&frame);
        }
    }

    async fn fixture(limited: bool) -> (Session, mpsc::Receiver<Message>, mpsc::Receiver<Audio>) {
        // The host is inaccessible even if a test fails during dispatch.
        let cfg = crate::transport_tests::fixture_with_mode(true, false, false, limited).await;
        cfg.lifetime.host.close();
        let (tx, _events) = mpsc::channel(64);
        let (out, messages) = mpsc::channel(128);
        let mut s = Session::new(cfg, tx, out);
        let (sender, frames) = mpsc::channel(256);
        s.mic = Some(Worker {
            sender,
            task: tokio::spawn(std::future::pending()),
        });
        feed(&mut s, 80);
        assert!(s.turn.voice);
        (s, messages, frames)
    }

    fn hypothesis(s: &mut Session, text: &str) {
        s.handle(Event::PrivatePartial {
            generation: s.asr_generation,
            text: text.to_owned(),
            decoded_samples: s.vad.segment_samples(),
        });
    }

    fn begin(s: &mut Session) -> u64 {
        hypothesis(s, START);
        assert!(s.parallel.is_none() && !s.turn.first_action);
        feed(s, 10);
        hypothesis(s, MORE);
        let op = s.parallel.as_ref().expect("continued speech required");
        assert!(op.early && !s.turn.finalized && s.plan.is_none());
        assert_eq!(
            op.action,
            Action::Chrome {
                mode: ChromeMode::NewWindowAt(Layout::Left)
            }
        );
        op.id
    }

    #[tokio::test]
    async fn a_pause_between_hypotheses_requires_two_fresh_observations() {
        for renewed in [false, true] {
            let (mut s, mut out, _frames) = fixture(false).await;
            hypothesis(&mut s, START);
            assert!(s.turn.new_window_lead.is_some());
            // No intervening hypothesis. The pause breaks continuity but
            // stays short of VAD End and within the decode spacing limit.
            for _ in 0..12 {
                s.frame(&[0u8; FRAME_SAMPLES * 2]);
            }
            feed(&mut s, 5);
            assert!(s.turn.voice && s.turn.waiting.is_none());
            hypothesis(&mut s, MORE);
            assert!(s.turn.new_window_lead.is_some());
            assert!(!s.turn.first_action && s.parallel.is_none() && s.active.is_none());

            let text = format!("{MORE} today");
            if renewed {
                feed(&mut s, 5);
                hypothesis(&mut s, &text);
                assert!(s.parallel.as_ref().unwrap().early);
            }
            s.transcript(text, true);
            let op = s.parallel.as_ref().unwrap();
            assert_eq!(op.early, renewed);
            assert_eq!(
                op.action,
                Action::Chrome {
                    mode: ChromeMode::NewWindowAt(Layout::Left)
                }
            );
            assert_eq!(s.turn.input, "explain gravity on Earth today");
            assert!(s.plan.is_some());
            let mut running = 0;
            while let Ok(Message::Text(message)) = out.try_recv() {
                let row: Value = serde_json::from_str(&message).unwrap();
                if row["type"] == "action" && row["status"] == "running" {
                    running += 1;
                }
            }
            assert_eq!(running, 1);
            s.client(Client::Stop);
        }
    }

    #[tokio::test]
    async fn fresh_private_voice_is_required_and_the_final_still_works() {
        for case in [
            "duplicate",
            "same_audio",
            "quiet",
            "old",
            "future",
            "far_apart",
            "changed",
            "other_stream",
            "limited",
            "no_mic",
            "retracted",
            "no_growth",
        ] {
            let (mut s, _out, _frames) = fixture(case == "limited").await;
            hypothesis(&mut s, START);
            match case {
                "same_audio" => (),
                "far_apart" => feed(&mut s, 40),
                "quiet" => {
                    for _ in 0..8 {
                        s.frame(&[0u8; FRAME_SAMPLES * 2]);
                    }
                }
                _ => feed(&mut s, 10),
            }
            match case {
                "duplicate" => hypothesis(&mut s, START),
                "old" | "future" => s.handle(Event::PrivatePartial {
                    generation: s.asr_generation,
                    text: MORE.into(),
                    decoded_samples: if case == "old" {
                        s.vad.segment_samples() - 19 * FRAME_SAMPLES
                    } else {
                        s.vad.segment_samples() + FRAME_SAMPLES
                    },
                }),
                "no_mic" => {
                    s.mic = None;
                    hypothesis(&mut s, MORE);
                }
                "other_stream" => s.transcript(MORE.into(), false),
                "changed" => hypothesis(&mut s, OTHER),
                "retracted" => {
                    hypothesis(&mut s, "Do not open Chrome.");
                    feed(&mut s, 10);
                    hypothesis(&mut s, MORE);
                }
                "no_growth" => hypothesis(
                    &mut s,
                    "Open a new Chrome window on the left and explain energy",
                ),
                _ => hypothesis(&mut s, MORE),
            }
            assert!(
                s.parallel.is_none() && s.active.is_none() && !s.turn.first_action,
                "{case}"
            );
            if case == "quiet" {
                s.transcript(MORE.into(), true);
                assert!(!s.parallel.as_ref().unwrap().early);
                assert!(s.plan.is_some());
            }
            s.client(Client::Stop);
        }
    }

    #[tokio::test]
    async fn exact_final_reuses_one_placement_and_only_real_receipts_authorize_followups() {
        for final_text in [CHROME, MORE] {
            for timing in ["before", "after", "failed", "expired", "stop", "revision"] {
                let (mut s, mut out, _frames) = fixture(false).await;
                let id = begin(&mut s);
                let receipt = || Event::Host {
                    id,
                    result: if timing == "failed" {
                        Err("Unverified window".into())
                    } else {
                        Ok("Opened once".into())
                    },
                };
                if matches!(timing, "before" | "expired" | "revision") {
                    s.handle(receipt());
                }
                if timing == "expired" {
                    s.clock -= Duration::from_secs(31);
                }
                if timing == "revision" {
                    hypothesis(&mut s, OTHER);
                }
                s.transcript(final_text.into(), true);
                if final_text == MORE {
                    assert_eq!(s.turn.input, "explain gravity on Earth");
                    let id = s.plan.as_ref().unwrap().0;
                    s.handle(Event::Model(Input::ModelText {
                        id,
                        text: "Gravity pulls us toward Earth.".into(),
                    }));
                    s.handle(Event::Model(Input::ModelDone { id, calls: vec![] }));
                }
                if timing == "stop" {
                    s.client(Client::Stop);
                }
                if matches!(timing, "after" | "failed" | "stop") {
                    s.handle(receipt());
                }
                assert!(s.parallel.is_none() && s.active.is_none());
                let mut running = 0;
                while let Ok(Message::Text(message)) = out.try_recv() {
                    let item: Value = serde_json::from_str(&message).unwrap();
                    if item["type"] == "action" && item["status"] == "running" {
                        assert_eq!(item["early"], true);
                        running += 1;
                    }
                }
                assert_eq!(running, 1);
                s.client(Client::Text {
                    text: "Move it right.".into(),
                    done: true,
                });
                if matches!(timing, "before" | "after") {
                    assert_eq!(
                        s.active.as_ref().unwrap().action,
                        Action::Chrome {
                            mode: ChromeMode::Follow(Layout::Right)
                        }
                    );
                } else {
                    assert!(
                        s.active.is_none() && s.parallel.is_none(),
                        "{timing} {final_text}"
                    );
                }
                s.client(Client::Stop);
            }
        }
    }

    #[tokio::test]
    async fn changed_final_never_creates_a_second_window_or_adopts_the_wrong_one() {
        for text in [
            OTHER,
            "Open a new Chrome window on the right.",
            "Open two new Chrome windows side by side.",
            "Open Chrome.",
            "Do not open Chrome.",
        ] {
            let (mut s, mut out, _frames) = fixture(false).await;
            let id = begin(&mut s);
            let flag = s.parallel.as_ref().unwrap().cancelled.clone();
            s.transcript(text.into(), true);
            assert!(flag.load(Ordering::Acquire));
            s.handle(Event::Host {
                id,
                result: Ok("Late window".into()),
            });
            assert!(s.active.is_none() && s.parallel.is_none(), "{text}");
            assert!(!s.turn.output.contains("Late window"));
            let mut running = 0;
            while let Ok(Message::Text(message)) = out.try_recv() {
                let msg: Value = serde_json::from_str(&message).unwrap();
                if msg["type"] == "action" && msg["status"] == "running" {
                    running += 1;
                }
            }
            assert_eq!(running, 1, "{text}");
            s.client(Client::Stop);
        }
    }
}
