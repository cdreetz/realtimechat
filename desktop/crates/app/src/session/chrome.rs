//! Early creation and mail-related activation require continued private speech.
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

// An earlier hypothesis can contain a veto or an explicit request for
// a different layout. Remember just this constraint until the turn ends.
// It can only defer creation to the final, never grant early authority.
#[derive(Default)]
pub(super) struct CreationHistory {
    pair: Option<bool>,
    layout: Option<ChromeMode>,
    blocked: bool,
}

impl CreationHistory {
    pub(super) fn vetoed(&self) -> bool {
        self.blocked
    }

    pub(super) fn observe(&mut self, text: &str) {
        if self.blocked {
            return;
        }
        if veto(text, true) {
            self.blocked = true;
            return;
        }
        let first = crate::parallel::clauses(text)
            .next()
            .map_or(text, |p| p.first);
        let command = first
            .trim()
            .trim_end_matches(['.', ',', '!', '?'])
            .to_ascii_lowercase();
        let mut words = command.split_ascii_whitespace();
        let count = match (words.next(), words.next(), words.next()) {
            (Some("open"), Some("a" | "one" | "1"), Some("new")) => false,
            (Some("open"), Some("two" | "2"), Some("new")) => true,
            _ => return,
        };
        if self.pair.replace(count).is_some_and(|prior| prior != count) {
            self.blocked = true;
        }
        if let Some(mode @ (ChromeMode::Pair | ChromeMode::NewWindowAt(_))) =
            rt_engine::chrome_request(&command)
        {
            self.blocked |= self.layout.replace(mode).is_some_and(|prior| prior != mode);
        }
    }
}

// A later ASR revision may drop the negation or report entirely. An
// unambiguous final can still be handled by the ordinary, reviewed route.
pub(super) fn vetoed(text: &str) -> bool {
    veto(text, false)
}

fn veto(text: &str, creation: bool) -> bool {
    if text.len() > 768
        || text.contains(char::is_control)
        || text.contains(['"', '“', '”', '‘', '`'])
    {
        return true;
    }
    let lower = text.to_ascii_lowercase();
    let words: Vec<_> = lower
        .split(|c: char| !c.is_alphanumeric() && !matches!(c, '\'' | '’'))
        .filter(|word| !word.is_empty())
        .collect();
    let mut second = false;
    rt_engine::retracts_or_reports(&words)
        || words.iter().any(|&w| {
            second |= matches!(w, "and" | "also" | "meanwhile");
            w.ends_with(['\'', '’'])
                || (creation
                    && matches!(
                        w,
                        "desktop"
                            | "spaces"
                            | "minimize"
                            | "minimise"
                            | "switch"
                            | "assuming"
                            | "provided"
                            | "depending"
                            | "otherwise"
                            | "whether"
                            | "once"
                    ))
                || (rt_engine::blocks_command(w)
                    && !(creation && second && matches!(w, "how" | "explain" | "would")))
        })
}

impl Session {
    pub(super) fn confirm_private_chrome(
        &mut self,
        candidate: Option<(ChromeMode, ChromeLead)>,
    ) -> Option<ChromeMode> {
        // Consume every previous observation, including when this hypothesis
        // has no audio cursor, arrived after a pause or changed the target.
        let previous = self.turn.private_chrome_lead.take();
        let (mode, lead) = candidate?;
        if !self.cfg.remote
            || (self.cfg.limited && mode != ChromeMode::Open)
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
        self.turn.private_chrome_lead = Some(Observation {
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
    const PAIR: &str = "Open two new Chrome windows side by side.";
    const TWO: &str = "Open two new Chrome windows side by side and explain gravity";
    const BOTH: &str = "Open two new Chrome windows side by side and explain gravity on Earth";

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

    const MAIL: &str = "Hey can you open Chrome and go to my email";
    const SEARCH: &str = "Hey can you open Chrome and go to my email and find the last email";
    const MIXED: &str = "Hey can you open Chrome and go to my email and find the last email from Jeff so I can write a response. Also can you check on the weather in Texas this weekend?";

    fn mail_begin(s: &mut Session) -> u64 {
        hypothesis(s, MAIL);
        assert!(s.parallel.is_none() && s.plan.is_none());
        feed(s, 10);
        hypothesis(s, SEARCH);
        let op = s.parallel.as_ref().expect("early plain activation");
        assert!(op.early && !s.turn.finalized);
        assert_eq!(
            op.action,
            Action::Chrome {
                mode: ChromeMode::Open
            }
        );
        op.id
    }

    #[tokio::test]
    async fn mail_chrome_opens_once_without_early_review_forecast_or_sender_disclosure() {
        for case in ["early", "delayed", "failed"] {
            let (mut s, mut out, _frames) = fixture(case == "delayed").await;
            let id = mail_begin(&mut s);
            let result = || Event::Host {
                id,
                result: if case == "failed" {
                    Err("Activation failed".into())
                } else {
                    Ok("Opened once".into())
                },
            };
            if case != "delayed" {
                s.handle(result());
            }
            for text in [MIXED.split_once(" Also").unwrap().0, MIXED] {
                feed(&mut s, 10);
                hypothesis(&mut s, text);
                s.clock -= Duration::from_secs(1);
                s.drive(Input::Tick);
                assert!(s.plan.is_none() && s.mail.is_none() && s.turn.forecast.is_none());
            }
            s.transcript(MIXED.into(), true);
            let forecast = s.turn.forecast.as_ref().unwrap().id;
            s.handle(Event::LocalAnswer {
                id: forecast,
                text: "Forecast details.".into(),
                speech: None,
                available: true,
            });
            assert_eq!(s.turn.output, "Forecast details.");
            if case == "delayed" {
                assert_eq!(s.parallel.as_ref().unwrap().id, id);
                s.handle(result());
            }
            assert!(s.engine.private_input() && s.history.is_empty() && s.plan.is_none());
            let mut launches = 0;
            let mut reviews = 0;
            let mut committed = false;
            while let Ok(Message::Text(message)) = out.try_recv() {
                let row: Value = serde_json::from_str(&message).unwrap();
                if row["type"] == "transcript" {
                    committed = row["final"] == true;
                    continue;
                }
                assert!(!message.to_ascii_lowercase().contains("jeff"));
                if row["type"] != "action" {
                    continue;
                }
                match row["action"]["kind"].as_str().unwrap() {
                    "chrome" => {
                        assert_eq!(row["early"], true);
                        assert_ne!(row["status"], "cancelled");
                        if row["status"] == "running" {
                            assert!(!committed);
                            launches += 1;
                        }
                    }
                    "gmail_search" => {
                        assert!(committed && row["status"] == "done");
                        reviews += 1;
                    }
                    "forecast" => assert!(committed),
                    other => panic!("unexpected {other}"),
                }
            }
            assert_eq!((launches, reviews), (1, 1));
        }
    }

    #[tokio::test]
    async fn mail_chrome_restarts_evidence_after_an_unstable_search_noun() {
        let (mut s, _out, _frames) = fixture(true).await;
        for tail in [
            "",
            " and find my email?",
            " and find",
            " and find the last one?",
            " and find the last",
        ] {
            hypothesis(&mut s, &format!("{MAIL}{tail}"));
            assert!(s.turn.mail_context && !s.turn.mail_revised, "{tail}");
            assert!(s.parallel.is_none() && s.plan.is_none() && s.mail.is_none());
            if tail.ends_with('?') {
                assert!(s.turn.private_chrome_lead.is_none());
            }
            feed(&mut s, 10);
        }
        hypothesis(&mut s, SEARCH);
        let op = s.parallel.as_ref().unwrap();
        assert!(op.early && !s.turn.finalized && s.plan.is_none() && s.mail.is_none());
        assert_eq!(
            op.action,
            Action::Chrome {
                mode: ChromeMode::Open
            }
        );
        s.client(Client::Stop);
    }

    #[tokio::test]
    async fn mail_chrome_privacy_starts_before_a_valid_launch_prefix() {
        for initial in [
            "Open Chrome and go to my email and find the last email from Jeff one",
            "Find the last email from Jeff.",
            "Check my e-mail for Jeff.",
        ] {
            for replacement in [
                "Explain Jeff.",
                "Open Chrome and explain Jeff.",
                "Work in the background on researching Jeff.",
            ] {
                let (mut s, mut out, _frames) = fixture(false).await;
                hypothesis(&mut s, initial);
                assert!(s.turn.mail_private && !s.turn.mail_context, "{initial}");
                for text in [
                    replacement.to_owned(),
                    format!("{} today", replacement.trim_end_matches('.')),
                ] {
                    feed(&mut s, 10);
                    hypothesis(&mut s, &text);
                    s.clock -= Duration::from_secs(1);
                    s.drive(Input::Tick);
                    assert!(s.plan.is_none() && s.parallel.is_none() && s.active.is_none());
                }
                s.transcript(replacement.into(), true);
                assert!(
                    s.turn.output.contains("Gmail sender search"),
                    "{replacement}"
                );
                assert!(s.history.is_empty() && s.plan.is_none() && s.mail.is_none());
                assert!(s.active.is_none() && s.parallel.is_none() && s.turn.forecast.is_none());
                while let Ok(Message::Text(message)) = out.try_recv() {
                    let row: Value = serde_json::from_str(&message).unwrap();
                    assert!(!matches!(row["type"].as_str(), Some("error" | "action")));
                    if row["type"] != "transcript" {
                        assert!(!message.contains("Jeff"));
                    }
                }
                s.client(Client::Stop);
            }
        }
    }

    #[tokio::test]
    async fn mail_chrome_privacy_is_not_evidence_or_a_correction_veto() {
        for case in ["private", "final", "stop"] {
            let (mut s, _out, _frames) = fixture(false).await;
            hypothesis(&mut s, "Hey can you open Chrome and go to my e-mail");
            assert!(s.turn.mail_private && !s.turn.mail_context && !s.turn.mail_revised);
            assert!(s.turn.private_chrome_lead.is_none());
            feed(&mut s, 10);
            match case {
                "private" => {
                    mail_begin(&mut s);
                }
                "final" => {
                    s.transcript(format!("{SEARCH} from Jeff."), true);
                    assert!(!s.parallel.as_ref().unwrap().early);
                    assert!(s.plan.is_none() && s.history.is_empty());
                }
                _ => {
                    hypothesis(&mut s, "Stop.");
                    assert!(s.mic.is_none() && !s.turn.mail_private && !s.turn.voice);
                    assert!(s.parallel.is_none() && s.mail.is_none() && s.plan.is_none());
                }
            }
            s.client(Client::Stop);
        }
    }

    #[tokio::test]
    async fn mail_chrome_cannot_rearm_after_a_changed_request() {
        for change in [
            "Don't open Chrome and go to my email and find the last one?",
            "Open Safari and go to my email and find my email?",
            "Open Chrome and go to my email and find the last file",
            "Open Chrome and go to my email and find the last one instead",
            "Open Chrome and go to my email and find the last one if possible",
            "Open Chrome and go to my email and delete the last one",
            "She said open Chrome and go to my email and find my email",
            "Open Chrome and go to my email and find the last email from Jeff one",
        ] {
            let (mut s, _out, _frames) = fixture(false).await;
            hypothesis(&mut s, MAIL);
            for text in [change, MAIL, SEARCH] {
                feed(&mut s, 10);
                hypothesis(&mut s, text);
                assert!(s.turn.mail_context && s.turn.mail_revised, "{change}");
                assert!(s.parallel.is_none() && s.plan.is_none() && s.mail.is_none());
            }
            s.client(Client::Stop);
        }
    }

    #[tokio::test]
    async fn mail_chrome_requires_private_growth_and_falls_back_only_on_valid_final() {
        for case in [
            "same_audio",
            "duplicate",
            "legacy",
            "retraction",
            "paused",
            "different",
        ] {
            let (mut s, _out, _frames) = fixture(false).await;
            if case == "retraction" {
                hypothesis(&mut s, "Do not open Chrome.");
                feed(&mut s, 10);
            }
            hypothesis(&mut s, MAIL);
            if case == "paused" {
                for _ in 0..10 {
                    s.frame(&[0; FRAME_SAMPLES * 2]);
                }
            }
            if case != "same_audio" {
                feed(&mut s, 10);
            }
            match case {
                "duplicate" => hypothesis(&mut s, MAIL),
                "legacy" => s.transcript(SEARCH.into(), false),
                "different" => hypothesis(&mut s, "Launch Chrome and find the latest email"),
                _ => hypothesis(&mut s, SEARCH),
            }
            assert!(
                s.parallel.is_none() && !s.turn.first_action && s.plan.is_none(),
                "{case}"
            );
            s.transcript(MIXED.into(), true);
            let op = s.parallel.as_ref().expect("final activation");
            assert!(
                !op.early
                    && op.action
                        == (Action::Chrome {
                            mode: ChromeMode::Open
                        })
            );
            assert!(s.turn.forecast.is_some() && s.plan.is_none());
            s.client(Client::Stop);
        }
    }

    #[tokio::test]
    async fn mail_chrome_never_uses_a_rewritten_negation_quote_or_condition_as_growth() {
        for prefix in [
            "Don't open Chrome.",
            "I can't open Chrome.",
            "Don’t open Chrome.",
            "I can’t open Chrome.",
            "Don t open Chrome.",
            "\"Open Chrome\"",
            "'Open Chrome'",
            "“If I ask, open Chrome.”",
            "Open Chrome if I ask.",
        ] {
            let (mut s, _out, _frames) = fixture(false).await;
            hypothesis(&mut s, prefix);
            assert!(s.turn.mail_revised, "{prefix}");
            for text in [MAIL, SEARCH] {
                feed(&mut s, 10);
                hypothesis(&mut s, text);
                assert!(!s.turn.first_action && s.parallel.is_none(), "{prefix}");
            }
            s.client(Client::Stop);
        }
    }

    #[tokio::test]
    async fn mail_chrome_revokes_pending_activation_and_never_sends_rewrites_to_chat() {
        for changed in [
            "Stop.",
            "disconnect",
            "Do not open Chrome and find the last email from Jeff.",
            "Instead, explain Jeff.",
            "Work in the background on researching Jeff.",
            "Open Calculator and explain Jeff.",
        ] {
            let (mut s, _out, _frames) = fixture(false).await;
            let id = mail_begin(&mut s);
            let flag = s.parallel.as_ref().unwrap().cancelled.clone();
            if changed == "disconnect" {
                s.disconnect();
            } else {
                hypothesis(&mut s, changed);
                s.clock -= Duration::from_secs(1);
                s.drive(Input::Tick);
                if s.turn.voice {
                    s.transcript(changed.into(), true);
                }
            }
            assert!(flag.load(Ordering::Acquire), "{changed}");
            s.handle(Event::Host {
                id,
                result: Ok("Stale".into()),
            });
            assert!(s.parallel.is_none() && s.active.is_none() && s.mail.is_none());
            assert!(s.plan.is_none() && s.turn.forecast.is_none() && s.history.is_empty());
            assert!(!s.turn.output.contains("Stale"));
        }
    }

    #[tokio::test]
    async fn a_pause_between_hypotheses_requires_two_fresh_observations() {
        for renewed in [false, true] {
            let (mut s, mut out, _frames) = fixture(false).await;
            hypothesis(&mut s, START);
            assert!(s.turn.private_chrome_lead.is_some());
            // No intervening hypothesis. The pause breaks continuity but
            // stays short of VAD End and within the decode spacing limit.
            for _ in 0..12 {
                s.frame(&[0u8; FRAME_SAMPLES * 2]);
            }
            feed(&mut s, 5);
            assert!(s.turn.voice && s.turn.waiting.is_none());
            hypothesis(&mut s, MORE);
            assert!(s.turn.private_chrome_lead.is_some());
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

    fn begin_pair(s: &mut Session) -> u64 {
        hypothesis(s, TWO);
        assert!(s.parallel.is_none() && !s.turn.first_action);
        feed(s, 10);
        hypothesis(s, BOTH);
        let op = s.parallel.as_ref().expect("two growing private decodes");
        assert!(op.early && !s.turn.finalized && s.plan.is_none());
        assert_eq!(
            op.action,
            Action::Chrome {
                mode: ChromeMode::Pair
            }
        );
        op.id
    }

    #[tokio::test]
    async fn brief_launch_rewrites_never_plan_before_the_pair_question() {
        // The shifted recording retained only the shapes "open [?].",
        // "Open [?] [?].", "[?], [?].". Exercise distinct replacements
        // and a duplicate, giving every observation ample time to speculate.
        for rewrite in ["Amber, amber.", "Amber, violet."] {
            let (mut s, mut out, _frames) = fixture(false).await;
            for text in ["open amber.", "Open amber violet.", rewrite, rewrite] {
                hypothesis(&mut s, text);
                s.clock -= Duration::from_millis(600);
                s.drive(Input::Tick);
                assert_eq!(s.turn.input, text);
                assert!(s.plan.is_none() && s.active.is_none() && s.parallel.is_none());
                assert_eq!(s.engine.stats().speculations, 0);
                feed(&mut s, 10);
            }
            let id = begin_pair(&mut s);
            s.handle(Event::Host {
                id,
                result: Ok("Tiled once".into()),
            });
            s.transcript(BOTH.into(), true);
            assert!(s.turn.question_only && s.plan.is_some());
            assert_eq!(s.turn.input, "explain gravity on Earth");
            assert!(s.turn.results.is_empty() && s.history.is_empty());
            let mut launches = 0;
            let mut requests = 0;
            while let Ok(Message::Text(raw)) = out.try_recv() {
                let item: Value = serde_json::from_str(&raw).unwrap();
                if item["type"] == "action" && item["status"] == "running" {
                    launches += 1;
                    assert_eq!(item["action"]["mode"], "pair");
                    assert_eq!(item["early"], true);
                }
                if item["type"] == "metric" && item["label"] == "Model start" {
                    requests += 1;
                }
            }
            assert_eq!((launches, requests), (1, 1));
            s.client(Client::Stop);
        }
    }

    #[tokio::test]
    async fn short_launch_hold_releases_for_chat_finals_and_stop() {
        for (prefix, chat) in [
            (None, "Explain gravity."),
            (Some("Open amber."), "Explain gravity."),
            (Some("Launch amber."), "Tell me a story."),
        ] {
            let (mut s, _out, _frames) = fixture(false).await;
            if let Some(text) = prefix {
                hypothesis(&mut s, text);
                assert!(s.turn.launch_fragment);
                feed(&mut s, 10);
            }
            hypothesis(&mut s, chat);
            s.clock -= Duration::from_secs(1);
            s.drive(Input::Tick);
            assert!(s.plan.is_some() && !s.turn.launch_fragment, "{chat}");
            assert_eq!(s.engine.stats().speculations, 1);
            s.transcript(chat.into(), true);
            assert_eq!(s.engine.stats().reused, 1);
            s.client(Client::Stop);
        }
        let (mut s, _out, _frames) = fixture(false).await;
        hypothesis(&mut s, "Open amber.");
        hypothesis(&mut s, "Amber violet.");
        assert!(s.turn.launch_fragment);
        s.transcript("Explain gravity.".into(), true);
        assert!(!s.turn.launch_fragment && s.plan.is_some());
        s.client(Client::Stop);

        let (mut s, _out, _frames) = fixture(false).await;
        hypothesis(&mut s, "Open amber.");
        hypothesis(&mut s, "Stop.");
        assert!(!s.turn.launch_fragment && s.mic.is_none() && s.plan.is_none());
    }

    #[tokio::test]
    async fn pair_is_one_operation_in_either_receipt_order_and_never_a_pronoun_target() {
        for text in [PAIR, BOTH] {
            for timing in ["before", "after", "failure"] {
                let (mut s, mut out, _frames) = fixture(false).await;
                let id = begin_pair(&mut s);
                let result = Event::Host {
                    id,
                    result: if timing == "failure" {
                        Err("Could not tile".into())
                    } else {
                        Ok("Tiled once".into())
                    },
                };
                let mut receipt = Some(result);
                if timing == "before" {
                    s.handle(receipt.take().unwrap());
                }
                s.transcript(text.into(), true);
                if text == BOTH {
                    assert!(s.turn.question_only);
                    assert_eq!(s.turn.input, "explain gravity on Earth");
                    let id = s.plan.as_ref().unwrap().0;
                    s.handle(Event::Model(Input::ModelText {
                        id,
                        text: "Earth pulls objects toward it.".into(),
                    }));
                    s.handle(Event::Model(Input::ModelDone { id, calls: vec![] }));
                    if timing != "before" {
                        assert!(s.parallel.is_some());
                    }
                }
                if let Some(event) = receipt {
                    s.handle(event);
                }
                assert!(s.parallel.is_none() && s.active.is_none());
                s.client(Client::Text {
                    text: "Move it right.".into(),
                    done: true,
                });
                assert!(
                    s.active.is_none() && s.parallel.is_none(),
                    "{timing} {text}"
                );
                let mut running = 0;
                while let Ok(Message::Text(message)) = out.try_recv() {
                    let item: Value = serde_json::from_str(&message).unwrap();
                    if item["type"] == "action" && item["status"] == "running" {
                        assert_eq!(item["early"], true);
                        running += 1;
                    }
                }
                assert_eq!(running, 1);
                s.client(Client::Stop);
            }
        }
    }

    #[tokio::test]
    async fn interrupted_pair_never_reopens_even_if_recognition_oscillates() {
        for correction in [
            None,
            Some(OTHER),
            Some("Actually, don't."),
            Some("Open Chrome."),
        ] {
            let (mut s, mut out, _frames) = fixture(false).await;
            let id = begin_pair(&mut s);
            let flag = s.parallel.as_ref().unwrap().cancelled.clone();
            if let Some(partial) = correction {
                feed(&mut s, 10);
                hypothesis(&mut s, partial);
                s.transcript(BOTH.into(), true);
            } else {
                s.client(Client::Stop);
            }
            assert!(flag.load(Ordering::Acquire));
            s.handle(Event::Host {
                id,
                result: Ok("Late pair".into()),
            });
            assert!(s.parallel.is_none() && s.active.is_none());
            let mut running = 0;
            while let Ok(Message::Text(message)) = out.try_recv() {
                let item: Value = serde_json::from_str(&message).unwrap();
                assert!(!message.contains("Late pair"));
                if item["type"] == "action" && item["status"] == "running" {
                    running += 1;
                }
            }
            assert_eq!(running, 1);
            s.client(Client::Stop);
        }
    }

    #[tokio::test]
    async fn creation_veto_survives_two_later_growing_hypotheses_for_the_turn() {
        for (first, second) in [(TWO, BOTH), (START, MORE)] {
            for previous in [
                "Do not open Chrome",
                "I said open Chrome",
                "Open Chrome if possible",
                "Go to Mac desktop two",
                "Minimize my windows",
                "“Open Chrome”",
                "Actually, wait",
                if first == TWO { START } else { TWO },
                if first == TWO {
                    "Open a new Chrome"
                } else {
                    OTHER
                },
            ] {
                let (mut s, _out, _frames) = fixture(false).await;
                hypothesis(&mut s, previous);
                feed(&mut s, 10);
                hypothesis(&mut s, first);
                feed(&mut s, 10);
                hypothesis(&mut s, second);
                assert!(
                    s.parallel.is_none() && !s.turn.first_action,
                    "{previous} to {second}"
                );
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
