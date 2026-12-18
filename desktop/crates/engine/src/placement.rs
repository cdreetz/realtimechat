//! Early placement after a verified launch. A repeated WebSocket message
//! alone cannot promote a preview. Require speech to keep advancing and
//! the same complete second instruction on three separate decodes.

use super::{
    intent,
    vad::{Vad, FRAME_MS, FRAME_SAMPLES},
    Action, Effect, Engine, Input, Phase,
};

mod endpoint;
pub(super) use endpoint::Endpoint;

#[derive(Clone, Copy)]
pub(super) struct Observation {
    first_ms: u64,
    last_ms: u64,
    first_voiced: usize,
    last_voiced: usize,
    first_audio: usize,
    last_audio: usize,
    has_pair: bool,
}

impl Observation {
    fn first(now: u64, voiced: usize, audio: usize) -> Self {
        Self {
            first_ms: now,
            last_ms: now,
            first_voiced: voiced,
            last_voiced: voiced,
            first_audio: audio,
            last_audio: audio,
            has_pair: false,
        }
    }

    fn fresh(&self, now: u64, voiced: usize, audio: usize) -> bool {
        (120..=360).contains(&now.saturating_sub(self.last_ms))
            && (120..=360).contains(&audio.saturating_sub(self.last_audio))
            && voiced.saturating_sub(self.last_voiced) >= 40
    }

    fn advance(&mut self, now: u64, voiced: usize, audio: usize) -> bool {
        // The private recognizer normally updates every 200 ms. Ignore
        // packet bursts, silence, sparse updates after a stall and resets.
        if !self.fresh(now, voiced, audio) {
            *self = Self::first(now, voiced, audio);
            return false;
        }
        // Slide by exactly one observation. Never accumulate the voiced
        // minimum across four or more individually weak updates.
        let confirmed = self.has_pair
            && (320..=660).contains(&(now - self.first_ms))
            && (320..=660).contains(&(audio - self.first_audio))
            && voiced - self.first_voiced >= 160;
        self.first_ms = self.last_ms;
        self.first_voiced = self.last_voiced;
        self.has_pair = true;
        self.last_ms = now;
        self.last_voiced = voiced;
        self.first_audio = self.last_audio;
        self.last_audio = audio;
        confirmed
    }
}

impl Engine {
    /// Feed a complete current hypothesis from private speech recognition
    /// with the corresponding local audio detector. Never use for a draft,
    /// a reconstructed desktop prefix or an already committed utterance.
    pub fn private_speech_partial(
        &mut self,
        text: String,
        now: u64,
        vad: &Vad,
        decoded_samples: usize,
    ) -> Vec<Effect> {
        let prior = self.turn.placement;
        let endpoint = self.chrome_observation(&text, now, vad, decoded_samples);
        let mut out = self.push(
            Input::Transcript {
                text,
                is_final: false,
            },
            now,
        );
        if self.turn.phase == Phase::Listening && !self.pending_chrome_endpoint() {
            self.turn.chrome_endpoint = endpoint;
        }
        let t = &self.turn;
        if t.placement_revised
            || !t.voice
            || t.phase != Phase::Listening
            || self.limited
            || !vad.speaking()
            || vad.quiet_ms() >= 140
            || !t.intent.complete
            || t.intent.question.is_some()
            || t.active.is_some()
            || t.plan.is_some()
            || !t.pending.is_empty()
        {
            return out;
        }
        let [Action::OpenApp { app }, placement @ Action::SnapWindow { app: same, layout }] =
            t.intent.actions.as_slice()
        else {
            return out;
        };
        if app != same
            || self.confirmed_prefix(&t.intent.actions) != Some(1)
            || !t.window_result().is_some_and(|r| {
                r.source.is_some()
                    && r.target == intent::WindowRef::App(*app)
                    && now.checked_sub(r.at).is_some_and(|age| age <= 4000)
            })
        {
            return out;
        }
        let Some(voiced) = vad.decoded_voice_ms(decoded_samples) else {
            return out;
        };
        let audio = decoded_samples / FRAME_SAMPLES * FRAME_MS;
        let Some(mut observation) = prior else {
            // Match the full original request. No inferred app, quoted
            // launch, shorthand layout, revision or incomplete connector.
            let Some(body) = t.text.strip_suffix('.') else {
                return out;
            };
            if intent::launch_placement(body) == Some((*app, *layout)) {
                let lower = body.to_ascii_lowercase();
                if [
                    " and move it ",
                    " then move it ",
                    " and put it ",
                    " and snap it ",
                ]
                .iter()
                .any(|p| lower.contains(p))
                {
                    self.turn.placement_observed = true;
                    self.turn.placement = Some(Observation::first(now, voiced, audio));
                }
            }
            return out;
        };
        if observation.advance(now, voiced, audio) {
            self.turn.pending.push_back(placement.clone());
            self.advance(&mut out);
        } else {
            self.turn.placement = Some(observation);
        }
        out
    }
}
