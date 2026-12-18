//! Only a verified, immediately preceding Chrome window can be moved at
//! local speech end. The host still has to claim the exact native receipt.

use super::{intent, Action, Effect, Engine, Observation, Phase, Vad, FRAME_MS, FRAME_SAMPLES};
use crate::{WindowSource, WINDOW_REFERENCE_MS};
use rt_protocol::{ChromeMode, Layout};

#[derive(Clone, Copy, Default)]
pub(crate) enum Endpoint {
    #[default]
    Prefix,
    Observed {
        segment: u64,
        layout: Layout,
        timing: Observation,
        samples: usize,
        confirmed: bool,
    },
    Blocked,
    Dispatched {
        layout: Layout,
        disputed: bool,
    },
}

fn direction(text: &str) -> Option<Layout> {
    let body = text.strip_suffix(['.', '!']).unwrap_or(text);
    if body.eq_ignore_ascii_case("move it right") {
        Some(Layout::Right)
    } else if body.eq_ignore_ascii_case("move it left") {
        Some(Layout::Left)
    } else {
        None
    }
}

impl Engine {
    /// For an optional native preflight before endpoint dispatch. Once
    /// dispatched, only placement_source for the active action is valid.
    pub fn previous_chrome_source(&self) -> Option<WindowSource> {
        self.turn
            .previous_window
            .filter(|r| r.target == intent::WindowRef::Chrome)?
            .source
    }

    pub fn pending_chrome_endpoint(&self) -> bool {
        matches!(self.turn.chrome_endpoint, Endpoint::Dispatched { .. })
    }

    /// Call for a routed partial that bypasses private_speech_partial.
    /// Never erase a dispatched operation's final-transcript fence.
    pub fn invalidate_chrome_endpoint(&mut self) {
        if !self.pending_chrome_endpoint() {
            self.turn.chrome_endpoint = Endpoint::Blocked;
        }
    }

    fn eligible_chrome_followup(&self, now: u64) -> bool {
        let t = &self.turn;
        t.phase == Phase::Listening
            && t.voice
            && (!self.live || (self.mac_tools && !self.limited))
            && t.attempted.is_empty()
            && t.active.is_none()
            && t.withdrawn.is_none()
            && t.pending.is_empty()
            && t.plan.is_none()
            && !t.failed
            && self.previous_chrome_source().is_some()
            && t.previous_window
                .and_then(|r| now.checked_sub(r.at))
                .is_some_and(|age| age <= WINDOW_REFERENCE_MS)
    }

    pub(super) fn chrome_observation(
        &self,
        text: &str,
        now: u64,
        vad: &Vad,
        samples: usize,
    ) -> Endpoint {
        let prior = self.turn.chrome_endpoint;
        if !self.eligible_chrome_followup(now)
            || !vad.speaking()
            || matches!(prior, Endpoint::Blocked | Endpoint::Dispatched { .. })
        {
            return Endpoint::Blocked;
        }
        let Some(layout) = direction(text) else {
            let body = text.strip_suffix('.').unwrap_or(text);
            return if matches!(prior, Endpoint::Prefix)
                && (body.eq_ignore_ascii_case("move") || body.eq_ignore_ascii_case("move it"))
            {
                Endpoint::Prefix
            } else {
                Endpoint::Blocked
            };
        };
        // A late result can arrive after substantial quiet. Require voice
        // at the decoded cutoff, then verify the true tail at VAD End.
        let Some(voiced) = vad.decoded_voice_ms(samples) else {
            return Endpoint::Blocked;
        };
        let audio = samples / FRAME_SAMPLES * FRAME_MS;
        let (timing, confirmed) = match prior {
            Endpoint::Prefix if audio >= 600 && voiced >= 280 => {
                (Observation::first(now, voiced, audio), false)
            }
            Endpoint::Observed {
                segment,
                mut timing,
                ..
            } if segment == vad.segment()
                && text == self.turn.text
                && timing.fresh(now, voiced, audio) =>
            {
                let confirmed = timing.advance(now, voiced, audio);
                (timing, confirmed)
            }
            _ => return Endpoint::Blocked,
        };
        Endpoint::Observed {
            segment: vad.segment(),
            layout,
            samples,
            timing,
            confirmed,
        }
    }

    /// Call only on the normal End frame of an eligible private capture.
    /// The exact transcript must agree again before any answer is released.
    pub fn private_chrome_endpoint(&mut self, now_ms: u64, vad: &Vad) -> Vec<Effect> {
        let mut out = Vec::new();
        let Endpoint::Observed {
            segment,
            layout,
            timing,
            samples,
            confirmed: true,
        } = self.turn.chrome_endpoint
        else {
            return out;
        };
        if !self.eligible_chrome_followup(now_ms)
            || !vad.covers_endpoint(segment, samples)
            || !now_ms
                .checked_sub(timing.last_ms)
                .is_some_and(|ms| ms <= 480)
        {
            return out;
        }
        let intent = intent::parse(&self.turn.text, true, true, Some(intent::WindowRef::Chrome));
        let action = Action::Chrome {
            mode: ChromeMode::Follow(layout),
        };
        if intent.complete && intent.previous_app && intent.actions == [action.clone()] {
            self.private_input = true;
            self.turn.chrome_endpoint = Endpoint::Dispatched {
                layout,
                disputed: false,
            };
            self.turn.intent = intent;
            self.turn.pending.push_back(action);
            self.advance(&mut out);
        }
        out
    }

    pub(crate) fn resolve_chrome_endpoint(
        &mut self,
        text: &str,
        done: bool,
        out: &mut Vec<Effect>,
    ) {
        let Endpoint::Dispatched { layout, disputed } = self.turn.chrome_endpoint else {
            return;
        };
        if !disputed && direction(text) == Some(layout) {
            if done {
                self.turn.chrome_endpoint = Endpoint::Blocked;
                self.turn.phase = Phase::Committed;
                self.advance(out);
            }
            return;
        }
        if let Some(id) = self.turn.active.take() {
            out.push(Effect::CancelAction { id });
        }
        self.turn.chrome_endpoint = Endpoint::Dispatched {
            layout,
            disputed: true,
        };
        if done {
            self.parallel_window = None;
            self.recent_window = None;
            let message = if self.live {
                "The request changed. Chrome may already have moved. Check its position before asking again."
            } else {
                "The request changed. The earlier Chrome placement was only a preview."
            };
            out.push(Effect::Error {
                message: message.into(),
            });
            self.finish(out);
        }
    }
}
