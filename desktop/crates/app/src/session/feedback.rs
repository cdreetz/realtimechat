//! Residual echo guard for the 24 kHz duplex stream. WebKit requests
//! device AEC, but microphone input can still contain our own reply.
//! Store only a bounded, downsampled output reference. No mic history.
use rt_engine::vad::FRAME_SAMPLES;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

const STRIDE: usize = 6;
const RATE: usize = 24_000 / STRIDE;
const WIDTH: usize = FRAME_SAMPLES / STRIDE;
const LAG: Duration = Duration::from_millis(600);
const LEAD: usize = RATE * 80 / 1000;
// The Web Audio player rejects more than 30 s of queued audio.
const CAP: usize = 31 * RATE;

#[derive(Default)]
pub(super) struct Playback {
    samples: VecDeque<f32>,
    sum: i32,
    count: usize,
    until: Option<Instant>,
}

fn samples(time: Duration) -> usize {
    (time.as_micros() * RATE as u128 / 1_000_000) as usize
}

impl Playback {
    fn advance(&mut self, now: Instant) -> Option<usize> {
        let end = self.until?;
        if now.saturating_duration_since(end) > LAG {
            *self = Self::default();
            return None;
        }
        let queued = samples(end.saturating_duration_since(now));
        let old = self.samples.len().saturating_sub(queued + samples(LAG));
        self.samples.drain(..old);
        Some(queued)
    }

    pub(super) fn sent(&mut self, chunk: &[u8], now: Instant) {
        self.advance(now);
        let end = self.until.unwrap_or(now);
        if now > end {
            let missing = samples(now - end);
            self.samples
                .resize((self.samples.len() + missing).min(CAP), 0.);
            self.count = 0;
            self.sum = 0;
        }
        // A malformed provider cannot grow this queue without bound.
        let room = (CAP - self.samples.len()) * STRIDE - self.count;
        let length = (chunk.len() / 2).min(room);
        for pair in chunk[..2 * length].chunks_exact(2) {
            self.sum += i16::from_le_bytes([pair[0], pair[1]]) as i32;
            self.count += 1;
            if self.count == STRIDE {
                self.samples.push_back(self.sum as f32 / STRIDE as f32);
                self.count = 0;
                self.sum = 0;
            }
        }
        self.until = Some(end.max(now) + Duration::from_secs_f64(length as f64 / 24_000.));
    }

    /// Replace only a strongly correlated frame, preserving the PCM
    /// timeline and normal barge-in for independent speech. Never search
    /// seconds of queued future output for an accidental correlation.
    pub(super) fn filter(&mut self, frame: &mut [i16; FRAME_SAMPLES], now: Instant) -> bool {
        let Some(queued) = self.advance(now) else {
            return false;
        };
        let available = self
            .samples
            .len()
            .saturating_sub(queued.saturating_sub(LEAD));
        let reference = &self.samples.make_contiguous()[..available];
        if reference.len() >= WIDTH && matches_output(reference, frame) {
            frame.fill(0);
        }
        true
    }
}

fn matches_output(reference: &[f32], frame: &[i16; FRAME_SAMPLES]) -> bool {
    let mut mic = [0f32; WIDTH];
    for (out, block) in mic.iter_mut().zip(frame.chunks_exact(STRIDE)) {
        *out = block.iter().map(|&x| x as i32).sum::<i32>() as f32 / STRIDE as f32;
    }
    let mean = mic.iter().sum::<f32>() / WIDTH as f32;
    mic.iter_mut().for_each(|x| *x -= mean);
    let energy = mic.iter().map(|x| x * x).sum::<f32>();
    if energy < 95. * 95. * WIDTH as f32 {
        return false;
    }
    // Squared normalized correlation handles gain changes and reversed
    // polarity. The original PCM stays untouched during independent speech.
    reference.windows(WIDTH).any(|window| {
        let mut dot = 0.;
        let mut power = 0.;
        for (&a, &b) in mic.iter().zip(window) {
            dot += a * b;
            power += b * b;
        }
        power > 95. * 95. * WIDTH as f32 && dot * dot > 0.82 * 0.82 * energy * power
    })
}

/// A decoder can return only punctuation or a nonverbal marker such as
/// [BLANK_AUDIO]. Never strip a prefix to expose an embedded command.
pub(super) fn annotation(text: &str) -> bool {
    let text = text.trim().trim_end_matches(['.', '!', '?']).trim_end();
    !text.chars().any(char::is_alphanumeric)
        || (text.starts_with('[') && text.ends_with(']'))
        || (text.starts_with('(') && text.ends_with(')'))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32, amplitude: f32) -> [i16; FRAME_SAMPLES] {
        std::array::from_fn(|i| {
            (amplitude * (std::f32::consts::TAU * hz * i as f32 / 24_000.).sin()) as i16
        })
    }

    fn bytes(frame: [i16; FRAME_SAMPLES]) -> Vec<u8> {
        frame.into_iter().flat_map(i16::to_le_bytes).collect()
    }

    #[test]
    fn detect_delayed_attenuated_echo_while_preserving_a_different_voice() {
        let start = Instant::now();
        let mut guard = Playback::default();
        let pcm = bytes(tone(400., 5300.)).repeat(50);
        // Transport packets need not end on a frame or decimation boundary.
        for chunk in pcm.chunks(778) {
            guard.sent(chunk, start);
        }
        let mut leaked = tone(400., 2300.);
        leaked.rotate_left(37);
        for (x, noise) in leaked.iter_mut().zip(tone(1300., 380.)) {
            *x += noise;
        }
        let later = start + Duration::from_millis(1140);
        assert!(guard.filter(&mut leaked, later));
        assert_eq!(leaked, [0; FRAME_SAMPLES]);
        let voice = tone(570., 3600.);
        let mut input = voice;
        assert!(guard.filter(&mut input, later));
        assert_eq!(input, voice);
        assert!(!guard.filter(&mut input, start + Duration::from_secs(2)));
        assert!(guard.samples.is_empty());
    }

    #[test]
    fn bounded_reference_never_matches_future_audio() {
        let mut guard = Playback::default();
        let now = Instant::now();
        guard.sent(&bytes(tone(400., 3400.)).repeat(30), now);
        let voice = tone(630., 3800.);
        guard.sent(&bytes(voice).repeat(2000), now);
        guard.sent(&bytes(voice), now);
        assert_eq!(guard.samples.len(), CAP);
        let mut frame = voice;
        assert!(guard.filter(&mut frame, now));
        assert_eq!(voice, frame);
    }

    #[test]
    fn no_phrases_are_blacklisted() {
        for text in [
            "Thank you.",
            "Okay!",
            "Stop.",
            "What is gravity?",
            "Open Calculator.",
        ] {
            assert!(!annotation(text), "{text}");
        }
        for text in ["[BLANK_AUDIO]", "[Music].", "…", "♪", "(silence)"] {
            assert!(annotation(text), "{text}");
        }
    }
}
