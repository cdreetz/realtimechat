//! A lightweight, causal speech gate for the native 24 kHz mono input.
//!
//! The first stage removes DC. The ratio of first-difference energy to
//! signal energy screens low hum and broadband hiss. A noise estimate and
//! separate onset and sustain thresholds reject ambient sound and short clicks.
//! This gate complements microphone echo cancellation. It cannot tell a nearby
//! person or loudspeaker apart from the intended speaker.

use std::collections::VecDeque;

pub const FRAME_SAMPLES: usize = 480;
pub const FRAME_MS: usize = 20;
const PREROLL: usize = 300 / FRAME_MS * FRAME_SAMPLES;
const ATTACK: usize = 60 / FRAME_MS;
// A quiet room can settle the adaptive estimate below the level of a fan
// or residual loudspeaker audio. Require a strong majority in the existing
// attack window. Do not raise the sustain threshold on quiet consonants.
const ONSET_RMS: f32 = 360.;
const PLAYBACK_RMS: f32 = 720.;
const SILENCE: usize = 420 / FRAME_MS;
const SIBILANT_GRACE: usize = 120 / FRAME_MS;
const UNFINISHED_SILENCE: usize = 900 / FRAME_MS;
const MIN_CHUNK: usize = 14_000 / FRAME_MS;
const CHUNK_PAUSE: usize = 140 / FRAME_MS;
const SPLIT_AT: usize = 23_000 / FRAME_MS;
// At the limit we wait through silence for either an endpoint or a
// resumption. Even the longer endpoint and a frame of rounding fit.
const _: () = assert!((SPLIT_AT + UNFINISHED_SILENCE + 1) * FRAME_MS <= 25_000);

#[derive(Debug, PartialEq, Eq)]
pub enum VadEvent {
    /// Send this buffered audio to ASR exactly once. Includes the onset frame.
    Start { preroll: Vec<i16> },
    /// Finish the ASR chunk BEFORE this frame. Send this frame once as the
    /// first PCM of the next chunk. Continue the same turn and transcript.
    Continue,
    /// The current frame still belongs to this segment. Commit after sending it.
    End,
}

pub struct Vad {
    history: VecDeque<i16>,
    low_pass: f32,
    previous: f32,
    noise: f32,
    onset: usize,
    strong_onset: u8,
    quiet: usize,
    high_band_frames: usize,
    active_frames: usize,
    voiced_frames: usize,
    // A normal End clears active_frames. Retain its last voiced cutoff
    // for that frame only, bound to this detector's speech onset.
    segment: u64,
    ended_voice: Option<usize>,
    // Bit 0 is the latest 20 ms frame. Retain no audio for decode matching.
    recent_voice: u32,
    continued: bool,
    unfinished: bool,
}

impl Default for Vad {
    fn default() -> Self {
        Self {
            history: VecDeque::with_capacity(PREROLL),
            low_pass: 0.,
            previous: 0.,
            noise: 80.,
            onset: 0,
            strong_onset: 0,
            quiet: 0,
            high_band_frames: 0,
            active_frames: 0,
            voiced_frames: 0,
            segment: 0,
            ended_voice: None,
            recent_voice: 0,
            continued: false,
            unfinished: false,
        }
    }
}

impl Vad {
    pub fn speaking(&self) -> bool {
        self.active_frames != 0
    }

    /// A short transient can cross the onset gate before a speech provider
    /// returns a whole phrase. Keep this evidence through the matching End.
    /// A tail of an already split utterance is never a separate short burst.
    pub fn brief_burst(&self) -> bool {
        !self.continued && self.voiced_frames != 0 && self.voiced_frames * FRAME_MS < 100
    }

    // Duration in received PCM, never elapsed wall time while input stalls.
    pub(super) fn quiet_ms(&self) -> usize {
        self.quiet * FRAME_MS
    }

    /// Number of 24 kHz input samples in this active chunk, including preroll.
    pub fn segment_samples(&self) -> usize {
        self.active_frames * FRAME_SAMPLES
    }

    pub(super) fn segment(&self) -> u64 {
        self.segment
    }

    pub(super) fn covers_endpoint(&self, segment: u64, decoded: usize) -> bool {
        self.segment == segment
            && self
                .ended_voice
                .is_some_and(|last| decoded >= last && decoded - last <= 6 * FRAME_SAMPLES)
    }

    /// Voiced milliseconds through this decode's sample cutoff, only while
    /// the input is still active. Compare two counts to require fresh speech
    /// rather than counting newer buffered frames or silence as progress.
    pub fn active_decode_ms(&self, samples: usize) -> Option<usize> {
        if !self.speaking() || self.quiet_ms() >= 140 {
            return None;
        }
        // A multi-clause question has longer Whisper passes. Accommodate
        // one 340 ms decoder stride plus a frame of transport jitter. Never
        // bridge a 140 ms pause in the unseen speech after the cutoff.
        let ms = self.voiced_at(samples, 18)?;
        let lag = (self.segment_samples() - samples) / FRAME_SAMPLES;
        if (0..=lag).any(|shift| (self.recent_voice >> shift) & 0x7f == 0) {
            return None;
        }
        (ms != 0).then_some(ms)
    }

    /// Match a remote decode to the detector at its exact input cutoff.
    /// Neither later speech nor newer audio buffered in transport can
    /// establish continuity for an older recognition result.
    pub(super) fn decoded_voice_ms(&self, samples: usize) -> Option<usize> {
        self.voiced_at(samples, 12)
    }

    fn voiced_at(&self, samples: usize, max_lag: usize) -> Option<usize> {
        if self.continued || samples == 0 || !samples.is_multiple_of(FRAME_SAMPLES) {
            return None;
        }
        let lag = self.segment_samples().checked_sub(samples)? / FRAME_SAMPLES;
        if lag > max_lag || (self.recent_voice >> lag) & 0x7f == 0 {
            return None;
        }
        let newer = (self.recent_voice & ((1 << lag) - 1)).count_ones() as usize;
        Some(self.voiced_frames.checked_sub(newer)? * FRAME_MS)
    }

    /// Discard all buffered microphone data and start fresh.
    pub fn reset(&mut self) {
        *self = Self {
            segment: self.segment,
            ..Self::default()
        };
    }

    /// Give an unfinished instruction longer to continue through a pause.
    /// Recompute on each ASR revision. This is never an execution signal.
    pub fn partial(&mut self, text: &str) {
        if !self.speaking() {
            return;
        }
        let clean = text.trim().trim_end_matches(['.', ',', ':', ';', '!', '?']);
        let mut words = clean.split_whitespace();
        let last = clean.split_whitespace().next_back().unwrap_or("");
        self.unfinished = [
            "and", "then", "the", "a", "an", "to", "into", "while", "because",
        ]
        .iter()
        .any(|w| last.eq_ignore_ascii_case(w))
            || (words.next().is_some_and(|w| {
                w.eq_ignore_ascii_case("type")
                    || w.eq_ignore_ascii_case("write")
                    || w.eq_ignore_ascii_case("tight")
            }) && words
                .next()
                .is_some_and(|w| w.eq_ignore_ascii_case("in") || w.eq_ignore_ascii_case("into"))
                && words.next().is_some()
                && words.next().is_none());
    }

    fn measure(&mut self, frame: &[i16]) -> (f32, bool, bool) {
        let mut energy = 0.0;
        let mut difference = 0.0;
        for &sample in frame {
            let sample = sample as f32;
            // One pole near 110 Hz. Preserve filter state across frames.
            self.low_pass += 0.028 * (sample - self.low_pass);
            let value = sample - self.low_pass;
            energy += value * value;
            let diff = value - self.previous;
            difference += diff * diff;
            self.previous = value;
        }
        let rms = (energy / FRAME_SAMPLES as f32).sqrt();
        // For a tone, the ratio is 2 - 2*cos(2*pi*f/24000). Speech typically
        // has much more variation than a 50/60 Hz hum and less than white noise.
        let voiced_band = difference > 0.00065 * energy && difference < 1.35 * energy;
        (rms, voiced_band, difference >= 1.35 * energy)
    }

    /// Detect a fresh pause after a link failure without buffering audio,
    /// emitting an onset or teaching the noise estimator to ignore speech.
    /// Call reset before returning to ordinary capture.
    pub fn quiet_frame(&mut self, frame: &[i16; FRAME_SAMPLES]) -> bool {
        let (rms, voiced_band, _) = self.measure(frame);
        !voiced_band || rms < (self.noise * 1.65).max(95.)
    }

    /// Supply exactly 20 ms of signed 16-bit PCM per call. Invalid frame
    /// sizes are ignored. No allocation on the steady-state audio path.
    pub fn push(&mut self, frame: &[i16]) -> Option<VadEvent> {
        self.push_during_playback(frame, false)
    }

    /// As above, with a higher attack threshold while the controller has
    /// audio queued. Strong speech still interrupts after the same 60 ms.
    pub fn push_during_playback(&mut self, frame: &[i16], playback: bool) -> Option<VadEvent> {
        self.ended_voice = None;
        if frame.len() != FRAME_SAMPLES {
            return None;
        }
        let (rms, voiced_band, high_band) = self.measure(frame);
        if self.speaking() {
            let threshold = (self.noise * 1.65).max(95.);
            // A strong /s/ after a pause can precede the next vowel by
            // several frames. It cannot start speech or reset the silence
            // counter. Require consecutive frames to exclude single clicks.
            self.high_band_frames = if high_band && rms >= 4. * threshold {
                self.high_band_frames + 1
            } else {
                0
            };
            // The filter can ring for a frame after an abrupt stop. Near
            // a possible split require energy in the actual incoming PCM,
            // so residual state alone cannot create an empty tail chunk.
            let voiced = voiced_band
                && rms >= threshold
                && (self.active_frames + CHUNK_PAUSE < MIN_CHUNK
                    || frame.iter().any(|&v| (v as f32).abs() >= threshold));
            if voiced {
                // Count only already forwarded frames, including the first
                // chunk's preroll. Silence never starts another chunk.
                let split = self.active_frames >= SPLIT_AT
                    || (self.active_frames >= MIN_CHUNK && self.quiet >= CHUNK_PAUSE);
                self.quiet = 0;
                if split {
                    self.active_frames = 1;
                    self.voiced_frames = 1;
                    self.recent_voice = 1;
                    self.continued = true;
                    return Some(VadEvent::Continue);
                }
                self.voiced_frames += 1;
            } else {
                self.quiet += 1;
            }
            self.recent_voice = (self.recent_voice << 1) | u32::from(voiced);
            self.active_frames += 1;
            let limit = if self.unfinished {
                UNFINISHED_SILENCE
            } else if self.high_band_frames >= 2 {
                SILENCE + SIBILANT_GRACE
            } else {
                SILENCE
            };
            if self.quiet >= limit {
                if self.quiet == SILENCE && limit == SILENCE && !self.continued {
                    self.ended_voice = Some((self.active_frames - self.quiet) * FRAME_SAMPLES);
                }
                self.active_frames = 0;
                self.unfinished = false;
                self.quiet = 0;
                self.high_band_frames = 0;
                return Some(VadEvent::End);
            }
        } else {
            if self.history.len() == PREROLL {
                self.history.drain(..FRAME_SAMPLES);
            }
            self.history.extend(frame);
            if voiced_band && rms >= (self.noise * 2.6).max(180.) {
                let floor = if playback { PLAYBACK_RMS } else { ONSET_RMS };
                self.onset = (self.onset + 1).min(ATTACK);
                self.strong_onset =
                    (self.strong_onset << 1 | u8::from(rms >= floor)) & ((1 << ATTACK) - 1);
                if self.onset == ATTACK && self.strong_onset.count_ones() >= 2 {
                    self.segment = self.segment.wrapping_add(1);
                    self.active_frames = self.history.len() / FRAME_SAMPLES;
                    self.voiced_frames = ATTACK;
                    self.recent_voice = (1 << ATTACK) - 1;
                    self.continued = false;
                    self.onset = 0;
                    self.strong_onset = 0;
                    return Some(VadEvent::Start {
                        preroll: self.history.drain(..).collect(),
                    });
                }
            } else {
                self.onset = 0;
                self.strong_onset = 0;
                // Update only outside speech, and limit the effect of transients.
                let rate = if rms < self.noise { 0.16 } else { 0.045 };
                self.noise += rate * (rms.min(2. * self.noise) - self.noise);
                self.noise = self.noise.max(40.);
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_decode_tracks_only_voice_through_the_exact_cutoff() {
        let mut vad = Vad::default();
        let tone: [i16; FRAME_SAMPLES] =
            std::array::from_fn(|i| if i % 48 < 24 { 3000 } else { -3000 });
        for _ in 0..5 {
            vad.push(&[0; FRAME_SAMPLES]);
        }
        for _ in 0..15 {
            vad.push(&tone);
        }
        let cutoff = vad.segment_samples();
        assert_eq!(cutoff, 20 * FRAME_SAMPLES);
        assert_eq!(vad.active_decode_ms(cutoff), Some(300));
        assert_eq!(vad.active_decode_ms(0), None);
        assert_eq!(vad.active_decode_ms(cutoff - 1), None);
        assert_eq!(vad.active_decode_ms(cutoff + FRAME_SAMPLES), None);
        for _ in 0..12 {
            vad.push(&tone);
        }
        assert_eq!(vad.active_decode_ms(cutoff), Some(300));
        assert_eq!(vad.active_decode_ms(vad.segment_samples()), Some(540));
        vad.push(&tone);
        assert_eq!(vad.decoded_voice_ms(cutoff), None);
        for _ in 0..5 {
            vad.push(&tone);
        }
        assert_eq!(vad.active_decode_ms(cutoff), Some(300));
        vad.push(&tone);
        assert_eq!(vad.active_decode_ms(cutoff), None);
        vad.reset();
        assert_eq!(vad.active_decode_ms(cutoff), None);
    }

    #[test]
    fn active_decode_rejects_a_pause_even_when_the_cutoff_was_voiced() {
        let mut vad = Vad {
            active_frames: 20,
            voiced_frames: 20,
            recent_voice: (1 << 20) - 1,
            ..Vad::default()
        };
        let cutoff = vad.segment_samples();
        for _ in 0..6 {
            vad.push(&[0; FRAME_SAMPLES]);
        }
        assert_eq!(vad.quiet_ms(), 120);
        assert_eq!(vad.active_decode_ms(cutoff), Some(400));
        assert_eq!(vad.active_decode_ms(vad.segment_samples()), Some(400));
        vad.continued = true;
        assert_eq!(vad.active_decode_ms(cutoff), None);
        vad.continued = false;
        vad.push(&[0; FRAME_SAMPLES]);
        assert_eq!(vad.quiet_ms(), 140);
        assert_eq!(vad.decoded_voice_ms(cutoff), Some(400));
        assert_eq!(vad.active_decode_ms(cutoff), None);
        // A resumption must not hide the pause between capture and decode.
        let tone =
            std::array::from_fn::<_, FRAME_SAMPLES, _>(|i| if i % 48 < 24 { 3000 } else { -3000 });
        vad.push(&tone);
        assert_eq!(vad.quiet_ms(), 0);
        assert_eq!(vad.active_decode_ms(cutoff), None);
    }
}
