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
    quiet: usize,
    high_band_frames: usize,
    active_frames: usize,
    voiced_frames: usize,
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
            quiet: 0,
            high_band_frames: 0,
            active_frames: 0,
            voiced_frames: 0,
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

    // Duration in received PCM, never elapsed wall time while input stalls.
    pub(super) fn quiet_ms(&self) -> usize {
        self.quiet * FRAME_MS
    }

    /// Number of 24 kHz input samples in this active chunk, including preroll.
    pub fn segment_samples(&self) -> usize {
        self.active_frames * FRAME_SAMPLES
    }

    /// Match a remote decode to the detector at its exact input cutoff.
    /// Neither later speech nor newer audio buffered in transport can
    /// establish continuity for an older recognition result.
    pub(super) fn decoded_voice_ms(&self, samples: usize) -> Option<usize> {
        if self.continued || samples == 0 || !samples.is_multiple_of(FRAME_SAMPLES) {
            return None;
        }
        let lag = self.segment_samples().checked_sub(samples)? / FRAME_SAMPLES;
        // 240 ms for one recognition interval plus two frames of jitter.
        // Require speech within the last 140 ms at the cutoff as well as now.
        if lag > 12 || (self.recent_voice >> lag) & 0x7f == 0 {
            return None;
        }
        let newer = (self.recent_voice & ((1 << lag) - 1)).count_ones() as usize;
        Some(self.voiced_frames.checked_sub(newer)? * FRAME_MS)
    }

    /// Discard all buffered microphone data and start fresh.
    pub fn reset(&mut self) {
        *self = Self::default();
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
                self.onset += 1;
                if self.onset == ATTACK {
                    self.active_frames = self.history.len() / FRAME_SAMPLES;
                    self.voiced_frames = ATTACK;
                    self.recent_voice = (1 << ATTACK) - 1;
                    self.continued = false;
                    self.onset = 0;
                    return Some(VadEvent::Start {
                        preroll: self.history.drain(..).collect(),
                    });
                }
            } else {
                self.onset = 0;
                // Update only outside speech, and limit the effect of transients.
                let rate = if rms < self.noise { 0.16 } else { 0.045 };
                self.noise += rate * (rms.min(2. * self.noise) - self.noise);
                self.noise = self.noise.max(40.);
            }
        }
        None
    }
}
