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
const UNFINISHED_SILENCE: usize = 900 / FRAME_MS;
const MAX_FRAMES: usize = 45_000 / FRAME_MS;

#[derive(Debug, PartialEq, Eq)]
pub enum VadEvent {
    /// Send this buffered audio to ASR exactly once. Includes the onset frame.
    Start { preroll: Vec<i16> },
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
    active_frames: usize,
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
            active_frames: 0,
            unfinished: false,
        }
    }
}

impl Vad {
    pub fn speaking(&self) -> bool {
        self.active_frames != 0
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

    /// Supply exactly 20 ms of signed 16-bit PCM per call. Invalid frame
    /// sizes are ignored. No allocation on the steady-state audio path.
    pub fn push(&mut self, frame: &[i16]) -> Option<VadEvent> {
        if frame.len() != FRAME_SAMPLES {
            return None;
        }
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
        if self.speaking() {
            self.active_frames += 1;
            if voiced_band && rms >= (self.noise * 1.65).max(95.) {
                self.quiet = 0;
            } else {
                self.quiet += 1;
            }
            let limit = if self.unfinished {
                UNFINISHED_SILENCE
            } else {
                SILENCE
            };
            if self.quiet >= limit || self.active_frames >= MAX_FRAMES {
                self.active_frames = 0;
                self.unfinished = false;
                self.quiet = 0;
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
