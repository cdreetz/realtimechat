//! Native, optional on-device recognition. A single model worker consumes
//! cumulative snapshots; only the newest pending snapshot needs decoding.

#[cfg(feature = "whisper")]
mod native;
#[cfg(feature = "whisper")]
pub use native::{LongFinal, PartialContext, Recognizer};

const INPUT_HZ: usize = 24_000;
const MAX_SAMPLES: usize = INPUT_HZ * 45;

// Preserve the emergency stop even when Whisper repeats the same short
// word. Never use a partial match or simplify an action or dictated payload.
#[cfg(any(feature = "whisper", test))]
fn repeated_stop(text: &str) -> Option<&str> {
    let mut words = text
        .split_whitespace()
        .map(|w| w.trim_end_matches(['.', ',', '!', '?']));
    let first = words.next()?;
    if !first.eq_ignore_ascii_case("cancel") && !first.eq_ignore_ascii_case("stop") {
        return None;
    }
    let second = words.next()?;
    (second.eq_ignore_ascii_case(first) && words.all(|w| w.eq_ignore_ascii_case(first)))
        .then_some(first)
}

// A complete multiword hypothesis can loop even twice. Require an independent
// decode to confirm the phrase, never execute a substring of the original.
#[cfg(any(feature = "whisper", test))]
fn repeated_phrase(text: &str) -> Option<Vec<&str>> {
    let words = text
        .split_whitespace()
        .map(|w| w.trim_end_matches(['.', '!', '?', ',']))
        .collect::<Vec<_>>();
    if words.len() < 6
        || words.len() > 96
        || words.iter().any(|w| {
            ["type", "write", "tight"]
                .iter()
                .any(|v| w.eq_ignore_ascii_case(v))
        })
    {
        return None;
    }
    (3..=words.len() / 2)
        .find(|&n| {
            words.len().is_multiple_of(n)
                && words[n..]
                    .iter()
                    .zip(&words)
                    .all(|(a, b)| a.eq_ignore_ascii_case(b))
        })
        .map(|n| words[..n].to_vec())
}

#[cfg(any(feature = "whisper", test))]
fn confirms_phrase(words: &[&str], retry: &str) -> bool {
    words.len() == retry.split_whitespace().count()
        && words
            .iter()
            .zip(retry.split_whitespace())
            .all(|(a, b)| a.eq_ignore_ascii_case(b.trim_end_matches(['.', '!', '?', ','])))
}

#[cfg(any(feature = "whisper", test))]
fn dangling(text: &str) -> bool {
    text.split_whitespace().next_back().is_some_and(|word| {
        let word = word.trim_end_matches(['.', ',', ';', ':', '!', '?']);
        [
            "a", "an", "the", "my", "and", "then", "to", "on", "in", "into", "for", "with",
        ]
        .iter()
        .any(|article| word.eq_ignore_ascii_case(article))
    })
}

#[cfg(any(feature = "whisper", test))]
fn extends_fragment(fragment: &str, retry: &str) -> bool {
    if dangling(retry) || repeated_tail(retry) {
        return false;
    }
    let mut prefix = fragment.split_whitespace().collect::<Vec<_>>();
    if prefix.len() < 2 || retry.split_whitespace().count() <= prefix.len() {
        return false;
    }
    // The last article or preposition can shift. Preserve all other words,
    // including negation and the speaker's initial framing.
    prefix.pop();
    prefix.iter().zip(retry.split_whitespace()).all(|(a, b)| {
        a.trim_end_matches(['.', ',', ':'])
            .eq_ignore_ascii_case(b.trim_end_matches(['.', ',', ':']))
    })
}

// A short encoder window can occasionally cause a loop such as "Remember
// To Remember To ...". Withhold it from command matching and remote planning.
#[cfg(any(feature = "whisper", test))]
fn repeated_tail(text: &str) -> bool {
    let words: Vec<_> = text.split_whitespace().rev().take(96).collect();
    (1..=words.len() / 4).any(|n| {
        let window = &words[..4 * n];
        window
            .iter()
            .skip(n)
            .zip(window)
            .all(|(a, b)| a.eq_ignore_ascii_case(b))
    })
}

/// PCM and resampled prefixes belong to one utterance, never to the shared
/// recognizer. Move this value into the model worker, then append accumulated
/// microphone frames when it returns. Dropping the worker drops both buffers.
#[derive(Default)]
pub struct Segment {
    samples: Vec<i16>,
    decoded: usize,
    #[cfg(any(test, feature = "whisper"))]
    mono: Vec<f32>,
    #[cfg(feature = "onset-cadence")]
    onset_delay: usize,
}

impl Segment {
    pub fn push(&mut self, frame: &[i16]) -> Result<(), String> {
        if frame.len() > MAX_SAMPLES - self.samples.len() {
            return Err("Local speech segment exceeds 45 seconds".into());
        }
        self.samples.extend_from_slice(frame);
        Ok(())
    }

    // Diagnostic only. Re-run the capture detector on at most its preroll
    // once per segment. A cold detector may differ from the microphone's
    // running noise estimate. Never use this estimate to edit audio or
    // decide which speech is safe to act on.
    #[cfg(all(feature = "onset-cadence", any(test, feature = "whisper")))]
    fn align_onset(&mut self, cuda: bool, done: bool) {
        use rt_engine::vad::{Vad, VadEvent, FRAME_MS, FRAME_SAMPLES};

        if !cuda || done || self.decoded != 0 {
            return;
        }
        let mut detector = Vad::default();
        for block in self
            .samples
            .as_chunks::<FRAME_SAMPLES>()
            .0
            .iter()
            .take(300 / FRAME_MS)
        {
            if let Some(VadEvent::Start { preroll }) = detector.push(block) {
                // On the Start frame, active speech counts only the attack.
                // Keep a whole-frame clock, independent of packet boundaries.
                if let Some(attack_ms) = detector.active_decode_ms(preroll.len()) {
                    let attack = attack_ms / FRAME_MS * FRAME_SAMPLES;
                    let lead = preroll.len().saturating_sub(attack);
                    // A complete 200 ms stride is already in phase. Never
                    // spend more than 80 ms waiting for a closer alignment.
                    self.onset_delay = (lead % (INPUT_HZ / 5)).min(80 * INPUT_HZ / 1000);
                }
                break;
            }
        }
    }

    /// Return true when decoding a new hypothesis is useful. A commit always
    /// bypasses the timer. Preserve the original schedule for short clauses,
    /// then bound repeated full encoder work as the input grows. At 24 s a
    /// 640 ms stride saves nearly half the passes versus 340 ms.
    pub fn due(&self, done: bool) -> bool {
        if done {
            return true;
        }
        let len = self.samples.len();
        let elapsed = len - self.decoded;
        // Preserve the 600/800/1000 ms cuts. After that, move the origin
        // of the schedule once. A busy decoder already past the origin
        // pays no additional wait. All public cursors remain actual PCM.
        #[cfg(feature = "onset-cadence")]
        let (len, elapsed) = if self.decoded >= INPUT_HZ && self.onset_delay > 0 {
            let origin = INPUT_HZ + self.onset_delay;
            (
                len - self.onset_delay,
                len.saturating_sub(self.decoded.max(origin)),
            )
        } else {
            (len, elapsed)
        };
        let stride = if len <= 4 * INPUT_HZ {
            INPUT_HZ / 5
        } else {
            (len / 24).clamp(INPUT_HZ / 3, INPUT_HZ * 640 / 1000)
        };
        len >= INPUT_HZ * 3 / 5 && elapsed >= stride
    }

    /// Compatibility API for consumers that require ownership of 24 kHz
    /// snapshots. The native worker uses decode_segment to avoid this copy.
    pub fn snapshot(&mut self, done: bool) -> Option<Vec<i16>> {
        if done {
            return Some(std::mem::take(self).samples);
        }
        if !self.due(false) {
            return None;
        }
        self.decoded = self.samples.len();
        Some(self.samples.clone())
    }

    #[cfg(any(test, feature = "whisper"))]
    fn prepare(&mut self) -> &[f32] {
        // Extending the input changes outputs near its old right edge.
        // Recompute a conservative full filter radius in output samples.
        // Absolute output indices preserve phase for arbitrary chunk sizes.
        self.mono
            .truncate(self.mono.len().saturating_sub(FIR_RADIUS));
        extend_resampled(&self.samples, &mut self.mono);
        self.decoded = self.samples.len();
        &self.mono
    }
}

#[cfg(any(test, feature = "whisper"))]
const FIR_RADIUS: usize = 16;

/// 24→16 kHz polyphase FIR. Consecutive outputs lie at input sample offsets
/// 0, 1.5, 3, 4.5, ... so there are only two interpolation kernels. Frequencies
/// above the new Nyquist limit must be attenuated before decimation.
#[cfg(any(test, feature = "whisper"))]
fn resample(input: &[i16], output: &mut Vec<f32>) {
    output.clear();
    extend_resampled(input, output);
}

#[cfg(any(test, feature = "whisper"))]
fn extend_resampled(input: &[i16], output: &mut Vec<f32>) {
    use std::f32::consts::PI;
    use std::sync::OnceLock;
    const TAPS: usize = FIR_RADIUS * 2 + 1;
    const MID: usize = TAPS / 2;
    static KERNELS: OnceLock<[[f32; TAPS]; 2]> = OnceLock::new();
    let kernels = KERNELS.get_or_init(|| {
        std::array::from_fn(|phase| {
            let mut kernel = std::array::from_fn(|i| {
                let x = i as f32 - MID as f32 - 0.5 * phase as f32;
                let cutoff = 7000.0 / 12000.0;
                let sinc = if x == 0.0 {
                    cutoff
                } else {
                    (PI * x * cutoff).sin() / (PI * x)
                };
                let angle = PI * i as f32 / MID as f32;
                let window = 0.42 - 0.5 * angle.cos() + 0.08 * (2.0 * angle).cos();
                sinc * window
            });
            let gain = kernel.iter().sum::<f32>() * 32768.0;
            for w in &mut kernel {
                *w /= gain;
            }
            kernel
        })
    });
    let len = input.len() * 2 / 3;
    let start = output.len();
    output.reserve(len - start);
    for i in start..len {
        let center = i * 3 / 2;
        let weights = &kernels[i % 2];
        let mut sum = 0.0;
        if center >= MID && center + MID < input.len() {
            for (&x, &w) in input[center - MID..=center + MID].iter().zip(weights) {
                sum += x as f32 * w;
            }
        } else {
            for (j, &w) in weights.iter().enumerate() {
                let index = (center + j).saturating_sub(MID).min(input.len() - 1);
                sum += input[index] as f32 * w;
            }
        }
        output.push(sum);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn signal(n: usize) -> Vec<i16> {
        let mut state = 7u32;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                (state >> 16) as i16
            })
            .collect()
    }

    #[cfg(feature = "onset-cadence")]
    mod onset {
        use super::*;
        use rt_engine::vad::FRAME_SAMPLES as FRAME;

        fn audio(lead: usize, frames: usize) -> Vec<i16> {
            // Nonzero quiet frames, then a sustained voice-band tone with
            // the same noise. Neither frame boundaries nor silence markers
            // are supplied to the detector.
            signal(frames * FRAME)
                .into_iter()
                .enumerate()
                .map(|(i, sample)| {
                    let noise = sample / 512;
                    if i < lead * FRAME {
                        noise
                    } else {
                        noise + if i % 48 < 24 { 3000 } else { -3000 }
                    }
                })
                .collect()
        }

        #[test]
        fn noisy_phase_shifts_late_cuts_once_and_preserves_early_cuts() {
            for (lead, shift) in [
                (0, 0),
                (1, 1),
                (2, 2),
                (3, 3),
                (4, 4),
                (8, 4),
                (10, 0),
                (12, 2),
            ] {
                let mut segment = Segment::default();
                let mut cuts = Vec::new();
                let pcm = audio(lead, 225);
                for (n, frame) in pcm.as_chunks::<FRAME>().0.iter().enumerate() {
                    segment.push(frame).unwrap();
                    assert!(segment.due(true));
                    if segment.due(false) {
                        segment.align_onset(true, false);
                        cuts.push(segment.snapshot(false).unwrap().len() / FRAME);
                        assert_eq!(cuts.last(), Some(&(n + 1)));
                    }
                }
                let mut expected = vec![30, 40, 50];
                expected.extend((60..=200).step_by(10).map(|n| n + shift));
                expected.push(217 + shift);
                assert_eq!(cuts, expected, "lead frames: {lead}");
                assert_eq!(segment.snapshot(true).unwrap(), pcm);
                assert_eq!(segment.onset_delay, 0);
            }
        }

        #[test]
        fn cpu_finals_and_uncertain_onsets_keep_the_original_clock() {
            for (lead, cuda, done) in [
                (4, false, false),
                (4, true, true),
                (13, true, false), // Attack extends beyond the preroll.
                (30, true, false), // Noise alone.
            ] {
                let mut segment = Segment::default();
                segment.push(&audio(lead, 30)).unwrap();
                segment.align_onset(cuda, done);
                assert_eq!(segment.onset_delay, 0);
            }
        }

        #[test]
        fn late_worker_consumes_delay_and_commit_keeps_every_sample() {
            let mut segment = Segment::default();
            let pcm = audio(4, 67);
            // An unaligned packet boundary and a coalesced first decode
            // at 1120 ms. No extra hold on the next 200 ms stride.
            for chunk in pcm[..56 * FRAME].chunks(733) {
                segment.push(chunk).unwrap();
            }
            segment.align_onset(true, false);
            assert_eq!(segment.onset_delay, 4 * FRAME);
            segment.prepare();
            segment.push(&pcm[56 * FRAME..66 * FRAME - 1]).unwrap();
            assert!(!segment.due(false));
            segment.push(&pcm[66 * FRAME - 1..66 * FRAME]).unwrap();
            assert!(segment.due(false));
            segment.prepare();
            segment.push(&pcm[66 * FRAME..]).unwrap();
            assert!(!segment.due(false) && segment.due(true));
            let mut full = Vec::new();
            resample(&pcm, &mut full);
            assert_eq!(segment.prepare(), full.as_slice());
            assert_eq!(segment.snapshot(true).unwrap(), pcm);
        }
    }

    #[test]
    fn incremental_fir_matches_full_recompute_on_all_sample_phases() {
        let samples = signal(32_100);
        let mut segment = Segment::default();
        let mut full = Vec::new();
        let mut offset = 0;
        for size in [
            1, 1, 1, 13, 18, 35, 480, 481, 479, 999, 16_001, 2, 3, 4096, 1,
        ] {
            segment.push(&samples[offset..offset + size]).unwrap();
            offset += size;
            resample(&samples[..offset], &mut full);
            assert_eq!(segment.prepare(), full.as_slice());
            assert_eq!(segment.prepare(), full.as_slice());
        }
    }

    #[test]
    fn queued_or_cancelled_segment_cannot_influence_a_new_utterance() {
        let mut cancelled = Segment::default();
        cancelled.push(&signal(INPUT_HZ)).unwrap();
        assert!(cancelled.prepare().iter().any(|&v| v != 0.));
        let mut next = Segment::default();
        next.push(&[0; 480]).unwrap();
        assert_eq!(next.prepare(), &[0.; 320]);
        drop(cancelled);
        assert_eq!(next.snapshot(true).unwrap().len(), 480);
        assert!(next.samples.is_empty() && next.mono.is_empty());
        next.push(&[1000; 480]).unwrap();
        assert!(next.prepare().iter().all(|&v| v > 0.));
    }

    #[test]
    fn short_cadence_unchanged_long_updates_bounded_and_commit_always_due() {
        let mut segment = Segment::default();
        let mut last = 0;
        let mut count = 0;
        let mut previous = 0;
        for frame in 1..=2250 {
            segment.push(&[0; 480]).unwrap();
            let old = frame >= 30 && frame - previous >= if frame <= 200 { 10 } else { 17 };
            if frame <= 300 {
                assert_eq!(old, segment.due(false), "changed at {frame}");
            }
            if old {
                previous = frame;
            }
            if segment.due(false) {
                assert!(frame - last <= 32);
                last = frame;
                count += 1;
                segment.prepare();
                assert!(!segment.due(false));
            }
            assert!(segment.due(true));
        }
        assert!(count < 95, "{count}");
        assert_eq!(segment.prepare().len(), 45 * 16_000);
    }

    // Focused release-only probe. The example additionally measures neural
    // inference, while this test isolates PCM copy and FIR work at identical
    // request points and checks every intermediate result.
    #[cfg(not(debug_assertions))]
    #[test]
    fn long_frontend() {
        use std::time::{Duration, Instant};
        let mut segment = Segment::default();
        let signal = signal(MAX_SAMPLES);
        let mut full = Vec::new();
        let mut old = Duration::ZERO;
        let mut cached = Duration::ZERO;
        let mut calls = 0;
        for (i, frame) in signal.as_chunks::<480>().0.iter().enumerate() {
            segment.push(frame).unwrap();
            let checkpoint = (i + 1).is_multiple_of(750);
            if segment.due(false) || checkpoint {
                let start = Instant::now();
                let copy = std::hint::black_box(segment.samples.clone());
                resample(&copy, &mut full);
                old += start.elapsed();
                let start = Instant::now();
                let actual = segment.prepare();
                cached += start.elapsed();
                assert_eq!(actual, full.as_slice());
                calls += 1;
            }
            if checkpoint {
                println!(
                    "FIR at {}s, {calls} calls: full={}us incremental={}us",
                    (i + 1) / 50,
                    old.as_micros(),
                    cached.as_micros()
                );
            }
        }
    }

    #[test]
    fn only_identical_repeated_stops_are_collapsed() {
        assert_eq!(repeated_stop("Stop, STOP! stop."), Some("Stop"));
        assert_eq!(repeated_stop("cancel Cancel"), Some("cancel"));
        for text in [
            "open open",
            "write in notes stop stop",
            "cancel cancel a meeting",
            "stop signs",
            "stop",
            "",
        ] {
            assert_eq!(repeated_stop(text), None);
        }
    }

    #[test]
    fn repeated_phrases_require_confirmation_and_exclude_dictation() {
        let words = repeated_phrase("Start the browser. Start the browser!").unwrap();
        assert!(confirms_phrase(&words, "Start the browser."));
        assert!(!confirms_phrase(&words, "Start the editor."));
        assert!(!confirms_phrase(&words, "Start the browser and more"));
        assert!(repeated_phrase("Type in Notes, yes yes. Type in Notes, yes yes.").is_none());
        assert!(repeated_phrase("Start the editor. Start the calculator.").is_none());
    }

    #[test]
    fn recover_only_unambiguous_completions() {
        assert!(dangling("Please tell me about the."));
        assert!(!dangling("Bring up Files."));
        assert!(extends_fragment("Set it on the", "Set it on my desk."));
        assert!(extends_fragment(
            "Could you fetch the",
            "Could you fetch me a cup?"
        ));
        assert!(!extends_fragment(
            "Don't launch the",
            "Launch the editor now."
        ));
        assert!(!extends_fragment("Please open the", "Please open up my"));
        assert!(!extends_fragment(
            "Look at my",
            "Look at the desk desk desk desk"
        ));
        assert!(!extends_fragment("The", "The Terminal window."));
    }

    #[test]
    fn detects_runaway_decoding_without_truncating_normal_corrections() {
        assert!(repeated_tail(
            "Remember Remember To Remember To Remember To Remember To"
        ));
        assert!(repeated_tail(
            "Open Notes. Open Notes. Open notes. Open Notes."
        ));
        assert!(!repeated_tail(
            "Open Notes and then open a note on the left."
        ));
        assert!(!repeated_tail("Very very good"));
        assert!(!repeated_tail(""));
    }

    #[test]
    fn snapshot_coalesces_and_commit_resets() {
        let mut s = Segment::default();
        for _ in 0..29 {
            s.push(&[1; 480]).unwrap();
            assert!(s.snapshot(false).is_none());
        }
        s.push(&[1; 480]).unwrap();
        assert_eq!(s.snapshot(false).unwrap().len(), 14_400);
        assert!(s.snapshot(false).is_none());
        for _ in 0..70 {
            s.push(&[2; 480]).unwrap();
        }
        let latest = s.snapshot(false).unwrap();
        assert_eq!(latest.len(), 48_000);
        assert_eq!(s.snapshot(true).unwrap(), latest);
        assert!(s.snapshot(false).is_none());
        s.push(&[3; 480]).unwrap();
        assert_eq!(s.snapshot(true).unwrap(), [3; 480]);
    }

    #[test]
    fn bound_input_without_discarding_the_previous_segment() {
        let mut s = Segment::default();
        s.push(&[7; 480]).unwrap();
        assert!(s.push(&vec![0; MAX_SAMPLES]).is_err());
        assert_eq!(s.snapshot(true).unwrap(), [7; 480]);
    }

    #[test]
    fn output_rate_gain_and_alias_suppression() {
        let mut out = Vec::new();
        resample(&[16384; 480], &mut out);
        assert_eq!(out.len(), 320);
        assert!(out.iter().all(|v| (v - 0.5).abs() < 0.0001));
        for freq in [1000., 11_000.] {
            let tone: Vec<i16> = (0..2400)
                .map(|i| {
                    (16000.0 * (std::f32::consts::TAU * freq * i as f32 / 24000.).sin()) as i16
                })
                .collect();
            resample(&tone, &mut out);
            let energy = out[100..1500].iter().map(|v| v * v).sum::<f32>() / 1400.;
            if freq < 8000. {
                assert!(energy > 0.1);
            } else {
                assert!(energy < 0.0001);
            }
        }
    }
}
