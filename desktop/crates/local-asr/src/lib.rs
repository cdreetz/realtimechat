//! Native, optional on-device recognition. A single model worker consumes
//! cumulative snapshots; only the newest pending snapshot needs decoding.

#[cfg(feature = "whisper")]
mod native;
#[cfg(feature = "whisper")]
pub use native::Recognizer;

const INPUT_HZ: usize = 24_000;
const MAX_SAMPLES: usize = INPUT_HZ * 45;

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

/// One bounded utterance. Capture keeps appending while a decode is in
/// flight. Request a snapshot only when the model worker is available.
#[derive(Default)]
pub struct Segment {
    samples: Vec<i16>,
    decoded: usize,
}

impl Segment {
    pub fn push(&mut self, frame: &[i16]) -> Result<(), String> {
        if frame.len() > MAX_SAMPLES - self.samples.len() {
            return Err("Local speech segment exceeds 45 seconds".into());
        }
        self.samples.extend_from_slice(frame);
        Ok(())
    }

    /// Coalesce interim requests. The final bypasses the cadence and moves
    /// the accumulated samples out, ready for the next utterance.
    pub fn snapshot(&mut self, done: bool) -> Option<Vec<i16>> {
        if done {
            self.decoded = 0;
            return Some(std::mem::take(&mut self.samples));
        }
        // Short clauses are cheap to decode. Back off once the encoder has
        // several seconds to revisit so it leaves room for other model work.
        let stride = if self.samples.len() <= 4 * INPUT_HZ {
            INPUT_HZ / 5
        } else {
            INPUT_HZ / 3
        };
        if self.samples.len() < INPUT_HZ * 3 / 5 || self.samples.len() - self.decoded < stride {
            return None;
        }
        self.decoded = self.samples.len();
        Some(self.samples.clone())
    }
}

/// 24→16 kHz polyphase FIR. Consecutive outputs lie at input sample offsets
/// 0, 1.5, 3, 4.5, ... so there are only two interpolation kernels. Frequencies
/// above the new Nyquist limit must be attenuated before decimation.
#[cfg(any(test, feature = "whisper"))]
fn resample(input: &[i16], output: &mut Vec<f32>) {
    use std::f32::consts::PI;
    use std::sync::OnceLock;
    const TAPS: usize = 33;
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
    output.clear();
    let len = input.len() * 2 / 3;
    output.reserve(len);
    for i in 0..len {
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
