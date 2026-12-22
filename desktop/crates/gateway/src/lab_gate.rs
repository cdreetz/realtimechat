//! Speech boundaries for mono, 24 kHz input aligned to 32 ms Silero decisions.
//! All timings are measured in received audio, independent of network jitter.
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;

const MS: u32 = 32;
const FRAME: usize = 768;

#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(default)]
pub struct Settings {
    pub voice: String,
    pub barge: bool,
    pub onset_ms: u32,
    pub threshold: f32,
    pub endpoint_ms: u32,
    pub pre_roll_ms: u32,
    pub release_threshold: f32,
    pub max_turn_ms: u32,
    pub min_rms: f32,
    pub onset_gap_ms: u32,
    pub min_voiced_ratio: f32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            voice: "af_heart".into(),
            barge: false,
            onset_ms: 240,
            threshold: 0.72,
            endpoint_ms: 530,
            pre_roll_ms: 256,
            release_threshold: 0.52,
            max_turn_ms: 22000,
            min_rms: 0.004,
            onset_gap_ms: 0,
            min_voiced_ratio: 0.8,
        }
    }
}

impl Settings {
    pub fn valid(&self) -> bool {
        matches!(
            self.voice.as_str(),
            "af_heart" | "af_bella" | "af_sarah" | "af_sky" | "am_michael" | "am_adam"
        ) && (100..=750).contains(&self.onset_ms)
            && (0.45..=0.98).contains(&self.threshold)
            && (250..=1600).contains(&self.endpoint_ms)
            && self.pre_roll_ms <= 960
            && (0.05..=0.95).contains(&self.release_threshold)
            && (3000..=22000).contains(&self.max_turn_ms)
            && (0.0..=0.05).contains(&self.min_rms)
            && self.onset_gap_ms <= 320
            && (0.0..=1.0).contains(&self.min_voiced_ratio)
    }

    pub fn schema() -> serde_json::Value {
        serde_json::json!([
            {"key":"pre_roll_ms","label":"Pre-roll (ms)","group":"Speech detection","min":0,"max":960,"step":32},
            {"key":"min_rms","label":"Minimum mic level (RMS)","group":"Speech detection","min":0,"max":0.05,"step":0.001},
            {"key":"onset_gap_ms","label":"Allowed gap during onset (ms)","group":"Speech detection","min":0,"max":320,"step":32},
            {"key":"min_voiced_ratio","label":"Minimum voiced fraction at onset","group":"Speech detection","min":0,"max":1,"step":0.05},
            {"key":"release_threshold","label":"Release threshold","group":"End of turn","min":0.05,"max":0.95,"step":0.01},
            {"key":"max_turn_ms","label":"Maximum turn (ms)","group":"End of turn","min":3000,"max":22000,"step":500}
        ])
    }
}

#[derive(Debug, PartialEq)]
pub enum Event {
    Start,
    Audio(Vec<i16>),
    Commit { quiet_ms: u32 },
}

#[derive(Default)]
pub struct Gate {
    recent: VecDeque<i16>,
    candidates: u32,
    voiced: u32,
    sent: usize,
    quiet_ms: u32,
}

impl Gate {
    pub fn reset(&mut self) {
        self.recent.clear();
        self.candidates = 0;
        self.voiced = 0;
        self.sent = 0;
        self.quiet_ms = 0;
    }

    pub fn feed(&mut self, pcm: &[i16], probability: f32, settings: &Settings) -> Vec<Event> {
        if pcm.len() != FRAME || !settings.valid() || !(0.0..=1.0).contains(&probability) {
            self.candidates = 0;
            self.voiced = 0;
            return vec![];
        }
        // Silero retains context. A high score alone on silence or a single
        // sharp click must not start a turn or hold an endpoint open.
        let floor = settings.min_rms * 32768.;
        let mut occupied = 0;
        let mut energy = 0f32;
        for &sample in pcm {
            let x = sample as f32;
            energy += x * x;
            occupied += usize::from(x.abs() > floor * 0.5);
        }
        let present = occupied >= 48 && energy >= FRAME as f32 * floor * floor;
        if self.sent == 0 {
            // At most 24 frames. Keep the last onset window so a sparse
            // start can recover without first waiting for another pause.
            let window = settings.onset_ms.div_ceil(MS);
            let strong = present && probability >= settings.threshold;
            self.voiced = ((self.voiced << 1) | u32::from(strong)) & ((1 << window) - 1);
            if self.voiced.trailing_zeros() > settings.onset_gap_ms / MS {
                self.candidates = 0;
                self.voiced = 0;
            } else {
                self.candidates = (self.candidates + 1).min(window);
            }
            self.recent.extend(pcm);
            let keep = (settings.pre_roll_ms.div_ceil(MS) + self.candidates) as usize * FRAME;
            let excess = self.recent.len().saturating_sub(keep);
            self.recent.drain(..excess);
            if !strong
                || self.candidates < window
                || (self.voiced.count_ones() as f32) < settings.min_voiced_ratio * window as f32
            {
                return vec![];
            }
            self.sent = self.recent.len() / FRAME;
            self.candidates = 0;
            return vec![Event::Start, Event::Audio(self.recent.drain(..).collect())];
        }

        // Hysteresis lets quieter consonants sustain a confirmed segment.
        self.quiet_ms =
            if present && probability >= settings.release_threshold.min(settings.threshold) {
                0
            } else {
                self.quiet_ms + MS
            };
        self.sent += 1;
        let mut events = vec![Event::Audio(pcm.to_vec())];
        if self.quiet_ms >= settings.endpoint_ms
            || self.sent >= (settings.max_turn_ms / MS) as usize
        {
            // Preserve the actual number of silent audio frames, including
            // frame rounding and early cutoffs caused by the duration cap.
            events.push(Event::Commit {
                quiet_ms: self.quiet_ms,
            });
            self.reset();
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOICE: [i16; FRAME] = [1000; FRAME];
    const SILENT: [i16; FRAME] = [0; FRAME];

    #[test]
    fn older_clients_get_defaults_and_schema_matches_validation() {
        let s: Settings = serde_json::from_value(serde_json::json!({
            "voice":"af_sky","barge":true,"onset_ms":320,"threshold":0.75,"endpoint_ms":700
        }))
        .unwrap();
        assert!(s.valid() && s.barge);
        assert_eq!(s.voice, "af_sky");
        let values = serde_json::to_value(s).unwrap();
        let defaults = serde_json::to_value(Settings::default()).unwrap();
        let schema = Settings::schema();
        let controls = schema.as_array().unwrap();
        assert_eq!(controls.len(), 6);
        for control in controls {
            let key = control["key"].as_str().unwrap();
            assert!(values[key].is_number());
            assert_eq!(values[key], defaults[key]);
            for bound in ["min", "max"] {
                let mut config = values.clone();
                config[key] = control[bound].clone();
                assert!(
                    serde_json::from_value::<Settings>(config).unwrap().valid(),
                    "{key}"
                );
            }
            let mut invalid = values.clone();
            invalid[key] = serde_json::json!(control["max"].as_f64().unwrap() as u32 + 1);
            assert!(
                !serde_json::from_value::<Settings>(invalid).unwrap().valid(),
                "{key}"
            );
        }
    }

    #[test]
    fn gap_budget_and_voiced_fraction_both_apply() {
        for (gap, ratio, start) in [
            (0, 0.75, false),
            (32, 0.75, false),
            (64, 0.8, false),
            (64, 0.75, true),
        ] {
            let s = Settings {
                onset_gap_ms: gap,
                min_voiced_ratio: ratio,
                pre_roll_ms: 0,
                ..Default::default()
            };
            let mut gate = Gate::default();
            for _ in 0..16 {
                assert!(gate.feed(&SILENT, 0., &s).is_empty());
            }
            for p in [1., 1., 1., 0., 0., 1., 1.] {
                assert!(gate.feed(&VOICE, p, &s).is_empty());
            }
            let events = gate.feed(&VOICE, 1., &s);
            if start {
                assert_eq!(events, vec![Event::Start, Event::Audio(VOICE.repeat(8))]);
            } else {
                assert!(events.is_empty());
            }
        }
    }

    #[test]
    fn runtime_rms_release_and_max_turn() {
        let mut gate = Gate::default();
        let mut s = Settings {
            min_rms: 0.04,
            release_threshold: 0.68,
            max_turn_ms: 3000,
            ..Default::default()
        };
        for _ in 0..16 {
            assert!(gate.feed(&VOICE, 1., &s).is_empty());
        }
        s.min_rms = 0.02;
        for _ in 0..7 {
            assert!(gate.feed(&VOICE, 1., &s).is_empty());
        }
        assert_eq!(gate.feed(&VOICE, 1., &s).first(), Some(&Event::Start));
        for _ in 0..16 {
            assert_eq!(gate.feed(&VOICE, 0.67, &s).len(), 1);
        }
        assert_eq!(
            gate.feed(&VOICE, 0.67, &s).last(),
            Some(&Event::Commit { quiet_ms: 544 })
        );
        for _ in 0..92 {
            assert!(!matches!(
                gate.feed(&VOICE, 1., &s).last(),
                Some(Event::Commit { .. })
            ));
        }
        assert_eq!(
            gate.feed(&VOICE, 1., &s).last(),
            Some(&Event::Commit { quiet_ms: 0 })
        );
    }

    #[test]
    fn settings_ranges_and_voices() {
        let mut s = Settings::default();
        for v in [
            "af_heart",
            "af_bella",
            "af_sarah",
            "af_sky",
            "am_michael",
            "am_adam",
        ] {
            s.voice = v.into();
            assert!(s.valid());
        }
        for (onset_ms, threshold, endpoint_ms, valid) in [
            (100, 0.45, 250, true),
            (750, 0.98, 1600, true),
            (99, 0.6, 500, false),
            (751, 0.6, 500, false),
            (240, 0.44, 500, false),
            (240, f32::NAN, 500, false),
            (240, 0.99, 500, false),
            (240, 0.6, 249, false),
            (240, 0.6, 1601, false),
        ] {
            assert_eq!(
                Settings {
                    onset_ms,
                    threshold,
                    endpoint_ms,
                    ..s.clone()
                }
                .valid(),
                valid
            );
        }
        s.voice = "unsupported".into();
        assert!(!s.valid());
    }

    #[test]
    fn silence_clicks_and_broken_onsets_do_not_trigger() {
        let mut gate = Gate::default();
        let s = Settings::default();
        let mut click = SILENT;
        click[180..184].fill(i16::MIN);
        for pcm in [SILENT, [64; FRAME], click] {
            for _ in 0..32 {
                assert!(gate.feed(&pcm, 1., &s).is_empty());
            }
        }
        for p in [0.71, f32::NAN, 1.1] {
            for _ in 0..7 {
                assert!(gate.feed(&VOICE, 0.9, &s).is_empty());
            }
            assert!(gate.feed(&VOICE, p, &s).is_empty());
        }
        gate.reset();
        assert!(gate.feed(&VOICE, 0.9, &s).is_empty());
    }

    #[test]
    fn preroll_onset_hysteresis_and_exactly_one_commit() {
        let mut gate = Gate::default();
        let s = Settings::default();
        for _ in 0..64 {
            assert!(gate.feed(&SILENT, 0., &s).is_empty());
        }
        for _ in 0..7 {
            assert!(gate.feed(&VOICE, 0.72, &s).is_empty());
        }
        assert_eq!(
            gate.feed(&VOICE, 0.72, &s),
            vec![
                Event::Start,
                Event::Audio([SILENT.repeat(8), VOICE.repeat(8)].concat())
            ]
        );
        for p in [0.1, 0.60] {
            for _ in 0..16 {
                assert_eq!(gate.feed(&VOICE, p, &s), vec![Event::Audio(VOICE.to_vec())]);
            }
        }
        for _ in 0..16 {
            assert_eq!(gate.feed(&SILENT, 1., &s).len(), 1);
        }
        assert_eq!(
            gate.feed(&SILENT, 1., &s),
            vec![
                Event::Audio(SILENT.to_vec()),
                Event::Commit {
                    quiet_ms: s.endpoint_ms.div_ceil(MS) * MS
                }
            ]
        );
        assert!(gate.feed(&SILENT, 0., &s).is_empty());
    }

    #[test]
    fn runtime_settings_reset_and_length_cap() {
        let mut gate = Gate::default();
        let s = Settings {
            onset_ms: 100,
            endpoint_ms: 250,
            threshold: 0.45,
            ..Default::default()
        };
        for _ in 0..3 {
            assert!(gate.feed(&VOICE, 0.46, &s).is_empty());
        }
        gate.reset();
        for _ in 0..3 {
            assert!(gate.feed(&VOICE, 0.46, &s).is_empty());
        }
        assert_eq!(
            gate.feed(&VOICE, 0.46, &s),
            vec![Event::Start, Event::Audio(VOICE.repeat(4))]
        );
        for _ in 0..7 {
            assert_eq!(gate.feed(&SILENT, 0., &s).len(), 1);
        }
        assert_eq!(
            gate.feed(&SILENT, 0., &s).last(),
            Some(&Event::Commit { quiet_ms: 256 })
        );
        for _ in 1..687 {
            assert!(!matches!(
                gate.feed(&VOICE, 1., &s).last(),
                Some(Event::Commit { .. })
            ));
        }
        assert_eq!(
            gate.feed(&VOICE, 1., &s).last(),
            Some(&Event::Commit { quiet_ms: 0 })
        );
        assert!(gate.feed(&VOICE, 1., &s).is_empty());
    }
}
