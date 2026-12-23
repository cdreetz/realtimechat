use rt_engine::vad::{Vad, VadEvent, FRAME_SAMPLES};
use std::f32::consts::TAU;

const SILENCE: [i16; FRAME_SAMPLES] = [0; FRAME_SAMPLES];

fn tone(hz: f32, amplitude: f32, frame: usize) -> [i16; FRAME_SAMPLES] {
    std::array::from_fn(|i| {
        let t = (frame * FRAME_SAMPLES + i) as f32 / 24_000.;
        (amplitude * (TAU * hz * t).sin()) as i16
    })
}

#[test]
fn a_sibilant_can_bridge_a_pause_but_cannot_hold_a_turn_open() {
    let vowel = tone(250., 2500., 0);
    let hiss = tone(7000., 2700., 0);
    let mut vad = Vad::default();
    for _ in 0..100 {
        assert_eq!(vad.push(&hiss), None);
    }
    assert!(!vad.speaking());
    let speaking = || {
        let mut gate = Vad::default();
        for _ in 0..10 {
            gate.push(&vowel);
        }
        assert!(gate.speaking());
        gate
    };
    // Recreate 16 quiet frames and 7 high-band frames before speech
    // resumes. A 420 ms deadline alone cuts this into two utterances.
    let mut gate = speaking();
    for frame in [&SILENCE; 16]
        .into_iter()
        .chain([&hiss; 7])
        .chain([&vowel; 3])
    {
        assert_eq!(gate.push(frame), None);
    }
    let ordinary = (1..=30)
        .find(|_| gate.push(&SILENCE) == Some(VadEvent::End))
        .unwrap();
    assert!((21..=22).contains(&ordinary));
    for (start, expected) in [(ordinary, ordinary), (16, ordinary + 6)] {
        let mut gate = speaking();
        let end = (1..=35)
            .find(|&n| gate.push(if n < start { &SILENCE } else { &hiss }) == Some(VadEvent::End));
        assert_eq!(end, Some(expected));
    }
}

#[test]
fn recovery_samples_cannot_enter_a_new_utterance() {
    let mut vad = Vad::default();
    for n in 0..100 {
        assert!(!vad.quiet_frame(&tone(310., 8000., n)));
        assert!(!vad.speaking());
    }
    // Allow the high-pass filter to settle after cutting a tone mid-cycle.
    vad.quiet_frame(&SILENCE);
    assert!(vad.quiet_frame(&SILENCE));
    vad.reset();
    let mut expected = vec![];
    for n in 0..3 {
        let frame = tone(520., 1500., n);
        expected.extend(frame);
        if let Some(VadEvent::Start { preroll }) = vad.push(&frame) {
            assert_eq!(n, 2);
            assert_eq!(preroll, expected);
            return;
        }
    }
    panic!("Expected a fresh speech onset");
}

#[test]
fn thirty_ms_clicks_dc_mains_and_hiss_do_not_start_speech() {
    let mut vad = Vad::default();
    assert_eq!(vad.push(&[700; FRAME_SAMPLES - 1]), None);
    for index in 0..50 {
        assert_eq!(vad.push(&[2000; FRAME_SAMPLES]), None);
        if index % 10 == 0 {
            assert_eq!(vad.push(&tone(440., 5000., index)), None);
            assert_eq!(vad.push(&SILENCE), None);
        }
    }
    for hz in [50., 60.] {
        for index in 0..100 {
            assert_eq!(vad.push(&tone(hz, 2200., index)), None);
        }
    }
    let mut state = 42u32;
    for _ in 0..200 {
        let noise: [i16; FRAME_SAMPLES] = std::array::from_fn(|_| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state >> 20) as i16 - 2048) / 4
        });
        assert_eq!(vad.push(&noise), None);
    }
    assert!(!vad.speaking());
    // A speaker above the acquired background should still be detected.
    for index in 0..3 {
        vad.push(&tone(280., 1400., index));
    }
    assert!(vad.speaking());
}

#[test]
fn faint_mic_updates_and_playback_leakage_cannot_start_a_turn() {
    for (playback, level) in [(false, 430.), (true, 850.)] {
        let mut vad = Vad::default();
        for _ in 0..25 {
            vad.push(&SILENCE);
        }
        for frame in 0..80 {
            let peak = if frame == 52 { 3000. } else { level };
            assert!(vad
                .push_during_playback(&tone(310., peak, frame), playback)
                .is_none());
        }
        assert!(!vad.speaking());
        vad.push(&SILENCE);
        let speaker = tone(250., 2600., 0);
        assert_eq!(vad.push_during_playback(&speaker, playback), None);
        assert_eq!(vad.push_during_playback(&speaker, playback), None);
        assert!(matches!(
            vad.push_during_playback(&speaker, playback),
            Some(VadEvent::Start { .. })
        ));
    }
}

#[test]
fn brief_noise_evidence_outlives_the_commit_but_not_a_new_segment() {
    let mut vad = Vad::default();
    let voice = tone(300., 4200., 0);
    for _ in 0..3 {
        vad.push(&voice);
    }
    assert!(vad.brief_burst());
    for _ in 0..30 {
        vad.push(&SILENCE);
    }
    assert!(!vad.speaking() && vad.brief_burst());
    for _ in 0..6 {
        vad.push(&voice);
    }
    assert!(vad.speaking() && !vad.brief_burst());
    vad.reset();
    assert!(!vad.brief_burst());
}

#[test]
fn exact_pcm_preroll_pause_resume_then_endpoint() {
    let mut vad = Vad::default();
    for _ in 0..100 {
        assert_eq!(vad.push(&SILENCE), None);
    }
    let voiced = tone(250., 2500., 0);
    assert_eq!(vad.push(&voiced), None);
    assert_eq!(vad.push(&voiced), None);
    let Some(VadEvent::Start { preroll }) = vad.push(&voiced) else {
        panic!("missing onset");
    };
    assert_eq!(preroll.len(), 15 * FRAME_SAMPLES);
    assert_eq!(&preroll[12 * FRAME_SAMPLES..], voiced.repeat(3));
    for _ in 0..15 {
        assert_eq!(vad.push(&SILENCE), None);
    }
    assert!(vad.speaking());
    for _ in 0..8 {
        assert_eq!(vad.push(&voiced), None);
    }
    let mut end = None;
    for frame in 1..=40 {
        if let Some(event) = vad.push(&SILENCE) {
            assert_eq!(event, VadEvent::End);
            assert!(end.replace(frame).is_none());
        }
    }
    assert!(matches!(end, Some(21..=22)));
    assert!(!vad.speaking());
}

#[test]
fn reset_discards_old_pcm_and_temporal_state() {
    let mut vad = Vad::default();
    let frame = tone(300., 1800., 0);
    for _ in 0..4 {
        vad.push(&frame);
    }
    assert!(vad.speaking());
    vad.reset();
    assert!(!vad.speaking());
    for _ in 0..2 {
        assert_eq!(vad.push(&frame), None);
    }
    let Some(VadEvent::Start { preroll }) = vad.push(&frame) else {
        panic!("missing onset");
    };
    assert_eq!(preroll, frame.repeat(3));
}

#[test]
fn continuous_input_splits_before_next_frame_without_ending_the_turn() {
    let mut vad = Vad::default();
    let frame = tone(350., 2200., 0);
    for i in 1..=3500 {
        let event = vad.push(&frame);
        match i {
            3 => assert!(matches!(event, Some(VadEvent::Start { .. }))),
            1151 | 2301 | 3451 => assert_eq!(event, Some(VadEvent::Continue)),
            _ => assert_eq!(event, None),
        }
        assert_eq!(vad.speaking(), i >= 3);
    }
    let end = (1..=25).find(|_| vad.push(&SILENCE) == Some(VadEvent::End));
    assert!(matches!(end, Some(21..=22)));
    assert!(!vad.speaking());
}

// Build exactly the specified amount of forwarded PCM, including pre-roll.
fn ongoing(frames: usize) -> Vad {
    let mut vad = Vad::default();
    let frame = tone(350., 2200., 0);
    for _ in 0..30 {
        assert_eq!(vad.push(&SILENCE), None);
    }
    for _ in 0..2 {
        assert_eq!(vad.push(&frame), None);
    }
    let Some(VadEvent::Start { preroll }) = vad.push(&frame) else {
        panic!("expected one onset");
    };
    assert_eq!(preroll.len(), 15 * FRAME_SAMPLES);
    for _ in 15..frames {
        assert_eq!(vad.push(&frame), None);
    }
    vad
}

#[test]
fn split_requires_a_sufficient_chunk_and_pause_or_the_voice_limit() {
    let frame = tone(350., 2200., 0);
    for (spoken, quiet, split) in [
        (692, 7, false), // 13.98 s including the pause
        (693, 7, true),  // exactly 14 s
        (740, 6, false), // 120 ms pause
        (740, 7, true),
        (1149, 1, true), // resumed voice at 23 s
        (1150, 44, true),
    ] {
        let mut vad = ongoing(spoken);
        vad.partial("Please check the");
        for _ in 0..quiet {
            assert_eq!(vad.push(&SILENCE), None);
        }
        assert_eq!(vad.push(&frame), split.then_some(VadEvent::Continue));
        assert!(vad.speaking());
        assert_eq!(vad.push(&frame), None);
        // The unfinished instruction belongs to the whole turn.
        for _ in 0..30 {
            assert_eq!(vad.push(&SILENCE), None);
        }
        assert!(vad.speaking());
    }
}

#[test]
fn stopping_near_a_chunk_boundary_has_one_end_and_no_empty_tail() {
    for frames in [700, 1140, 1149, 1150] {
        for (partial, silence) in [("A full sentence.", 21), ("Open the", 45)] {
            let mut vad = ongoing(frames);
            vad.partial(partial);
            for _ in 1..silence {
                assert_eq!(vad.push(&SILENCE), None);
                assert!(vad.speaking());
            }
            assert_eq!(vad.push(&SILENCE), Some(VadEvent::End));
            assert!(!vad.speaking());
            assert_eq!(vad.push(&SILENCE), None);
        }
    }
}

#[test]
fn interrupt_during_an_eligible_pause_discards_chunk_and_endpoint_state() {
    let mut vad = ongoing(1150);
    vad.partial("Type in Notes");
    for _ in 0..10 {
        assert_eq!(vad.push(&SILENCE), None);
    }
    vad.reset();
    let frame = tone(350., 2200., 0);
    assert_eq!(vad.push(&frame), None);
    assert_eq!(vad.push(&frame), None);
    let Some(VadEvent::Start { preroll }) = vad.push(&frame) else {
        panic!("expected fresh onset");
    };
    assert_eq!(preroll, frame.repeat(3));
    let end = (1..=25).find(|_| vad.push(&SILENCE) == Some(VadEvent::End));
    assert!(matches!(end, Some(21..=22)));
}

#[test]
fn unfinished_instruction_survives_a_pause_but_never_waits_forever() {
    for text in [
        "Type in Notes,",
        "Tight in Notes,",
        "Open the editor and",
        "Put that on the",
    ] {
        let mut vad = Vad::default();
        for n in 0..5 {
            vad.push(&tone(250., 2500., n));
        }
        vad.partial(text);
        for _ in 0..30 {
            assert_eq!(vad.push(&SILENCE), None);
        }
        assert!(vad.speaking());
        for n in 0..5 {
            vad.push(&tone(250., 2500., n));
        }
        vad.partial("Open the editor and launch notes.");
        let end = (1..=25).find(|_| vad.push(&SILENCE) == Some(VadEvent::End));
        assert!(matches!(end, Some(21..=22)));
        for n in 0..5 {
            vad.push(&tone(250., 2500., n));
        }
        vad.partial(text);
        let end = (1..=48).find(|_| vad.push(&SILENCE) == Some(VadEvent::End));
        assert!(matches!(end, Some(45..=46)));
    }
}
