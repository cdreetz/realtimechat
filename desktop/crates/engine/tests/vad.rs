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
fn continuous_input_has_a_hard_bound() {
    let mut vad = Vad::default();
    let frame = tone(350., 2200., 0);
    for i in 1..=2250 {
        let event = vad.push(&frame);
        match i {
            3 => assert!(matches!(event, Some(VadEvent::Start { .. }))),
            2250 => assert_eq!(event, Some(VadEvent::End)),
            _ => assert_eq!(event, None),
        }
    }
    assert!(!vad.speaking());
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
