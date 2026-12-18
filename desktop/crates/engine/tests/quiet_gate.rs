use rt_engine::{
    vad::{Vad, FRAME_SAMPLES},
    Effect, Engine, Input,
};
use rt_protocol::{Action, App};

const QUIET: [i16; FRAME_SAMPLES] = [0; FRAME_SAMPLES];
const REQUEST: &str = "Compare trains to Austin";

fn voice() -> [i16; FRAME_SAMPLES] {
    // Keep the final half frame silent so the high-pass filter has settled
    // before counting exact 20 ms intervals of detector quiet.
    std::array::from_fn(|n| match n {
        240.. => 0,
        _ if n % 48 < 24 => 3000,
        _ => -3000,
    })
}

fn transcript(text: &str, is_final: bool) -> Input {
    Input::Transcript {
        text: text.into(),
        is_final,
    }
}

fn plan(effects: &[Effect], expected: bool) -> u64 {
    let [Effect::Plan {
        id, speculative, ..
    }] = effects
    else {
        panic!("expected exactly one plan");
    };
    assert_eq!(*speculative, expected);
    *id
}

fn second(spoken: bool) -> (Engine, Vad) {
    let mut vad = Vad::default();
    for _ in 0..4 {
        vad.push(&voice());
    }
    assert!(vad.speaking());
    let mut e = Engine::new(true);
    e.push(Input::SpeechStart, 0);
    if spoken {
        e.mark_voice();
    }
    e.push(transcript("Compare trains", false), 600);
    let id = plan(&e.tick_with_quiet_gate(720, &vad), true);
    assert_eq!(
        e.push(transcript(REQUEST, false), 800),
        [Effect::CancelPlan { id }]
    );
    (e, vad)
}

#[test]
fn only_consecutive_pcm_quiet_releases_the_reserved_attempt() {
    let (mut e, mut vad) = second(true);
    e.push(transcript(REQUEST, false), 1000);
    assert!(e.tick_with_quiet_gate(1010, &vad).is_empty());
    // An idle stream and a repeated partial do not constitute a pause.
    assert!(e.tick_with_quiet_gate(2000, &vad).is_empty());
    for _ in 0..4 {
        vad.push(&QUIET);
    }
    assert!(e.tick_with_quiet_gate(2080, &vad).is_empty());
    vad.push(&voice());
    for _ in 0..4 {
        vad.push(&QUIET);
    }
    assert!(e.tick_with_quiet_gate(2180, &vad).is_empty());
    vad.push(&QUIET);
    assert!(vad.speaking());
    plan(&e.tick_with_quiet_gate(2200, &vad), true);
    e.push(transcript(REQUEST, true), 2400);
    assert_eq!((e.stats().speculations, e.stats().reused), (2, 1));
}

#[test]
fn ordinary_ticks_typed_text_and_endpoint_keep_the_normal_timer() {
    let (mut default, _) = second(true);
    plan(&default.push(Input::Tick, 1100), true);
    let (mut typed, vad) = second(false);
    plan(&typed.tick_with_quiet_gate(1100, &vad), true);
    let (mut e, mut vad) = second(true);
    for _ in 0..5 {
        vad.push(&QUIET);
    }
    // Quiet cannot bypass the existing cadence requirement.
    assert!(e.tick_with_quiet_gate(900, &vad).is_empty());
    for _ in 0..20 {
        vad.push(&QUIET);
    }
    assert!(!vad.speaking());
    plan(&e.tick_with_quiet_gate(1300, &vad), true);
}

#[test]
fn revisions_cancel_and_exact_final_is_still_required() {
    let (mut e, mut vad) = second(true);
    for _ in 0..5 {
        vad.push(&QUIET);
    }
    let id = plan(&e.tick_with_quiet_gate(1100, &vad), true);
    assert!(e
        .push(
            Input::ModelText {
                id,
                text: "Stale answer.".into(),
            },
            1101
        )
        .is_empty());
    let revised = "Compare trains to Austin?";
    assert_eq!(
        e.push(transcript(revised, false), 1150),
        [Effect::CancelPlan { id }]
    );
    assert!(e.tick_with_quiet_gate(1650, &vad).is_empty());
    plan(&e.push(transcript(revised, true), 1651), false);
    assert_eq!((e.stats().speculations, e.stats().reused), (2, 0));
}

#[test]
fn a_closed_gate_never_delays_final_stop_or_early_native_launch() {
    let (mut e, vad) = second(true);
    assert!(e.tick_with_quiet_gate(1200, &vad).is_empty());
    plan(&e.push(transcript(REQUEST, true), 1201), false);

    let (mut e, vad) = second(true);
    assert!(e.tick_with_quiet_gate(1200, &vad).is_empty());
    assert_eq!(
        e.push(transcript("Stop.", false), 1201),
        [Effect::Interrupted]
    );
    assert!(e.tick_with_quiet_gate(2000, &vad).is_empty());

    let (mut e, vad) = second(true);
    assert!(e.tick_with_quiet_gate(1200, &vad).is_empty());
    e.push(transcript("Launch editor left.", false), 1210);
    let events = e.push(transcript("Launch editor left. And...", false), 1400);
    assert!(events.iter().any(|effect| matches!(
        effect,
        Effect::Execute {
            action: Action::OpenApp { app: App::Editor },
            early: true,
            ..
        }
    )));
}
