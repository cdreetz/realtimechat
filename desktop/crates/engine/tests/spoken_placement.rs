use rt_engine::{
    vad::{Vad, FRAME_SAMPLES},
    Effect, Engine, Input,
};
use rt_protocol::{Action, App, Layout};

const LEFT: &str = "Open Calculator and move it left.";
const OPEN: Action = Action::OpenApp {
    app: App::Calculator,
};
const MOVE: Action = Action::SnapWindow {
    app: App::Calculator,
    layout: Layout::Left,
};

fn feed(vad: &mut Vad, frames: usize, quiet: bool) {
    let frame: [i16; FRAME_SAMPLES] = std::array::from_fn(|i| {
        if quiet {
            0
        } else if i % 48 < 24 {
            3000
        } else {
            -3000
        }
    });
    for _ in 0..frames {
        vad.push(&frame);
    }
}

fn start(limited: bool, success: Option<bool>) -> (Engine, Vad, u64) {
    let mut v = Vad::default();
    feed(&mut v, 20, false);
    let mut e = Engine::new(true)
        .with_live_guidance(true)
        .with_launch_guidance(limited);
    e.push(Input::SpeechStart, 0);
    e.mark_voice();
    e.private_speech_partial("Open Calculator.".into(), 200, &v);
    feed(&mut v, 10, false);
    let out = e.private_speech_partial("Open Calculator and".into(), 400, &v);
    let id = action(&out, OPEN, true);
    if let Some(ok) = success {
        e.push(result(id, ok), 430);
    }
    (e, v, id)
}

fn result(id: u64, ok: bool) -> Input {
    Input::ActionResult {
        id,
        ok,
        detail: String::new(),
    }
}

fn action(effects: &[Effect], target: Action, live: bool) -> u64 {
    let mut result = None;
    for event in effects {
        if let Effect::Execute { id, action, early } = event {
            assert_eq!(*action, target);
            assert_eq!(*early, live);
            assert!(result.replace(*id).is_none());
        }
    }
    result.expect("expected a desktop action")
}

fn no_action(events: &[Effect]) {
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, Effect::Execute { .. } | Effect::Plan { .. })),
        "{events:?}"
    );
}

fn update(e: &mut Engine, v: &mut Vad, text: &str, at: u64) -> Vec<Effect> {
    feed(v, 10, false);
    e.private_speech_partial(text.to_owned(), at, v)
}

fn final_text(text: &str) -> Input {
    Input::Transcript {
        text: text.to_owned(),
        is_final: true,
    }
}

#[test]
fn continued_voice_can_confirm_one_dependent_move_without_a_connector() {
    for (text, layout) in [
        (LEFT, Layout::Left),
        (
            "Open Calculator and move it to the top right.",
            Layout::TopRight,
        ),
        ("Open Calculator and put it on the right.", Layout::Right),
        (
            "Open Calculator then move it to the bottom left.",
            Layout::BottomLeft,
        ),
    ] {
        let (mut e, mut v, _) = start(false, Some(true));
        no_action(&update(&mut e, &mut v, text, 600));
        no_action(&update(&mut e, &mut v, text, 800));
        let id = action(
            &update(&mut e, &mut v, text, 1000),
            Action::SnapWindow {
                app: App::Calculator,
                layout,
            },
            true,
        );
        no_action(&e.push(result(id, true), 1050));
        no_action(&update(&mut e, &mut v, text, 1200));
        no_action(&e.push(final_text(text), 1500));
        assert_eq!(e.stats().actions, 2);
        assert_eq!(e.stats().rounds, 0);
    }
}

#[test]
fn cumulative_weak_frames_or_a_retracted_direction_never_rearm_the_move() {
    let (mut e, mut v, _) = start(false, Some(true));
    for (n, frames) in [10, 2, 4, 2, 4, 2].into_iter().enumerate() {
        feed(&mut v, frames, false);
        no_action(&e.private_speech_partial(LEFT.into(), 600 + 200 * n as u64, &v));
    }
    for change in [
        "Open Calculator and move it left, actually",
        "Open Calculator and move it right.",
        "",
    ] {
        let (mut e, mut v, _) = start(false, Some(true));
        no_action(&update(&mut e, &mut v, LEFT, 600));
        no_action(&update(&mut e, &mut v, LEFT, 800));
        no_action(&update(&mut e, &mut v, change, 1000));
        for t in [1200, 1400, 1600, 1800] {
            no_action(&update(&mut e, &mut v, LEFT, t));
        }
        action(&e.push(final_text(LEFT), 2000), MOVE, false);
    }
}

#[test]
fn burst_replay_silence_and_stalled_audio_cannot_promote_a_move() {
    for (dt, frames, quiet) in [
        (20, 10, false),
        (200, 0, false),
        (200, 10, true),
        (200, 2, false),
        (400, 10, false),
    ] {
        let (mut e, mut v, _) = start(false, Some(true));
        for i in 0..6 {
            feed(&mut v, frames, quiet);
            no_action(&e.private_speech_partial(LEFT.into(), 600 + i * dt, &v));
        }
        assert_eq!(e.stats().actions, 1);
    }
}

#[test]
fn never_infer_from_failed_unverified_limited_or_old_launch() {
    for (limited, result, time) in [
        (false, Some(false), 600),
        (false, None, 600),
        (true, Some(true), 600),
        (false, Some(true), 5000),
    ] {
        let (mut e, mut v, _) = start(limited, result);
        for dt in [0, 200, 400, 600] {
            no_action(&update(&mut e, &mut v, LEFT, time + dt));
        }
    }
}

#[test]
fn a_revision_or_unobserved_partial_cancels_the_evidence() {
    for middle in [
        "Open Calculator and move it left and...",
        "Open Calculator and move it right.",
        "Open Calculator and move it left?",
        "Open Calculator and move it left...",
        "Open Calculator and move it left, actually",
        "Open Calculator left.",
        "",
    ] {
        let (mut e, mut v, _) = start(false, Some(true));
        no_action(&update(&mut e, &mut v, LEFT, 600));
        no_action(&update(&mut e, &mut v, LEFT, 800));
        no_action(&update(&mut e, &mut v, middle, 1000));
        no_action(&update(&mut e, &mut v, LEFT, 1200));
        no_action(&update(&mut e, &mut v, LEFT, 1400));
        no_action(&e.push(
            Input::Transcript {
                text: LEFT.into(),
                is_final: false,
            },
            1600,
        ));
        no_action(&update(&mut e, &mut v, LEFT, 1800));
        action(&e.push(final_text(LEFT), 2000), MOVE, false);
    }
}

#[test]
fn no_extra_authority_for_a_partial_placement_or_a_different_target() {
    for text in [
        "Open Calculator and move it left and...",
        "Open Calculator and move it left?",
        "Open Calculator and move it left...",
        "Open Calculator left.",
        "Move it left.",
        "Open Calculator and move it left, actually right.",
        "Open Calculator and move Notes left.",
    ] {
        let (mut e, mut v, _) = start(false, Some(true));
        for dt in [0, 200, 400, 600] {
            no_action(&update(&mut e, &mut v, text, 600 + dt));
        }
    }
}

#[test]
fn withdrawn_move_cannot_be_replayed_by_the_final_or_a_late_receipt() {
    for revision in ["", "Open Calculator and move it."] {
        for changed in [false, true] {
            let (mut e, mut v, _) = start(false, Some(true));
            no_action(&update(&mut e, &mut v, LEFT, 600));
            no_action(&update(&mut e, &mut v, LEFT, 800));
            let old = action(&update(&mut e, &mut v, LEFT, 1000), MOVE, true);
            let events = update(&mut e, &mut v, revision, 1200);
            assert!(events.contains(&Effect::CancelAction { id: old }));
            no_action(&events);
            // A returning hypothesis cannot re-arm the retired operation.
            for at in [1400, 1600, 1800] {
                no_action(&update(&mut e, &mut v, LEFT, at));
            }
            let request = if changed {
                "Open Calculator and move it to the right."
            } else {
                "Open Calculator and move it to the left."
            };
            let events = e.push(final_text(request), 2000);
            assert!(e.push(result(old, true), 2010).is_empty());
            if changed {
                let right = Action::SnapWindow {
                    app: App::Calculator,
                    layout: Layout::Right,
                };
                let new = action(&events, right, false);
                assert_ne!(old, new);
                let done = e.push(result(new, true), 2020);
                no_action(&done);
                assert!(matches!(done.last(), Some(Effect::Done)));
                assert_eq!(e.stats().actions, 3);
            } else {
                no_action(&events);
                assert!(
                    matches!(events.as_slice(), [.., Effect::Error { message }, Effect::Done]
                    if message.contains("Check the window position"))
                );
                assert_eq!(e.stats().actions, 2);
            }
            assert_eq!(e.stats().rounds, 0);
        }
    }
}

#[test]
fn stop_and_actual_correction_still_own_an_early_move() {
    for stop in [false, true] {
        let (mut e, mut v, _) = start(false, Some(true));
        no_action(&update(&mut e, &mut v, LEFT, 600));
        no_action(&update(&mut e, &mut v, LEFT, 800));
        let id = action(&update(&mut e, &mut v, LEFT, 1000), MOVE, true);
        if stop {
            let effects = e.push(Input::Interrupt, 1020);
            assert!(effects.contains(&Effect::Interrupted));
            no_action(&e.push(result(id, true), 1100));
            no_action(&e.push(final_text(LEFT), 1200));
            assert_eq!(e.stats().actions, 2);
        } else {
            no_action(&e.push(result(id, true), 1050));
            let effects = e.push(
                final_text("Open Calculator and move it left, actually move it right."),
                1200,
            );
            action(
                &effects,
                Action::SnapWindow {
                    app: App::Calculator,
                    layout: Layout::Right,
                },
                false,
            );
            assert_eq!(e.stats().actions, 3);
        }
    }
}
