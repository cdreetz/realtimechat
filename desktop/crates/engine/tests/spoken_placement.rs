use rt_engine::{
    vad::{Vad, FRAME_SAMPLES},
    Effect, Engine, Input, WindowSource,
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
    e.private_speech_partial("Open Calculator.".into(), 200, &v, v.segment_samples());
    feed(&mut v, 10, false);
    let out = e.private_speech_partial("Open Calculator and".into(), 400, &v, v.segment_samples());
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
    e.private_speech_partial(text.to_owned(), at, v, v.segment_samples())
}

fn final_text(text: &str) -> Input {
    Input::Transcript {
        text: text.to_owned(),
        is_final: true,
    }
}

#[test]
fn launch_only_reports_confirmed_activation_and_denied_move_together() {
    for early in [false, true] {
        let mut e = if early {
            start(true, Some(true)).0
        } else {
            let mut e = Engine::new(true)
                .with_live_guidance(true)
                .with_launch_guidance(true);
            e.push(Input::SpeechStart, 0);
            e
        }
        .with_available_tools(true, false, false);
        let events = e.push(final_text(LEFT), 500);
        let placement = if early {
            events
        } else {
            let id = action(&events, OPEN, false);
            e.push(result(id, true), 520)
        };
        let id = action(&placement, MOVE, false);
        assert_eq!(e.placement_source(id), None);
        let hint = e.launch_restriction();
        let done = e.push(
            Input::ActionResult {
                id,
                ok: false,
                detail: hint.into(),
            },
            600,
        );
        let text = format!("The app was activated, but I couldn’t move its window. {hint}");
        assert_eq!(
            done,
            [
                Effect::Reply { text: text.clone() },
                Effect::Speak { text },
                Effect::Done,
            ]
        );
        e.push(Input::SpeechStart, 700);
        no_action(&e.push(final_text("Move it right."), 800));
    }
}

#[test]
fn no_activation_claim_for_preview_failed_launch_or_revised_request() {
    let no_claim = |events: &[Effect]| {
        no_action(events);
        assert!(events.contains(&Effect::Done));
        for event in events {
            if let Effect::Reply { text } | Effect::Speak { text } = event {
                assert!(!text.contains("activated"), "{text}");
            }
        }
    };
    let (mut limited, _, launch) = start(true, None);
    assert!(limited.push(result(launch + 1, true), 420).is_empty());
    no_action(&limited.push(result(launch, false), 430));
    no_claim(&limited.push(final_text(LEFT), 500));

    let (mut limited, _, _) = start(true, Some(true));
    let events = limited.push(final_text("Move Calculator left."), 500);
    let id = action(&events, MOVE, false);
    no_claim(&limited.push(result(id, false), 600));

    let mut preview = Engine::new(true).with_available_tools(true, false, false);
    preview.push(Input::SpeechStart, 0);
    let launch = action(&preview.push(final_text(LEFT), 100), OPEN, false);
    let id = action(&preview.push(result(launch, true), 200), MOVE, false);
    no_claim(&preview.push(result(id, true), 300));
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
fn a_gap_in_decoder_evidence_cannot_hide_a_later_correction() {
    for gap in [0, 13] {
        let (mut e, mut v, _) = start(false, Some(true));
        no_action(&update(&mut e, &mut v, LEFT, 600));
        feed(&mut v, 10, false);
        let cursor = if gap == 0 {
            0
        } else {
            v.segment_samples() - gap * FRAME_SAMPLES
        };
        no_action(&e.private_speech_partial(LEFT.into(), 800, &v, cursor));
        no_action(&update(
            &mut e,
            &mut v,
            "Open Calculator and move it left, actually",
            1000,
        ));
        for t in [1200, 1400, 1600] {
            no_action(&update(&mut e, &mut v, LEFT, t));
        }
        action(&e.push(final_text(LEFT), 1800), MOVE, false);
    }
}

#[test]
fn cumulative_weak_frames_or_a_retracted_direction_never_rearm_the_move() {
    let (mut e, mut v, _) = start(false, Some(true));
    for (n, frames) in [10, 2, 4, 2, 4, 2].into_iter().enumerate() {
        feed(&mut v, frames, false);
        no_action(&e.private_speech_partial(
            LEFT.into(),
            600 + 200 * n as u64,
            &v,
            v.segment_samples(),
        ));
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
            no_action(&e.private_speech_partial(
                LEFT.into(),
                600 + i * dt,
                &v,
                v.segment_samples(),
            ));
        }
        assert_eq!(e.stats().actions, 1);
    }
}

#[test]
fn decoder_cutoffs_must_track_new_speech_within_the_current_chunk() {
    for (lag_frames, pass) in [(0, true), (9, true), (12, true), (13, false)] {
        let (mut e, mut v, _) = start(false, Some(true));
        for n in 0..3 {
            feed(&mut v, 10, false);
            let cutoff = v.segment_samples() - lag_frames * FRAME_SAMPLES;
            let out = e.private_speech_partial(LEFT.into(), 600 + 200 * n, &v, cutoff);
            if pass && n == 2 {
                action(&out, MOVE, true);
            } else {
                no_action(&out);
            }
        }
    }

    // By the time all three results arrive, the microphone is voiced.
    // The first decode, however, ended in silence. Newer frames cannot
    // retroactively establish speech at that cutoff.
    let (mut e, mut v, _) = start(false, Some(true));
    feed(&mut v, 10, true);
    let mut cutoff = v.segment_samples();
    feed(&mut v, 5, false);
    for now in [600, 800, 1000] {
        no_action(&e.private_speech_partial(LEFT.into(), now, &v, cutoff));
        feed(&mut v, 10, false);
        cutoff += 10 * FRAME_SAMPLES;
    }
    assert_eq!(e.stats().actions, 1);

    // A partial from the previous chunk never proves continuity after
    // Continue, even when its sample count also fits the new chunk.
    let (mut e, mut v, _) = start(false, Some(true));
    feed(&mut v, 1150, false);
    assert!(v.segment_samples() < 100 * FRAME_SAMPLES);
    for now in [600, 800, 1000] {
        no_action(&update(&mut e, &mut v, LEFT, now));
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
            let (mut e, mut v, launch) = start(false, Some(true));
            no_action(&update(&mut e, &mut v, LEFT, 600));
            no_action(&update(&mut e, &mut v, LEFT, 800));
            let old = action(&update(&mut e, &mut v, LEFT, 1000), MOVE, true);
            let prior = Some(WindowSource::Foreground(launch));
            assert_eq!(e.placement_source(old), prior);
            let events = update(&mut e, &mut v, revision, 1200);
            assert!(events.contains(&Effect::CancelAction { id: old }));
            assert_eq!(e.placement_source(old), None);
            assert_eq!(e.confirmed_window_source(App::Calculator), None);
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
                assert_eq!(e.placement_source(new), prior);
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
            let correction = action(
                &effects,
                Action::SnapWindow {
                    app: App::Calculator,
                    layout: Layout::Right,
                },
                false,
            );
            assert_eq!(
                e.placement_source(correction),
                Some(WindowSource::Foreground(id))
            );
            assert_eq!(e.stats().actions, 3);
        }
    }
}

#[test]
fn completed_early_pair_keeps_the_placement_id_across_question_adoption() {
    let (mut e, mut v, open) = start(false, Some(true));
    assert_eq!(
        e.confirmed_window_source(App::Calculator),
        Some(WindowSource::Foreground(open))
    );
    no_action(&update(&mut e, &mut v, LEFT, 600));
    no_action(&update(&mut e, &mut v, LEFT, 800));
    let placement = action(&update(&mut e, &mut v, LEFT, 1000), MOVE, true);
    no_action(&e.push(result(placement, true), 1050));
    let receipt = Some(WindowSource::Foreground(placement));
    assert_eq!(e.confirmed_window_source(App::Calculator), receipt);
    e.bind_parallel_window(&[OPEN, MOVE], None);
    let question = e.push(Input::LocalQuestion, 1100);
    let [.., Effect::LocalQuestion { id }] = question.as_slice() else {
        panic!("expected an independent local question");
    };
    assert_eq!(e.confirmed_window_source(App::Calculator), None);
    e.push(
        Input::LocalAnswer {
            id: *id,
            text: "Answer.".into(),
            speech: None,
        },
        1200,
    );
    e.push(Input::SpeechStart, 1300);
    let right = Action::SnapWindow {
        app: App::Calculator,
        layout: Layout::Right,
    };
    let follow = action(&e.push(final_text("Move it right."), 1400), right, false);
    assert_eq!(e.placement_source(follow), receipt);
}

#[test]
fn shortened_voice_final_keeps_the_completed_move_out_of_planner_history() {
    for ok in [true, false] {
        let (mut e, mut v, _) = start(false, Some(true));
        no_action(&update(&mut e, &mut v, LEFT, 600));
        no_action(&update(&mut e, &mut v, LEFT, 800));
        let id = action(&update(&mut e, &mut v, LEFT, 1000), MOVE, true);
        let receipt = Input::ActionResult {
            id,
            ok,
            detail: "Private placement verification.".into(),
        };
        no_action(&e.push(receipt, 1050));

        // The final no longer mentions the placement, but its receipt
        // can still supply the local summary. The driver checks this flag
        // at Done before saving either side of the turn to model history.
        let events = e.push(final_text("Open Calculator."), 1200);
        no_action(&events);
        assert_eq!(events.last(), Some(&Effect::Done));
        assert!(e.private_input(), "placement success = {ok}");
        assert_eq!((e.stats().actions, e.stats().rounds), (2, 0));

        e.push(Input::SpeechStart, 1300);
        assert!(!e.private_input());
    }
}
