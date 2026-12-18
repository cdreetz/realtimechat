use rt_engine::{
    vad::{Vad, VadEvent, FRAME_SAMPLES},
    Effect, Engine, Input, WindowSource,
};
use rt_protocol::{Action, ChromeMode, Layout};

const OPEN: &str = "Open a new Chrome window on the left.";
const RIGHT: &str = "Move it right.";
const LEFT: &str = "Move it left.";

fn final_text(text: &str) -> Input {
    Input::Transcript {
        text: text.into(),
        is_final: true,
    }
}

fn receipt(id: u64, ok: bool) -> Input {
    Input::ActionResult {
        id,
        ok,
        detail: if ok { "Verified." } else { "Unavailable." }.into(),
    }
}

fn prior(mut e: Engine, command: &str, ok: bool) -> (Engine, u64) {
    e.push(Input::SpeechStart, 0);
    let effects = e.push(final_text(command), 1);
    let id = effects
        .iter()
        .find_map(|effect| match effect {
            Effect::Execute {
                id, early: false, ..
            } => Some(*id),
            _ => None,
        })
        .expect("explicit previous action");
    assert!(e.push(receipt(id, ok), 5).contains(&Effect::Done));
    e.push(Input::SpeechStart, 10);
    e.mark_voice();
    (e, id)
}

fn live() -> Engine {
    Engine::new(true)
        .with_live_guidance(true)
        .with_available_tools(true, false, false)
}

fn no_work(effects: &[Effect]) {
    for effect in effects {
        assert!(
            !matches!(
                effect,
                Effect::Execute { .. }
                    | Effect::Plan { .. }
                    | Effect::LocalQuestion { .. }
                    | Effect::Reply { .. }
                    | Effect::Speak { .. }
            ),
            "{effects:?}"
        );
    }
}

// 240 ms preroll. Decodes cover 800/1000/1200 ms, each delivered
// 160 ms later. The last 120 ms of the third decode are already quiet.
fn capture(e: &mut Engine, text: &str, case: &str) -> (Vad, u64) {
    let tone: [i16; FRAME_SAMPLES] =
        std::array::from_fn(|i| if i % 48 < 24 { 1000 } else { -1000 });
    let mut v = Vad::default();
    for frame in 1..=120 {
        let voiced =
            (13..=54).contains(&frame) || (case == "resumed" && (65..=68).contains(&frame));
        let event = if voiced {
            v.push(&tone)
        } else {
            v.push(&[0; FRAME_SAMPLES])
        };
        let at = 10 + (frame * 20) as u64;
        if event == Some(VadEvent::End) {
            if case.is_empty() {
                assert_eq!(frame, 75);
            }
            return (v, at);
        }
        if frame == 38 {
            let prefix = match case {
                "correction" => "Actually move it.",
                "other" => LEFT,
                "negative" => "Do not move it.",
                "quoted" => "She said move it.",
                _ => "Move it.",
            };
            no_work(&e.private_speech_partial(prefix.into(), at, &v, 30 * FRAME_SAMPLES));
        }
        if matches!(frame, 48 | 58 | 68) {
            if case == "missing" && frame == 58 {
                continue;
            }
            let part = match (case, frame) {
                ("changed", 58) => LEFT,
                ("punctuation", 58) => "Move it right!",
                ("shortened", 58) => "Move it.",
                _ => text,
            };
            let cutoff = match (case, frame) {
                ("replay", 58) => 40,
                ("future", 58) => 59,
                ("stale", 48) => 33,
                ("silent", 68) => 61,
                _ => frame - 8,
            };
            let time = if case == "burst" && frame == 58 {
                at - 130
            } else {
                at
            };
            no_work(&e.private_speech_partial(part.into(), time, &v, cutoff * FRAME_SAMPLES));
        }
        if frame == 68 {
            match case {
                "bypass" => e.invalidate_chrome_endpoint(),
                "legacy" => no_work(&e.push(
                    Input::Transcript {
                        text: text.into(),
                        is_final: false,
                    },
                    at + 1,
                )),
                "extended" => v.partial("move it and"),
                "interrupted" => {
                    e.push(Input::Interrupt, at + 1);
                }
                _ => {}
            }
            no_work(&e.private_chrome_endpoint(at, &v));
        }
    }
    panic!("expected a bounded endpoint");
}

fn dispatch(e: &mut Engine, text: &str, layout: Layout) -> (u64, u64) {
    let source = e.previous_chrome_source().unwrap();
    let (v, at) = capture(e, text, "");
    let effects = e.private_chrome_endpoint(at, &v);
    let [Effect::Execute {
        id,
        action,
        early: true,
    }] = effects.as_slice()
    else {
        panic!("expected one early placement, got {effects:?}");
    };
    assert_eq!(
        *action,
        Action::Chrome {
            mode: ChromeMode::Follow(layout)
        }
    );
    assert_eq!(e.placement_source(*id), Some(source));
    assert!(e.pending_chrome_endpoint() && e.private_input());
    assert!(e.private_chrome_endpoint(at, &v).is_empty());
    no_work(&e.push(Input::Tick, at + 5));
    (*id, at)
}

#[test]
fn dispatches_only_at_normal_end_and_waits_for_both_final_and_receipt() {
    for (text, side) in [(RIGHT, Layout::Right), (LEFT, Layout::Left)] {
        for (base, first) in [(live(), true), (Engine::new(true), false)] {
            let (mut e, launched) = prior(base, OPEN, true);
            assert_eq!(
                e.previous_chrome_source(),
                Some(WindowSource::Foreground(launched))
            );
            let (id, at) = dispatch(&mut e, text, side);
            let order = if first {
                [receipt(id, true), final_text(text)]
            } else {
                [final_text(text), receipt(id, true)]
            };
            let [before, after] = order;
            assert!(e.push(before, at + 20).is_empty());
            let finished = e.push(after, at + 210);
            assert!(finished.contains(&Effect::Done));
            assert!(finished
                .iter()
                .any(|ev| matches!(ev, Effect::Reply { text } if text == "Verified.")));
            assert!(e.private_input() && !e.pending_chrome_endpoint());
            assert_eq!(e.stats().actions, 2);
            assert_eq!(e.stats().early_actions, 1);
            assert_eq!(e.stats().rounds, 0);
            e.push(Input::SpeechStart, at + 220);
            assert_eq!(
                e.previous_chrome_source(),
                Some(WindowSource::Foreground(id))
            );
        }
    }
}

#[test]
fn independent_answer_can_supply_a_single_verified_parallel_target() {
    let mut e = live();
    e.push(Input::SpeechStart, 0);
    let action = Action::Chrome {
        mode: ChromeMode::NewWindowAt(Layout::Left),
    };
    e.bind_parallel_window(&[action], Some(41));
    let effects = e.push(
        Input::IndependentQuestion {
            text: "Explain gravity.".into(),
        },
        1,
    );
    let [Effect::Plan { id, .. }] = effects.as_slice() else {
        panic!()
    };
    e.parallel_result(41, true, None, 2);
    e.push(
        Input::ModelText {
            id: *id,
            text: "Masses attract.".into(),
        },
        3,
    );
    e.push(
        Input::ModelDone {
            id: *id,
            calls: vec![],
        },
        4,
    );
    e.push(Input::SpeechStart, 10);
    e.mark_voice();
    assert_eq!(e.previous_chrome_source(), Some(WindowSource::Parallel(41)));
    dispatch(&mut e, RIGHT, Layout::Right);
}

#[test]
fn insufficient_or_invalid_evidence_preserves_ordinary_final_routing() {
    for case in [
        "correction",
        "other",
        "negative",
        "quoted",
        "missing",
        "changed",
        "punctuation",
        "shortened",
        "replay",
        "future",
        "stale",
        "silent",
        "burst",
        "resumed",
        "bypass",
        "legacy",
        "extended",
        "interrupted",
        "expired",
        "late",
        "next_frame",
        "reset",
    ] {
        let (mut e, _) = prior(live(), OPEN, true);
        let (mut v, at) = capture(&mut e, RIGHT, case);
        let now = match case {
            "expired" => 31_000,
            "late" => at + 600,
            "next_frame" => {
                v.push(&[0; FRAME_SAMPLES]);
                at
            }
            "reset" => {
                v.reset();
                at
            }
            _ => at,
        };
        assert!(e.private_chrome_endpoint(now, &v).is_empty(), "{case}");
        assert!(!e.pending_chrome_endpoint());
        if !matches!(case, "interrupted" | "expired") {
            assert!(
                e.push(final_text(RIGHT), now + 1)
                    .iter()
                    .any(|effect| matches!(
                        effect,
                        Effect::Execute {
                            action: Action::Chrome {
                                mode: ChromeMode::Follow(Layout::Right)
                            },
                            early: false,
                            ..
                        }
                    )),
                "{case}"
            );
        }
    }
}

#[test]
fn endpoint_never_widens_the_prior_target_or_the_grammar() {
    for (base, command, success) in [
        (live(), OPEN, false),
        (live(), "Open Calculator.", true),
        (live(), "Open two Chrome windows side by side.", true),
        (live().with_launch_guidance(true), OPEN, true),
        (Engine::new(true).with_live_guidance(true), OPEN, true),
    ] {
        let (mut e, _) = prior(base, command, success);
        let (v, at) = capture(&mut e, RIGHT, "");
        assert!(e.private_chrome_endpoint(at, &v).is_empty(), "{command}");
    }
    for text in [
        "Move it to the right.",
        "Move it right now.",
        "Move it right?",
        "Move it to the top right.",
        "Move that window right.",
        "Move Chrome right.",
        "Move it right and open Notes.",
        "Please move it right.",
        "Do not move it right.",
    ] {
        let (mut e, _) = prior(live(), OPEN, true);
        let (v, at) = capture(&mut e, text, "");
        assert!(e.private_chrome_endpoint(at, &v).is_empty(), "{text}");
    }
}

#[test]
fn changed_final_blocks_other_work_and_retires_the_pin_even_after_receipt() {
    for arrived in [true, false] {
        for replacement in [
            LEFT,
            "Open Notes.",
            "What is gravity?",
            "Never move it right.",
        ] {
            let (mut e, _) = prior(live(), OPEN, true);
            let (id, at) = dispatch(&mut e, RIGHT, Layout::Right);
            if arrived {
                no_work(&e.push(receipt(id, true), at + 10));
            }
            let out = e.push(final_text(replacement), at + 20);
            no_work(&out);
            assert_eq!(out.contains(&Effect::CancelAction { id }), !arrived);
            assert!(out.iter().any(|x| matches!(x, Effect::Error { .. })));
            assert!(out.contains(&Effect::Done));
            assert!(e.private_input() && !e.pending_chrome_endpoint());
            no_work(&e.push(receipt(id, true), at + 30));
            no_work(&e.push(final_text(RIGHT), at + 40));
            e.push(Input::SpeechStart, at + 50);
            assert_eq!(e.previous_chrome_source(), None);
        }
    }
}
