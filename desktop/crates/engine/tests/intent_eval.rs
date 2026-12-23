//! Replay cumulative prefixes, just like an incremental speech recognizer.
//! No credentials or OS actions. Only the first local action counts.
use rt_engine::{Effect, Engine, Input};
use rt_protocol::{Action, App, Layout};
use std::time::Instant;

fn target(label: &str, name: &str) -> Option<Action> {
    if label == "reject" {
        return None;
    }
    if label == "describe" {
        return Some(Action::DescribeDesktop);
    }
    if label == "list_windows" {
        return Some(Action::ListWindows);
    }
    let app = match name {
        "editor" => App::Editor,
        "notes" => App::Notes,
        "browser" => App::Browser,
        "files" => App::Files,
        "calculator" => App::Calculator,
        "terminal" => App::Terminal,
        _ => panic!("missing target"),
    };
    Some(match label {
        "open" => Action::OpenApp { app },
        "focus" => Action::FocusApp { app },
        "left" => Action::SnapWindow {
            app,
            layout: Layout::Left,
        },
        "right" => Action::SnapWindow {
            app,
            layout: Layout::Right,
        },
        "max" => Action::SnapWindow {
            app,
            layout: Layout::Maximize,
        },
        _ => panic!("invalid label"),
    })
}

#[test]
fn local_intent_evaluation() {
    let mut engine = Engine::new(false);
    let mut positives = 0;
    let mut correct = 0;
    let mut negatives = 0;
    let mut timing = Vec::new();
    for line in include_str!("../data/intent-eval.tsv")
        .lines()
        .filter(|s| !s.starts_with('#'))
    {
        let mut row = line.split('\t');
        let expected = target(row.next().unwrap(), row.next().unwrap());
        let text = row.next().unwrap();
        engine.push(Input::SpeechStart, 0);
        for (n, end) in text
            .match_indices(' ')
            .map(|(i, _)| i)
            .chain([text.len()])
            .enumerate()
        {
            let effects = engine.push(
                Input::Transcript {
                    text: text[..end].into(),
                    is_final: false,
                },
                n as u64 * 180,
            );
            assert!(
                !effects.iter().any(|e| matches!(e, Effect::Execute { .. })),
                "premature action for {text}"
            );
        }
        let input = Input::Transcript {
            text: text.into(),
            is_final: true,
        };
        let start = Instant::now();
        let effects = engine.push(input, 4000);
        timing.push(start.elapsed().as_nanos());
        let actual = effects.into_iter().find_map(|e| match e {
            Effect::Execute { action, .. } => Some(action),
            _ => None,
        });
        if expected.is_some() {
            positives += 1;
            if actual.is_some() {
                assert_eq!(expected, actual, "wrong action for {text}");
                correct += 1;
            } else {
                println!("abstained: {text}");
            }
        } else {
            assert_eq!(actual, None, "false positive for {text}");
            negatives += 1;
        }
    }
    timing.sort_unstable();
    println!("local intents: {correct}/{positives} correct, 0/{negatives} false positives, 0 premature actions. Final dispatch p50={} ns p95={} ns",timing[timing.len()/2],timing[timing.len()*95/100]);
    assert!(correct * 100 >= positives * 85);
}

#[test]
fn dictation_confusion_is_final_only() {
    let mut engine = Engine::new(true);
    engine.push(Input::SpeechStart, 0);
    engine.mark_voice();
    let text = "Tight in Notes, Meet me at seven.";
    assert!(engine
        .push(
            Input::Transcript {
                text: text.into(),
                is_final: false
            },
            100
        )
        .is_empty());
    assert!(engine.push(Input::Tick, 500).is_empty());
    let out = engine.push(
        Input::Transcript {
            text: text.into(),
            is_final: true,
        },
        600,
    );
    assert!(matches!(out.as_slice(), [Effect::Execute {
        action: Action::TypeText { app: App::Notes, text },
        early:false, ..
    }] if text == "Meet me at seven."));
    engine.push(Input::SpeechStart, 700);
    let typed = engine.push(
        Input::Transcript {
            text: text.into(),
            is_final: true,
        },
        800,
    );
    assert!(!typed
        .iter()
        .any(|event| matches!(event, Effect::Execute { .. })));
}

#[test]
fn visibility_is_final_only_and_grounded_in_the_host_result() {
    for online in [false, true] {
        for text in [
            "Can you see my desktop?",
            "Can you see my screen right now?",
            "Hey, can you see my desktop?",
            "Can you see my desktop, please?",
            "Hey can you see my screen right now please?",
            "What apps are open?",
        ] {
            let mut engine = Engine::new(online).with_live_guidance(true);
            engine.push(Input::SpeechStart, 0);
            engine.mark_voice();
            let question = |is_final| Input::Transcript {
                text: text.into(),
                is_final,
            };
            assert!(engine.push(question(false), 300).is_empty());
            assert!(engine.push(Input::Tick, 1500).is_empty());
            let events = engine.push(question(true), 1600);
            let [Effect::Execute {
                id,
                action: Action::ListWindows,
                early: false,
            }] = events[..]
            else {
                panic!("Expected a single read-only desktop request, got {events:?}");
            };
            assert!(engine.private_input());
            let detail = "1. Slack (focused) · 2. Calculator";
            let reply = engine.push(
                Input::ActionResult {
                    id,
                    ok: true,
                    detail: detail.into(),
                },
                1650,
            );
            assert!(reply.iter().any(|e| matches!(e, Effect::Reply {text}
                if text.contains(detail) && text.contains("screen contents"))));
            assert!(reply.iter().any(|e| matches!(e, Effect::Speak {text}
                if !text.contains("Slack") && !text.contains("Calculator") && text.contains("screen contents"))));
            for event in &reply {
                if let Effect::Reply { text } | Effect::Speak { text } = event {
                    assert!(
                        text.ends_with(" Say “Inspect window one” to check available controls.")
                    );
                }
            }
            assert!(!reply
                .iter()
                .any(|e| matches!(e, Effect::Plan { .. } | Effect::Execute { .. })));
        }
    }
}

#[test]
fn spoken_question_wrappers_never_reparse_commands_or_quotations() {
    for phrase in [
        "Hey, open Calculator.",
        "Hey, look at my screen.",
        "Hey, what’s on my screen? Never mind.",
        "Hey, can you see my desktop and open Calculator?",
        "Hey, can you see my desktop? Never mind.",
        "Hey, can you see my desktop, please? Take that back.",
        "Hey, can you see my desktop, or actually my screen?",
        "Hey, “can you see my desktop?”",
        "She asked, “Hey, can you see my desktop?”",
        "Hey, don't check my desktop.",
        "Hey, can you see their desktop?",
        "How can you help me write a report?",
        "What can you do right now about the budget?",
    ] {
        let mut engine = Engine::new(true).with_live_guidance(true);
        engine.push(Input::SpeechStart, 0);
        engine.mark_voice();
        let partial = engine.push(
            Input::Transcript {
                text: "Hey, can you see my desktop".into(),
                is_final: false,
            },
            100,
        );
        assert!(partial.is_empty() && engine.push(Input::Tick, 1500).is_empty());
        let events = engine.push(
            Input::Transcript {
                text: phrase.into(),
                is_final: true,
            },
            1600,
        );
        if matches!(
            phrase,
            "Hey, look at my screen." | "Hey, what’s on my screen? Never mind."
        ) {
            // The greeting does not authorize capture. The screen request
            // must also stay out of the planner and conversation history.
            assert!(engine.private_input());
            assert!(events.contains(&Effect::Done));
            assert!(events.iter().all(|event| matches!(
                event,
                Effect::Reply { .. } | Effect::Speak { .. } | Effect::Done
            )));
            continue;
        }
        assert!(
            matches!(events.as_slice(), [Effect::Plan { text, speculative: false, .. }] if text == phrase),
            "{phrase}: {events:?}"
        );
    }
}

#[test]
fn mac_preview_explains_the_no_grant_option_before_asking_for_window_control() {
    for online in [true, false] {
        let mut engine = Engine::new(online).with_available_tools(true, false, false);
        for text in ["What can you help me with?", "Can you see my desktop?"] {
            engine.push(Input::SpeechStart, 0);
            let mut events = engine.push(
                Input::Transcript {
                    text: text.into(),
                    is_final: true,
                },
                1,
            );
            if text.starts_with("Can") {
                let [Effect::Execute {
                    id,
                    action: Action::ListWindows,
                    early: false,
                }] = events[..]
                else {
                    panic!("{events:?}");
                };
                events = engine.push(
                    Input::ActionResult {
                        id,
                        ok: true,
                        detail: "Preview only. No desktop changes.".into(),
                    },
                    2,
                );
            }
            assert!(!events.iter().any(|e| matches!(e, Effect::Plan { .. })));
            assert!(events.iter().any(|e| matches!(e, Effect::Reply { text }
                if text.contains("Preview") && text.contains("Launch only")
                   && text.contains("Session settings") && text.contains("List my windows"))));
            assert!(events.iter().any(|e| matches!(e, Effect::Speak { text }
                if text.contains("Launch only"))));
        }
    }
}

#[test]
fn no_control_hint_without_a_populated_live_window_list() {
    for (live, detail) in [
        (true, "No visible app windows found."),
        (false, "Preview only."),
    ] {
        let mut engine = Engine::new(true).with_live_guidance(live);
        engine.push(Input::SpeechStart, 0);
        let events = engine.push(
            Input::Transcript {
                text: "Can you see my desktop?".into(),
                is_final: true,
            },
            1,
        );
        let [Effect::Execute {
            id,
            action: Action::ListWindows,
            ..
        }] = events[..]
        else {
            panic!("{events:?}");
        };
        let reply = engine.push(
            Input::ActionResult {
                id,
                ok: true,
                detail: detail.into(),
            },
            2,
        );
        for event in reply {
            if let Effect::Reply { text } | Effect::Speak { text } = event {
                assert!(!text.contains("Inspect window"));
            }
        }
    }
}

#[test]
fn desktop_visibility_speaks_the_inventory_status_but_never_window_names() {
    const EMPTY: &str = "No visible app windows found.";
    const WINDOWS: &str = "1. PrivateApp (focused)";
    for limited in [false, true] {
        for screen in [false, true] {
            let mut engine = Engine::new(true)
                .with_live_guidance(true)
                .with_available_tools(true, screen, false)
                .with_launch_guidance(limited);
            for detail in [WINDOWS, EMPTY] {
                engine.push(Input::SpeechStart, 0);
                let actions = engine.push(
                    Input::Transcript {
                        text: "Can you see my desktop?".into(),
                        is_final: true,
                    },
                    1,
                );
                let [Effect::Execute {
                    id,
                    action: Action::ListWindows,
                    early: false,
                }] = actions[..]
                else {
                    panic!("{actions:?}");
                };
                assert!(engine.private_input());
                let reply = engine.push(
                    Input::ActionResult {
                        id,
                        ok: true,
                        detail: detail.into(),
                    },
                    2,
                );
                let [Effect::Reply { text }, Effect::Speak { text: spoken }, Effect::Done] =
                    reply.as_slice()
                else {
                    panic!("{reply:?}");
                };
                if detail == EMPTY {
                    assert!(text.starts_with(EMPTY));
                    assert_eq!(spoken, text);
                } else {
                    assert!(text.contains(WINDOWS));
                }
                assert!(!spoken.contains("PrivateApp"));
                for answer in [text, spoken] {
                    assert_eq!(
                        answer.contains("without reading screen contents"),
                        detail != EMPTY
                    );
                    assert_eq!(answer.contains("What am I looking at?"), screen);
                    assert_eq!(answer.contains("before sharing"), screen);
                    assert_eq!(answer.contains("Screen Recording"), !screen);
                    assert_eq!(
                        answer.contains("Inspect window one"),
                        !limited && detail != EMPTY
                    );
                }
            }
        }
    }
}

#[test]
fn screen_access_questions_explain_review_without_reading_the_desktop() {
    for phrase in [
        "What do you see?",
        "What can you see right now?",
        "Can you see my monitor?",
        "Do you have screen access?",
        "Hey, do you have access to my desktop?",
    ] {
        for screen in [false, true] {
            let mut engine = Engine::new(true)
                .with_live_guidance(true)
                .with_available_tools(true, screen, false);
            engine.push(Input::SpeechStart, 0);
            engine.mark_voice();
            let events = engine.push(
                Input::Transcript {
                    text: phrase.into(),
                    is_final: true,
                },
                1200,
            );
            let [Effect::Reply { text }, chunks @ .., Effect::Done] = events.as_slice() else {
                panic!("{phrase}: {events:?}");
            };
            let speech = chunks
                .iter()
                .map(|chunk| match chunk {
                    Effect::Speak { text } => text.trim(),
                    _ => panic!("{phrase}: {events:?}"),
                })
                .collect::<Vec<_>>()
                .join(" ");
            assert_eq!(text, &speech);
            assert_eq!(speech.contains("What am I looking at?"), screen);
            assert_eq!(speech.contains("Screen Recording"), !screen);
            assert!(engine.private_input());
        }
    }
}

#[test]
fn failed_or_withdrawn_desktop_questions_do_not_invent_observations() {
    let mut engine = Engine::new(true).with_live_guidance(true);
    for phrase in [
        "What can you help me with?",
        "What can you do?",
        "What can you do right now?",
        "How can you help me?",
        "Hey, what can you help me with, please?",
    ] {
        engine.push(Input::SpeechStart, 0);
        let partial = engine.push(
            Input::Transcript {
                text: phrase.into(),
                is_final: false,
            },
            1,
        );
        assert!(partial.is_empty() && engine.push(Input::Tick, 1500).is_empty());
        let help = engine.push(
            Input::Transcript {
                text: phrase.into(),
                is_final: true,
            },
            1600,
        );
        assert!(help.iter().any(|e| matches!(e, Effect::Reply {text} if text.contains("Calculator") && !text.contains("Preview"))));
        assert!(!help
            .iter()
            .any(|e| matches!(e, Effect::Plan { .. } | Effect::Execute { .. })));
    }
    engine.push(Input::SpeechStart, 2);
    let events = engine.push(
        Input::Transcript {
            text: "Can you see my desktop?".into(),
            is_final: true,
        },
        3,
    );
    let [Effect::Execute { id, .. }] = events[..] else {
        panic!()
    };
    let reply = engine.push(
        Input::ActionResult {
            id,
            ok: false,
            detail: "No WindowServer session.".into(),
        },
        4,
    );
    assert!(reply
        .iter()
        .any(|e| matches!(e, Effect::Reply {text} if text == "No WindowServer session.")));
    for phrase in [
        "Can you see my desktop? Never mind.",
        "Don't check my desktop.",
        "He asked “Can you see my desktop?”",
    ] {
        engine.push(Input::SpeechStart, 5);
        engine.push(
            Input::Transcript {
                text: "Can you see my desktop".into(),
                is_final: false,
            },
            6,
        );
        let final_events = engine.push(
            Input::Transcript {
                text: phrase.into(),
                is_final: true,
            },
            7,
        );
        assert!(
            !final_events
                .iter()
                .any(|e| matches!(e, Effect::Execute { .. })),
            "{phrase}"
        );
    }
}

#[test]
fn desktop_descriptions_need_an_explicit_desktop_reference() {
    for text in [
        "Show me",
        "What?",
        "What do you see?",
        "Please show me",
        "Tell me what's running",
        "List active",
    ] {
        let mut engine = Engine::new(false);
        engine.push(Input::SpeechStart, 0);
        engine.mark_voice();
        let out = engine.push(
            Input::Transcript {
                text: text.into(),
                is_final: true,
            },
            1200,
        );
        assert!(
            !out.iter().any(|e| matches!(e, Effect::Execute { .. })),
            "unexpected action for {text}"
        );
    }
}

#[test]
fn spoken_articles_never_authorize_launches() {
    for (voice, text, first) in [
        (
            true,
            "Put a browser on the left",
            Action::SnapWindow {
                app: App::Browser,
                layout: Layout::Left,
            },
        ),
        (
            true,
            "Put the browser on the left",
            Action::SnapWindow {
                app: App::Browser,
                layout: Layout::Left,
            },
        ),
        (
            true,
            "Put an editor on the right",
            Action::SnapWindow {
                app: App::Editor,
                layout: Layout::Right,
            },
        ),
        (
            true,
            "Open a browser on the left",
            Action::OpenApp { app: App::Browser },
        ),
        (
            false,
            "Put a browser on the left",
            Action::OpenApp { app: App::Browser },
        ),
    ] {
        let mut engine = Engine::new(false);
        engine.push(Input::SpeechStart, 0);
        if voice {
            engine.mark_voice();
        }
        engine.push(
            Input::Transcript {
                text: text.into(),
                is_final: false,
            },
            700,
        );
        let out = engine.push(
            Input::Transcript {
                text: format!("{text} and"),
                is_final: false,
            },
            900,
        );
        assert!(
            out.iter()
                .any(|op| matches!(op,Effect::Execute{action,early:true,..} if action == &first)),
            "{text}, voice={voice}, {out:?}"
        );
    }
}
