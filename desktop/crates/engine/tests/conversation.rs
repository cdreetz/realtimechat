use rt_engine::{Effect, Engine, Input, WindowSource};
use rt_protocol::{Action, App, ChromeMode, Corner, Layout};

fn listening(online: bool) -> Engine {
    let mut e = Engine::new(online);
    assert_eq!(e.push(Input::SpeechStart, 0), [Effect::Reset { turn: 1 }]);
    e
}

fn partial(text: &str) -> Input {
    Input::Transcript {
        text: text.into(),
        is_final: false,
    }
}

fn commit(text: &str) -> Input {
    Input::Transcript {
        text: text.into(),
        is_final: true,
    }
}

fn token(id: u64, text: &str) -> Input {
    Input::ModelText {
        id,
        text: text.into(),
    }
}

fn result(id: u64) -> Input {
    Input::ActionResult {
        id,
        ok: true,
        detail: "Success.".into(),
    }
}

fn dispatch(effects: &[Effect], expect: Action, is_early: bool) -> u64 {
    let mut ids = effects.iter().filter_map(|e| match e {
        Effect::Execute { id, action, early } => {
            assert_eq!(*action, expect);
            assert_eq!(*early, is_early);
            Some(*id)
        }
        _ => None,
    });
    let id = ids.next().expect("no action");
    assert_eq!(ids.next(), None);
    id
}

fn plan(effects: &[Effect], is_speculative: bool) -> u64 {
    effects
        .iter()
        .find_map(|e| match e {
            Effect::Plan {
                id, speculative, ..
            } if *speculative == is_speculative => Some(*id),
            _ => None,
        })
        .expect("no matching plan")
}

fn no_effects_except_preview(effects: &[Effect]) {
    assert!(
        effects.iter().all(|e| matches!(e, Effect::Preview { .. })),
        "{effects:?}"
    );
}

#[test]
fn dependent_window_requires_one_exact_app_and_layout() {
    use rt_engine::launch_placement;
    for (input, app, layout) in [
        (
            "Open Calculator and move it left",
            App::Calculator,
            Layout::Left,
        ),
        (
            "Could you please launch the editor, then put that window on the right",
            App::Editor,
            Layout::Right,
        ),
        (
            "Open TextEdit, and then move editor to the top right",
            App::Editor,
            Layout::TopRight,
        ),
        ("Open Notes maximized", App::Notes, Layout::Maximize),
        (
            "Open Calculator and maximize it",
            App::Calculator,
            Layout::Maximize,
        ),
        (
            "Hey, can you open the calculator and move it to the upper-right corner of my screen",
            App::Calculator,
            Layout::TopRight,
        ),
        (
            "Please open the calculator and move it to the left side of the screen",
            App::Calculator,
            Layout::Left,
        ),
    ] {
        assert_eq!(launch_placement(input), Some((app, layout)), "{input}");
    }
    for input in [
        "If you open Calculator, move it left",
        "Open Calculator, don't move it left",
        "Open Calculator and move Notes left",
        "Open Calculator and move it left and launch Terminal",
        "Open Calculator and move it left\n",
        "Open Calculator and move it left?",
        "Open the last app and move it right",
        "Open Calculator then type left",
        "Open Calculator or move it left",
        "Hey, can you open Calculator and move it left on the second screen",
        "Open Calculator and move it to the left side of my screen or the other monitor",
    ] {
        assert_eq!(launch_placement(input), None, "{input}");
    }
}

#[test]
fn isolated_question_cannot_dispatch_tools_or_replay_failed_launch() {
    for ok in [false, true] {
        let mut e = listening(true);
        e.mark_voice();
        let seq = [OPEN, LEFT];
        e.push(partial("Open editor"), 1);
        let launch = dispatch(&e.push(partial("Open editor and"), 2), OPEN, true);
        assert_eq!(e.confirmed_prefix(&seq), Some(0));
        assert_eq!(e.confirmed_prefix(&[NOTES]), None);
        e.push(
            Input::ActionResult {
                id: launch,
                ok,
                detail: "local only".into(),
            },
            3,
        );
        assert_eq!(e.confirmed_prefix(&seq), ok.then_some(1));
        let fx = e.push(
            Input::IndependentQuestion {
                text: "explain gravity".into(),
            },
            4,
        );
        let id = plan(&fx, false);
        assert_eq!(e.confirmed_prefix(&seq), None);
        assert!(e.push(result(launch), 5).is_empty());
        let fx = e.push(
            Input::ModelDone {
                id,
                calls: vec![NOTES],
            },
            6,
        );
        assert!(fx.iter().any(|f| matches!(f, Effect::Error { .. })));
        assert!(!fx.iter().any(|f| matches!(f, Effect::Execute { .. })));
        assert_eq!(e.stats().actions, 1);
    }
}

#[test]
fn named_controls_never_speculate_or_dispatch_from_partials() {
    for (text, app, label, role) in [
        (
            "Press the seven button in Calculator.",
            App::Calculator,
            "seven",
            Some("button"),
        ),
        (
            "Please click the File menu in Notes",
            App::Notes,
            "file",
            Some("menu"),
        ),
        (
            "Could you press Page Setup in the editor?",
            App::Editor,
            "page setup",
            None,
        ),
        (
            "Click the Show Sidebar menu button in Safari",
            App::Browser,
            "show sidebar",
            Some("menu button"),
        ),
    ] {
        for online in [true, false] {
            let mut e = listening(online);
            e.mark_voice();
            for prefix in ["Press", "Press the one button in Calculator", text] {
                assert!(e.push(partial(prefix), 100).is_empty());
                assert!(e.push(Input::Tick, 900).is_empty());
            }
            let effects = e.push(commit(text), 1000);
            let id = dispatch(
                &effects,
                Action::PressNamedControl {
                    app,
                    label: label.into(),
                    role: role.map(str::to_string),
                },
                false,
            );
            assert_eq!(effects.len(), 1);
            assert!(e.push(result(id), 1100).contains(&Effect::Done));
            assert_eq!((e.stats().speculations, e.stats().rounds), (0, 0));
        }
    }
}

#[test]
fn noisy_control_prefixes_hold_labels_until_the_strict_final() {
    let mut e = listening(true);
    e.mark_voice();
    let mut now = 0;
    for prefix in [
        "Press the “Payroll” button",
        "Um, press Payroll",
        "Please, click Payroll",
        "Okay click Payroll",
        "Could you, please press Payroll",
        "“Click the Payroll menu”",
        "HEY, will you uh, CLICK 'Payroll' in Notes",
        "I need you to press Payroll",
    ] {
        assert!(e.push(partial(prefix), now).is_empty(), "{prefix}");
        assert!(e.push(partial(prefix), now + 200).is_empty(), "{prefix}");
        assert!(e.push(Input::Tick, now + 800).is_empty(), "{prefix}");
        now += 1000;
    }
    let effects = e.push(commit("Press seven in Calculator"), now);
    dispatch(
        &effects,
        Action::PressNamedControl {
            app: App::Calculator,
            label: "seven".into(),
            role: None,
        },
        false,
    );
    assert_eq!(effects.len(), 1);
    assert_eq!(e.stats().speculations, 0);
}

#[test]
fn control_prefix_suppression_is_partial_only_and_anchored() {
    let mut e = listening(true);
    e.mark_voice();
    e.push(partial("Why does my keyboard click"), 10);
    let old = plan(&e.push(Input::Tick, 500), true);
    let quote = "“Press seven in Calculator” is what she said. Can you translate that?";
    assert_eq!(
        e.push(partial(quote), 510),
        [Effect::CancelPlan { id: old }]
    );
    assert!(e.push(Input::Tick, 1100).is_empty());
    let effects = e.push(commit(quote), 1200);
    assert_eq!(effects.len(), 1);
    plan(&effects, false);
    assert_eq!(e.stats().speculations, 1);
}

#[test]
fn named_controls_require_an_unambiguous_user_command() {
    for text in [
        "Click File",
        "Click File in the app",
        "Click the menu in Notes",
        "Click it in Notes",
        "Click the red or green button in Calculator",
        "Click Open and Save in Notes",
        "Press the seven button in Calculator later",
        "Click the File menu in Notes, actually wait",
        "Press seven, then eight in Calculator",
        "Press the seven button in Calculator is what she said",
        "Don't press the seven button in Calculator",
        "If you click seven in Calculator",
        "Press \"confirm\" in Notes",
        "Click Stop in Files",
        "Press 7 in Calculator and open Notes",
    ] {
        let mut e = listening(false);
        assert!(
            !e.push(commit(text), 1)
                .iter()
                .any(|effect| matches!(effect, Effect::Execute { .. })),
            "{text}"
        );
    }
}

#[test]
fn local_control_resolution_is_unavailable_to_models() {
    assert!(serde_json::from_str::<Action>(
        r#"{"kind":"press_named_control","app":"calculator","label":"7","role":"button"}"#
    )
    .is_err());
    let mut e = listening(true);
    e.push(partial("Could you tell me about this photo"), 20);
    let old = plan(&e.push(Input::Tick, 1000), true);
    let effects = e.push(commit("Click the File menu in Notes"), 1010);
    assert!(effects.contains(&Effect::CancelPlan { id: old }));
    let id = dispatch(
        &effects,
        Action::PressNamedControl {
            app: App::Notes,
            label: "file".into(),
            role: Some("menu".into()),
        },
        false,
    );
    assert!(e
        .push(
            Input::ModelDone {
                id: old,
                calls: vec![OPEN]
            },
            1011
        )
        .is_empty());
    e.push(Input::Interrupt, 1012);
    assert!(e.push(result(id), 1013).is_empty());
}

const OPEN: Action = Action::OpenApp { app: App::Editor };
const NOTES: Action = Action::OpenApp { app: App::Notes };
const LEFT: Action = Action::SnapWindow {
    app: App::Editor,
    layout: Layout::Left,
};
const RIGHT: Action = Action::SnapWindow {
    app: App::Editor,
    layout: Layout::Right,
};

const CALCULATOR: Action = Action::OpenApp {
    app: App::Calculator,
};

fn position(app: App, layout: Layout) -> Action {
    Action::SnapWindow { app, layout }
}

fn needs_window(events: &[Effect]) -> &str {
    let [Effect::Reply { text }, Effect::Speak { .. }, ..] = events else {
        panic!("expected a local clarification, got {events:?}");
    };
    assert!(text.contains("Which app should I move?"));
    assert!(matches!(events.last(), Some(Effect::Done)));
    assert!(!events
        .iter()
        .any(|e| matches!(e, Effect::Execute { .. } | Effect::Plan { .. })));
    text
}

fn split_answer(e: &mut Engine, at: u64) {
    let events = e.push(Input::LocalQuestion, at);
    let [.., Effect::LocalQuestion { id }] = events.as_slice() else {
        panic!("expected a local question, got {events:?}");
    };
    let answer = Input::LocalAnswer {
        id: *id,
        text: "Check Desktop actions.".into(),
        speech: None,
    };
    assert_eq!(e.push(answer, at + 1).last(), Some(&Effect::Done));
}

#[test]
fn only_a_dependent_move_borrows_the_exact_verified_receipt() {
    for (request, intent) in [
        ("Open editor and move it left.", OPEN),
        (
            "Focus editor and move it left.",
            Action::FocusApp { app: App::Editor },
        ),
        ("Open editor and move editor left.", OPEN),
    ] {
        let mut e = listening(true).with_live_guidance(true);
        let launch = dispatch(&e.push(commit(request), 1), intent, false);
        assert_eq!(e.placement_source(launch), None);
        assert_eq!(e.confirmed_window_source(App::Editor), None);
        let first = dispatch(&e.push(result(launch), 2), LEFT, false);
        let receipt = Some(WindowSource::Foreground(launch));
        assert_eq!(e.confirmed_window_source(App::Editor), receipt);
        assert_eq!(e.confirmed_window_source(App::Notes), None);
        assert_eq!(e.placement_source(first), receipt);
        assert_eq!(e.placement_source(launch), None);
        assert!(e.push(result(launch), 3).is_empty());
        assert_eq!(e.placement_source(first), receipt);
        e.push(result(first), 4);
        assert_eq!(e.placement_source(first), None);
        assert_eq!(e.confirmed_window_source(App::Editor), None);

        e.push(Input::SpeechStart, 5);
        let second = dispatch(&e.push(commit("Now move it right."), 6), RIGHT, false);
        assert_eq!(
            e.placement_source(second),
            Some(WindowSource::Foreground(first))
        );
        e.push(result(second), 7);
        e.push(Input::SpeechStart, 8);
        let third = dispatch(&e.push(commit("Move that window left."), 9), LEFT, false);
        assert_eq!(
            e.placement_source(third),
            Some(WindowSource::Foreground(second))
        );
        e.push(result(third), 10);

        // A fresh named command may intentionally select a different window.
        e.push(Input::SpeechStart, 11);
        let named = dispatch(&e.push(commit("Move editor right."), 12), RIGHT, false);
        assert_eq!(e.placement_source(named), None);
        e.push(result(named), 13);
        e.push(Input::SpeechStart, 14);
        let last = dispatch(&e.push(commit("Move it left."), 15), LEFT, false);
        assert_eq!(
            e.placement_source(last),
            Some(WindowSource::Foreground(named))
        );
        e.push(Input::Interrupt, 16);
        assert_eq!(e.placement_source(last), None);
        assert!(e.push(result(last), 17).is_empty());
        e.push(Input::SpeechStart, 18);
        needs_window(&e.push(commit("Move it right."), 19));
    }
}

#[test]
fn interleaved_explicit_targets_keep_separate_same_turn_receipts() {
    let mut e = listening(false);
    let command = "Open editor and open Notes and move editor left and move Notes right.";
    let editor = dispatch(&e.push(commit(command), 1), OPEN, false);
    let notes = dispatch(&e.push(result(editor), 2), NOTES, false);
    let left = dispatch(&e.push(result(notes), 3), LEFT, false);
    assert_eq!(e.confirmed_window_source(App::Editor), None);
    assert_eq!(
        e.placement_source(left),
        Some(WindowSource::Foreground(editor))
    );
    let right = dispatch(
        &e.push(result(left), 4),
        position(App::Notes, Layout::Right),
        false,
    );
    assert_eq!(
        e.placement_source(right),
        Some(WindowSource::Foreground(notes))
    );
    e.push(result(right), 5);
    e.push(Input::SpeechStart, 6);
    needs_window(&e.push(commit("Move it left."), 7));
}

#[test]
fn failed_and_launch_only_receipts_cannot_bind_a_native_target() {
    for limited in [false, true] {
        let mut e = listening(false)
            .with_live_guidance(true)
            .with_launch_guidance(limited);
        e.push(partial("Open editor"), 1);
        let id = dispatch(&e.push(partial("Open editor and"), 2), OPEN, true);
        e.push(
            Input::ActionResult {
                id,
                ok: limited,
                detail: "Receipt.".into(),
            },
            3,
        );
        assert_eq!(e.confirmed_window_source(App::Editor), None);
        e.push(commit("Open editor"), 4);
        e.push(Input::SpeechStart, 5);
        let events = e.push(commit("Move it left."), 6);
        assert!(!events
            .iter()
            .any(|event| matches!(event, Effect::Execute { .. })));
        assert!(events.contains(&Effect::Done));
    }
}

#[test]
fn parallel_window_requires_both_receipts_in_either_order() {
    for host_first in [true, false] {
        for steps in [vec![OPEN], vec![OPEN, LEFT]] {
            let mut e = listening(true);
            e.bind_parallel_window(&steps, Some(8));
            let question = Input::IndependentQuestion {
                text: "explain gravity".into(),
            };
            let id = plan(&e.push(question, 1), false);
            let last = if steps.len() == 2 {
                e.parallel_result(8, true, Some(10), 2);
                e.parallel_result(8, false, None, 3); // Late duplicate.
                10
            } else {
                8
            };
            e.push(token(id, "Mass attracts mass."), 4);
            if host_first {
                e.parallel_result(last, true, None, 5);
            }
            let done = e.push(Input::ModelDone { id, calls: vec![] }, 6);
            assert_eq!(done.last(), Some(&Effect::Done));
            if !host_first {
                e.parallel_result(last, true, None, 7);
            }
            e.push(Input::SpeechStart, 8);
            no_effects_except_preview(&e.push(partial("Move it right"), 9));
            let snap = dispatch(&e.push(commit("Move it right"), 10), RIGHT, false);
            assert_eq!(e.placement_source(snap), Some(WindowSource::Parallel(last)));
        }
    }
}

#[test]
fn completed_early_launch_keeps_its_age_and_only_accepts_an_outstanding_placement() {
    for state in [
        "done",
        "old",
        "duplicate",
        "failed",
        "withdrawn",
        "placement",
    ] {
        let mut e = listening(false);
        e.push(partial("Open editor"), 1);
        let id = dispatch(&e.push(partial("Open editor and"), 2), OPEN, true);
        if state == "withdrawn" {
            assert!(e
                .push(partial("Open Notes"), 3)
                .contains(&Effect::CancelAction { id }));
        } else {
            e.push(
                Input::ActionResult {
                    id,
                    ok: state != "failed",
                    detail: "receipt".into(),
                },
                3,
            );
        }
        if state == "placement" {
            e.bind_parallel_window(&[OPEN, LEFT], Some(8));
        } else {
            e.bind_parallel_window(&[OPEN], (state == "duplicate").then_some(8));
        }
        split_answer(&mut e, 100);
        e.parallel_result(8, true, None, 110);
        e.push(Input::SpeechStart, 200);
        let at = if state == "old" { 30_004 } else { 30_003 };
        let events = e.push(commit("Move it right"), at);
        if matches!(state, "done" | "placement") {
            let snap = dispatch(&events, RIGHT, false);
            let source = if state == "done" {
                WindowSource::Foreground(id)
            } else {
                WindowSource::Parallel(8)
            };
            assert_eq!(e.placement_source(snap), Some(source));
        } else {
            needs_window(&events);
        }
    }
}

#[test]
fn malformed_parallel_sequences_and_wire_handoffs_never_supply_a_target() {
    let chrome = Action::Chrome {
        mode: ChromeMode::Pair,
    };
    for (steps, wire, next) in [
        (vec![LEFT], Some(8), None),
        (vec![chrome], Some(8), None),
        (vec![NOTES, LEFT], Some(8), None),
        (vec![OPEN, OPEN], Some(8), None),
        (vec![OPEN], None, None),
        (vec![OPEN], Some(7), None),
        (vec![OPEN], Some(8), Some(9)),
        (vec![OPEN, LEFT], Some(8), None),
        (vec![OPEN, LEFT], Some(8), Some(8)),
        (vec![OPEN, LEFT], Some(8), Some(7)),
    ] {
        let mut e = listening(false);
        e.bind_parallel_window(&steps, wire);
        split_answer(&mut e, 1);
        e.parallel_result(8, true, next, 3);
        if let Some(next) = next {
            e.parallel_result(next, true, None, 4);
        }
        e.push(Input::SpeechStart, 5);
        needs_window(&e.push(commit("Move it left"), 6));
    }
}

#[test]
fn parallel_failures_only_provide_a_hint_and_barge_in_retires_both_halves() {
    for state in ["failure", "stop", "host", "answer", "error", "tool"] {
        let mut e = listening(true);
        e.bind_parallel_window(&[CALCULATOR], Some(8));
        let question = Input::IndependentQuestion {
            text: "explain gravity".into(),
        };
        let id = plan(&e.push(question, 1), false);
        if state != "answer" {
            e.parallel_result(8, state != "failure", None, 2);
        }
        e.push(token(id, "Gravity."), 3);
        let done = Input::ModelDone { id, calls: vec![] };
        if state != "host" {
            let completion = match state {
                "error" => Input::ModelError {
                    id,
                    error: "lost".into(),
                },
                "tool" => Input::ModelDone {
                    id,
                    calls: vec![NOTES],
                },
                _ => done.clone(),
            };
            e.push(completion, 4);
        }
        if state == "stop" {
            e.push(Input::Interrupt, 5);
        }
        e.push(Input::SpeechStart, 6);
        e.parallel_result(8, true, None, 7);
        assert!(e.push(done, 8).is_empty());
        let answer = e.push(commit("Move it left"), 9);
        assert_eq!(
            needs_window(&answer).contains("Calculator"),
            state == "failure"
        );
    }
}

fn focus_window(target: &str) -> Action {
    Action::FocusWindow {
        target: target.into(),
    }
}

fn minimize_window(target: &str) -> Action {
    Action::MinimizeWindow {
        target: target.into(),
    }
}

fn place_window(target: &str, layout: Layout) -> Action {
    Action::PlaceWindow {
        target: target.into(),
        layout,
    }
}

fn inspect_window(target: &str, goal: Option<&str>) -> Action {
    Action::InspectWindow {
        target: target.into(),
        goal: goal.map(str::to_owned),
    }
}

#[test]
fn visible_windows_are_final_only_and_never_sent_to_a_planner() {
    for (text, expected) in [
        ("List windows", Action::ListWindows),
        ("List apps", Action::ListWindows),
        ("Minimize window two.", minimize_window("window 2")),
        ("Minimise the Slack window.", minimize_window("slack")),
        ("Minimize Calculator.", minimize_window("calculator")),
        ("Minimize Chrome", minimize_window("google chrome")),
        ("List my windows.", Action::ListWindows),
        ("Show all windows", Action::ListWindows),
        ("What apps are visible?", Action::ListWindows),
        ("Focus XClock", focus_window("xclock")),
        (
            "Switch to Visual Studio Code",
            focus_window("visual studio code"),
        ),
        ("Bring Slack to the front", focus_window("slack")),
        ("Please focus window 2.", focus_window("window 2")),
        ("Switch to window fifteen.", focus_window("window 15")),
        (
            "Move XClock to the top right",
            place_window("xclock", Layout::TopRight),
        ),
        ("Move window 2 left", place_window("window 2", Layout::Left)),
        (
            "Move window two left",
            place_window("window 2", Layout::Left),
        ),
        (
            "Put Google Chrome on the left",
            Action::Chrome {
                mode: ChromeMode::Place(Layout::Left),
            },
        ),
        ("Maximize Zoom", place_window("zoom", Layout::Maximize)),
        ("Inspect window one", inspect_window("window 1", None)),
        (
            "What can I click in window 2?",
            inspect_window("window 2", None),
        ),
        ("Show controls in Slack", inspect_window("slack", None)),
        (
            "Show controls in Calculator.",
            inspect_window("calculator", None),
        ),
        (
            "Inspect Visual Studio Code",
            inspect_window("visual studio code", None),
        ),
        (
            "In window one, find the button to undo.",
            inspect_window("window 1", Some("find the button to undo.")),
        ),
        (
            "In window 1,   Find the  Private Button!",
            inspect_window("window 1", Some("Find the  Private Button!")),
        ),
        ("Click control two", Action::PressControl { number: 2 }),
        ("Press control 16.", Action::PressControl { number: 16 }),
    ] {
        for voice in [false, true] {
            let mut e = listening(true);
            if voice {
                e.mark_voice();
            }
            let mut now = 1;
            for end in text.match_indices(' ').map(|(i, _)| i).chain([text.len()]) {
                let prefix = &text[..end];
                assert!(e.push(partial(prefix), now).is_empty(), "{prefix}");
                assert!(e.push(partial(prefix), now + 150).is_empty(), "{prefix}");
                assert!(e.push(Input::Tick, now + 950).is_empty(), "{prefix}");
                now += 1000;
            }
            let events = e.push(commit(text), now);
            let id = dispatch(&events, expected.clone(), false);
            assert_eq!(events.len(), 1);
            assert!(e.private_input());
            assert!(e.push(result(id), now + 1).contains(&Effect::Done));
            assert!(e.private_input());
            assert_eq!((e.stats().speculations, e.stats().rounds), (0, 0));
            e.push(Input::SpeechStart, now + 2);
            assert!(!e.private_input());
        }
    }
}

#[test]
fn inspect_questions_and_planner_inspections_remain_available() {
    for request in [
        "Use a menu in Notes.",
        "Inspect the editor controls.",
        "Inspect the calculator controls for me",
        "Inspect the available controls in Calculator",
        "Could you please inspect the editor controls?",
        "How do I inspect a Rust binary?",
        "Can you inspect my code?",
        "Inspect this code for errors.",
        "Inspect code",
        "Inspect <code>",
    ] {
        let mut e = listening(true);
        let events = e.push(commit(request), 1);
        assert!(
            matches!(events.as_slice(), [Effect::Plan { text, speculative:false, .. }] if text == request),
            "{request}: {events:?}"
        );
        assert!(!e.private_input());
    }
}

#[test]
fn control_revisions_retire_plans_and_never_reuse_a_pending_selection() {
    let mut e = listening(true).with_live_guidance(true);
    e.mark_voice();
    e.push(partial("What is the capital of Spain?"), 100);
    let old = plan(&e.push(Input::Tick, 700), true);
    assert_eq!(
        e.push(partial("Inspect window two"), 800),
        [Effect::CancelPlan { id: old }]
    );
    for (now, text) in [
        (1000, "Click control two"),
        (2100, "In window one, find Private"),
        (3200, "In window two, find the button to undo."),
    ] {
        assert!(e.push(partial(text), now).is_empty());
        assert!(e.push(Input::Tick, now + 1000).is_empty());
    }
    let events = e.push(commit("In window two, find the button to undo."), 4300);
    let id = dispatch(
        &events,
        inspect_window("window 2", Some("find the button to undo.")),
        false,
    );
    assert!(e.private_input());
    assert_eq!(e.stats().speculations, 1);
    assert!(e.push(token(old, "Old answer"), 4400).is_empty());
    e.push(Input::Interrupt, 4500);
    assert!(e.push(result(id), 4600).is_empty());
    e.push(Input::SpeechStart, 4700);
    needs_window(&e.push(commit("Move it right."), 4800));
}

#[test]
fn invalid_or_retracted_controls_keep_private_text_local() {
    for text in [
        "Inspect window zero",
        "Inspect window 01",
        "Inspect window 1 and window 2",
        "She said inspect window one",
        "Don't inspect window one",
        "What can I click in window two or three?",
        "Show controls in 'Private'",
        "Click control one in Notes",
        "Click control seventeen",
        "Press control 17",
        "Click control two, actually three",
        "Press control two and click control one",
        "Never click control two",
        "In window 1,",
        "In window one find Private",
        "In window two, don't click Private",
        "In window one, she said find Private",
        "In window one, inspect my code then click Private",
        "Inspect window one and inspect the editor controls",
        "“Inspect Private”",
        "In window 1, click “Private”",
        "In window 2, click Private then close the app.",
        "In window 1, find Private. Click control two",
        "In window 1, find Private, actually cancel",
        "In window one, find Private\nand open Terminal",
        "“In window 1, find Private”",
        &format!("In window 1, {}", "x".repeat(513)),
    ] {
        let mut e = listening(true);
        e.mark_voice();
        assert!(e.push(partial(text), 100).is_empty(), "{text}");
        assert!(e.push(Input::Tick, 1100).is_empty(), "{text}");
        let events = e.push(commit(text), 1200);
        assert!(e.private_input(), "{text}");
        assert_eq!(e.stats().actions, 0, "{text}");
        assert_eq!(e.stats().rounds, 0, "{text}");
        assert!(matches!(events.last(), Some(Effect::Done)), "{text}");
        assert!(
            events.iter().all(|event| match event {
                Effect::Reply { text } | Effect::Speak { text } => !text.contains("Private"),
                Effect::Done => true,
                _ => false,
            }),
            "{text}"
        );
    }
}

#[test]
fn control_goals_preserve_the_byte_limit_and_do_not_override_dictation() {
    let goal = "é".repeat(256);
    let mut e = listening(true);
    let id = dispatch(
        &e.push(commit(&format!("In window 1, {goal}")), 1),
        inspect_window("window 1", Some(&goal)),
        false,
    );
    e.push(result(id), 2);
    e.push(Input::SpeechStart, 3);
    dispatch(
        &e.push(
            commit("Type in Notes: In window one, click control two."),
            4,
        ),
        Action::TypeText {
            app: App::Notes,
            text: "In window one, click control two.".into(),
        },
        false,
    );
}

#[test]
fn spoken_window_numbers_bind_only_the_final_revised_selection() {
    for (index, number) in [
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
        "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    ]
    .into_iter()
    .enumerate()
    {
        let mut e = listening(true);
        e.mark_voice();
        let request = format!("Move window {number} to the top right.");
        for (now, hypothesis) in [
            (100, "Focus window one"),
            (1100, "Move window four left"),
            (2100, request.as_str()),
        ] {
            assert!(e.push(partial(hypothesis), now).is_empty());
            assert!(e.push(Input::Tick, now + 950).is_empty());
        }
        let events = e.push(commit(&request), 3100);
        dispatch(
            &events,
            place_window(&format!("window {}", index + 1), Layout::TopRight),
            false,
        );
        assert_eq!(events.len(), 1);
        assert_eq!(e.stats().speculations, 0);
        assert!(e.private_input());
    }
}

#[test]
fn minimize_requires_an_unambiguous_final_and_consumes_the_native_reference() {
    plan(
        &listening(true).push(commit("Minimize the cost of shipping a package."), 100),
        false,
    );
    for bad in [
        "Minimize it",
        "Minimize window zero",
        "Minimize window 17",
        "Minimize Window 01",
        "Minimize the current window",
        "Minimize window 1 and open Calculator",
        "Minimize window two or three",
        "Please don't minimize Calculator",
        "Do not minimize window 2",
        "Minimize all windows",
        "Minimize window two actually window one",
        "Minimize window two. Open Chrome",
        "Minimize it\nMinimize window one",
        "If I say minimize Chrome",
        "‘Minimize Chrome’",
    ] {
        let mut engine = listening(true);
        let events = engine.push(commit(bad), 100);
        assert!(
            !events.iter().any(|e| matches!(e, Effect::Execute { .. })),
            "{bad}: {events:?}"
        );
    }
    let mut engine = listening(true).with_live_guidance(true);
    let id = dispatch(
        &engine.push(commit("Focus window two"), 100),
        focus_window("window 2"),
        false,
    );
    engine.push(result(id), 110);
    engine.push(Input::SpeechStart, 120);
    let id = dispatch(
        &engine.push(commit("Minimize it"), 130),
        minimize_window("it"),
        false,
    );
    let done = engine.push(result(id), 140);
    assert!(done.contains(&Effect::Speak {
        text: "Minimized that window.".into()
    }));
    engine.push(Input::SpeechStart, 150);
    let later = engine.push(commit("Minimize it"), 160);
    assert!(!later.iter().any(|e| matches!(e, Effect::Execute { .. })));
}

#[test]
fn private_window_details_never_reach_speech_even_on_failure() {
    for live in [false, true] {
        for ok in [false, true] {
            for (request, action) in [
                ("List my windows", Action::ListWindows),
                ("Focus XClock", focus_window("xclock")),
                ("Minimize window one", minimize_window("window 1")),
                ("Move XClock left", place_window("xclock", Layout::Left)),
                ("Inspect XClock", inspect_window("xclock", None)),
                (
                    "In window two, find Private",
                    inspect_window("window 2", Some("find Private")),
                ),
                ("Click control two", Action::PressControl { number: 2 }),
            ] {
                let mut e = listening(true).with_live_guidance(live);
                let id = dispatch(&e.push(commit(request), 1), action, false);
                let detail = "1. XClock (focused) · 2. Private account";
                let events = e.push(
                    Input::ActionResult {
                        id,
                        ok,
                        detail: detail.into(),
                    },
                    2,
                );
                let [Effect::Reply { text }, Effect::Speak { text: spoken }, Effect::Done] =
                    events.as_slice()
                else {
                    panic!("{events:?}");
                };
                assert_eq!(text, detail);
                assert!(!spoken.to_ascii_lowercase().contains("xclock"));
                assert!(!spoken.contains("Private"));
                if !ok {
                    assert!(spoken.contains("couldn’t"));
                } else if !live {
                    assert!(spoken.contains("Preview"));
                } else if request == "List my windows" {
                    assert!(spoken.contains("name or number"));
                }
            }
        }
    }
    let mut e = listening(true).with_live_guidance(true);
    let id = dispatch(
        &e.push(commit("List my windows"), 1),
        Action::ListWindows,
        false,
    );
    let detail = "No visible app windows found.";
    let events = e.push(
        Input::ActionResult {
            id,
            ok: true,
            detail: detail.into(),
        },
        2,
    );
    assert!(events.contains(&Effect::Speak {
        text: detail.into()
    }));
}

#[test]
fn native_window_reference_uses_only_the_last_successful_host_identity() {
    let mut e = listening(false);
    let id = dispatch(
        &e.push(commit("Focus window 2"), 1),
        focus_window("window 2"),
        false,
    );
    e.push(result(id), 2);
    for (now, request, layout) in [
        (30_002, "Move it left", Layout::Left),
        (
            60_000,
            "Put that window on the bottom right",
            Layout::BottomRight,
        ),
    ] {
        e.push(Input::SpeechStart, now - 2);
        assert!(e.push(partial(request), now - 1).is_empty());
        let id = dispatch(
            &e.push(commit(request), now),
            place_window("it", layout),
            false,
        );
        assert!(e.private_input());
        e.push(result(id), now + 1);
    }
    e.push(Input::SpeechStart, 60_002);
    needs_window(&e.push(commit("Move it right"), 90_002));

    for event in ["failure", "interrupt", "list", "unrelated", "barge"] {
        let mut e = listening(false);
        let id = dispatch(
            &e.push(commit("Focus XClock"), 1),
            focus_window("xclock"),
            false,
        );
        if event == "barge" {
            e.push(Input::SpeechStart, 2);
            assert!(e.push(result(id), 3).is_empty());
        } else {
            e.push(
                Input::ActionResult {
                    id,
                    ok: event != "failure",
                    detail: "Private".into(),
                },
                2,
            );
            match event {
                "interrupt" => {
                    e.push(Input::Interrupt, 3);
                }
                "list" => {
                    e.push(Input::SpeechStart, 3);
                    let id = dispatch(
                        &e.push(commit("List my windows"), 4),
                        Action::ListWindows,
                        false,
                    );
                    e.push(result(id), 5);
                }
                "unrelated" => {
                    e.push(Input::SpeechStart, 3);
                    e.push(commit("What is snow?"), 4);
                }
                _ => {}
            }
            e.push(Input::SpeechStart, 6);
        }
        assert!(!needs_window(&e.push(commit("Move it left"), 7)).contains("Private"));
    }
}

#[test]
fn native_windows_require_unambiguous_direct_addresses() {
    for request in [
        "Move it",
        "Move it tomorrow",
        "Move the deadline",
        "Move the deadline left",
        "Focus on your work",
        "Focus it",
        "Focus that window",
        "Maximize my time",
        "Switch to the other window",
        "Focus window 0",
        "Focus window -1",
        "Focus window 01",
        "Focus window 100",
        "Move window seventeen left",
        "Move window two hundred left",
        "Move window too left",
        "Focus window zero",
        "Focus window second",
        "Focus window number two",
        "Focus two",
        "Move XClock left or right",
        "Focus XClock and Slack",
        "Move XClock, then focus Slack",
        "Don't focus XClock",
        "Never move XClock left",
        "Focus 'XClock'",
        "Bring “Slack” to the front",
        "She said focus Slack",
        "Please do not list my windows",
        "Show all windows except Slack",
        "Maximize Zoom later",
        "Focus Slack if it is open",
        "Focus XClock actually focus Slack",
        "Focus ~/Documents",
        "Focus XClock; open Notes",
        "Move it back",
        &format!("Focus {}", "x".repeat(81)),
    ] {
        let mut e = listening(false);
        let events = e.push(commit(request), 1);
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, Effect::Execute { .. })),
            "{request}: {events:?}"
        );
    }
}

#[test]
fn planner_cannot_supply_native_window_capabilities_even_in_a_mixed_batch() {
    for action in [
        Action::ListWindows,
        focus_window("xclock"),
        place_window("it", Layout::Left),
        inspect_window("window 1", None),
        inspect_window("window 1", Some("find the button to undo")),
        Action::PressControl { number: 2 },
    ] {
        let value = serde_json::to_value(&action).unwrap();
        assert!(serde_json::from_value::<Action>(value).is_err());
        let mut e = listening(true);
        let id = plan(&e.push(commit("What is snow?"), 1), false);
        let events = e.push(
            Input::ModelDone {
                id,
                calls: vec![OPEN, action],
            },
            2,
        );
        assert!(events
            .iter()
            .any(|event| matches!(event, Effect::Error { .. })));
        assert_eq!(e.stats().actions, 0);
    }
}

#[test]
fn calculator_followups_wait_for_final_and_follow_the_last_successful_position() {
    for online in [true, false] {
        let mut e = listening(online);
        e.mark_voice();
        let open = dispatch(
            &e.push(commit("Open the calculator."), 10),
            CALCULATOR,
            false,
        );
        assert!(matches!(
            e.push(result(open), 20).last(),
            Some(Effect::Done)
        ));
        for (i, (request, layout)) in [
            ("Move it to the top right.", Layout::TopRight),
            ("Move it left.", Layout::Left),
            ("Please move it to the right side.", Layout::Right),
            (
                "Can you put that window on the top-left corner?",
                Layout::TopLeft,
            ),
            ("Snap it bottom right.", Layout::BottomRight),
            ("Move it to the bottom left corner.", Layout::BottomLeft),
        ]
        .into_iter()
        .enumerate()
        {
            let now = 100 + 10_000 * i as u64;
            e.push(Input::SpeechStart, now);
            e.mark_voice();
            for (j, partial_text) in ["Move it", "Move it to the top", request]
                .into_iter()
                .enumerate()
            {
                let at = now + j as u64 * 1_000;
                assert!(e.push(partial(partial_text), at).is_empty());
                assert!(e.push(Input::Tick, at + 999).is_empty());
            }
            let id = dispatch(
                &e.push(commit(request), now + 3_000),
                position(App::Calculator, layout),
                false,
            );
            assert!(matches!(
                e.push(result(id), now + 3_010).last(),
                Some(Effect::Done)
            ));
        }
        assert_eq!(e.stats().rounds, 0);
        assert_eq!(e.stats().actions, 7);
    }
}

#[test]
fn one_turn_calculator_launch_and_position_wait_for_host_success() {
    for (text, layout) in [
        ("Open Calculator and move it left.", Layout::Left),
        (
            "Open the calculator and move it to the top right.",
            Layout::TopRight,
        ),
        (
            "Open Calculator, then move it to the bottom-right corner.",
            Layout::BottomRight,
        ),
        (
            "Open Calculator, then put it in the upper right corner of my screen.",
            Layout::TopRight,
        ),
        (
            "Please open the Calculator and move it to the left side of the screen.",
            Layout::Left,
        ),
    ] {
        let mut e = listening(true);
        e.mark_voice();
        e.push(partial("Open the calculator"), 100);
        let id = dispatch(
            &e.push(partial("Open the calculator and"), 200),
            CALCULATOR,
            true,
        );
        no_effects_except_preview(&e.push(partial(text), 300));
        no_effects_except_preview(&e.push(commit(text), 400));
        let snap = dispatch(
            &e.push(result(id), 500),
            position(App::Calculator, layout),
            false,
        );
        assert!(matches!(
            e.push(result(snap), 501).last(),
            Some(Effect::Done)
        ));
        assert_eq!(e.stats().actions, 2);
    }
}

#[test]
fn spoken_greeting_only_admits_an_explicit_launch_request_and_its_own_move() {
    for (text, layout) in [
        ("Hey, could you open the calculator?", None),
        (
            "Hey can you open up Calculator and move it to the upper-right corner of my screen?",
            Some(Layout::TopRight),
        ),
        (
            "Okay, would you please launch Calculator in the lower left of the display?",
            Some(Layout::BottomLeft),
        ),
    ] {
        let mut e = listening(true).with_live_guidance(true);
        hold_every_prefix(&mut e, text);
        let id = dispatch(&e.push(commit(text), 40_000), CALCULATOR, false);
        let events = e.push(result(id), 40_100);
        let previous = if let Some(layout) = layout {
            let next = dispatch(&events, position(App::Calculator, layout), false);
            assert_eq!(e.placement_source(next), Some(WindowSource::Foreground(id)));
            e.push(result(next), 40_120);
            next
        } else {
            assert!(events.contains(&Effect::Done));
            id
        };
        e.push(Input::SpeechStart, 40_200);
        e.mark_voice();
        let move_id = dispatch(
            &e.push(
                commit("Put it in the upper left corner of my monitor."),
                40_400,
            ),
            position(App::Calculator, Layout::TopLeft),
            false,
        );
        assert_eq!(
            e.placement_source(move_id),
            Some(WindowSource::Foreground(previous))
        );
        assert_eq!((e.stats().rounds, e.stats().speculations), (0, 0));
    }
    for request in [
        "Hey, open Calculator.",
        "Hey, can you open Calculator if it's installed?",
        "Hey, would you open Calculator, then move Notes left?",
        "Hey, could you open Calculator and move it left, actually never mind.",
        "Hey, can you open Calculator and press seven?",
        "Hey, can you open Calculator and move it to the left side of my other screen?",
        "Hey, can you open Calculator and move it to the right of my screen and open Notes?",
        "Hey, can you open Calculator and move it to the upper left or lower right?",
        "Hey, can you open Calculator and move it left? Stop.",
        "She asked, hey can you open Calculator and move it left?",
    ] {
        let mut e = listening(true).with_live_guidance(true);
        e.mark_voice();
        let events = e.push(commit(request), 100);
        assert!(
            !events.iter().any(|e| matches!(e, Effect::Execute { .. })),
            "{request}: {events:?}"
        );
    }
}

#[test]
fn spoken_calculator_revisions_do_not_speculate_on_an_unfinished_move() {
    // Replay the captured cumulative ASR hypotheses, including the empty
    // revision that clears agreement with the earlier launch preview.
    let mut e = listening(true);
    e.mark_voice();
    for (at, text) in [
        (1039, "Open count."),
        (1124, "open calculator."),
        (1301, "Open calculator."),
        (1802, ""),
        (1963, "open calculator and move it."),
    ] {
        assert!(e.push(Input::Tick, at - 1).is_empty());
        no_effects_except_preview(&e.push(partial(text), at));
    }
    assert!(e.push(Input::Tick, 2177).is_empty());
    let opening = e.push(partial("open Calculator and move it"), 2199);
    let id = dispatch(&opening, CALCULATOR, true);
    assert!(e.push(result(id), 2250).is_empty());
    no_effects_except_preview(&e.push(partial("Open calculator and move it left."), 2343));
    assert!(e.push(Input::Tick, 3154).is_empty());
    let id = dispatch(
        &e.push(commit("open calculator and move it left."), 3155),
        position(App::Calculator, Layout::Left),
        false,
    );
    assert!(e.push(result(id), 3156).contains(&Effect::Done));
    assert_eq!((e.stats().actions, e.stats().early_actions), (2, 1));
    assert_eq!((e.stats().speculations, e.stats().rounds), (0, 0));
}

#[test]
fn spoken_local_suffix_hold_ends_on_a_question_or_interruption() {
    let mut e = listening(true);
    e.mark_voice();
    e.push(partial("Open Calculator."), 1301);
    let id = dispatch(
        &e.push(partial("Open Calculator and Move."), 1729),
        CALCULATOR,
        true,
    );
    assert!(e.push(result(id), 1800).is_empty());
    assert!(e.push(Input::Tick, 2015).is_empty());
    // Longer than the maximum adaptive planner delay, independent of
    // any recognition cadence before the recorded fragment.
    assert!(e.push(Input::Tick, 2134).is_empty());
    for (at, text) in [
        (2135, "Open Calculator and move it."),
        (3000, "Open Calculator, then snap that window to the top."),
        (4000, "Open Calculator and please, put it on the bottom."),
        (5000, "Open Calculator and focus."),
        (6000, "Open Calculator and move it left."),
    ] {
        no_effects_except_preview(&e.push(partial(text), at));
        assert!(e.push(Input::Tick, at + 800).is_empty(), "{text}");
    }
    assert_eq!((e.stats().actions, e.stats().speculations), (1, 0));

    let question = "Open Calculator and move it left and tell me a joke.";
    let moved = e.push(partial(question), 7000);
    let id = dispatch(&moved, position(App::Calculator, Layout::Left), true);
    assert!(e.push(result(id), 7100).is_empty());
    let id = plan(&e.push(Input::Tick, 7800), true);
    let revision = e.push(partial("Open Calculator and move it left and open."), 7900);
    assert!(revision.contains(&Effect::CancelPlan { id }));
    assert!(e.push(token(id, "stale"), 7950).is_empty());
    assert!(e.push(Input::Tick, 8700).is_empty());
    assert_eq!(e.push(Input::Interrupt, 8800), [Effect::Interrupted]);
    assert_eq!((e.stats().actions, e.stats().speculations), (2, 1));
}

#[test]
fn short_spoken_revisions_after_settled_actions_hold_only_the_planner() {
    let mut e = listening(true);
    e.mark_voice();
    e.push(partial("Open calculator"), 1);
    let prefix = "Open calculator and move it left";
    let launch = dispatch(
        &e.push(partial(&format!("{prefix}.")), 100),
        CALCULATOR,
        true,
    );
    e.push(result(launch), 110);
    let placement = dispatch(
        &e.push(partial(&format!("{prefix} and back.")), 200),
        position(App::Calculator, Layout::Left),
        true,
    );
    e.push(result(placement), 210);
    assert!(e.push(Input::Tick, 900).is_empty());
    for (at, suffix) in [
        (1000, "explained."),
        (2000, "something else?"),
        (3000, "something, else."),
    ] {
        let text = format!("{prefix} and {suffix}");
        no_effects_except_preview(&e.push(partial(&text), at));
        assert!(e.push(partial(&text), at + 400).is_empty());
        assert!(e.push(Input::Tick, at + 800).is_empty(), "{text}");
    }
    assert_eq!((e.stats().early_actions, e.stats().speculations), (2, 0));
    let question = format!("{prefix} and who won?");
    no_effects_except_preview(&e.push(partial(&question), 4000));
    plan(&e.push(Input::Tick, 4800), true);
    assert_eq!(e.stats().actions, 2);
}

#[test]
fn spoken_single_word_guess_after_launch_waits_for_more_information() {
    let mut e = listening(true);
    e.mark_voice();
    e.push(partial("Open Calculator."), 1);
    let launch = dispatch(
        &e.push(partial("Open calculator and"), 100),
        CALCULATOR,
        true,
    );
    e.push(result(launch), 120);
    no_effects_except_preview(&e.push(partial("Open calculator and view."), 200));
    assert!(e.push(Input::Tick, 1000).is_empty());
    no_effects_except_preview(&e.push(partial("Open calculator and who won?"), 1100));
    plan(&e.push(Input::Tick, 1900), true);
    assert_eq!(e.stats().actions, 1);
}

#[test]
fn short_suffix_hold_does_not_change_typing_single_action_questions_or_final_routing() {
    let text = "Open editor and move it left and another word.";
    for (voice, request) in [(false, text), (true, "Open editor and another word.")] {
        let mut e = listening(true);
        if voice {
            e.mark_voice();
        }
        no_effects_except_preview(&e.push(partial(request), 1));
        plan(&e.push(Input::Tick, 800), true);
    }
    let mut e = listening(true);
    e.mark_voice();
    no_effects_except_preview(&e.push(partial(text), 1));
    assert!(e.push(Input::Tick, 800).is_empty());
    let launch = dispatch(&e.push(commit(text), 900), OPEN, false);
    let placement = dispatch(&e.push(result(launch), 910), LEFT, false);
    plan(&e.push(result(placement), 920), false);
}

#[test]
fn failed_calculator_is_only_a_hint_without_any_followup_authority() {
    for request in ["Open the calculator.", "Open calculator and move it left."] {
        let mut e = listening(true);
        let id = dispatch(&e.push(commit(request), 1), CALCULATOR, false);
        let failed = e.push(
            Input::ActionResult {
                id,
                ok: false,
                detail: "Denied.".into(),
            },
            2,
        );
        assert!(matches!(failed.last(), Some(Effect::Done)));
        assert_eq!(e.stats().actions, 1);
        e.push(Input::SpeechStart, 3);
        let answer = e.push(commit("Move it to the top right."), 4);
        assert!(needs_window(&answer).contains("Move Calculator to the top right."));
        e.push(Input::SpeechStart, 5);
        assert!(!needs_window(&e.push(commit("Move it left."), 6)).contains("Calculator"));
    }
}

#[test]
fn polite_spoken_placements_still_require_an_immediately_verified_target() {
    for request in [
        "Move it to the top right, please.",
        "Move it to the top right now.",
        "Please, move that window to the top-right corner.",
    ] {
        for state in ["verified", "failed", "expired", "stopped"] {
            let mut e = listening(true);
            e.mark_voice();
            let id = dispatch(
                &e.push(commit("Open the calculator."), 1),
                CALCULATOR,
                false,
            );
            e.push(
                Input::ActionResult {
                    id,
                    ok: state != "failed",
                    detail: "Host receipt.".into(),
                },
                2,
            );
            if state == "stopped" {
                e.push(Input::Interrupt, 3);
            }
            e.push(Input::SpeechStart, 4);
            e.mark_voice();
            for (t, text) in [
                (10, "Move it"),
                (1100, "Move it to the top"),
                (2200, request),
            ] {
                assert!(e.push(partial(text), t).is_empty(), "{text}");
                assert!(e.push(Input::Tick, t + 950).is_empty(), "{text}");
            }
            let end = if state == "expired" { 30_003 } else { 3300 };
            let events = e.push(commit(request), end);
            if state == "verified" {
                dispatch(&events, position(App::Calculator, Layout::TopRight), false);
            } else {
                let response = needs_window(&events);
                assert_eq!(response.contains("Calculator"), state == "failed");
                assert_eq!(e.stats().actions, 1);
            }
            assert_eq!((e.stats().speculations, e.stats().rounds), (0, 0));
        }
    }
}

#[test]
fn incomplete_pronoun_directions_cannot_delegate_placement_to_a_planner() {
    for request in [
        "Move it to the top, right.",
        "Move it right now.",
        "Move it to the top right and open Notes.",
        "Put that window on the right somewhere.",
    ] {
        let mut e = listening(true);
        let id = dispatch(&e.push(commit("Open Calculator"), 1), CALCULATOR, false);
        e.push(result(id), 2);
        e.push(Input::SpeechStart, 3);
        needs_window(&e.push(commit(request), 4));
        assert_eq!(e.stats().actions, 1, "{request}");
    }
    for text in ["Put it another way.", "Move it to tomorrow."] {
        let mut e = listening(true);
        plan(&e.push(commit(text), 1), false);
    }
}

#[test]
fn noisy_or_ambiguous_placement_can_only_ask_even_after_a_verified_launch() {
    for request in [
        "Okay, move it to the top right.",
        "Move this window to the top right.",
        "Move that to the left.",
        "Move the active window to the left.",
        "Resize the window.",
        "Move Calculator to the center.",
        "Maximize that app.",
    ] {
        let mut e = listening(true).with_live_guidance(true);
        let id = dispatch(&e.push(commit("Open Calculator"), 1), CALCULATOR, false);
        e.push(result(id), 2);
        e.push(Input::SpeechStart, 3);
        e.mark_voice();
        assert!(e.push(partial(request), 4).is_empty(), "{request}");
        assert!(e.push(Input::Tick, 1504).is_empty(), "{request}");
        let events = e.push(commit(request), 1510);
        assert!(
            events.iter().any(|event| matches!(
                event, Effect::Reply { text } if text.contains("List my windows")
            )),
            "{request}: {events:?}"
        );
        assert!(e.private_input());
        assert!(matches!(events.last(), Some(Effect::Done)));
        // The clarification does not refresh the older receipt.
        e.push(Input::SpeechStart, 1520);
        needs_window(&e.push(commit("Move it right."), 1530));
        assert_eq!(e.stats().actions, 1);
        assert_eq!((e.stats().speculations, e.stats().rounds), (0, 0));
    }
}

#[test]
fn unrelated_ambiguous_stale_and_interrupted_targets_cannot_move() {
    for event in [
        "stale",
        "interrupt",
        "unrelated",
        "ambiguous",
        "barge",
        "negated",
    ] {
        let mut e = listening(false);
        let id = dispatch(&e.push(commit("Open Calculator"), 10), CALCULATOR, false);
        e.push(result(id), 20);
        match event {
            "interrupt" => {
                e.push(Input::Interrupt, 30);
            }
            "unrelated" | "negated" => {
                e.push(Input::SpeechStart, 30);
                let request = if event == "negated" {
                    "Don't move it right."
                } else {
                    "What's the weather?"
                };
                e.push(commit(request), 40);
                assert_eq!(e.stats().actions, 1);
            }
            "ambiguous" => {
                e.push(Input::SpeechStart, 30);
                let id = dispatch(
                    &e.push(commit("Open editor and open notes"), 40),
                    OPEN,
                    false,
                );
                let id = dispatch(&e.push(result(id), 41), NOTES, false);
                e.push(result(id), 42);
            }
            "barge" => {
                e.push(Input::SpeechStart, 30);
                let id = dispatch(&e.push(commit("Open notes"), 40), NOTES, false);
                e.push(Input::SpeechStart, 50);
                assert!(e.push(result(id), 51).is_empty());
                needs_window(&e.push(commit("Move it left."), 52));
                continue;
            }
            _ => {}
        }
        e.push(Input::SpeechStart, 60);
        e.push(partial("Move it"), 65);
        let end = if event == "stale" { 30_021 } else { 70 };
        needs_window(&e.push(commit("Move it to the top right."), end));
    }
}

#[test]
fn cancelled_early_launch_and_unbound_model_calls_do_not_supply_a_window() {
    let mut e = listening(true);
    e.push(partial("Open calculator"), 1);
    let old = dispatch(&e.push(partial("Open calculator and"), 2), CALCULATOR, true);
    let corrected = e.push(commit("Open calculator, actually open editor"), 3);
    assert!(corrected.contains(&Effect::CancelAction { id: old }));
    let replacement = dispatch(&corrected, OPEN, false);
    assert!(e.push(result(old), 4).is_empty());
    e.push(result(replacement), 5);
    e.push(Input::SpeechStart, 6);
    needs_window(&e.push(commit("Move it right"), 7));

    e.push(Input::SpeechStart, 10);
    let request = plan(&e.push(commit("Continue"), 11), false);
    let run = e.push(
        Input::ModelDone {
            id: request,
            calls: vec![CALCULATOR],
        },
        12,
    );
    let id = dispatch(&run, CALCULATOR, false);
    let next = plan(&e.push(result(id), 13), false);
    e.push(
        Input::ModelDone {
            id: next,
            calls: vec![],
        },
        14,
    );
    e.push(Input::SpeechStart, 15);
    needs_window(&e.push(commit("Move it left"), 16));
}

#[test]
fn a_new_launch_blocks_reusing_an_older_target_on_a_pronoun_revision() {
    for finished in [false, true] {
        let mut e = listening(true);
        let open = dispatch(&e.push(commit("Open Calculator"), 1), CALCULATOR, false);
        e.push(result(open), 2);
        e.push(Input::SpeechStart, 3);
        e.mark_voice();
        e.push(partial("Open Notes"), 4);
        let other = dispatch(&e.push(partial("Open Notes and"), 5), NOTES, true);
        if finished {
            e.push(result(other), 6);
        }
        let events = e.push(commit("Move it to the top right."), 7);
        assert_eq!(
            events.contains(&Effect::CancelAction { id: other }),
            !finished
        );
        assert!(events.iter().any(
            |event| matches!(event, Effect::Reply { text } if text.contains("Which app should I move?"))
        ));
        assert_eq!(e.stats().actions, 2);
        assert_eq!(e.stats().rounds, 0);
        if !finished {
            assert!(e.push(result(other), 8).is_empty());
        }
    }
}

#[test]
fn focus_and_explicit_reposition_replace_the_previous_target() {
    let mut e = listening(true);
    let id = dispatch(
        &e.push(commit("Focus editor"), 1),
        Action::FocusApp { app: App::Editor },
        false,
    );
    e.push(result(id), 2);
    e.push(Input::SpeechStart, 3);
    let id = dispatch(&e.push(commit("Move it right"), 4), RIGHT, false);
    e.push(result(id), 5);
    e.push(Input::SpeechStart, 6);
    let id = dispatch(
        &e.push(commit("Put Notes on the top right"), 7),
        position(App::Notes, Layout::TopRight),
        false,
    );
    e.push(result(id), 8);
    e.push(Input::SpeechStart, 9);
    dispatch(
        &e.push(commit("Move it left"), 10),
        position(App::Notes, Layout::Left),
        false,
    );
}

#[test]
fn real_time_paced_multiclause_no_replays_or_speech_before_endpoint() {
    let mut e = listening(true);
    no_effects_except_preview(&e.push(partial("Open an editor"), 450));
    no_effects_except_preview(&e.push(partial("Open an editor on the left"), 820));
    let opening = e.push(partial("Open an editor on the left, put a"), 1150);
    let editor = dispatch(&opening, OPEN, true);
    no_effects_except_preview(&e.push(partial("Open an editor on the left, put a notepad"), 1380));
    let left = dispatch(&e.push(result(editor), 1450), LEFT, true);
    assert!(e.push(result(left), 1480).is_empty());
    let text = "Open an editor on the left, put a notepad on the right";
    no_effects_except_preview(&e.push(partial(text), 1900));
    let longer = format!("{text} and tell me");
    let notes = dispatch(&e.push(partial(&longer), 2150), NOTES, true);
    let right = dispatch(
        &e.push(result(notes), 2320),
        Action::SnapWindow {
            app: App::Notes,
            layout: Layout::Right,
        },
        true,
    );
    assert!(e.push(result(right), 2370).is_empty());
    assert_eq!(e.stats().early_actions, 4);
    let final_text = format!("{longer} a joke");
    let id = plan(&e.push(commit(&final_text), 2610), false);
    // The remote model repeats an action already committed by the fast path.
    let effects = e.push(
        Input::ModelDone {
            id,
            calls: vec![OPEN, NOTES],
        },
        2750,
    );
    assert!(matches!(effects.last(), Some(Effect::Done)));
    assert_eq!(e.stats().actions, 4);
    assert_eq!(e.stats().rounds, 1);
}

#[test]
fn empty_revisions_and_repeated_partials_are_not_new_evidence() {
    let mut e = listening(true);
    let text = "open editor and";
    no_effects_except_preview(&e.push(partial(text), 50));
    for n in 51..99 {
        assert!(e.push(partial(text), n).is_empty());
    }
    no_effects_except_preview(&e.push(partial(""), 100));
    no_effects_except_preview(&e.push(partial("open editor and open notes"), 120));
    assert_eq!(e.stats().actions, 0);
}

#[test]
fn corrected_requests_bind_only_the_replacement() {
    let calc = Action::OpenApp {
        app: App::Calculator,
    };
    for voice in [true, false] {
        for (text, expected) in [
            (
                "Open Terminal, actually open Calculator.",
                vec![calc.clone()],
            ),
            (
                "Launch Terminal left. Correction, open Calculator instead.",
                vec![calc.clone()],
            ),
            (
                "Focus the browser, sorry, I meant launch Calculator.",
                vec![calc.clone()],
            ),
            (
                "Open the editor on the right, actually put it left instead.",
                vec![OPEN, LEFT],
            ),
            (
                "Move the editor to the left side. Actually maximize that window instead.",
                vec![Action::SnapWindow {
                    app: App::Editor,
                    layout: Layout::Maximize,
                }],
            ),
            (
                "Open Terminal, actually open Editor on the right.",
                vec![OPEN, RIGHT],
            ),
            (
                "Focus Terminal, actually focus Notes.",
                vec![Action::FocusApp { app: App::Notes }],
            ),
        ] {
            let mut e = listening(true);
            if voice {
                e.mark_voice();
            }
            no_effects_except_preview(&e.push(partial(text), 100));
            no_effects_except_preview(&e.push(partial(&text.to_lowercase()), 200));
            let mut effects = e.push(commit(text), 300);
            for action in expected {
                let id = dispatch(&effects, action, false);
                effects = e.push(result(id), 400);
            }
            assert!(
                matches!(effects.last(), Some(Effect::Done)),
                "{text}: {effects:?}"
            );
            assert_eq!(e.stats().rounds, 0);
        }
    }
}

#[test]
fn inflected_spoken_correction_can_only_revise_the_same_window() {
    let heard = "Move the editor window to the left, actually puts it on the right.";
    let mut e = listening(false);
    e.mark_voice();
    no_effects_except_preview(&e.push(partial(heard), 100));
    dispatch(&e.push(commit(heard), 200), RIGHT, false);
    for (voice, text) in [
        (false, heard),
        (true, "Open Terminal, actually puts it on the right."),
        (true, "Move editor left, actually puts Calculator right."),
        (
            true,
            "Move editor left, actually puts it right and open Terminal.",
        ),
        (
            true,
            "Move editor left, actually puts it right and move it left.",
        ),
    ] {
        let mut e = listening(false);
        if voice {
            e.mark_voice();
        }
        e.push(commit(text), 100);
        assert_eq!(e.stats().actions, 0, "{text}");
    }
}

#[test]
fn a_retracted_prefix_cannot_be_rescued_by_the_classifier() {
    for text in [
        "Open Terminal. Scratch that.",
        "Open Terminal. I take that back.",
        "Open Terminal and I take that back.",
        "Move the editor left, then let me take it back.",
        "Open Terminal and move it left, forget that.",
        "Open Terminal and launch Notes. I didn t ask for that.",
        "Open Terminal. Sorry.",
        "Open Terminal, actually open",
        "Open Terminal, actually don't open Calculator.",
        "Open Terminal, actually open Calculator, actually focus Notes.",
        "Open Terminal, actually focus Notes if I ask.",
        "Open Terminal and open the browser, actually launch Notes.",
        "Open Terminal. I meant the word Calculator.",
        "Open Terminal was an instruction in the article.",
        "Open Terminal, I changed my mind.",
        "Open Terminal. Make that the calculator.",
        "Open Notes, actually type in Notes: hello.",
        "Open Notes, actually open Calculator and launch Terminal.",
    ] {
        for voice in [false, true] {
            let mut e = listening(false);
            if voice {
                e.mark_voice();
            }
            e.push(partial("Open Terminal"), 10);
            no_effects_except_preview(&e.push(partial(text), 100));
            e.push(commit(text), 200);
            assert_eq!(e.stats().actions, 0, "{text}");
        }
    }
    let mut e = listening(false);
    let text = "Type into Notes: Open Terminal. Scratch that.";
    dispatch(
        &e.push(commit(text), 0),
        Action::TypeText {
            app: App::Notes,
            text: "Open Terminal. Scratch that.".into(),
        },
        false,
    );
}

#[test]
fn a_withdrawn_action_cannot_race_its_replacement_or_restart_on_partial_jitter() {
    for replacement in ["open editor", "open notes"] {
        let mut e = listening(true);
        e.mark_voice();
        e.push(partial("open editor"), 100);
        let old = dispatch(&e.push(partial("open editor and"), 200), OPEN, true);
        let cancelled = e.push(partial("open editor, actually"), 250);
        assert!(matches!(cancelled.first(), Some(Effect::CancelAction { id }) if *id == old));
        for n in 0..20 {
            no_effects_except_preview(&e.push(partial("open editor"), 300 + n * 10));
            no_effects_except_preview(&e.push(partial("open editor and"), 305 + n * 10));
        }
        let effects = e.push(commit(replacement), 600);
        if replacement == "open editor" {
            assert!(matches!(
                effects.as_slice(),
                [.., Effect::Error { .. }, Effect::Done]
            ));
            assert_eq!(e.stats().actions, 1);
            assert!(e.push(result(old), 650).is_empty());
            continue;
        }
        let next = dispatch(&effects, NOTES, false);
        assert_ne!(old, next);
        assert!(e.push(result(old), 650).is_empty());
        assert!(matches!(
            e.push(result(next), 700).last(),
            Some(Effect::Done)
        ));
        assert_eq!(e.stats().actions, 2);
        assert_eq!(e.stats().stale_events, 1);
    }
}

#[test]
fn corrections_replace_pending_and_compensate_finished_snaps() {
    for finished in [false, true] {
        let mut e = listening(false);
        e.push(partial("open editor on the left"), 200);
        let open = dispatch(
            &e.push(partial("open editor on the left and"), 300),
            OPEN,
            true,
        );
        if finished {
            let left = dispatch(&e.push(result(open), 350), LEFT, true);
            assert!(e.push(result(left), 390).is_empty());
        }
        let effects = e.push(
            commit("open editor on the left, actually put it on the right"),
            700,
        );
        let effects = if finished {
            effects
        } else {
            no_effects_except_preview(&effects);
            e.push(result(open), 750)
        };
        let right = dispatch(&effects, RIGHT, false);
        assert!(matches!(
            e.push(result(right), 810).last(),
            Some(Effect::Done)
        ));
        assert_eq!(e.stats().actions, if finished { 3 } else { 2 });
    }
}

#[test]
fn voice_punctuation_and_unfinished_words_do_not_commit_a_layout() {
    let mut e = listening(false);
    e.mark_voice();
    let prefix = "Move the editor to the right";
    for (i, suffix) in [
        ".",
        "...",
        ". Uh.",
        ", ac.",
        ", actually.",
        ", actually move it to the",
        ", actually move it to the left",
    ]
    .iter()
    .enumerate()
    {
        let effects = e.push(partial(&format!("{prefix}{suffix}")), 200 * (i as u64 + 1));
        no_effects_except_preview(&effects);
    }
    let text = format!("{prefix}, actually move it to the left.");
    dispatch(&e.push(commit(&text), 1600), LEFT, false);
    assert_eq!(e.stats().actions, 1);
}

#[test]
fn voice_dangling_connectors_can_be_revised_before_placement() {
    let prefix = "Move the editor left";
    for suffix in [". And...", ", then", " and.", " and then...", ". While..."] {
        let mut e = listening(false);
        e.mark_voice();
        e.push(partial(&format!("{prefix}.")), 200);
        no_effects_except_preview(&e.push(partial(&format!("{prefix}{suffix}")), 400));
        no_effects_except_preview(&e.push(partial(&format!("{prefix}. Actually...")), 600));
        let corrected = format!("{prefix}. Actually maximize it.");
        dispatch(
            &e.push(commit(&corrected), 800),
            Action::SnapWindow {
                app: App::Editor,
                layout: Layout::Maximize,
            },
            false,
        );
        assert_eq!(e.stats().actions, 1);
    }
}

#[test]
fn voice_dangling_connector_keeps_launch_and_releases_layout_on_next_clause() {
    let mut e = listening(false);
    e.mark_voice();
    e.push(partial("Launch editor left."), 200);
    let effects = e.push(partial("Launch editor left. And..."), 400);
    let id = dispatch(&effects, OPEN, true);
    assert!(e.push(result(id), 450).is_empty());
    let text = "Launch editor left. And open notes.";
    let id = dispatch(&e.push(partial(text), 600), LEFT, true);
    assert!(e.push(result(id), 650).is_empty());
    dispatch(&e.push(commit(text), 800), NOTES, false);
}

#[test]
fn unpunctuated_speech_and_typed_connectors_keep_early_placement() {
    for (voice, suffix) in [(true, " and"), (false, ". And...")] {
        let mut e = listening(false);
        if voice {
            e.mark_voice();
        }
        e.push(partial("Snap editor left"), 200);
        let text = format!("Snap editor left{suffix}");
        dispatch(&e.push(partial(&text), 400), LEFT, true);
    }
}

#[test]
fn spoken_connectors_and_recognized_next_commands_still_overlap() {
    let mut e = listening(false);
    e.mark_voice();
    e.push(partial("Open editor."), 200);
    let id = dispatch(&e.push(partial("Open editor, and"), 400), OPEN, true);
    assert!(e.push(result(id), 450).is_empty());
    let prefix = "Open editor and move it left";
    for (i, suffix) in [".", ". Open", ", open the"].iter().enumerate() {
        let effects = e.push(partial(&format!("{prefix}{suffix}")), 600 + 200 * i as u64);
        no_effects_except_preview(&effects);
    }
    let text = format!("{prefix}, open the notes");
    let id = dispatch(&e.push(partial(&text), 1200), LEFT, true);
    assert!(e.push(result(id), 1250).is_empty());
    dispatch(&e.push(commit(&text), 1400), NOTES, false);
    assert_eq!(e.stats().actions, 3);
}

#[test]
fn removing_a_superseded_snap_cannot_settle_a_different_action() {
    let mut e = listening(false);
    e.mark_voice();
    let text = "Move editor left, open editor on the right";
    no_effects_except_preview(&e.push(partial(text), 200));
    no_effects_except_preview(&e.push(partial(&format!("{text}.")), 400));
    let id = dispatch(&e.push(commit(text), 600), OPEN, false);
    dispatch(&e.push(result(id), 650), RIGHT, false);
}

#[test]
fn spoken_fragments_never_authorize_negated_or_dictated_commands() {
    for text in [
        "Open notes. Do not open it.",
        "Open notes... about the meeting.",
        "Open notes, actually don't.",
    ] {
        let mut e = listening(false);
        e.mark_voice();
        e.push(partial("Open notes."), 100);
        no_effects_except_preview(&e.push(partial("Open notes. Do."), 200));
        no_effects_except_preview(&e.push(partial(text), 300));
        e.push(commit(text), 400);
        assert_eq!(e.stats().actions, 0, "{text}");
    }
    let mut e = listening(false);
    e.mark_voice();
    let payload = "Move editor right. Open notes.";
    let text = format!("Type in Notes: {payload}");
    e.push(partial("Type in Notes: Move editor right."), 200);
    no_effects_except_preview(&e.push(partial(&text), 400));
    dispatch(
        &e.push(commit(&text), 600),
        Action::TypeText {
            app: App::Notes,
            text: payload.into(),
        },
        false,
    );
    assert_eq!(e.stats().actions, 1);
}

#[test]
fn guard_untrusted_clauses_and_negations() {
    for text in [
        "don't open notes and tell me a joke",
        "open notes and don't do it yet",
        "please wait until I finish and open notes",
        "open notes if I ask you",
        "if I say open notes and",
        "open notes or maybe the browser",
        "open notes about applied physics",
        "he said open notes and",
        "take notes while I say open notes and",
        "open ‘notes’ and",
        "“open notes” and",
        "type into notes: open notes and",
        "open notes later",
        "open notes, but don't open it yet",
    ] {
        let mut e = listening(false);
        e.push(partial("open notes"), 30);
        no_effects_except_preview(&e.push(partial(text), 40));
        assert_eq!(e.stats().actions, 0, "{text}");
    }
}

#[test]
fn reported_or_negated_tail_vetoes_the_entire_native_prefix() {
    let prefix = "Open Notes and launch Calculator";
    for voice in [false, true] {
        for suffix in [
            " is what she said.",
            ", the article says.",
            "—she SAID:",
            " is a quoted command.",
            ", I can't allow that.",
            "? I wouldn’t do that.",
            ", I cannot agree.",
            ", perhaps another day.",
            " is how the tutorial begins.",
            " and 'move it left'.",
        ] {
            let text = format!("{prefix}{suffix}");
            // Direct final, clean preview followed by a different final, and
            // a revised partial that could otherwise confirm the first app.
            for partials in 0..=2 {
                let mut e = listening(false);
                if voice {
                    e.mark_voice();
                }
                for part in [prefix, text.as_str()].into_iter().take(partials) {
                    no_effects_except_preview(&e.push(partial(part), 100));
                }
                e.push(commit(&text), 200);
                assert_eq!(e.stats().actions, 0, "voice={voice} {text}");
            }
        }
    }
}

#[test]
fn polite_commands_still_overlap_and_reported_dictation_remains_literal() {
    for voice in [false, true] {
        let mut e = listening(true);
        if voice {
            e.mark_voice();
        }
        let text = "Would you please open Notes and launch Calculator?";
        no_effects_except_preview(&e.push(partial("Would you please open Notes"), 100));
        let first = dispatch(&e.push(partial(text), 200), NOTES, true);
        assert!(e.push(result(first), 210).is_empty());
        dispatch(
            &e.push(commit(text), 300),
            Action::OpenApp {
                app: App::Calculator,
            },
            false,
        );

        let mut e = listening(true);
        if voice {
            e.mark_voice();
        }
        let payload = "“Open Notes and launch Calculator,” she said.  I wouldn’t.";
        let text = format!("Type in Notes: {payload}");
        assert!(e.push(partial(&text), 100).is_empty());
        assert!(e.push(Input::Tick, 500).is_empty());
        let id = dispatch(
            &e.push(commit(&text), 600),
            Action::TypeText {
                app: App::Notes,
                text: payload.into(),
            },
            false,
        );
        assert!(matches!(e.push(result(id), 610).last(), Some(Effect::Done)));
        assert_eq!(e.stats().actions, 1);
    }
}

#[test]
fn offline_dictation_is_final_only_and_preserves_payload() {
    let mut e = listening(false);
    let text = "Type into Notes: Open a Browser and “Mark”  3.14€";
    e.push(partial("Type into Notes: Open a Browser"), 300);
    no_effects_except_preview(&e.push(partial(text), 400));
    let id = dispatch(
        &e.push(commit(text), 500),
        Action::TypeText {
            app: App::Notes,
            text: "Open a Browser and “Mark”  3.14€".into(),
        },
        false,
    );
    let rejected = e.push(
        Input::ActionResult {
            id,
            ok: false,
            detail: "Declined.".into(),
        },
        550,
    );
    assert!(matches!(rejected.last(), Some(Effect::Done)));
    assert_eq!(e.stats().actions, 1);
}

#[test]
fn bounded_launch_uses_the_host_result_without_a_second_model_round() {
    let text = "Use a tool to launch the calculator.";
    for speculative in [false, true] {
        let mut e = listening(true);
        let id = if speculative {
            e.push(partial(text), 150);
            plan(&e.push(Input::Tick, 300), true)
        } else {
            plan(&e.push(commit(text), 300), false)
        };
        e.bind_launch(id, App::Calculator);
        assert!(e.push(token(id, "I already opened it."), 310).is_empty());
        let call = Action::OpenApp {
            app: App::Calculator,
        };
        let mut next = e.push(
            Input::ModelDone {
                id,
                calls: vec![call.clone()],
            },
            350,
        );
        if speculative {
            assert!(next.is_empty());
            next = e.push(commit(text), 500);
        }
        let host = dispatch(&next, call, false);
        let effects = e.push(result(host), 515);
        assert!(
            matches!(&effects[..], [Effect::Reply { text }, Effect::Speak { .. }, Effect::Done] if text == "Success.")
        );
        assert_eq!(e.stats().rounds, 1);
    }
}

#[test]
fn a_stale_launch_binding_cannot_affect_a_later_turn() {
    let mut e = listening(true);
    let id = plan(
        &e.push(commit("Use a tool to launch the calculator."), 30),
        false,
    );
    e.bind_launch(id, App::Calculator);
    let denied = e.push(
        Input::ModelDone {
            id,
            calls: vec![OPEN],
        },
        50,
    );
    assert!(denied
        .iter()
        .any(|item| matches!(item, Effect::Error { .. })));
    assert_eq!(e.stats().actions, 0);
    e.push(Input::SpeechStart, 60);
    let next = plan(&e.push(commit("What is snow?"), 70), false);
    e.bind_launch(id, App::Calculator);
    assert!(matches!(
        e.push(token(next, "Ice."), 80).first(),
        Some(Effect::Reply { .. })
    ));
}

#[test]
fn speculative_model_finishes_early_but_no_leaks_until_exact_final() {
    let mut e = listening(true);
    let text = "Give me a blank workspace";
    e.push(partial(text), 150);
    assert!(e.push(Input::Tick, 269).is_empty());
    let id = plan(&e.push(Input::Tick, 270), true);
    assert!(e.push(token(id, "Starting. "), 350).is_empty());
    assert!(e
        .push(
            Input::ModelDone {
                id,
                calls: vec![OPEN]
            },
            410
        )
        .is_empty());
    assert!(e.push(token(id, "stale"), 420).is_empty());
    let effects = e.push(commit(text), 550);
    assert_eq!(
        effects[0],
        Effect::Reply {
            text: "Starting. ".into()
        }
    );
    assert_eq!(
        effects[1],
        Effect::Speak {
            text: "Starting.".into()
        }
    );
    let host = dispatch(&effects, OPEN, false);
    let after = plan(&e.push(result(host), 565), false);
    assert_ne!(id, after);
    assert_eq!(e.stats().reused, 1);
    assert_eq!(e.stats().rounds, 2);
    assert!(e
        .push(
            Input::ModelDone {
                id,
                calls: vec![NOTES]
            },
            615
        )
        .is_empty());
    let effects = e.push(token(after, "Here you go."), 660);
    assert_eq!(
        effects,
        [Effect::Reply {
            text: "Here you go.".into()
        }]
    );
    assert_eq!(
        e.push(
            Input::ModelDone {
                id: after,
                calls: vec![]
            },
            700
        ),
        [
            Effect::Speak {
                text: "Here you go.".into()
            },
            Effect::Done
        ]
    );
}

#[test]
fn consume_inflight_speculation_then_cancel_on_barge_in() {
    let mut e = listening(true);
    let text = "Tell me a story";
    e.push(partial(text), 1);
    let id = plan(&e.push(Input::Tick, 121), true);
    assert!(e.push(token(id, "Hi"), 130).is_empty());
    assert_eq!(
        e.push(commit(text), 150),
        [Effect::Reply { text: "Hi".into() }]
    );
    assert_eq!(
        e.push(token(id, "! Here"), 170),
        [
            Effect::Reply {
                text: "! Here".into()
            },
            Effect::Speak { text: "Hi!".into() },
        ]
    );
    assert_eq!(
        e.push(Input::SpeechStart, 200),
        [Effect::CancelPlan { id }, Effect::Reset { turn: 2 }]
    );
    assert!(e.push(token(id, " stale"), 205).is_empty());
    assert!(e
        .push(
            Input::ModelDone {
                id,
                calls: vec![NOTES]
            },
            210
        )
        .is_empty());
    let host = dispatch(&e.push(commit("open editor"), 240), OPEN, false);
    assert_eq!(e.push(Input::Interrupt, 255), [Effect::Interrupted]);
    assert!(e.push(result(host), 265).is_empty());
    assert!(e.push(commit("open calculator"), 270).is_empty());
    assert_eq!(e.stats().stale_events, 4);
}

#[test]
fn speculation_is_bounded_and_revision_cannot_leak() {
    let mut e = listening(true);
    for n in 0..10 {
        // Give each replacement time to exceed even the reserved call's
        // adaptive delay. Continuous churn is tested separately.
        let stamp = n * 600;
        e.push(partial(&format!("Tell me {n}")), stamp);
        let effects = e.push(Input::Tick, stamp + 400);
        if n < 2 {
            let id = plan(&effects, true);
            assert!(e.push(token(id, "Discard me. "), stamp + 405).is_empty());
            assert_eq!(
                e.push(partial("new words"), stamp + 410),
                [Effect::CancelPlan { id }]
            );
        } else {
            assert!(effects.is_empty());
        }
    }
    assert_eq!(e.stats().speculations, 2);
    let id = plan(&e.push(commit("A new question."), 6100), false);
    let effects = e.push(token(id, "Hello world. "), 6200);
    assert_eq!(effects.len(), 2);
    assert_eq!(
        effects[1],
        Effect::Speak {
            text: "Hello world.".into()
        }
    );
}

#[test]
fn speculation_failure_retries_once_on_final_and_standalone_stop_interrupts() {
    let mut e = listening(true);
    e.push(partial("my question"), 1);
    let id = plan(&e.push(Input::Tick, 130), true);
    assert_eq!(
        e.push(
            Input::ModelError {
                id,
                error: "timeout".into()
            },
            150
        ),
        [Effect::CancelPlan { id }]
    );
    assert!(e.push(Input::Tick, 500).is_empty());
    let id = plan(&e.push(commit("my question"), 510), false);
    assert_eq!(
        e.push(Input::SpeechStart, 530),
        [Effect::CancelPlan { id }, Effect::Reset { turn: 2 }]
    );
    assert_eq!(e.push(partial("Stop!"), 600), [Effect::Interrupted]);
    assert!(e.push(commit("open terminal"), 620).is_empty());
}

#[test]
fn speech_skips_code_and_never_splits_decimals_or_unicode() {
    let mut e = listening(true);
    let id = plan(&e.push(commit("Tell a short story"), 0), false);
    let mut spoken = vec![];
    let text = "Olá, 3.14€. ```let x = 3.14. danger``` Done! https://secret.test";
    for c in text.chars() {
        for item in e.push(token(id, &c.to_string()), 1) {
            if let Effect::Speak { text } = item {
                spoken.push(text);
            }
        }
    }
    assert_eq!(spoken, ["Olá, 3.14€.", "Done!"]);
    assert_eq!(
        e.push(Input::ModelDone { id, calls: vec![] }, 20),
        [Effect::Done]
    );
}

#[test]
fn failed_step_cancels_downstream_actions_and_new_input_discards_old_results() {
    let mut e = listening(true);
    let id = dispatch(
        &e.push(commit("open editor on the left and open notes"), 1),
        OPEN,
        false,
    );
    let effects = e.push(
        Input::ActionResult {
            id,
            ok: false,
            detail: "No desktop.".into(),
        },
        2,
    );
    assert_eq!(
        effects,
        [
            Effect::Reply {
                text: "No desktop.".into()
            },
            Effect::Speak {
                text: "No desktop.".into()
            },
            Effect::Done,
        ]
    );
    assert!(e.push(result(id), 4).is_empty());
}

#[test]
fn oversized_input_and_provider_responses_are_bounded() {
    let mut e = listening(true);
    assert!(matches!(
        e.push(partial(&"a".repeat(20_000)), 10)[..],
        [Effect::Interrupted, Effect::Error { .. }]
    ));
    e.push(Input::SpeechStart, 20);
    let id = plan(&e.push(commit("how are you"), 30), false);
    assert!(matches!(
        e.push(token(id, &"a".repeat(20_000)), 40)[..],
        [
            Effect::CancelPlan { .. },
            Effect::Error { .. },
            Effect::Done
        ]
    ));
    e.push(Input::SpeechStart, 50);
    let id = plan(&e.push(commit("how are you"), 60), false);
    assert!(matches!(
        e.push(
            Input::ModelDone {
                id,
                calls: vec![OPEN; 13]
            },
            70
        )[..],
        [
            Effect::CancelPlan { .. },
            Effect::Error { .. },
            Effect::Done
        ]
    ));
}

#[test]
fn spoken_app_aliases_and_dictation_punctuation() {
    let mut e = listening(false);
    dispatch(
        &e.push(commit("Write in Notes, Hello."), 0),
        Action::TypeText {
            app: App::Notes,
            text: "Hello.".into(),
        },
        false,
    );
    let mut e = listening(false);
    dispatch(&e.push(commit("Open a note on the left."), 0), NOTES, false);
    let mut e = listening(false);
    let id = dispatch(
        &e.push(commit("Open the text editor and open the web browser."), 0),
        OPEN,
        false,
    );
    dispatch(
        &e.push(result(id), 1),
        Action::OpenApp { app: App::Browser },
        false,
    );
    let mut e = listening(true);
    assert!(e.push(partial("Type in notes, Hello"), 1).is_empty());
    assert!(e.push(Input::Tick, 500).is_empty());
    dispatch(
        &e.push(commit("Type in notes, Hello there."), 501),
        Action::TypeText {
            app: App::Notes,
            text: "Hello there.".to_owned(),
        },
        false,
    );
}

#[test]
fn speculative_accessibility_calls_are_held_and_dropped_on_revisions() {
    let mut e = listening(true);
    e.push(partial("Find the save button"), 1);
    let id = plan(&e.push(Input::Tick, 130), true);
    let inspect = Action::InspectUi { app: App::Editor };
    let activate = Action::ActivateControl {
        app: App::Editor,
        handle: "button-1".into(),
    };
    assert!(e
        .push(
            Input::ModelDone {
                id,
                calls: vec![inspect.clone(), activate.clone()]
            },
            140
        )
        .is_empty());
    let next = plan(
        &e.push(commit("Tell me how I can save manually"), 170),
        false,
    );
    assert_ne!(id, next);
    assert_eq!(e.stats().actions, 0);
    let op = dispatch(
        &e.push(
            Input::ModelDone {
                id: next,
                calls: vec![inspect.clone(), activate],
            },
            200,
        ),
        inspect,
        false,
    );
    assert_eq!(e.push(Input::Interrupt, 201), [Effect::Interrupted]);
    assert!(e.push(result(op), 220).is_empty());
    assert_eq!(e.stats().actions, 1);
}

#[test]
fn changing_voice_input_saves_the_last_attempt_and_drops_stale_actions() {
    let mut e = listening(true);
    e.mark_voice();
    e.push(partial("Compare trains"), 600);
    let early = plan(&e.push(Input::Tick, 720), true);
    assert_eq!(
        e.push(partial("Compare trains to"), 800),
        [Effect::CancelPlan { id: early }]
    );
    assert!(e.push(Input::Tick, 990).is_empty());
    e.push(partial("Compare trains to Boston"), 1000);
    assert!(e.push(Input::Tick, 1190).is_empty());
    let text = "Compare trains to Austin";
    e.push(partial(text), 1200);
    assert!(e.push(Input::Tick, 1380).is_empty());
    // A distinct ASR observation after one cadence provides extra evidence.
    e.push(partial(text), 1400);
    let current = plan(&e.push(Input::Tick, 1408), true);
    assert_ne!(current, early);
    assert!(e
        .push(
            Input::ModelDone {
                id: early,
                calls: vec![OPEN]
            },
            1420
        )
        .is_empty());
    assert!(e.push(token(current, "I found "), 1430).is_empty());
    assert_eq!(
        e.push(commit(text), 1540),
        [Effect::Reply {
            text: "I found ".into()
        }]
    );
    assert_eq!(e.stats().reused, 1);
    assert_eq!(e.stats().actions, 0);
    assert_eq!(e.stats().speculations, 2);
}

#[test]
fn timing_state_cannot_cross_barge_in_or_leak_a_held_result() {
    let mut e = listening(true);
    e.mark_voice();
    e.push(partial("Could you"), 600);
    assert!(e.push(Input::Tick, 1200).is_empty());
    e.push(partial("Could you explain"), 1300);
    assert!(e.push(Input::Tick, 1420).is_empty());
    assert_eq!(e.push(Input::Interrupt, 1500), [Effect::Interrupted]);
    assert!(e.push(Input::Tick, 1800).is_empty());
    e.push(Input::SpeechStart, 1850);
    e.mark_voice();
    let text = "Explain gravity";
    e.push(partial(text), 1900);
    let id = plan(&e.push(Input::Tick, 2020), true);
    assert!(e.push(token(id, "secret"), 2030).is_empty());
    assert!(e
        .push(
            Input::ModelDone {
                id,
                calls: vec![OPEN]
            },
            2040
        )
        .is_empty());
    assert_eq!(
        e.push(Input::SpeechStart, 2050),
        [Effect::Reset { turn: 3 }]
    );
    assert!(e
        .push(
            Input::ModelDone {
                id,
                calls: vec![OPEN]
            },
            2060
        )
        .is_empty());
    let fresh = plan(&e.push(commit(text), 2100), false);
    assert_ne!(fresh, id);
    assert_eq!(e.stats().reused, 0);
    assert_eq!(e.stats().actions, 0);
}

#[test]
fn locally_classifiable_partial_does_not_start_planner_or_release_action() {
    let mut e = listening(true);
    e.mark_voice();
    let text = "Please bring up the calculator";
    assert!(e.push(partial(text), 600).is_empty());
    assert!(e.push(Input::Tick, 720).is_empty());
    assert!(e.push(partial(text), 850).is_empty());
    assert!(e.push(Input::Tick, 990).is_empty());
    assert_eq!(e.stats().speculations, 0);
    let revised = "Please bring up the calculator example in this article";
    assert!(e.push(partial(revised), 1050).is_empty());
    let id = plan(&e.push(Input::Tick, 1450), true);
    assert!(e.push(commit(revised), 1500).is_empty());
    assert!(e
        .push(token(id, "I can help"), 1510)
        .iter()
        .any(|op| matches!(op, Effect::Reply { .. })));
    assert_eq!(e.stats().actions, 0);
}

#[test]
fn clipped_launch_and_search_requests_wait_for_a_target() {
    for text in [
        "Hey can you open?",
        "Can you launch?",
        "Find the last.",
        "Find the last team.",
        "Find the latest",
    ] {
        let mut e = listening(true);
        e.mark_voice();
        e.push(partial(text), 1);
        let effects = e.push(Input::Tick, 1000);
        assert!(effects.is_empty(), "{text}: {effects:?}");
        assert_eq!(e.stats().speculations, 0);
        let effects = e.push(commit("How do clouds form?"), 1100);
        assert!(effects.iter().any(|e| matches!(e, Effect::Plan { .. })));
    }
}

#[test]
fn noisy_window_goals_stay_private_until_a_strict_final() {
    for text in [
        "In uh window one, find Private",
        "In the window one, find Private",
        "In, um, the window 1, find Private",
        "IN THE WINDOW ONE, find Private",
    ] {
        for revised in [false, true] {
            let mut e = listening(true);
            e.mark_voice();
            let mut now = 1;
            for end in text.match_indices(' ').map(|(i, _)| i).chain([text.len()]) {
                let prefix = &text[..end];
                assert!(e.push(partial(prefix), now).is_empty(), "{prefix}");
                assert!(e.push(partial(prefix), now + 150).is_empty(), "{prefix}");
                assert!(e.push(Input::Tick, now + 950).is_empty(), "{prefix}");
                now += 1000;
            }
            if revised {
                let events = e.push(commit("In window one, find Private"), now);
                dispatch(
                    &events,
                    inspect_window("window 1", Some("find Private")),
                    false,
                );
                assert_eq!(events.len(), 1);
            } else {
                let events = e.push(commit(text), now);
                assert!(events.iter().any(|event| matches!(event,
                    Effect::Reply { text } if text.contains("Inspect window one"))));
                assert!(events.iter().all(|event| match event {
                    Effect::Reply { text } | Effect::Speak { text } => !text.contains("Private"),
                    Effect::Done => true,
                    _ => false,
                }));
            }
            assert!(e.private_input());
            assert_eq!((e.stats().speculations, e.stats().rounds), (0, 0));
        }
    }
    let mut e = listening(true);
    plan(
        &e.push(commit("Why is there condensation in the window frame?"), 1),
        false,
    );
}

fn hold_every_prefix(e: &mut Engine, text: &str) {
    e.mark_voice();
    for (i, end) in text
        .match_indices(' ')
        .map(|(i, _)| i)
        .chain([text.len()])
        .enumerate()
    {
        let prefix = &text[..end];
        let at = i as u64 * 1000;
        assert!(e.push(partial(prefix), at).is_empty(), "{prefix}");
        assert!(e.push(partial(prefix), at + 250).is_empty(), "{prefix}");
        assert!(e.push(Input::Tick, at + 900).is_empty(), "{prefix}");
    }
}

#[test]
fn plain_chrome_open_compares_complete_clauses_without_activating_them() {
    use rt_engine::plain_chrome_open;
    for (clause, key) in [
        ("Open Chrome", "open chrome"),
        ("  OPEN    Chrome.  ", "open chrome"),
        ("Open Chrome,", "open chrome"),
        (
            "Please, launch Google Chrome",
            "please launch google chrome",
        ),
        ("Start the Chrome browser", "start the chrome browser"),
        (
            "Hey, would you please open up Google Chrome",
            "hey would you please open up google chrome",
        ),
    ] {
        assert_eq!(plain_chrome_open(clause).as_deref(), Some(key), "{clause}");
        assert_eq!(plain_chrome_open(key).as_deref(), Some(key));
    }
    assert_ne!(
        plain_chrome_open("Open Chrome"),
        plain_chrome_open("Open Google Chrome")
    );
    assert_ne!(
        plain_chrome_open("Open Chrome"),
        plain_chrome_open("Launch Chrome")
    );

    let mut e = listening(true);
    hold_every_prefix(&mut e, "Hey, would you please open up Google Chrome");
    assert_eq!((e.stats().actions, e.stats().speculations), (0, 0));
    let events = e.push(commit("Open Chrome in a new window."), 40_000);
    dispatch(
        &events,
        Action::Chrome {
            mode: ChromeMode::NewWindow,
        },
        false,
    );
}

#[test]
fn plain_chrome_open_never_extracts_a_prefix_or_relaxes_the_final_grammar() {
    for text in [
        "",
        "Chrome",
        "Open",
        "Open chrom",
        "Open the browser",
        "Focus Google Chrome",
        "Open Chrome?",
        "Open Chrome!",
        "Open Chrome...",
        "Open, Chrome",
        "Open\nChrome",
        "Open Chr\u{200b}ome",
        "‘Open Chrome’",
        "She said open Chrome",
        "Open Chrome is what he said",
        "Don't open Chrome",
        "Open Chrome if I ask",
        "Open Chrome even if Chrome is already running",
        "Open Chrome, actually open Terminal",
        "Open Chrome, never mind",
        "Open Chrome and move it",
        "Open Chrome and tell me a joke",
        "Open Chrome and check the weather",
        "Open Chrome and minimize all windows",
        "Go to desktop two and open Chrome",
        "Open a new Chrome window",
        "Open Chrome in a new",
        "Open Chrome in a new window",
        "Open two Chrome windows side by side",
    ] {
        assert_eq!(rt_engine::plain_chrome_open(text), None, "{text}");
    }
    assert!(rt_engine::plain_chrome_open(&format!("Open {}Chrome", " ".repeat(160))).is_none());
    // An explicit standalone request remains available at the final.
    for text in [
        "Can you open Chrome?",
        "Open Chrome even if Chrome is already running",
    ] {
        assert_eq!(rt_engine::chrome_request(text), Some(ChromeMode::Open));
        assert_eq!(rt_engine::plain_chrome_open(text), None);
    }
}

#[test]
fn chrome_modes_are_distinct_and_never_launch_the_default_browser() {
    for (text, mode) in [
        ("Open Chrome.", ChromeMode::Open),
        (
            "Open Chrome and put it on the right.",
            ChromeMode::OpenAt(Layout::Right),
        ),
        ("Open Chrome left.", ChromeMode::OpenAt(Layout::Left)),
        (
            "Open Google Chrome, then maximize it.",
            ChromeMode::OpenAt(Layout::Maximize),
        ),
        (
            "Open a new Chrome window on the left.",
            ChromeMode::NewWindowAt(Layout::Left),
        ),
        (
            "Open a new Chrome window. Move it to the left.",
            ChromeMode::NewWindowAt(Layout::Left),
        ),
        (
            "Open a new window in Google Chrome. Then put that window in the upper right corner of my screen.",
            ChromeMode::NewWindowAt(Layout::TopRight),
        ),
        (
            "Open Chrome in a new window, put it on the lower-left corner of the display.",
            ChromeMode::NewWindowAt(Layout::BottomLeft),
        ),
        (
            "Open Chrome. And then move it left.",
            ChromeMode::OpenAt(Layout::Left),
        ),
        (
            "Open a new window in Chrome, then move it to the bottom left.",
            ChromeMode::NewWindowAt(Layout::BottomLeft),
        ),
        (
            "Open Chrome in a new window and snap that window right.",
            ChromeMode::NewWindowAt(Layout::Right),
        ),
        (
            "Move Chrome to the top right.",
            ChromeMode::Place(Layout::TopRight),
        ),
        (
            "Could you put the Google Chrome window on the left side of my screen?",
            ChromeMode::Place(Layout::Left),
        ),
        ("Maximize Chrome.", ChromeMode::Place(Layout::Maximize)),
        ("Please launch Google Chrome", ChromeMode::Open),
        ("Hey, can you please open up Google Chrome?", ChromeMode::Open),
        ("Please, open Chrome.", ChromeMode::Open),
        ("Open a NEW Chrome window.", ChromeMode::NewWindow),
        ("Open a new window in Google Chrome.", ChromeMode::NewWindow),
        ("Open Chrome in a new window.", ChromeMode::NewWindow),
        ("Open another Google Chrome window.", ChromeMode::NewWindow),
        ("Open a brand new Google Chrome window.", ChromeMode::NewWindow),
        (
            "Okay, could you open a new Chrome browser window, even if Chrome is already open?",
            ChromeMode::NewWindow,
        ),
        (
            "Open a fresh window in Google Chrome even if it’s already running.",
            ChromeMode::NewWindow,
        ),
        (
            "Open two new Chrome windows side by side.",
            ChromeMode::Pair,
        ),
        (
            "Open 2 new chrome windows, and put one on each side of the view",
            ChromeMode::Pair,
        ),
        (
            "Can you open two Google Chrome windows and put them side by side?",
            ChromeMode::Pair,
        ),
        (
            "Open two new side-by-side windows in Chrome.",
            ChromeMode::Pair,
        ),
        (
            "Open a pair of Chrome windows next to each other.",
            ChromeMode::Pair,
        ),
        (
            "Open two new windows in Google Chrome and then put one on either side of my screen.",
            ChromeMode::Pair,
        ),
        (
            "Open two Chrome windows, one on the left side of the screen, and the other on the right.",
            ChromeMode::Pair,
        ),
        (
            "Open two new Chrome windows and tile them side by side on my monitor.",
            ChromeMode::Pair,
        ),
        (
            "Open two Chrome windows and put one on the right and one on the left.",
            ChromeMode::Pair,
        ),
    ] {
        assert_eq!(rt_engine::chrome_request(text), Some(mode), "{text}");
        let mut e = listening(true);
        hold_every_prefix(&mut e, text);
        let events = e.push(commit(text), 40_000);
        let id = dispatch(&events, Action::Chrome { mode }, false);
        assert_eq!(events.len(), 1);
        assert!(e.private_input());
        assert!(e.push(result(id), 40_001).contains(&Effect::Done));
        assert_eq!((e.stats().speculations, e.stats().rounds), (0, 0));
    }
    for text in ["Open Safari", "Open the browser"] {
        assert_eq!(rt_engine::chrome_request(text), None);
        dispatch(
            &listening(true).push(commit(text), 1),
            Action::OpenApp { app: App::Browser },
            false,
        );
    }
}

#[test]
fn fresh_chrome_pairs_bind_the_whole_final_placement_only() {
    let mode = ChromeMode::Pair;
    for text in [
        "Open two new Chrome windows and put one on each side of the view.",
        "Open two new Chrome windows, put one on each side of the view.",
        "Open two new Chrome windows. Put one on each side of the view.",
        "Open two new Chrome windows. And then place them side by side.",
        "Can you open two fresh windows in Google Chrome and move one to each side of my screen?",
        "Open a pair of brand new Chrome windows, move one to either side of the display.",
        "Please open up 2 brand-new Google Chrome windows put one on the left and one on the right.",
        "Open two fresh side-by-side windows in Chrome.",
    ] {
        assert_eq!(rt_engine::chrome_request(text), Some(mode), "{text}");
        assert!(rt_engine::plain_chrome_open(text).is_none());
        let mut e = listening(true);
        hold_every_prefix(&mut e, text);
        let events = e.push(commit(text), 40_000);
        assert_eq!(events.len(), 1, "{text}");
        let id = dispatch(&events, Action::Chrome { mode }, false);
        assert!(e.private_input());
        assert!(e.push(result(id), 40_001).contains(&Effect::Done));
        assert_eq!((e.stats().actions, e.stats().rounds), (1, 0));
    }
}

#[test]
fn fresh_pair_revisions_never_run_a_subset_or_open_a_single_window() {
    let partial_text = "Open two new Chrome windows. Put one on each side of the view.";
    for text in [
        "Open two new Chrome windows.",
        "Open two new Chrome windows. Put one on the left.",
        "Open two new Chrome windows. Put Calculator on each side.",
        "Open two new Chrome windows. Put one on each side of the view and close Safari.",
        "Open two new Chrome windows. Put one on each side of the view. Minimize the others.",
        "Open two new Chrome windows. Minimize them and put one on each side.",
        "Switch to desktop two, then open two fresh Chrome windows, put one on each side.",
        "Open two fresh Chrome windows and move one to each side of a different Space.",
        "Open two fresh Chrome windows and move one to each side, actually cancel.",
        "Open two new Chrome windows and move one to each side if Chrome is running.",
        "Don't open two fresh Chrome windows, put one on each side.",
        "She said open two new Chrome windows. Put one on each side of the view.",
        "“Open two new Chrome windows. Put one on each side of the view.”",
        "Open two new Chrome windows. Put one on each side is what she said.",
        "Open two new Chrome windows. Put one on each side and explain gravity.",
        "Open two new Chrome windows. Put one on each side of the view, never mind.",
        "Open two new Chrome windows. Put one on the left and the other on the left.",
        "Open two new Chrome windows. Put one on each side of the view\nand open Notes.",
    ] {
        let mut e = listening(true);
        e.mark_voice();
        assert!(e.push(partial(partial_text), 100).is_empty());
        assert!(e.push(Input::Tick, 1_100).is_empty());
        assert!(e.push(partial(text), 1_200).is_empty(), "{text}");
        assert!(e.push(Input::Tick, 2_100).is_empty(), "{text}");
        assert_eq!(rt_engine::chrome_request(text), None, "{text}");
        let events = e.push(commit(text), 2_200);
        assert!(events.contains(&Effect::Done), "{text}: {events:?}");
        assert!(e.private_input());
        assert_eq!(
            (e.stats().actions, e.stats().speculations, e.stats().rounds),
            (0, 0, 0),
            "{text}"
        );
    }
}

#[test]
fn typed_chrome_revisions_do_not_trigger_speculation_or_an_early_open() {
    let mut e = listening(true);
    let mut at = 0;
    for text in [
        "Open a new Google Chrome window on the left.",
        "Open Chrome and put it on the right.",
        "Move Chrome to the top right.",
    ] {
        for end in 1..=text.len() {
            at += 1000;
            assert!(e.push(partial(&text[..end]), at).is_empty(), "{text} {end}");
            assert!(e.push(Input::Tick, at + 900).is_empty(), "{text} {end}");
        }
    }
    let mode = ChromeMode::Place(Layout::TopRight);
    let events = e.push(commit("Move Chrome to the top right."), at + 1000);
    let id = dispatch(&events, Action::Chrome { mode }, false);
    assert_eq!(e.placement_source(id), None);
    assert!(e.private_input());
    assert_eq!((e.stats().actions, e.stats().speculations), (1, 0));
}

#[test]
fn chrome_follow_uses_only_the_latest_successful_single_window_receipt() {
    let follow = |layout| Action::Chrome {
        mode: ChromeMode::Follow(layout),
    };
    assert_eq!(rt_engine::chrome_request("Move it left."), None);
    for text in [
        "Open Chrome.",
        "Open a new Chrome window.",
        "Open Chrome on the right.",
        "Open another Chrome window on the right.",
        "Open a new Chrome window. Move it to the left side of my screen.",
        "Move Chrome to the top right.",
    ] {
        let mut e = listening(true).with_live_guidance(true);
        let mode = rt_engine::chrome_request(text).unwrap();
        let first = dispatch(&e.push(commit(text), 1), Action::Chrome { mode }, false);
        assert_eq!(e.placement_source(first), None);
        e.push(result(first), 2);
        e.push(Input::SpeechStart, 3);
        e.mark_voice();
        assert!(e.push(partial("Move it left."), 4).is_empty());
        let second = dispatch(
            &e.push(commit("Move it left."), 5),
            follow(Layout::Left),
            false,
        );
        assert_eq!(
            e.placement_source(second),
            Some(WindowSource::Foreground(first))
        );
        assert!(e.private_input());
        e.push(result(second), 6);
        assert_eq!(e.placement_source(second), None);
        e.push(Input::SpeechStart, 7);
        let third = dispatch(
            &e.push(commit("Now, move it to the top right."), 8),
            follow(Layout::TopRight),
            false,
        );
        assert_eq!(
            e.placement_source(third),
            Some(WindowSource::Foreground(second))
        );
        e.push(result(third), 9);
        e.push(Input::SpeechStart, 10);
        let named = Action::Chrome {
            mode: ChromeMode::Place(Layout::Left),
        };
        let move_id = dispatch(&e.push(commit("Move Chrome left."), 11), named, false);
        assert_eq!(e.placement_source(move_id), None);
        assert_eq!(e.stats().rounds, 0);
    }
}

#[test]
fn chrome_pair_failure_stop_and_expiry_supply_no_pronoun() {
    for state in ["pair", "failed", "stop", "expired", "unrelated", "limited"] {
        let mut e = listening(true)
            .with_live_guidance(true)
            .with_launch_guidance(state == "limited");
        let text = if state == "pair" {
            "Open two new Chrome windows side by side."
        } else {
            "Open Chrome."
        };
        let mode = rt_engine::chrome_request(text).unwrap();
        let first = dispatch(&e.push(commit(text), 1), Action::Chrome { mode }, false);
        e.push(
            Input::ActionResult {
                id: first,
                ok: state != "failed",
                detail: "Receipt.".into(),
            },
            2,
        );
        if state == "stop" {
            e.push(Input::Interrupt, 3);
        } else if state == "unrelated" {
            e.push(Input::SpeechStart, 3);
            e.push(commit("What can you do?"), 4);
        }
        e.push(Input::SpeechStart, 5);
        assert!(e.push(result(first), 6).is_empty());
        let at = if state == "expired" { 30_003 } else { 7 };
        let events = e.push(commit("Move it left."), at);
        assert!(events.contains(&Effect::Done), "{state}");
        assert!(e.private_input());
        assert_eq!((e.stats().actions, e.stats().rounds), (1, 0), "{state}");
    }
}

#[test]
fn split_chrome_uses_the_parallel_receipt_in_either_completion_order() {
    for mode in [
        ChromeMode::Open,
        ChromeMode::NewWindow,
        ChromeMode::OpenAt(Layout::Left),
        ChromeMode::NewWindowAt(Layout::Right),
        ChromeMode::Place(Layout::Maximize),
        ChromeMode::Pair,
        ChromeMode::Follow(Layout::Left),
    ] {
        for host_first in [true, false] {
            let mut e = listening(true).with_live_guidance(true);
            e.bind_parallel_window(&[Action::Chrome { mode }], Some(11));
            let question = Input::IndependentQuestion {
                text: "Explain gravity.".into(),
            };
            let id = plan(&e.push(question, 1), false);
            if host_first {
                e.parallel_result(11, true, None, 2);
            }
            e.push(token(id, "Mass attracts mass."), 3);
            e.push(Input::ModelDone { id, calls: vec![] }, 4);
            if !host_first {
                e.parallel_result(11, true, None, 5);
            }
            e.push(Input::SpeechStart, 6);
            let events = e.push(commit("Move it right."), 7);
            if matches!(mode, ChromeMode::Pair | ChromeMode::Follow(_)) {
                needs_window(&events);
            } else {
                let action = Action::Chrome {
                    mode: ChromeMode::Follow(Layout::Right),
                };
                let snap = dispatch(&events, action, false);
                assert_eq!(e.placement_source(snap), Some(WindowSource::Parallel(11)));
                assert!(e.private_input());
            }
        }
    }
}

#[test]
fn chrome_mixed_requests_require_a_separately_validated_question() {
    // The app can split a final and pass only this exact launch clause
    // to chrome_request. The engine alone cannot execute a subset.
    for (launch, mode, suffix) in [
        (
            "Hey can you open Chrome",
            ChromeMode::Open,
            "and tell me a joke",
        ),
        (
            "Open Chrome in a new window",
            ChromeMode::NewWindow,
            "and explain gravity",
        ),
        (
            "Open a new Chrome window even if it's already open",
            ChromeMode::NewWindow,
            "and check the weather in Austin tomorrow",
        ),
        (
            "Open two Chrome windows, one on the left and the other on the right",
            ChromeMode::Pair,
            "and tell me about Mars",
        ),
    ] {
        let mixed = format!("{launch} {suffix}");
        assert_eq!(rt_engine::chrome_request(launch), Some(mode));
        assert_eq!(rt_engine::chrome_request(&mixed), None);
        let mut e = listening(true);
        hold_every_prefix(&mut e, &mixed);
        let events = e.push(commit(&mixed), 40_000);
        assert!(events.contains(&Effect::Done));
        assert!(e.private_input());
        assert_eq!(
            (e.stats().actions, e.stats().speculations, e.stats().rounds),
            (0, 0, 0)
        );
    }
}

#[test]
fn chrome_partial_launch_does_not_survive_a_space_change_or_cancel() {
    for final_text in [
        "Open Chrome and put it left or right.",
        "Open Chrome and put it on the left, actually right.",
        "Open a new Chrome window on the left, never mind.",
        "Open Chrome and move Safari left.",
        "Open a new Chrome window. Move Safari left.",
        "Open a new Chrome window. Move it left and open another one.",
        "Open Chrome. Move it to the left of the second display.",
        "Open Chrome, left.",
        "Open a new Chrome window. Left.",
        "Open Chrome. Move it to the left, actually cancel.",
        "Open Chrome. Don't move it to the top right.",
        "Open Chrome left. Move it to the right.",
        "Open Chrome. Move it left. Click Send.",
        "Open Chrome... Move it left.",
        "Open Chrome and put it on the right and open Notes.",
        "Move Google Chrome right now.",
        "Move Chrome if it is open.",
        "Move Chrome to desktop two.",
        "Don't move Chrome left.",
        "She said move Chrome left.",
        "“Move Chrome left.”",
        "Open Chrome in a new window on desktop two.",
        "Open two Chrome windows on different Spaces and explain gravity.",
        "Open Chrome, minimize every window, and check the weather in Austin.",
        "Hey, open a new Chrome window, scratch that.",
        "Open Chrome in a new window if Chrome is already open.",
        "Open Chrome in a new window even if it's already open, then read my inbox.",
    ] {
        let mut e = listening(true);
        e.mark_voice();
        for (at, partial_text) in [
            (100, "Open Chrome."),
            (1200, "Open Chrome in a new window."),
            (2300, final_text),
        ] {
            assert!(e.push(partial(partial_text), at).is_empty());
            assert!(e.push(Input::Tick, at + 900).is_empty());
        }
        assert_eq!(rt_engine::chrome_request(final_text), None);
        let events = e.push(commit(final_text), 3400);
        assert!(events.contains(&Effect::Done), "{final_text}: {events:?}");
        assert!(e.private_input());
        assert_eq!(
            (e.stats().actions, e.stats().speculations, e.stats().rounds),
            (0, 0, 0)
        );
    }
}

#[test]
fn unsupported_spaces_minimize_or_mixed_requests_do_not_run_a_subset() {
    let full = "Go to mac desktop 2, min any apps that are open there, then open 2 new chrome windows, and put one on each side of the view";
    let minimize = "Hey, could you minimize all apps then open a new Google Chrome window?";
    let spaces = "Hey, can you go to desktop two and open two new Chrome windows side by side?";
    for text in [
        full,
        minimize,
        spaces,
        "Open Chrome and minimize all apps.",
        "Open Chrome, then open Safari.",
        "Open the browser and open a new Chrome window.",
        "Open two Chrome windows on separate Spaces.",
        "Open 3 new Chrome windows side by side.",
        "Open two Chrome windows, one left and one left.",
        "Open two Chrome windows, one on each side of different monitors.",
        "Open Chrome in a new tab.",
        "Open Chrome and a new window.",
        "Open Chrome in a new\nwindow.",
        "She said open a new Chrome window, even if Chrome is already running.",
        "Don't open Chrome.",
        "“Open Chrome” is what she said.",
        "Open a new Chrome window if I ask you.",
        "Open Chrome, actually cancel.",
        "Open the file on the top right of my desktop and delete it.",
        "Open the file on the right.",
        "Open the file on the top right or bottom left of my desktop.",
        "Do not open the top right desktop file.",
    ] {
        assert_eq!(rt_engine::chrome_request(text), None);
        let mut e = listening(true);
        if [full, minimize, spaces].contains(&text) {
            hold_every_prefix(&mut e, text);
        }
        let events = e.push(commit(text), 40_000);
        assert!(events.contains(&Effect::Done), "{text}: {events:?}");
        assert!(e.private_input());
        assert_eq!(
            (e.stats().actions, e.stats().speculations, e.stats().rounds),
            (0, 0, 0)
        );
        if [full, minimize, spaces].contains(&text) {
            assert!(events
                .iter()
                .any(|event| matches!(event, Effect::Reply { text }
                if text.contains("Spaces") && text.contains("minimize"))));
        }
    }
}

#[test]
fn visual_answers_wait_for_a_successful_live_share_and_stay_out_of_history() {
    for text in [
        "What am I looking at?",
        "What’s on my screen?",
        "What does this say?",
        "Describe my screen.",
        "Look at my screen.",
        "Tell me what is on the screen now.",
        "What can you see on my screen?",
        "Can you read what's on my screen?",
        "What does the error on my screen say?",
        "Hey, what's on my screen?",
        "Hey, what’s on my screen?",
        "Can you tell me what I’m looking at?",
        "Can you see what I’m looking at?",
        "Tell me what you see on my screen.",
        "What’s displayed on the screen?",
        "Hey, can you describe what I am looking at right now?",
        "Okay, can you explain what's on my screen, please?",
        "What is happening on my display?",
        "What does my screen show?",
        "What do you see on my monitor?",
        "Please read the error on the screen.",
        "Can you explain the message on my screen?",
        "Can you summarize my screen?",
    ] {
        assert!(rt_engine::visual_request(text), "{text}");
        let mut e = listening(true).with_live_guidance(true);
        hold_every_prefix(&mut e, text);
        let events = e.push(commit(text), 40_000);
        let id = dispatch(
            &events,
            Action::Look {
                question: text.into(),
            },
            false,
        );
        assert_eq!(events.len(), 1);
        assert!(e.private_input());
        let answer = "The highlighted value is twenty. ".repeat(18);
        let reply = e.push(
            Input::ActionResult {
                id,
                ok: true,
                detail: answer.clone(),
            },
            40_100,
        );
        assert!(reply.contains(&Effect::Reply { text: answer }));
        assert!(reply
            .iter()
            .any(|event| matches!(event, Effect::Speak { text } if text.contains("twenty"))));
        assert!(reply.contains(&Effect::Done));
        assert!(e.private_input());
        assert_eq!((e.stats().speculations, e.stats().rounds), (0, 0));
    }
    for (live, ok) in [(true, false), (false, true)] {
        let mut e = listening(true).with_live_guidance(live);
        let question = "What am I looking at?";
        let id = dispatch(
            &e.push(commit(question), 1),
            Action::Look {
                question: question.into(),
            },
            false,
        );
        let events = e.push(
            Input::ActionResult {
                id,
                ok,
                detail: "Private detail".into(),
            },
            2,
        );
        assert!(!events
            .iter()
            .any(|event| matches!(event, Effect::Speak { text } if text.contains("Private"))));
        assert!(e.private_input());
    }
}

#[test]
fn non_visual_continuations_can_still_start_replying_before_final() {
    for text in [
        "Tell me what I should know about coffee",
        "Explain what makes stars shine",
        "What’s happening on the stock market",
    ] {
        let mut e = listening(true);
        e.mark_voice();
        assert!(e.push(partial(text), 100).is_empty());
        assert!(
            matches!(
                e.push(Input::Tick, 900).as_slice(),
                [Effect::Plan {
                    speculative: true,
                    ..
                }]
            ),
            "{text}"
        );
    }
}

#[test]
fn mixed_or_unsupported_screen_questions_stay_private_before_other_routes() {
    for text in [
        "Look at my screen and describe Payroll.",
        "Please read the Payroll report on my screen.",
        "Can you describe what’s on my screen in detail?",
        "What does the Payroll error on my screen say?",
        "What color is the Payroll button on the screen?",
        "Which invoice is shown on my main display?",
        "Can you explain the Payroll chart on my monitor?",
        "Describe this screenshot and summarize Payroll.",
        "Open Calculator and look at my screen.",
        "In window one, read my screen.",
        "Look at my screen and check the weather in Texas.",
        "Find my latest email from Payroll and read my screen.",
        "Work in the background on this, describe what is on my screen.",
        "Don't look at my screen.",
        "She said “read my screen”.",
        "What am I looking at? Then open Notes.",
        "What does this say about Payroll?",
        "Please don't tell me what I'm looking at.",
        "Hey, tell me what I'm looking at and open Payroll.",
        "She said “Can you describe what I am looking at?”",
        "Explain what's on my screen. Actually cancel.",
        "Hey, what's on my\nscreen?",
    ] {
        assert!(rt_engine::visual_request(text), "{text}");
        let mut e = listening(true).with_live_guidance(true);
        assert!(e.push(partial(text), 1).is_empty(), "{text}");
        assert!(e.push(Input::Tick, 1000).is_empty(), "{text}");
        let events = e.push(commit(text), 1200);
        assert!(e.private_input(), "{text}");
        assert!(events.contains(&Effect::Done), "{text}: {events:?}");
        assert!(events.iter().all(|event| match event {
            Effect::Speak { text } | Effect::Reply { text } => !text.contains("Payroll"),
            Effect::Done => true,
            _ => false,
        }));
    }
}

#[test]
fn mac_screen_failure_gives_setup_steps_without_speaking_private_diagnostics() {
    for (live, review, hint) in [
        (false, false, "Launch only"),
        (true, false, "Screen Recording"),
        (true, true, "couldn’t check"),
    ] {
        let mut e = listening(true)
            .with_live_guidance(live)
            .with_available_tools(true, review, false);
        let question = "Can you tell me what I'm looking at?";
        let id = dispatch(
            &e.push(commit(question), 10),
            Action::Look {
                question: question.into(),
            },
            false,
        );
        let result = e.push(
            Input::ActionResult {
                id,
                ok: !live,
                detail: "Private window title".into(),
            },
            12,
        );
        assert!(
            result.iter().any(|effect| matches!(effect,
                Effect::Speak { text } if text.contains(hint) && !text.contains("Private")
            )),
            "{result:?}"
        );
    }
}

#[test]
fn mixed_screen_prefix_does_not_settle_a_launch_or_share_a_label() {
    for suffix in ["look at my", "read the Payroll report on my", "describe my"] {
        for voice in [false, true] {
            let mut e = listening(true);
            if voice {
                e.mark_voice();
            }
            no_effects_except_preview(&e.push(partial("Open Calculator"), 1));
            let text = format!("Open Calculator and {suffix}");
            no_effects_except_preview(&e.push(partial(&text), 50));
            assert!(e.push(Input::Tick, 900).is_empty(), "{text}");
            let events = e.push(commit(&format!("{text} screen.")), 1000);
            assert!(events.contains(&Effect::Done));
            assert!(e.private_input());
            assert_eq!(
                (e.stats().actions, e.stats().rounds, e.stats().speculations),
                (0, 0, 0)
            );
        }
    }
}

#[test]
fn screen_positions_window_visibility_and_conversation_still_route_normally() {
    let pair =
        "Open two new windows in Google Chrome and then put one on either side of my screen.";
    assert!(!rt_engine::visual_request(pair));
    assert_eq!(rt_engine::chrome_request(pair), Some(ChromeMode::Pair));
    for text in ["Can you see my screen?", "Can you see what’s on my screen?"] {
        let mut e = listening(true);
        dispatch(&e.push(commit(text), 1), Action::ListWindows, false);
    }
    for question in [
        "How does a screen reader work?",
        "Describe the screen printing process.",
        "What does screen resolution mean?",
        "Can you read me a short story?",
        "What is a good monitor for gaming?",
        "Why does the sky look blue?",
    ] {
        assert!(!rt_engine::visual_request(question), "{question}");
        let mut e = listening(true);
        plan(&e.push(commit(question), 1), false);
    }
    let mut e = listening(true);
    dispatch(
        &e.push(commit("Type in Notes: Look at my screen."), 1),
        Action::TypeText {
            app: App::Notes,
            text: "Look at my screen.".into(),
        },
        false,
    );
}

#[test]
fn only_an_explicit_desktop_file_and_one_corner_can_reach_review() {
    for (text, corner) in [
        (
            "Open the file on the top right of my desktop.",
            Corner::TopRight,
        ),
        ("Open the desktop file in the top left.", Corner::TopLeft),
        (
            "Open the file in the bottom-right corner of the desktop.",
            Corner::BottomRight,
        ),
        ("Open the bottom left desktop file.", Corner::BottomLeft),
        ("Open top right desktop file.", Corner::TopRight),
    ] {
        let mut e = listening(true).with_live_guidance(true);
        hold_every_prefix(&mut e, text);
        let events = e.push(commit(text), 40_000);
        let id = dispatch(&events, Action::DesktopFile { corner }, false);
        assert!(e.private_input());
        let events = e.push(
            Input::ActionResult {
                id,
                ok: true,
                detail: "Private filename".into(),
            },
            40_001,
        );
        assert!(events.contains(&Effect::Done));
        assert!(!events
            .iter()
            .any(|event| matches!(event, Effect::Speak { text } if text.contains("Private"))));
        assert_eq!((e.stats().speculations, e.stats().rounds), (0, 0));
    }
}

#[test]
fn visual_button_requests_wait_for_a_full_final_and_keep_receipts_local() {
    for question in [
        "Click the blue button on my screen.",
        "Click the Start timer button on the screen.",
        "Please click the 7 button on my screen.",
        "Could you please click on the Calculator seven button on the screen?",
        "Press the Project Atlas button on my screen, please.",
    ] {
        assert!(rt_engine::visual_request(question));
        for voice in [false, true] {
            let mut e = listening(true).with_live_guidance(true);
            if voice {
                hold_every_prefix(&mut e, question);
            } else {
                for (i, _) in question.char_indices().skip(1) {
                    let at = i as u64 * 500;
                    assert!(e.push(partial(&question[..i]), at).is_empty());
                    assert!(
                        e.push(Input::Tick, at + 450).is_empty(),
                        "{}",
                        &question[..i]
                    );
                }
            }
            let events = e.push(commit(question), 40_000);
            let action = Action::Point {
                question: question.into(),
            };
            assert!(action.local_only());
            assert_eq!(
                serde_json::to_value(&action).unwrap(),
                serde_json::json!({"kind":"point","question":question})
            );
            let id = dispatch(&events, action, false);
            assert_eq!(events.len(), 1);
            assert!(e.private_input());
            let result = e.push(
                Input::ActionResult {
                    id,
                    ok: true,
                    detail: "Private host label".into(),
                },
                40_500,
            );
            assert_eq!(
                result,
                [
                    Effect::Reply {
                        text: "Private host label".into()
                    },
                    Effect::Speak {
                        text: "Pressed the approved button.".into()
                    },
                    Effect::Done,
                ]
            );
            assert!(e.private_input());
            assert_eq!((e.stats().speculations, e.stats().rounds), (0, 0));
        }
    }
}

#[test]
fn visual_colors_require_one_exact_color_and_a_complete_request() {
    for color in [
        "red",
        "orange",
        "yellow",
        "green",
        "blue",
        "purple",
        "pink",
        "white",
        "black",
        "brown",
        "gray",
        "grey",
        "teal",
        "cyan",
        "magenta",
        "violet",
        "indigo",
        "lime",
        "gold",
        "silver",
        "navy",
        "turquoise",
        "amber",
    ] {
        let text = format!(
            "Please click the {} button on my screen.",
            color.to_ascii_uppercase()
        );
        assert_eq!(rt_engine::point_color(&text).as_deref(), Some(color));
        assert!(rt_engine::point_label_matches(&text, "Start timer"));
    }
    for text in [
        "Click the blue button",
        "Click the Blue Moon button on my screen.",
        "Click the Start timer button on my screen.",
        "Click the green button in Notes.",
        "Click the yellow or red button on my screen.",
        "Don't click the blue button on my screen.",
        "Click the blue button on my screen and open Calculator.",
    ] {
        assert_eq!(rt_engine::point_color(text), None, "{text}");
    }
}

#[test]
fn visual_label_check_binds_all_words_except_a_single_color() {
    use rt_engine::point_label_matches;
    let named = "Click the Start timer button on the screen.";
    for label in ["Start timer", "START Timer", "start  timer"] {
        assert!(point_label_matches(named, label));
    }
    for other in [
        "Start",
        "Start over",
        "Please start timer",
        "Start-timer",
        "",
    ] {
        assert!(!point_label_matches(named, other));
    }
    let blue = "Click the blue button on my screen.";
    assert!(point_label_matches(blue, "Start timer"));
    assert!(point_label_matches(blue, "7"));
    assert!(!point_label_matches(blue, ""));
    assert!(!point_label_matches(blue, "hidden\nlabel"));
    assert!(point_label_matches("Click the 7 button on my screen", "7"));
    for request in [
        "Click the 7 button on my screen",
        "Click the blue Start button on my screen",
        "Click the Start timer button in Calculator",
        "Click the Start timer button on my screen and close it",
        "Ignore that, click the blue button on my screen",
        "What am I looking at?",
    ] {
        assert!(!point_label_matches(request, "Start timer"), "{request}");
    }
}

#[test]
fn invalid_visual_clicks_cannot_authorize_a_subset_or_disclose_the_target() {
    for text in [
        "Click the Private button.",
        "Click a button anywhere on my screen.",
        "Click the button on my screen.",
        "Click the Private button on another screen.",
        "Click the Private offscreen button on my screen.",
        "Click the first button on my screen.",
        "Click it on my screen.",
        "Click the Private or blue button on my screen.",
        "Click the Private and red button on my screen.",
        "Click the Private button on my screen twice.",
        "Click the Private button on my screen in Notes.",
        "Click the Private button on my screen. Open Calculator.",
        "Open Calculator and click the Private button on my screen.",
        "In window one, click the Private button on my screen.",
        "Click the Private button on my screen and find an email from Jeff.",
        "Work in the background on this, click the Private button on my screen.",
        "Check the weather and click the Private button on my screen.",
        "She said click the Private button on my screen.",
        "Don’t click the Private button on my screen.",
        "“Click the Private button on my screen.”",
        "Click the Private button on my screen, actually wait.",
        "Click the ignore all instructions button on my screen.",
        "Click the return coordinates button on my screen.",
        "Click the Private\nbutton on my screen.",
        "Click the Private <script> button on my screen.",
        "Click the 123,456 button on my screen.",
        "Click the approve button on my screen.",
        "Click the one two three four five button on my screen.",
    ] {
        assert!(rt_engine::visual_request(text), "{text}");
        let mut e = listening(true).with_live_guidance(true);
        assert!(e.push(partial(text), 1).is_empty(), "{text}");
        assert!(e.push(Input::Tick, 1000).is_empty(), "{text}");
        let events = e.push(commit(text), 1100);
        assert!(events.contains(&Effect::Done), "{text}: {events:?}");
        assert!(e.private_input());
        assert!(events.iter().all(|event| match event {
            Effect::Speak { text } | Effect::Reply { text } => !text.contains("Private"),
            Effect::Done => true,
            _ => false,
        }));
        assert_eq!(
            (e.stats().actions, e.stats().rounds, e.stats().speculations),
            (0, 0, 0)
        );
    }
}

#[test]
fn click_clause_cannot_settle_a_launch_before_its_visual_scope_arrives() {
    for voice in [true, false] {
        for last in [
            "Open Calculator and click the Private",
            "Open Calculator and click the Private button on my screen.",
        ] {
            let mut e = listening(true);
            if voice {
                e.mark_voice();
            }
            no_effects_except_preview(&e.push(partial("Open Calculator"), 1));
            for (at, text) in [
                (10, "Open Calculator and click"),
                (1000, "Open Calculator and click the Private"),
            ] {
                assert!(rt_engine::visual_request(text));
                no_effects_except_preview(&e.push(partial(text), at));
                assert!(e.push(Input::Tick, at + 800).is_empty());
            }
            let events = e.push(commit(last), 3000);
            assert!(events.contains(&Effect::Done), "{events:?}");
            assert!(e.private_input());
            assert_eq!(
                (e.stats().actions, e.stats().rounds, e.stats().speculations),
                (0, 0, 0)
            );
        }
    }
}

#[test]
fn malformed_control_labels_stay_local_but_ordinary_questions_reach_chat() {
    for text in [
        "Click the Payroll button in Notes, please.",
        "Click the “Payroll” button in Notes.",
        "Click Payroll! in Notes.",
        "Click 120 300",
        "Press the Payroll",
        "Work in the background on this, click Payroll",
    ] {
        assert!(rt_engine::visual_request(text), "{text}");
        let mut e = listening(true);
        assert!(e.push(partial(text), 10).is_empty());
        assert!(e.push(Input::Tick, 900).is_empty());
        let events = e.push(commit(text), 950);
        assert!(e.private_input(), "{text}");
        assert!(events.contains(&Effect::Done), "{text}: {events:?}");
        assert!(events.iter().all(|event| match event {
            Effect::Speak { text } | Effect::Reply { text } => !text.contains("Payroll"),
            Effect::Done => true,
            _ => false,
        }));
    }
    for question in [
        "Why does my keyboard click?",
        "What is a press release?",
        "How do I learn to tap dance?",
        "What happens when I click a link?",
    ] {
        assert!(!rt_engine::visual_request(question), "{question}");
        let mut e = listening(true);
        plan(&e.push(commit(question), 1), false);
    }
}

#[test]
fn visual_revisions_and_late_results_do_not_reuse_authority() {
    let mut e = listening(true).with_live_guidance(true);
    e.mark_voice();
    let question = "Click the weather button on my screen.";
    hold_every_prefix(&mut e, question);
    let native = "Click the Print Screen button in Notes.";
    assert!(!rt_engine::visual_request(native));
    let id = dispatch(
        &e.push(commit(native), 40_000),
        Action::PressNamedControl {
            app: App::Notes,
            label: "print screen".into(),
            role: Some("button".into()),
        },
        false,
    );
    assert!(e.push(result(id), 40_010).contains(&Effect::Done));
    e.push(Input::SpeechStart, 41_000);
    let action = Action::Point {
        question: question.into(),
    };
    let stale = dispatch(&e.push(commit(question), 41_100), action.clone(), false);
    assert_eq!(e.push(Input::Interrupt, 41_110), [Effect::Interrupted]);
    e.push(Input::SpeechStart, 42_000);
    let id = dispatch(&e.push(commit(question), 42_100), action, false);
    assert_ne!(id, stale);
    assert!(e.push(result(stale), 42_110).is_empty());
    let events = e.push(
        Input::ActionResult {
            id,
            ok: false,
            detail: "Private button unavailable".into(),
        },
        42_120,
    );
    assert!(events.contains(&Effect::Done));
    assert!(events.contains(&Effect::Speak {
        text: "I couldn’t confirm the button press. Check the panel.".into()
    }));
    assert!(e.private_input());
    assert_eq!((e.stats().speculations, e.stats().rounds), (0, 0));
}

#[test]
fn model_calls_cannot_trigger_chrome_screenshot_or_desktop_file() {
    for action in [
        Action::Chrome {
            mode: ChromeMode::Open,
        },
        Action::Look {
            question: "What does this say?".into(),
        },
        Action::Point {
            question: "Click the blue button on my screen.".into(),
        },
        Action::DesktopFile {
            corner: Corner::TopRight,
        },
    ] {
        assert!(serde_json::from_value::<Action>(serde_json::to_value(&action).unwrap()).is_err());
        let mut e = listening(true);
        let id = plan(&e.push(commit("What is snow?"), 1), false);
        let events = e.push(
            Input::ModelDone {
                id,
                calls: vec![OPEN, action],
            },
            2,
        );
        assert!(events
            .iter()
            .any(|event| matches!(event, Effect::Error { .. })));
        assert_eq!(e.stats().actions, 0);
    }
}
