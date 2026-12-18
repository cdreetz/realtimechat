//! Paired, deterministic scheduling replay. Inputs are general planner
//! questions only. No desktop grammar, model failure or native shortcut can
//! bypass the frozen 120 ms reference policy. Both see the same 16 ms ticks.
use rt_engine::{Effect, Engine, Input};

struct Case {
    name: &'static str,
    partials: Vec<(u64, String)>,
    end: u64,
    final_text: Option<String>,
}

impl Case {
    fn growing(name: &'static str, text: &str, gaps: &[u64], tail: u64) -> Self {
        let mut now = 600;
        let mut partials = vec![];
        for (n, end) in text
            .match_indices(' ')
            .map(|(i, _)| i)
            .chain([text.len()])
            .enumerate()
        {
            partials.push((now, text[..end].to_owned()));
            now += gaps[n % gaps.len()];
        }
        Self {
            name,
            end: partials.last().unwrap().0 + tail,
            partials,
            final_text: Some(text.into()),
        }
    }

    fn snapshots(name: &'static str, updates: &[(u64, &str)], tail: u64) -> Self {
        let &(last, text) = updates.last().unwrap();
        Self {
            name,
            partials: updates.iter().map(|&(t, s)| (t, s.into())).collect(),
            end: last + tail,
            final_text: Some(text.into()),
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
struct Run {
    started: u64,
    reused: u64,
    lead_ms: u64,
}

impl Run {
    fn add(&mut self, r: Run) {
        self.started += r.started;
        self.reused += r.reused;
        self.lead_ms += r.lead_ms;
    }
    fn discarded(self) -> u64 {
        self.started - self.reused
    }
}

fn pair(case: &Case) -> (Run, Run) {
    let mut e = Engine::new(true);
    e.push(Input::SpeechStart, 0);
    e.mark_voice();
    let mut source = case.partials.iter().peekable();
    let mut reference = Run::default();
    let mut current = "";
    let mut changed = 0;
    let mut old_start = None;
    let mut new_start = None;
    for now in 0..case.end {
        if source.peek().is_some_and(|(t, _)| *t == now) {
            let (_, text) = source.next().unwrap();
            if text != current {
                current = text;
                changed = now;
                old_start = None;
            }
            let out = e.push(
                Input::Transcript {
                    text: text.clone(),
                    is_final: false,
                },
                now,
            );
            assert!(
                out.iter().all(|op| matches!(op, Effect::CancelPlan { .. })),
                "{}",
                case.name
            );
        }
        if now % 16 != 0 {
            continue;
        }
        // Former policy: unchanged multi-word input for 120 ms, no active
        // request and at most two speculative requests per turn.
        if old_start.is_none()
            && reference.started < 2
            && current.split_whitespace().nth(1).is_some()
            && now - changed >= 120
        {
            reference.started += 1;
            old_start = Some(now);
        }
        for op in e.push(Input::Tick, now) {
            assert!(matches!(
                op,
                Effect::Plan {
                    speculative: true,
                    ..
                }
            ));
            new_start = Some(now);
        }
    }
    if let Some(text) = &case.final_text {
        if text == current {
            if let Some(start) = old_start {
                reference.reused = 1;
                reference.lead_ms = case.end - start;
            }
        }
        let out = e.push(
            Input::Transcript {
                text: text.clone(),
                is_final: true,
            },
            case.end,
        );
        assert!(
            out.iter().all(|op| matches!(
                op,
                Effect::CancelPlan { .. }
                    | Effect::Plan {
                        speculative: false,
                        ..
                    }
            )),
            "non-planner case {}: {out:?}",
            case.name
        );
        assert_eq!(e.stats().rounds, 1);
    } else {
        e.push(Input::Interrupt, case.end);
        assert_eq!(e.stats().rounds, 0);
    }
    let reused = e.stats().reused;
    let updated = Run {
        started: e.stats().speculations,
        reused,
        lead_ms: if reused == 1 {
            case.end - new_start.unwrap()
        } else {
            0
        },
    };
    assert!(updated.started <= 2 && updated.reused <= 1);
    (reference, updated)
}

#[test]
fn paired_speculation_replay() {
    let mut cases = vec![
        Case::growing("short", "Explain recursion", &[200], 180),
        Case::snapshots("single", &[(620, "Tell me a story")], 160),
        Case::growing(
            "travel",
            "Tell me about trains from Boston to New York",
            &[200],
            420,
        ),
        Case::growing(
            "audio",
            "How does noise cancellation work in a microphone",
            &[200],
            410,
        ),
        Case::growing(
            "code",
            "Explain why this function returns an empty array",
            &[200],
            360,
        ),
        Case::growing(
            "slow",
            "Compare the main arguments in those two papers",
            &[340],
            440,
        ),
        Case::growing(
            "long",
            "Can you help me decide what kind of camera would work best in low light",
            &[200, 200, 200, 340],
            445,
        ),
        Case::growing(
            "rapid",
            "Give me a simple explanation of gravity",
            &[70, 105, 90],
            255,
        ),
        Case::growing(
            "jitter",
            "Summarize what happened in the meeting this morning",
            &[155, 235, 180, 210],
            450,
        ),
        Case::snapshots(
            "repeated",
            &[
                (600, "Please give"),
                (800, "Please give me"),
                (1000, "Please give me a"),
                (1200, "Please give me a hint"),
                (1400, "Please give me a hint"),
            ],
            160,
        ),
        Case::snapshots(
            "correction",
            &[
                (600, "Compare these"),
                (800, "Compare these two"),
                (1000, "Compare those two"),
                (1200, "Compare those two prices"),
                (1400, "Compare those two prizes"),
            ],
            420,
        ),
        Case::snapshots(
            "questions",
            &[
                (610, "Who is"),
                (870, "Who is that"),
                (1040, "Who is that musician?"),
            ],
            180,
        ),
        Case::snapshots(
            "punctuation",
            &[
                (600, "What is."),
                (800, "What is quantum."),
                (1000, "What is quantum field."),
                (1200, "What is quantum field theory?"),
            ],
            420,
        ),
        // Deliberate counterexamples: there is too little time to infer a
        // pause, or the speaker stalls twice and spends both attempts.
        Case::snapshots(
            "early endpoint",
            &[
                (600, "Explain"),
                (800, "Explain the"),
                (1000, "Explain the chart"),
            ],
            170,
        ),
        Case::growing("hesitation", "Help me design a paper airplane", &[610], 480),
        Case::growing("no pause", "Give me a quote", &[110], 65),
    ];
    let mut revised = Case::growing("final rewrite", "Describe the city in spring", &[200], 420);
    revised.final_text = Some("Describe the city in winter".into());
    cases.push(revised);
    let mut stop = Case::growing("interrupt", "Explain why the earth spins", &[200], 320);
    stop.final_text = None;
    cases.push(stop);

    let mut old = Run::default();
    let mut new = Run::default();
    let mut finals = 0;
    let mut regressions = 0;
    for case in &cases {
        let (a, b) = pair(case);
        println!("{}: old={a:?} new={b:?}", case.name);
        old.add(a);
        new.add(b);
        finals += u64::from(case.final_text.is_some());
        regressions += u64::from(a.reused > b.reused);
    }
    for (name, run) in [("fixed", old), ("adaptive", new)] {
        println!("{name}: {finals} finals, {} reuses, {} speculative starts, {} discarded, {} total requests, {} ms aggregate lead",run.reused,run.started,run.discarded(),finals+run.discarded(),run.lead_ms);
    }
    println!("lost reuse on {regressions} cases");
    assert!(new.reused > old.reused);
    assert!(new.discarded() < old.discarded());
    assert!(new.lead_ms > old.lead_ms);
}
