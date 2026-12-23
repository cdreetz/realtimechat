//! Offline schedule comparison. The only input is a saved JSONL event stream.
//! Both modes execute the same real state machine. No provider or host runs.

use super::*;
use serde_json::Value;
use std::io::{BufRead, BufReader};

mod two_word;

#[derive(Debug)]
struct Recording<'a> {
    updates: Vec<(u64, &'a str)>,
    heard: &'a str,
    final_ms: u64,
}

fn relative_ms(value: &Value) -> u64 {
    // Voice harnesses report fractional milliseconds. Use the session's
    // integer clock and break ties in favor of transcript updates.
    let time = value.as_f64().expect("relative timestamp in ms");
    assert!((0.0..=300_000.0).contains(&time), "invalid timestamp");
    time as u64
}

fn read(row: &Value) -> Option<Recording<'_>> {
    let [heard] = row.get("heard")?.as_array()?.as_slice() else {
        return None;
    };
    let heard = heard.as_str()?;
    let final_ms = relative_ms(row.get("final_ms")?);
    let mut updates = Vec::new();
    for pair in row.get("partials")?.as_array()? {
        let ms = relative_ms(&pair[0]);
        assert!(
            ms <= final_ms && updates.last().is_none_or(|&(previous, _)| previous <= ms),
            "partials must be ordered, before or at final_ms"
        );
        updates.push((ms, pair[1].as_str().expect("partial text")));
    }
    Some(Recording {
        updates,
        heard,
        final_ms,
    })
}

#[derive(Default, Debug)]
struct Observation {
    started_at: Option<u64>,
    actions: Vec<(Action, bool, u64)>,
    stats: Stats,
}

impl Observation {
    fn feed(&mut self, e: &mut Engine, input: Input, time: u64) {
        let mut effects = VecDeque::from(e.push(input, time));
        while let Some(effect) = effects.pop_front() {
            match effect {
                Effect::Plan {
                    speculative: true, ..
                } => self.started_at = Some(time),
                Effect::Execute { id, action, early } => {
                    self.actions.push((action, early, time));
                    // Complete the native branch immediately so dependent
                    // actions and planner continuations are counted too.
                    effects.extend(e.push(
                        Input::ActionResult {
                            id,
                            ok: true,
                            detail: "Simulated.".into(),
                        },
                        time,
                    ));
                }
                _ => {}
            }
        }
    }

    fn run(trace: &Recording<'_>, fixed: bool) -> Self {
        Self::simulate(trace, fixed, false, 0)
    }

    fn simulate(trace: &Recording<'_>, fixed: bool, gate: bool, mut tick: u64) -> Self {
        let mut obs = Self::default();
        let mut e = Engine::new(true);
        obs.feed(&mut e, Input::SpeechStart, 0);
        e.mark_voice();
        e.turn.timing.fixed = fixed;
        e.turn.timing.gate_two_words = gate;
        let events = trace
            .updates
            .iter()
            .map(|&(at, text)| (at, text, false))
            .chain([(trace.final_ms, trace.heard, true)]);
        for (at, text, is_final) in events {
            // In a tie, deliver all transcript events before the timer.
            while tick < at {
                obs.feed(&mut e, Input::Tick, tick);
                tick += 16;
            }
            obs.feed(
                &mut e,
                Input::Transcript {
                    text: text.to_owned(),
                    is_final,
                },
                at,
            );
        }
        assert!(e.stats().speculations <= 2);
        obs.stats = e.stats().clone();
        obs
    }
}

#[derive(Default)]
struct Totals {
    finals: u64,
    reuses: u64,
    starts: u64,
    lead_ms: u64,
}

impl Totals {
    fn add(&mut self, obs: &Observation, final_ms: u64) {
        self.finals += obs.stats.rounds;
        self.reuses += obs.stats.reused;
        self.starts += obs.stats.speculations;
        if obs.stats.reused > 0 {
            self.lead_ms += final_ms - obs.started_at.expect("reused a missing request");
        }
    }

    fn report(&self, policy: &str) {
        let discarded = self.starts - self.reuses;
        println!("{policy}: {} planner finals, {} reuses, {} speculative starts, {discarded} discarded, {} total requests, {} ms aggregate lead",
            self.finals, self.reuses, self.starts, self.finals + discarded, self.lead_ms);
    }
}

#[derive(Default)]
struct Summary {
    planner: [Totals; 2],
    native: [Totals; 2],
    verified: u64,
    stopped: u64,
    stopped_starts: [u64; 2],
    possible: u64,
    skipped: u64,
}

fn compare(input: impl BufRead) -> Summary {
    let mut report = Summary::default();
    for (idx, line) in input.lines().enumerate() {
        let line = line.expect("read JSONL");
        if line.trim().is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(&line)
            .unwrap_or_else(|e| panic!("invalid JSON on line {}: {e}", idx + 1));
        let Some(trace) = read(&row) else {
            report.skipped += 1;
            continue;
        };
        let old = Observation::run(&trace, true);
        let new = Observation::run(&trace, false);
        assert_eq!(
            old.actions,
            new.actions,
            "changed native dispatch on line {}",
            idx + 1
        );
        assert_eq!(
            old.stats.rounds,
            new.stats.rounds,
            "changed authority on line {}",
            idx + 1
        );
        let group =
            if new.stats.rounds == 1 {
                // An exact final cannot be reused unless a matching hypothesis
                // already existed at least 120 ms earlier. This loose upper
                // bound ignores activation budgets and subsequent corrections.
                if trace.updates.iter().any(|(ms, text)| {
                    *ms + 120 <= trace.final_ms && text.trim() == trace.heard.trim()
                }) {
                    report.possible += 1;
                }
                &mut report.planner
            } else {
                assert_eq!(new.stats.rounds, 0);
                assert_eq!(new.stats.reused, 0);
                if new.actions.is_empty() {
                    report.stopped += 1;
                    report.stopped_starts[0] += old.stats.speculations;
                    report.stopped_starts[1] += new.stats.speculations;
                    continue;
                }
                report.verified += 1;
                &mut report.native
            };
        group[0].add(&old, trace.final_ms);
        group[1].add(&new, trace.final_ms);
        // Print timings and counts only. Never include the transcript.
        println!(
            "row={} partials={} planner={} native_actions={} starts={}->{} reused={}->{}",
            idx + 1,
            trace.updates.len(),
            new.stats.rounds,
            new.actions.len(),
            old.stats.speculations,
            new.stats.speculations,
            old.stats.reused,
            new.stats.reused
        );
    }
    report.planner[0].report("fixed");
    report.planner[1].report("adaptive");
    println!("{} planner rows had an exact matching hypothesis at least 120 ms before final. Speculative starts on stopped or empty rows: {} -> {}.",
        report.possible,report.stopped_starts[0],report.stopped_starts[1]);
    println!("{} native-only rows, unchanged actions and timing flags, speculative starts {} -> {}. {} stops or empty rows, {} skipped summaries or multi-segment rows.",
        report.verified,report.native[0].starts,report.native[1].starts,report.stopped,report.skipped);
    report
}

#[test]
fn recorded_replay() {
    if let Some(path) = std::env::var_os("RT_REPLAY_JSONL") {
        let input = std::fs::File::open(path).expect("open RT_REPLAY_JSONL");
        let report = compare(BufReader::new(input));
        assert!(
            report.planner[1].finals + report.verified > 0,
            "no usable traces"
        );
        return;
    }
    let input = br#"
{"reference":"sample", "partials":[[600,"Tell me"],[800,"Tell me about"],[1000,"Tell me about trains"]],"heard":["Tell me about trains"],"final_ms":1420}
{"partials":[[610,"Open Notes"],[810,"Open Notes and"]],"heard":["Open Notes and open Calculator"],"final_ms":1620}
{"partials":[[450,"Please pull up Files"]],"heard":["Please pull up Files"],"final_ms":880}
{"partials":[],"heard":["stop"],"final_ms":820}
{"partials":[],"heard":["first","second"],"final_ms":2100}
{"cases":5}
"#;
    let report = compare(input.as_slice());
    // “Tell me” can prefix a private screen request. Holding it leaves the
    // fixed policy one more start for the final "Tell me about trains".
    assert_eq!((report.planner[0].starts, report.planner[0].reuses), (2, 1));
    assert_eq!((report.planner[1].starts, report.planner[1].reuses), (1, 1));
    assert_eq!(report.verified, 2);
    assert_eq!(report.native[1].starts, 0);
    assert_eq!(report.stopped, 1);
    assert_eq!(report.skipped, 2);
}

#[test]
fn unstable_question_marks_and_intermediate_agreement() {
    let trace = Recording {
        updates: vec![
            (647, "Which flight goes west?"),
            (842, "Which flight goes first?"),
            (1044, "Which flight goes further?"),
            (1245, "Which flight goes further?"),
            (1454, "Which flight goes further in"),
            (1652, "Which flight goes further in summer?"),
            (1850, "Which flight goes further in summer?"),
        ],
        heard: "Which flight goes further in summer?",
        final_ms: 2110,
    };
    let old = Observation::run(&trace, true);
    let new = Observation::run(&trace, false);
    assert_eq!(old.stats.reused, 0);
    assert_eq!(new.stats.reused, 1);
    assert!(new.actions.is_empty());
}

#[test]
fn recognition_loop_and_blank_final_never_release_a_guess() {
    let trace = Recording {
        updates: vec![
            (620, "Could you could you could you"),
            (825, "Explain explain explain"),
            (1010, ""),
            (1230, "Could you explain how waves travel?"),
            (1420, "Could you explain how waves travel?"),
        ],
        heard: "",
        final_ms: 1670,
    };
    let obs = Observation::run(&trace, false);
    assert_eq!(obs.stats.speculations, 1);
    assert_eq!(obs.stats.reused, 0);
    assert_eq!(obs.stats.rounds, 0);
    assert!(obs.actions.is_empty());
}
