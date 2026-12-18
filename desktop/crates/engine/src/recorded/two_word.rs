//! Paired, test-only replay. RT_TWO_WORD_TRACES is a platform path list.
//! Report phase zero and the range of paired changes over all possible
//! 16 ms timer offsets. The offsets are not independent speech samples.
use super::*;
use serde_json::json;
use std::collections::BTreeSet;

#[derive(Default)]
struct Pair {
    baseline: Totals,
    candidate: Totals,
    lost: u64,
    gained: u64,
    later: u64,
    worst_loss_ms: u64,
}

#[derive(Default)]
struct Sweep {
    rows: usize,
    phases: [Pair; 16],
    lost_rows: BTreeSet<usize>,
    later_rows: BTreeSet<usize>,
}

fn attempts(t: &Totals) -> u64 {
    t.finals + t.starts - t.reuses
}

fn metrics(t: &Totals) -> Value {
    json!({"attempts": attempts(t), "speculative": t.starts,
           "discarded": t.starts - t.reuses, "reuse": t.reuses, "lead_ms": t.lead_ms})
}

fn lead(obs: &Observation, end: u64) -> u64 {
    if obs.stats.reused == 0 {
        0
    } else {
        end - obs.started_at.unwrap()
    }
}

impl Sweep {
    fn add(&mut self, line: usize, phase: usize, end: u64, a: &Observation, b: &Observation) {
        self.rows += usize::from(phase == 0);
        let pair = &mut self.phases[phase];
        pair.baseline.add(a, end);
        pair.candidate.add(b, end);
        let loss = lead(a, end).saturating_sub(lead(b, end));
        pair.worst_loss_ms = pair.worst_loss_ms.max(loss);
        if a.stats.reused > b.stats.reused {
            pair.lost += 1;
            self.lost_rows.insert(line);
        } else if a.stats.reused < b.stats.reused {
            pair.gained += 1;
        } else if loss > 0 {
            pair.later += 1;
            self.later_rows.insert(line);
        }
    }

    fn range(&self, metric: impl Fn(&Pair) -> i64) -> [i64; 2] {
        let mut values = self.phases.iter().map(metric);
        let first = values.next().unwrap();
        values.fold([first; 2], |[lo, hi], n| [lo.min(n), hi.max(n)])
    }

    fn summary(&self) -> Value {
        let p = &self.phases[0];
        json!({
            "rows": self.rows,
            "phase0": {"baseline": metrics(&p.baseline), "candidate": metrics(&p.candidate)},
            "phase_ranges": {
                "attempt_delta": self.range(|p| attempts(&p.candidate) as i64 - attempts(&p.baseline) as i64),
                "reuse_delta": self.range(|p| p.candidate.reuses as i64 - p.baseline.reuses as i64),
                "lead_delta_ms": self.range(|p| p.candidate.lead_ms as i64 - p.baseline.lead_ms as i64),
                "lost_reuse": self.range(|p| p.lost as i64),
                "gained_reuse": self.range(|p| p.gained as i64),
                "reused_later": self.range(|p| p.later as i64),
                "worst_lead_loss_ms": self.range(|p| p.worst_loss_ms as i64)
            },
            "lost_reuse_lines_any_phase": self.lost_rows,
            "reused_later_lines_any_phase": self.later_rows,
        })
    }
}

#[derive(Default)]
struct Comparison {
    planner: Sweep,
    short: Sweep,
    other: Sweep,
    skipped: usize,
}

fn replay(input: impl BufRead) -> Comparison {
    let mut result = Comparison::default();
    for (i, raw) in input.lines().enumerate() {
        let raw = raw.expect("read JSONL");
        if raw.trim().is_empty() {
            continue;
        }
        let row: Value = serde_json::from_str(&raw).expect("invalid JSONL");
        let Some(trace) = read(&row) else {
            result.skipped += 1;
            continue;
        };
        let line = i + 1;
        for phase in 0..16 {
            let a = Observation::simulate(&trace, false, false, phase);
            let b = Observation::simulate(&trace, false, true, phase);
            assert_eq!(
                a.actions, b.actions,
                "changed native dispatch on line {line}"
            );
            assert_eq!(
                a.stats.rounds, b.stats.rounds,
                "changed plan on line {line}"
            );
            assert!(a.stats.rounds <= 1);
            let add = |s: &mut Sweep| s.add(line, phase as usize, trace.final_ms, &a, &b);
            if a.stats.rounds == 0 {
                add(&mut result.other);
            } else {
                add(&mut result.planner);
                if trace.heard.split_whitespace().count() == 2 {
                    add(&mut result.short);
                }
            }
        }
    }
    result
}

fn report(label: &str, r: &Comparison) {
    let summary = json!({
        "trace": label, "skipped": r.skipped, "planner": r.planner.summary(),
        "two_word_planner_subset": r.short.summary(), "native_or_empty": r.other.summary(),
    });
    println!("{summary}");
}

#[test]
fn two_word_replay() {
    let Some(paths) = std::env::var_os("RT_TWO_WORD_TRACES") else {
        return;
    };
    for (i, path) in std::env::split_paths(&paths).enumerate() {
        let file = std::fs::File::open(path).expect("open trace");
        let result = replay(BufReader::new(file));
        assert!(result.planner.rows > 0, "no single-segment planner finals");
        report(&format!("file-{}", i + 1), &result);
    }
}

#[test]
fn two_word_controls() {
    // First snapshot, fast final after a revision, repeated evidence,
    // ordinary growing question, and a native launch.
    let input = br#"
{"partials":[[600,"Compare trains"]],"heard":["Compare trains"],"final_ms":800}
{"partials":[[400,"Compare"],[600.53,"Compare trains"]],"heard":["Compare trains"],"final_ms":780.61}
{"partials":[[400,"Compare"],[600,"Compare trains"],[800,"Compare trains"]],"heard":["Compare trains"],"final_ms":1050}
{"partials":[[400,"Which"],[600,"Which route"],[800,"Which route is faster"]],"heard":["Which route is faster"],"final_ms":1160}
{"partials":[[400,"Open"],[600,"Open editor"],[800,"Open editor and"]],"heard":["Open editor and open Notes"],"final_ms":1180}
"#;
    let result = replay(input.as_slice());
    report("synthetic-controls", &result);
    assert_eq!(result.other.rows, 1);
    assert_eq!(result.short.rows, 3);
    assert_eq!(result.short.lost_rows, BTreeSet::from([3]));
    assert_eq!(result.short.later_rows, BTreeSet::from([4]));
    for pair in result.planner.phases {
        assert_eq!(attempts(&pair.baseline), 5);
        assert_eq!(attempts(&pair.candidate), 4);
        assert_eq!((pair.lost, pair.later, pair.gained), (1, 1, 0));
    }
}
