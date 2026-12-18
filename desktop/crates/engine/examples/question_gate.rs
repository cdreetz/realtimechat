//! Offline companion to tests/question_gate.py. No model, network or host.
//! The candidate only withholds Tick for the *second* speculative call.
//! An ordinary planner or native final is never withheld.
use rt_engine::{
    vad::{Vad, VadEvent, FRAME_MS, FRAME_SAMPLES},
    Effect, Engine, Input,
};
use rt_protocol::Action;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::io::{self, Read};

const FRAME_BYTES: usize = FRAME_SAMPLES * 2;

struct Trace<'a> {
    partials: Vec<(usize, &'a str)>,
    heard: Option<&'a str>,
    terminal: usize,
}

struct Audio {
    start: usize,
    end: Option<usize>,
    quiet: Vec<bool>,
    any_ending: bool,
}

impl Audio {
    fn allows(&self, now: usize, text: &str) -> bool {
        self.end.is_some_and(|end| now >= end)
            || ((self.any_ending || text.trim_end().ends_with('?')) && self.quiet[now / FRAME_MS])
    }
}

fn listen(trace: &Trace, pcm: &[u8], threshold: usize, any_ending: bool) -> Audio {
    let mut vad = Vad::default();
    // quiet_frame updates the filter. Mirror the actual detector through
    // onset, then use its quiet_frame on the same frames. During speech the
    // noise estimate is frozen. These clips never reach the 14 s chunk rule.
    let mut meter = Vad::default();
    let mut quiet_ms = 0;
    let mut quiet = Vec::new();
    let (mut start, mut end) = (None, None);
    let mut partials = trace.partials.iter().peekable();
    let mut frames = pcm.chunks_exact(FRAME_BYTES);
    for now in (0..=trace.terminal).step_by(FRAME_MS) {
        while partials.peek().is_some_and(|(at, _)| *at < now) {
            vad.partial(partials.next().unwrap().1);
        }
        let mut frame = [0i16; FRAME_SAMPLES];
        if let Some(bytes) = frames.next() {
            for (sample, raw) in frame.iter_mut().zip(bytes.chunks_exact(2)) {
                *sample = i16::from_le_bytes([raw[0], raw[1]]);
            }
        }
        let event = vad.push(&frame);
        if start.is_none() {
            assert_eq!(meter.push(&frame), event);
        } else if meter.quiet_frame(&frame) {
            quiet_ms += FRAME_MS;
        } else {
            quiet_ms = 0;
        }
        quiet.push(quiet_ms >= threshold);
        match event {
            Some(VadEvent::Start { .. }) => start = Some(now),
            Some(VadEvent::End) => {
                assert!(quiet_ms >= 420, "quiet detector disagrees with endpoint");
                end = Some(now);
                break;
            }
            Some(VadEvent::Continue) => panic!("unexpected multi-chunk fixture"),
            None => (),
        }
    }
    let start = start.expect("missing speech onset");
    assert!(trace.partials.iter().all(|(at, _)| *at >= start));
    Audio {
        start,
        end,
        quiet,
        any_ending,
    }
}

#[derive(Default)]
struct Run {
    plans: Vec<usize>,
    lead: usize,
    rounds: u64,
    actions: Vec<(Action, bool, usize)>,
}

impl Run {
    fn feed(&mut self, engine: &mut Engine, input: Input, now: usize) {
        let mut events = VecDeque::from(engine.push(input, now as u64));
        while let Some(effect) = events.pop_front() {
            match effect {
                Effect::Plan {
                    speculative: true, ..
                } => self.plans.push(now),
                Effect::Execute { id, action, early } => {
                    self.actions.push((action, early, now));
                    events.extend(engine.push(
                        Input::ActionResult {
                            id,
                            ok: true,
                            detail: "Simulated.".into(),
                        },
                        now as u64,
                    ));
                }
                Effect::Error { .. } => panic!("unexpected scheduler error"),
                _ => (),
            }
        }
    }

    fn result(&self) -> Value {
        let reuse = usize::from(self.lead > 0);
        json!({"starts_ms": self.plans, "lead_ms": self.lead, "reuse": reuse,
            "attempts": self.plans.len() + self.rounds as usize - reuse})
    }
}

fn replay(trace: &Trace, audio: &Audio, phase: usize, gate: bool) -> Run {
    let mut run = Run::default();
    let mut engine = Engine::new(true);
    run.feed(&mut engine, Input::SpeechStart, audio.start);
    engine.mark_voice();
    let mut text = "";
    let mut tick = phase;
    // Partial precedes tick on ties. Endpoint is an acoustic event, never
    // inferred backwards from a final or the known length of the fixture.
    for (at, update) in trace
        .partials
        .iter()
        .map(|&(at, text)| (at, Some(text)))
        .chain([(trace.terminal, None)])
    {
        while tick < at {
            if tick >= audio.start && (!gate || run.plans.len() != 1 || audio.allows(tick, text)) {
                run.feed(&mut engine, Input::Tick, tick);
            }
            tick += 16;
        }
        if let Some(next) = update {
            text = next;
            run.feed(
                &mut engine,
                Input::Transcript {
                    text: next.into(),
                    is_final: false,
                },
                at,
            );
        }
    }
    let event = trace
        .heard
        .map_or(Input::Interrupt, |heard| Input::Transcript {
            text: heard.into(),
            is_final: true,
        });
    run.feed(&mut engine, event, trace.terminal);
    let stats = engine.stats();
    assert!(stats.speculations <= 2 && stats.rounds <= 1 && stats.reused <= 1);
    assert_eq!(stats.speculations as usize, run.plans.len());
    if stats.reused == 1 {
        assert_eq!(Some(text.trim()), trace.heard.map(str::trim));
        run.lead = trace.terminal - run.plans.last().unwrap();
    }
    run.rounds = stats.rounds;
    run
}

fn main() {
    // One bounded JSON line of timing and hypotheses, then raw 24 kHz i16le.
    let mut input = Vec::new();
    io::stdin().take(1_000_001).read_to_end(&mut input).unwrap();
    assert!(input.len() <= 1_000_000);
    let line = input.iter().position(|b| *b == b'\n').unwrap();
    let data: Value = serde_json::from_slice(&input[..line]).unwrap();
    let pcm = &input[line + 1..];
    assert!(!pcm.is_empty() && pcm.chunks_exact(FRAME_BYTES).remainder().is_empty());
    let trace = Trace {
        partials: data["partials"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| (v[0].as_u64().unwrap() as usize, v[1].as_str().unwrap()))
            .collect(),
        heard: data["heard"].as_str(),
        terminal: data["terminal"].as_u64().unwrap() as usize,
    };
    assert!((1..13_000).contains(&trace.terminal));
    assert!(trace.partials.len() <= 256);
    assert!(trace.partials.windows(2).all(|w| w[0].0 <= w[1].0));
    assert!(trace.partials.iter().all(|(at, _)| *at <= trace.terminal));
    let threshold = data["quiet_ms"].as_u64().unwrap_or(160) as usize;
    assert!((20..=420).contains(&threshold) && threshold.is_multiple_of(FRAME_MS));
    let any_ending = data["any_ending"].as_bool().unwrap_or(false);
    let audio = listen(&trace, pcm, threshold, any_ending);
    let mut pairs = Vec::new();
    for phase in 0..16 {
        let a = replay(&trace, &audio, phase, false);
        let b = replay(&trace, &audio, phase, true);
        assert_eq!(a.actions, b.actions, "native dispatch changed");
        assert_eq!(a.rounds, b.rounds);
        assert_eq!(a.plans.first(), b.plans.first());
        pairs.push(json!({"base":a.result(),"gate":b.result(),"rounds":a.rounds}));
    }
    println!(
        "{}",
        json!({"start_ms":audio.start, "end_ms":audio.end, "quiet_ms":threshold,
               "any_ending":any_ending, "pairs":pairs})
    );
}
