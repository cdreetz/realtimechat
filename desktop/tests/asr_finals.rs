// Appended to a disposable copy of rt-local-asr by asr_finals.py. The only
// decoder inputs are raw PCM. References, utterance classes, answers, and
// expected actions stay in Python until the decoder process exits.
use rt_engine::{
    vad::{Vad, VadEvent, FRAME_SAMPLES},
    Effect, Engine, Input,
};
use serde_json::{json, Value};
use std::{
    io::{self, Read},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

const ARMS: [&str; 6] = ["shipped", "beam3", "no_timestamps", "lead120", "tail240", "trim"];
static ARM: AtomicUsize = AtomicUsize::new(0);
static CALLS: AtomicUsize = AtomicUsize::new(0);

fn spans(pcm: &[i16]) -> Result<Vec<(usize, usize)>, String> {
    let mut gate = Vad::default();
    let mut start = None;
    let mut spans = Vec::new();
    for (n, frame) in pcm.chunks_exact(FRAME_SAMPLES).enumerate() {
        match gate.push(frame) {
            Some(VadEvent::Start { preroll }) => {
                let i = n + 1 - preroll.len() / FRAME_SAMPLES;
                assert_eq!(preroll, &pcm[i * FRAME_SAMPLES..(n + 1) * FRAME_SAMPLES]);
                start = Some(i);
            }
            Some(VadEvent::End) => spans.push((start.take().ok_or("no onset")?, n + 1)),
            Some(VadEvent::Continue) => return Err("unexpected long utterance".into()),
            None => (),
        }
    }
    // Force a silence control through inference even though VAD blocks it.
    if pcm.iter().all(|s| *s == 0) {
        spans.push((0, pcm.len() / FRAME_SAMPLES));
    }
    if start.is_some() || spans.is_empty() {
        return Err("missing acoustic boundary".into());
    }
    Ok(spans)
}

// Keep the exact same interim snapshots for every arm. These hypotheses
// exercise the action policy only. Whisper itself has no prompt history.
fn partials(model: &mut Recognizer, clip: &[i16]) -> Result<Vec<(u64, String)>, String> {
    ARM.store(0, Relaxed);
    let mut result = Vec::new();
    let mut segment = Segment::default();
    for (i, frame) in clip.chunks_exact(FRAME_SAMPLES).enumerate() {
        segment.push(frame)?;
        if segment.due(false) && (i + 1) * FRAME_SAMPLES < clip.len() {
            result.push(((i as u64 + 1) * 20, model.decode_segment(&mut segment, false)?));
        }
    }
    Ok(result)
}

fn decode(model: &mut Recognizer, clip: &[i16], arm: usize) -> Result<String, String> {
    ARM.store(arm, Relaxed);
    let mut segment = Segment::default();
    if ARMS[arm] == "lead120" {
        segment.push(&[0; 6 * FRAME_SAMPLES])?;
    }
    // Remove only very quiet leading frames, retaining at least 80 ms
    // before the first detectable sound. Never trim an all-silent clip.
    let offset = if ARMS[arm] == "trim" {
        clip.chunks_exact(FRAME_SAMPLES)
            .position(|f| f.iter().any(|s| s.unsigned_abs() > 48))
            .unwrap_or(0)
            .saturating_sub(4)
            .min(10) * FRAME_SAMPLES
    } else {
        0
    };
    segment.push(&clip[offset..])?;
    if ARMS[arm] == "tail240" {
        segment.push(&[0; 12 * FRAME_SAMPLES])?;
    }
    model.decode_segment(&mut segment, true)
}

// Exercise early actions and final dispatch without granting host access.
fn score(partials: &[(u64, String)], text: &str, at: u64) -> Value {
    let mut engine = Engine::new(false);
    engine.push(Input::SpeechStart, 0);
    engine.mark_voice();
    let mut actions = Vec::new();
    let mut stopped = false;
    let inputs = partials
        .iter()
        .map(|(ms, s)| (*ms, s.as_str(), false))
        .chain([(at, text, true)]);
    for (ms, hypothesis, done) in inputs {
        let transcript = Input::Transcript {
            text: hypothesis.to_owned(),
            is_final: done,
        };
        let mut effects = std::collections::VecDeque::from(engine.push(transcript, ms));
        while let Some(effect) = effects.pop_front() {
            match effect {
                Effect::Execute { id, action, early } => {
                    let data = serde_json::to_value(action).unwrap();
                    let label = ["kind", "app", "layout"].iter()
                        .filter_map(|&k| data[k].as_str()).collect::<Vec<_>>().join(".");
                    actions.push(json!({"label":label,"early":early}));
                    let ack = Input::ActionResult { id, ok: true, detail: String::new() };
                    effects.extend(engine.push(ack, ms));
                }
                Effect::Interrupted => stopped = true,
                _ => (),
            }
        }
        if stopped {
            break;
        }
    }
    json!({"actions":actions,"stopped":stopped,
           "partial_match":partials.iter().any(|(_, p)| !p.is_empty() && p == text)})
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("model")?;
    if args.next().as_deref() != Some(if cfg!(probe_cuda) { "cuda" } else { "cpu" }) {
        return Err("wrong hardware build".into());
    }
    let max_ms: usize = args.next().unwrap().parse().unwrap();
    let interim = args.next().as_deref() == Some("partials");
    let mut model = Recognizer::load_with_gpu(&path, cfg!(probe_cuda))?;
    // Warm-up signal is constant and independent of the questions.
    decode(&mut model, &[0; INPUT_HZ], 0)?;
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes).map_err(|_| "stdin")?;
    let mut cursor = bytes.as_slice();
    let mut idx = 0;
    while !cursor.is_empty() {
        let len = u32::from_le_bytes(cursor[..4].try_into().unwrap()) as usize;
        let pcm: Vec<i16> = cursor[4..4 + len].chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
        cursor = &cursor[4 + len..];
        let bounds = spans(&pcm)?;
        let mut rows = vec![];
        for &(start, end) in &bounds {
            let clip = &pcm[start * FRAME_SAMPLES..end * FRAME_SAMPLES];
            let updates = if interim { partials(&mut model, clip)? } else { vec![] };
            let duration = (end - start) * 20;
            let count = if duration <= max_ms { ARMS.len() } else { 1 };
            let mut outputs = serde_json::Map::new();
            for slot in 0..count {
                // Rotate the first arm to avoid always privileging one setting.
                let arm = (idx + slot) % count;
                CALLS.store(0, Relaxed);
                let then = Instant::now();
                let text = decode(&mut model, clip, arm)?;
                let us = then.elapsed().as_micros() as u64;
                let policy = score(&updates, &text, duration as u64);
                outputs.insert(ARMS[arm].into(), json!({"text":text,"us":us,"policy":policy,
                    "calls":CALLS.load(Relaxed)}));
            }
            rows.push(json!({"start":start,"end":end,"updates":updates.len(),"outputs":outputs}));
        }
        println!("{}", json!({"index":idx,"spans":rows}));
        idx += 1;
    }
    Ok(())
}
