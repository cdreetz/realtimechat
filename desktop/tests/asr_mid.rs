// Test-only entry point appended to an ephemeral copy of rt-local-asr.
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

const PADS: [usize; 3] = [136, 256, 384];
static PAD: AtomicUsize = AtomicUsize::new(136);
static CALLS: AtomicUsize = AtomicUsize::new(0);
static REPEAT: AtomicUsize = AtomicUsize::new(0);

fn bounds(pcm: &[i16]) -> Result<(usize, usize), String> {
    let mut vad = Vad::default();
    let mut start = None;
    let mut end = None;
    for (i, frame) in pcm.chunks_exact(FRAME_SAMPLES).enumerate() {
        match vad.push(frame) {
            Some(VadEvent::Start { preroll }) if start.is_none() => {
                start = Some(i + 1 - preroll.len() / FRAME_SAMPLES);
            }
            Some(VadEvent::End) => end = Some(i + 1),
            Some(_) => return Err("expected one short synthetic utterance".into()),
            None => (),
        }
    }
    start.zip(end).ok_or_else(|| "missing acoustic boundary".into())
}

fn decode(model: &mut Recognizer, clip: &[i16], pad: usize, done: bool) -> Result<Value, String> {
    PAD.store(pad, Relaxed);
    CALLS.store(0, Relaxed);
    let mut segment = Segment::default();
    segment.push(clip)?;
    let started = Instant::now();
    let text = model.decode_segment(&mut segment, done)?;
    let us = started.elapsed().as_micros() as u64;
    Ok(json!({"pad":pad,"us":us,"text":text,"calls":CALLS.load(Relaxed),
              "repeat":REPEAT.load(Relaxed)}))
}

// Ten possible input phases, not 46 consecutive 20 ms engine votes. Each
// track receives a shared initial prefix, then one hypothesis per 200 ms
// or longer. All tracks get the same unchanged final. No host is present.
fn replay(rows: &[Value], phase: usize, pad: usize) -> Value {
    let mut engine = Engine::new(false);
    engine.push(Input::SpeechStart, 0);
    engine.mark_voice();
    let mut actions = Vec::new();
    let mut stop = None;
    for row in rows {
        let n = row["frames"].as_u64().unwrap() as usize;
        let done = row["final"] == true;
        if !done && (70..130).contains(&n) && n % 10 != phase {
            continue;
        }
        let options = row["options"].as_array().unwrap();
        let choice = options.iter().find(|v| v["pad"] == pad).unwrap_or(&options[0]);
        let text = choice["text"].as_str().unwrap();
        let at = (n * 20) as u64;
        let command = Input::Transcript { text: text.into(), is_final: done };
        let mut queue = std::collections::VecDeque::from(engine.push(command, at));
        while let Some(effect) = queue.pop_front() {
            match effect {
                Effect::Execute { id, action, early } => {
                    let data = serde_json::to_value(action).unwrap();
                    let label = ["kind","app","layout"].iter()
                        .filter_map(|&key| data[key].as_str()).collect::<Vec<_>>().join(".");
                    actions.push(json!({"label":label,"early":early,"at":at}));
                    queue.extend(engine.push(Input::ActionResult {
                        id, ok: true, detail: String::new(),
                    }, at));
                }
                Effect::Interrupted => stop = Some(at),
                _ => (),
            }
        }
        if stop.is_some() {
            break;
        }
    }
    json!({"phase":phase,"pad":pad,"actions":actions,"stop":stop})
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("model")?;
    if args.next().as_deref() != Some(if cfg!(probe_cuda) { "cuda" } else { "cpu" })
        || args.next().is_some()
    {
        return Err("wrong mid-window probe arguments".into());
    }
    let mut model = Recognizer::load_with_gpu(&path, cfg!(probe_cuda))?;
    model.transcribe_segment(&[0; 14400], false)?;
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes).map_err(|_| "stdin")?;
    let mut cursor = bytes.as_slice();
    let mut index = 0;
    while !cursor.is_empty() {
        let size = u32::from_le_bytes(cursor[..4].try_into().unwrap()) as usize;
        let pcm: Vec<_> = cursor[4..4 + size].chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
        cursor = &cursor[4 + size..];
        let (start, end) = bounds(&pcm)?;
        let mut rows = Vec::new();
        let total = end - start;
        for n in 30..=total {
            let done = n == total;
            if !done && !(70..130).contains(&n) && (n % 10 != 0 || n == 130) {
                continue;
            }
            let clip = &pcm[start * FRAME_SAMPLES..(start + n) * FRAME_SAMPLES];
            let mut options = Vec::new();
            if !done && (75..=120).contains(&n) {
                for slot in 0..PADS.len() {
                    let pad = PADS[(slot + index + n) % PADS.len()];
                    options.push(decode(&mut model, clip, pad, false)?);
                }
            } else {
                options.push(decode(&mut model, clip, 136, done)?);
            }
            rows.push(json!({"frames":n,"final":done,"options":options}));
        }
        let mut histories = Vec::new();
        for phase in 0..10 {
            for pad in PADS {
                histories.push(replay(&rows, phase, pad));
            }
        }
        println!("{}", json!({"index":index,"bounds":[start,end],"rows":rows,"histories":histories}));
        index += 1;
    }
    Ok(())
}
