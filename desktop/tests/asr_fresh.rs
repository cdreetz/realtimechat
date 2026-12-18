// Appended to an unmodified copy of rt-local-asr by asr_fresh.py.
// Each synthetic input represents the first segment on a new socket.
use rt_engine::{
    vad::{Vad, VadEvent, FRAME_SAMPLES},
    Effect, Engine, Input,
};
use serde_json::{json, Value};
use std::{
    io::{self, Read},
    time::Instant,
};

struct Look {
    end: usize,
    us: u64,
    text: String,
}

fn decode(model: &mut Recognizer, pcm: &[i16], start: usize, end: usize) -> Result<Look, String> {
    // An independent segment keeps the extra pass from advancing the
    // shipped cadence to 680 ms, or seeing later FIR boundary samples.
    let mut segment = Segment::default();
    segment.push(&pcm[start * FRAME_SAMPLES..end * FRAME_SAMPLES])?;
    let clock = Instant::now();
    let text = model.decode_segment(&mut segment, false)?;
    Ok(Look { end, text, us: clock.elapsed().as_micros() as u64 })
}

fn listen() -> Engine {
    // Online scheduling, but no driver, application, network or model tools.
    let mut engine = Engine::new(true);
    engine.push(Input::SpeechStart, 0);
    engine.mark_voice();
    engine
}

fn deliver(engine: &mut Engine, look: &Look, at_ms: u64) -> Value {
    let effects = engine.push(Input::Transcript {
        text: look.text.clone(), is_final: false,
    }, at_ms);
    let stop = effects.iter().any(|e| matches!(e, Effect::Interrupted));
    let executed = effects.iter().any(|e| matches!(e, Effect::Execute { .. }));
    let cancelled = effects.iter().any(|e| matches!(e, Effect::CancelPlan { .. }));
    let preview: Vec<_> = effects.iter().filter_map(|e| match e {
        Effect::Preview { actions } => Some(actions),
        _ => None,
    }).flatten().collect();
    json!({"stop":stop,"executed":executed,"preview":preview,"cancelled":cancelled})
}

fn standalone(look: &Look, at_ms: u64) -> Value {
    let mut row = deliver(&mut listen(), look, at_ms);
    row["end"] = json!(look.end);
    row["us"] = json!(look.us);
    row["text"] = json!(look.text);
    row
}

fn replay(early: &Look, shipped: &Look) -> Value {
    let mut engine = listen();
    let first_us = 480_000 + early.us;
    let next_us = first_us.max(600_000) + shipped.us;
    let early_effects = deliver(&mut engine, early, first_us / 1000);
    if early_effects["stop"] == true {
        // The separate shipped arm still runs, but the candidate never
        // gets another chance to revise an already recognized interruption.
        return json!({"possible_plan":false,"second":null});
    }
    // The latest possible tick strictly before the second result gives an
    // upper bound across timer phases, not an actual provider request.
    let possible = engine.push(Input::Tick, (next_us - 1) / 1000)
        .iter().any(|e| matches!(e, Effect::Plan { speculative: true, .. }));
    let second = deliver(&mut engine, shipped, next_us / 1000);
    json!({"possible_plan":possible,"second":second})
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("model")?;
    if args.next().as_deref() != Some(if cfg!(probe_cuda) { "cuda" } else { "cpu" })
        || args.next().is_some()
    {
        return Err("incorrect fresh probe arguments".into());
    }
    let mut model = Recognizer::load_with_gpu(&path, cfg!(probe_cuda))?;
    model.transcribe_segment(&[0; 14400], false)?;
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes).map_err(|_| "stdin")?;
    let mut cursor = bytes.as_slice();
    let mut index = 0usize;
    let mut pairs = 0;
    while !cursor.is_empty() {
        let n = u32::from_le_bytes(cursor[..4].try_into().unwrap()) as usize;
        let pcm: Vec<i16> = cursor[4..4 + n].chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
        cursor = &cursor[4 + n..];
        // Eligibility depends only on the initial VAD burst available at
        // onset. Never infer it from the fixture name, offset or future PCM.
        let mut vad = Vad::default();
        let (origin, preroll) = pcm.chunks_exact(FRAME_SAMPLES).enumerate().find_map(|(i, frame)| {
            if let Some(VadEvent::Start { preroll }) = vad.push(frame) {
                let frames = preroll.len() / FRAME_SAMPLES;
                Some((i + 1 - frames, frames))
            } else {
                None
            }
        }).ok_or("missing VAD start")?;
        let fresh = preroll < 15;
        // Use the original onset probe's shipped deadline verbatim. Reject
        // incomplete clips instead of silently removing them from scoring.
        let (a, b) = first(&pcm)?.ok_or("missing baseline partial")?;
        assert_eq!((a, b), (origin, origin + 30));
        let early_first = fresh && pairs % 2 == 0;
        let mut extra = None;
        if early_first {
            extra = Some(decode(&mut model, &pcm, a, a + 24)?);
        }
        let shipped = decode(&mut model, &pcm, a, b)?;
        if fresh && !early_first {
            extra = Some(decode(&mut model, &pcm, a, a + 24)?);
        }
        if fresh {
            pairs += 1;
        }
        let baseline = standalone(&shipped, 600 + shipped.us / 1000);
        let early = extra.as_ref().map(|look| standalone(look, 480 + look.us / 1000));
        let sequence = extra.as_ref().map(|look| replay(look, &shipped));
        println!("{}", json!({"index":index,"bounds":[a,b],"preroll":preroll,
            "early_first":early_first,"shipped":baseline,"early":early,"sequence":sequence}));
        index += 1;
    }
    Ok(())
}
