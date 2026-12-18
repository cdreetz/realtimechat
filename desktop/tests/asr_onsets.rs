// Test-only entry point appended to a disposable copy of rt-local-asr.
use rt_engine::{
    vad::{Vad, VadEvent, FRAME_SAMPLES},
    Effect, Engine, Input,
};
use serde_json::json;
use std::{
    io::{self, Read},
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
    time::Instant,
};

static PAD: AtomicUsize = AtomicUsize::new(136);

// Preroll is part of the 600 ms input budget. Capture the first *eligible*
// snapshot before any model work. Never label an endpoint as an interim.
fn first(pcm: &[i16]) -> Result<Option<(usize, usize)>, String> {
    let mut vad = Vad::default();
    let mut segment = Segment::default();
    let mut start = None;
    for (i, frame) in pcm.chunks_exact(FRAME_SAMPLES).enumerate() {
        match vad.push(frame) {
            Some(VadEvent::Start { preroll }) => {
                let offset = i + 1 - preroll.len() / FRAME_SAMPLES;
                assert_eq!(preroll, &pcm[offset * FRAME_SAMPLES..(i + 1) * FRAME_SAMPLES]);
                segment.push(&preroll)?;
                start = Some(offset);
            }
            Some(VadEvent::End) => return Ok(None),
            Some(VadEvent::Continue) => return Err("unexpected chunk boundary".into()),
            None if vad.speaking() => segment.push(frame)?,
            None => (),
        }
        if segment.due(false) {
            return Ok(Some((start.unwrap(), i + 1)));
        }
    }
    Err("missing speech onset".into())
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("model")?;
    if args.next().as_deref() != Some(if cfg!(probe_cuda) { "cuda" } else { "cpu" }) {
        return Err("wrong hardware build".into());
    }
    let pads: Vec<usize> = args.map(|s| s.parse().unwrap()).collect();
    let mut model = Recognizer::load_with_gpu(&path, cfg!(probe_cuda))?;
    model.transcribe_segment(&[0; 14400], false)?;
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes).map_err(|_| "stdin")?;
    let mut cursor = bytes.as_slice();
    let mut index = 0;
    while !cursor.is_empty() {
        let n = u32::from_le_bytes(cursor[..4].try_into().unwrap()) as usize;
        let pcm: Vec<i16> = cursor[4..4 + n].chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]])).collect();
        cursor = &cursor[4 + n..];
        let bounds = first(&pcm)?;
        let mut rows = vec![];
        if let Some((a, b)) = bounds {
            for slot in 0..pads.len() {
                let pad = pads[(slot + index) % pads.len()];
                PAD.store(pad, Relaxed);
                let mut segment = Segment::default();
                segment.push(&pcm[a * FRAME_SAMPLES..b * FRAME_SAMPLES])?;
                let start = Instant::now();
                let text = model.decode_segment(&mut segment, false)?;
                let us = start.elapsed().as_micros() as u64;
                let mut engine = Engine::new(false);
                engine.push(Input::SpeechStart, 0);
                engine.mark_voice();
                let effects = engine.push(Input::Transcript {
                    text: text.clone(), is_final: false,
                }, ((b - a) * 20) as u64);
                let stop = effects.iter().any(|e| matches!(e, Effect::Interrupted));
                let executed = effects.iter().any(|e| matches!(e, Effect::Execute { .. }));
                let preview: Vec<_> = effects.iter().filter_map(|e| match e {
                    Effect::Preview { actions } => Some(actions),
                    _ => None,
                }).flatten().collect();
                rows.push(json!({"pad":pad,"us":us,"text":text,"stop":stop,
                                 "preview":preview,"executed":executed}));
            }
        }
        println!("{}", json!({"index":index,"bounds":bounds,"rows":rows}));
        index += 1;
    }
    Ok(())
}
