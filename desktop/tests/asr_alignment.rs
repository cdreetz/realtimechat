// Standalone offline driver appended to a disposable copy of rt-local-asr.
// The build helper includes first() from asr_onsets.rs unchanged.
use rt_engine::{
    vad::{Vad, VadEvent, FRAME_SAMPLES},
    Effect, Engine, Input,
};
use serde_json::json;
use std::{
    borrow::Cow,
    io::{self, Read},
    sync::atomic::{AtomicIsize, Ordering::Relaxed},
    time::Instant,
};

const ARMS: [isize; 9] = [0, -1, 1, -2, 2, -3, 3, -4, 4];
static SHIFT: AtomicIsize = AtomicIsize::new(0);

// Called only at the synchronous Whisper boundary, after all decoder
// parameters (including context size and token budget) have been fixed.
fn aligned(mono: &[f32]) -> Cow<'_, [f32]> {
    assert_eq!(mono.len(), 30 * 320);
    let shift = SHIFT.load(Relaxed);
    let samples = shift.unsigned_abs() * 320;
    if shift <= 0 {
        Cow::Borrowed(&mono[samples..])
    } else {
        let mut padded = vec![0.; samples];
        padded.extend_from_slice(mono);
        Cow::Owned(padded)
    }
}

fn effective(window: &[i16], arm: isize) -> isize {
    if arm >= 0 {
        return arm;
    }
    // Preserve at least 80 ms ahead of the first non-quiet frame, including
    // weak consonants below the gate's speech threshold. Never trim silence
    // without a later onset. Fall back to identity if the full shift is unsafe.
    let first_sound = window
        .chunks_exact(FRAME_SAMPLES)
        .position(|frame| frame.iter().any(|s| s.unsigned_abs() > 48));
    if first_sound.is_some_and(|n| n >= 4 + arm.unsigned_abs()) {
        arm
    } else {
        0
    }
}

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("model")?;
    if args.next().as_deref() != Some(if cfg!(probe_cuda) { "cuda" } else { "cpu" })
        || args.next().is_some()
    {
        return Err("incorrect alignment probe arguments".into());
    }
    let mut model = Recognizer::load_with_gpu(&path, cfg!(probe_cuda))?;
    model.transcribe_segment(&[0; 14400], false)?;
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes).map_err(|_| "stdin")?;
    let mut cursor = bytes.as_slice();
    let mut index = 0usize;
    while !cursor.is_empty() {
        let n = u32::from_le_bytes(cursor[..4].try_into().unwrap()) as usize;
        let pcm: Vec<i16> = cursor[4..4 + n]
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        cursor = &cursor[4 + n..];
        let (a, b) = first(&pcm)?.ok_or("missing first partial")?;
        assert_eq!(b - a, 30);
        let window = &pcm[a * FRAME_SAMPLES..b * FRAME_SAMPLES];
        let mut rows = vec![];
        // Rotate arm order. No arm receives a later sample. Synthetic zeros
        // are strictly prepended, never a wait for additional speech.
        for slot in 0..ARMS.len() {
            let arm = ARMS[(slot + index) % ARMS.len()];
            let mut segment = Segment::default();
            segment.push(window)?;
            let started = Instant::now();
            let actual = effective(window, arm);
            SHIFT.store(actual, Relaxed);
            let text = model.decode_segment(&mut segment, false)?;
            let us = started.elapsed().as_micros() as u64;
            let mut engine = Engine::new(false);
            engine.push(Input::SpeechStart, 0);
            engine.mark_voice();
            let out = engine.push(Input::Transcript { text: text.clone(), is_final: false }, 600);
            let stop = out.iter().any(|e| matches!(e, Effect::Interrupted));
            let executed = out.iter().any(|e| matches!(e, Effect::Execute { .. }));
            let preview: Vec<_> = out.iter().filter_map(|e| match e {
                Effect::Preview { actions } => Some(actions),
                _ => None,
            }).flatten().collect();
            rows.push(json!({"shift": arm, "actual": actual, "us": us, "text": text,
                             "stop": stop, "executed": executed, "preview": preview}));
        }
        println!("{}", json!({"index": index, "bounds": [a,b], "rows": rows}));
        index += 1;
    }
    Ok(())
}
