//! Real CPU recognition on the repository's 44.1 kHz mono PCM16 fixture.
//! This is an unpaced throughput test. No desktop actions or provider calls.
//! Append 15–45 (seconds) to compare both policies on repeated fixture audio.
use rt_local_asr::{Recognizer, Segment};
use std::time::Instant;

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let path = args.next().ok_or("expected model path")?;
    let wav = std::fs::read(args.next().ok_or("expected ../sample/female.wav")?)
        .map_err(|e| e.to_string())?;
    if wav.len() < 44
        || &wav[8..16] != b"WAVEfmt "
        || wav[20..24] != [1, 0, 1, 0]
        || wav[24..28] != 44100u32.to_le_bytes()
        || wav[34..36] != 16u16.to_le_bytes()
    {
        return Err("expected the 44.1 kHz mono PCM16 fixture".into());
    }
    let data = wav.windows(4).position(|x| x == b"data").ok_or("no data")? + 8;
    let samples = wav.get(data..).ok_or("invalid data")?;
    let start = Instant::now();
    let mut model = Recognizer::load(&path)?;
    println!("model load {} ms", start.elapsed().as_millis());

    // Match the capture worklet's sample-interval integration.
    let mut frames = Vec::new();
    let count = samples.len().div_ceil(1764);
    for n in 0..count {
        let mut frame = [0i16; 480];
        for (i, out) in frame.iter_mut().enumerate() {
            let from = (n * 480 + i) * 147;
            let to = from + 147;
            let mut sum = 0;
            for src in from / 80..to.div_ceil(80) {
                if let Some(pair) = samples.get(src * 2..src * 2 + 2) {
                    let overlap = to.min((src + 1) * 80) - from.max(src * 80);
                    sum += i16::from_le_bytes([pair[0], pair[1]]) as i32 * overlap as i32;
                }
            }
            *out = (sum / 147) as i16;
        }
        frames.push(frame);
    }
    if frames.is_empty() {
        return Err("empty audio fixture".into());
    }
    if let Some(seconds) = args.next() {
        let seconds = seconds
            .parse::<usize>()
            .map_err(|_| "expected duration in seconds")?;
        if !(15..=45).contains(&seconds) {
            return Err("choose 15–45 seconds".into());
        }
        let frames: Vec<_> = frames.iter().copied().cycle().take(seconds * 50).collect();
        // Prime both the model and the resampling kernels before comparison.
        let _ = model.transcribe(frames[..30].as_flattened())?;
        let a = run(&mut model, &frames, true, false)?;
        let b = run(&mut model, &frames, false, false)?;
        println!(
            "same short hypotheses={} same final={} ({} vs {} characters)",
            a.0 == b.0,
            a.1 == b.1,
            a.1.chars().count(),
            b.1.chars().count()
        );
    } else {
        run(&mut model, &frames, false, true)?;
    }
    Ok(())
}

fn run(
    model: &mut Recognizer,
    frames: &[[i16; 480]],
    legacy: bool,
    verbose: bool,
) -> Result<(Vec<String>, String), String> {
    let mut pcm = Vec::new();
    let mut segment = Segment::default();
    let mut timings = Vec::new();
    let mut early = Vec::new();
    let mut last = 0;
    let mut total_us = 0;
    let mut prefix_ms = 0;
    let mut final_us = 0;
    let mut final_text = String::new();
    for (i, frame) in frames.iter().enumerate() {
        let done = i + 1 == frames.len();
        let audio_ms = (i + 1) * 20;
        let now = Instant::now();
        let text = if legacy {
            pcm.extend_from_slice(frame);
            let stride = if audio_ms <= 4000 { 200 } else { 340 };
            if !done && (audio_ms < 600 || audio_ms - last < stride) {
                continue;
            }
            // Previous driver copied cumulative PCM before each partial and
            // moved the full vector only on commit.
            let snapshot = if done {
                std::mem::take(&mut pcm)
            } else {
                pcm.clone()
            };
            model.transcribe_segment(&snapshot, done)?
        } else {
            segment.push(frame)?;
            if !segment.due(done) {
                continue;
            }
            model.decode_segment(&mut segment, done)?
        };
        let elapsed = now.elapsed().as_micros();
        timings.push(elapsed);
        total_us += elapsed;
        prefix_ms += audio_ms;
        last = audio_ms;
        if verbose {
            println!(
                "audio={audio_ms}ms decode={}ms final={done} {text}",
                elapsed / 1000
            );
        }
        if audio_ms <= 6000 {
            early.push(text.clone());
        }
        if done {
            final_us = elapsed;
            final_text = text;
        }
    }
    timings.sort_unstable();
    let mode = if legacy { "full-copy" } else { "incremental" };
    println!("{mode}: {} ms decoding {} ms of audio, including partials; calls={} prefix_ms={} p50={}ms p95={}ms final={}ms",
        total_us/1000,frames.len()*20,timings.len(),prefix_ms,timings[timings.len()/2]/1000,
        timings[(timings.len()*95).div_ceil(100)-1]/1000, final_us/1000);
    if verbose && final_text.is_empty() {
        return Err("model returned an empty final transcript".into());
    }
    Ok((early, final_text))
}
