//! Real CPU recognition on the repository's 44.1 kHz mono PCM16 fixture.
//! This is an unpaced throughput test. No desktop actions or provider calls.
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
    let mut segment = Segment::default();
    let mut wall = std::time::Duration::ZERO;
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
        segment.push(&frame)?;
        let done = n + 1 == count;
        if let Some(pcm) = segment.snapshot(done) {
            let now = Instant::now();
            let text = model.transcribe_segment(&pcm, done)?;
            let elapsed = now.elapsed();
            wall += elapsed;
            println!(
                "audio={}ms decode={}ms final={done} {text}",
                pcm.len() / 24,
                elapsed.as_millis()
            );
            if done && text.is_empty() {
                return Err("model returned an empty final transcript".into());
            }
        }
    }
    println!(
        "{} ms decoding {} ms of audio, including partials",
        wall.as_millis(),
        count * 20
    );
    Ok(())
}
