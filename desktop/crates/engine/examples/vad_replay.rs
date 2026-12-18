//! Replay the repository's sample/female.wav (44.1 kHz mono PCM16) without
//! opening a microphone, contacting an API or permitting desktop actions.

use rt_engine::vad::{Vad, VadEvent, FRAME_MS, FRAME_SAMPLES};

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: vad_replay ../sample/female.wav");
    let wav = std::fs::read(path).expect("read audio fixture");
    assert_eq!(&wav[8..16], b"WAVEfmt ");
    assert_eq!(&wav[20..24], &[1, 0, 1, 0], "expected mono PCM");
    assert_eq!(&wav[24..28], &44100u32.to_le_bytes());
    assert_eq!(&wav[34..36], &16u16.to_le_bytes());
    let data = wav.windows(4).position(|x| x == b"data").unwrap() + 8;
    let mut vad = Vad::default();
    let mut voiced_ms = 0;
    let mut segments = 0;
    let mut start = 0;
    // One 20 ms window at a time. Integrate each output interval, the same
    // approach as the client worklet. Include one second of trailing silence.
    let samples = &wav[data..];
    for n in 0..samples.len().div_ceil(1764) + 50 {
        let mut frame = [0i16; FRAME_SAMPLES];
        for (i, out) in frame.iter_mut().enumerate() {
            let from = (n * FRAME_SAMPLES + i) * 147;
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
        let now = (n + 1) * FRAME_MS;
        match vad.push(&frame) {
            Some(VadEvent::Start { preroll }) => {
                start = now - preroll.len() / 24;
                println!("speech at {now} ms, audio from {start} ms");
            }
            Some(VadEvent::Continue) => {
                println!("continue same turn at {} ms", now - FRAME_MS);
            }
            Some(VadEvent::End) => {
                println!("end at {now} ms");
                segments += 1;
                voiced_ms += now - start;
            }
            None => {}
        }
    }
    println!("{segments} segments, {voiced_ms} ms forwarded including pre-roll and end padding");
    assert!(segments > 0 && !vad.speaking(), "expected complete speech");
}
