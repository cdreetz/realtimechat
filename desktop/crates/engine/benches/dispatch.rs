//! Measure in-process scheduling overhead separately from model and host latency.
use rt_engine::{
    vad::{Vad, FRAME_SAMPLES},
    Effect, Engine, Input,
};
use std::{hint::black_box, time::Instant};

fn measure(label: &str, mut run: impl FnMut()) {
    for _ in 0..1_000 {
        run();
    }
    let mut ns = Vec::with_capacity(25_000);
    for _ in 0..25_000 {
        let start = Instant::now();
        run();
        ns.push(start.elapsed().as_nanos());
    }
    ns.sort_unstable();
    println!(
        "{label}: n={}  p50={} ns  p95={} ns  p99={} ns",
        ns.len(),
        ns[ns.len() / 2],
        ns[ns.len() * 95 / 100],
        ns[ns.len() * 99 / 100]
    );
}

fn transcript(text: &str, is_final: bool) -> Input {
    Input::Transcript {
        text: text.into(),
        is_final,
    }
}

fn main() {
    let mut e = Engine::new(true);
    measure("speech onset + 2 partials → first dispatch", || {
        black_box(e.push(Input::SpeechStart, 0));
        black_box(e.push(transcript("open an editor on the left", false), 650));
        let effects = black_box(e.push(transcript("open an editor on the left and", false), 820));
        assert!(matches!(
            effects.last(),
            Some(Effect::Execute { early: true, .. })
        ));
    });

    measure(
        "held inference + final → tool dispatch and speech",
        || {
            black_box(e.push(Input::SpeechStart, 0));
            let text = "Give me a place to take notes";
            black_box(e.push(transcript(text, false), 900));
            let effects = black_box(e.push(Input::Tick, 1020));
            let Effect::Plan { id, .. } = effects[0] else {
                panic!("no plan")
            };
            black_box(e.push(
                Input::ModelText {
                    id,
                    text: "Opening notes. ".into(),
                },
                1100,
            ));
            let calls = vec![rt_protocol::Action::OpenApp {
                app: rt_protocol::App::Notes,
            }];
            black_box(e.push(Input::ModelDone { id, calls }, 1150));
            let effects = black_box(e.push(transcript(text, true), 1250));
            assert!(matches!(
                effects.last(),
                Some(Effect::Execute { early: false, .. })
            ));
        },
    );

    let tone: [i16; FRAME_SAMPLES] =
        std::array::from_fn(|i| ((std::f32::consts::TAU * i as f32 / 96.).sin() * 2500.) as i16);
    let mut vad = Vad::default();
    measure("24 kHz detector, one 20 ms frame", || {
        black_box(vad.push(black_box(&tone)));
    });
}
