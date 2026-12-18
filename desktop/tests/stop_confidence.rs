// Appended to the original offline onset driver. Only one decoder runs on
// this thread. Keep first-pass diagnostics separate from any native retry.
static EOT: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

#[derive(Default)]
struct Observation {
    calls: usize,
    raw: String,
    probabilities: Vec<f32>,
}

thread_local! {
    static OBSERVATION: std::cell::RefCell<Observation> = Default::default();
}

fn capture(state: &whisper_rs::WhisperState, raw: &str, padding: usize) -> Result<(), String> {
    OBSERVATION.with_borrow_mut(|obs| {
        obs.calls += 1;
        if obs.calls > 1 {
            return Ok(());
        }
        let eot = EOT.load(Relaxed);
        if padding != 136 || eot <= 0 {
            return Err("unrecognized first pass".into());
        }
        obs.raw = raw.to_owned();
        for segment in state.as_iter() {
            for index in 0..segment.n_tokens() {
                let token = segment.get_token(index).ok_or("missing token")?;
                if !(0..eot).contains(&token.token_id()) {
                    continue;
                }
                let text = token.to_str_lossy().map_err(|_| "token string unavailable")?;
                // English synthetic fixtures. Exclude punctuation and spaces.
                if text.bytes().any(|b| b.is_ascii_alphanumeric()) {
                    let p = token.token_probability();
                    if !(0.0..=1.0).contains(&p) {
                        return Err("invalid token probability".into());
                    }
                    obs.probabilities.push(p);
                }
            }
        }
        Ok(())
    })
}

fn take_confidence(text: &str) -> serde_json::Value {
    let obs = OBSERVATION.take();
    let values = obs.probabilities;
    json!({
        "passes": obs.calls,
        "first_equals_output": obs.raw == text,
        "repeated_stop": repeated_stop(&obs.raw).is_some(),
        "lexical_tokens": values.len(),
        "min_p": values.iter().copied().reduce(f32::min),
        "last_p": values.last(),
    })
}
