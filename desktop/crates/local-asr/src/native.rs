use super::{resample, MAX_SAMPLES};
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

/// Load once on a blocking worker. The context, decode state and resampling
/// scratch space are reused across utterances.
pub struct Recognizer {
    state: WhisperState,
    mono: Vec<f32>,
    threads: i32,
}

impl Recognizer {
    pub fn load(path: &str) -> Result<Self, String> {
        if path.contains('\0') || !std::path::Path::new(path).is_file() {
            return Err("Expected a local whisper.cpp model file".into());
        }
        let context = WhisperContext::new_with_params(path, WhisperContextParameters::default())
            .map_err(|e| format!("Loading speech model failed: {e}"))?;
        let state = context
            .create_state()
            .map_err(|e| format!("Creating speech decoder failed: {e}"))?;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4)) as i32;
        Ok(Self {
            state,
            mono: Vec::new(),
            threads,
        })
    }

    /// Decode a complete 24 kHz mono hypothesis. The caller replaces the
    /// previous transcript with the result, never appends two hypotheses.
    pub fn transcribe(&mut self, pcm24: &[i16]) -> Result<String, String> {
        if pcm24.len() > MAX_SAMPLES {
            return Err("Local speech segment exceeds 45 seconds".into());
        }
        if pcm24.is_empty() {
            return Ok(String::new());
        }
        resample(pcm24, &mut self.mono);
        let text = self.decode(64)?;
        if !super::repeated_tail(&text) {
            return Ok(text);
        }
        // One wider pass, only on suspicious output. Never turn a loop into
        // a command by cutting off its repeated tail.
        if self.mono.len() < 28 * 16_000 {
            let retry = self.decode(200)?;
            if !super::repeated_tail(&retry) {
                return Ok(retry);
            }
        }
        Ok(String::new())
    }

    fn decode(&mut self, padding: usize) -> Result<String, String> {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        params.set_language(Some("en"));
        params.set_n_threads(self.threads);
        params.set_no_context(true);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_temperature(0.);
        params.set_temperature_inc(0.);
        // Whisper encodes 50 frames per second. Avoid paying 30 seconds of
        // encoder attention for each subsecond update. Keep right-side padding
        // and let longer utterances use ordinary multi-window decoding.
        if self.mono.len() < 28 * 16_000 {
            let frames = self.mono.len().div_ceil(320) + padding;
            params.set_audio_ctx(frames.clamp(160, 1500) as i32);
            params.set_single_segment(true);
            // Timestamp tokens give Whisper a stopping cue on short partials.
            // Without a budget, a repeating hypothesis can stall later input.
            params.set_max_tokens((self.mono.len() / 1600 + 10) as i32);
        }
        self.state
            .full(params, &self.mono)
            .map_err(|e| format!("Speech inference failed: {e}"))?;
        let mut text = String::new();
        for segment in self.state.as_iter() {
            let part = segment
                .to_str_lossy()
                .map_err(|e| format!("Speech output failed: {e}"))?;
            text.push_str(&part);
        }
        Ok(text.trim().to_owned())
    }
}
