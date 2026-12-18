use super::{resample, Segment, MAX_SAMPLES};
use std::sync::atomic::{AtomicBool, Ordering};
use whisper_rs::{
    FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperState,
};

/// Load once on a blocking worker. Reuse the model and decode state
/// without storing a microphone segment in the shared decoder.
pub struct Recognizer {
    state: WhisperState,
    threads: i32,
    cuda: bool,
    partial_context: PartialContext,
    long_final: LongFinal,
}

/// Token policy for the initial pass of a long, single-window CUDA final.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LongFinal {
    #[default]
    Standard,
    NoTimestamps,
}

impl LongFinal {
    // Consume a per-snapshot copy so every fallback uses standard decoding.
    fn take_no_timestamps(&mut self, samples: usize, done: bool, cuda: bool) -> bool {
        std::mem::take(self) == Self::NoTimestamps
            && cuda
            && done
            && samples > 6 * 16_000
            && samples < 28 * 16_000
    }
}

/// Right context for interim recognition. The standard path applies to
/// every CPU decode and to every final, regardless of this setting.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PartialContext {
    #[default]
    Standard,
    Wide,
}

impl PartialContext {
    fn adjust(self, baseline: usize, samples: usize, done: bool, cuda: bool) -> usize {
        // Count the actual 16 kHz snapshot after resampling, including
        // buffered preroll. Wall time and the number of updates can vary.
        if self == Self::Wide && cuda && !done && (24_000..=38_400).contains(&samples) {
            384
        } else {
            baseline
        }
    }
}

// Keep the low-latency partial path independent of the final pass. Full
// context improved short follow-ups on small.en on H200. CPU hosts retain
// their lower-cost short window. decode() caps the sum at 1500 frames.
fn margin(samples: usize, done: bool, cuda: bool) -> usize {
    match (samples <= 6 * 16_000, done && cuda) {
        (true, true) => 1500,
        (true, false) => 136,
        (false, _) => 64,
    }
}

fn context_parameters(cuda: bool) -> WhisperContextParameters<'static> {
    // Flash attention is a context option. Keep a single warm model for
    // every pass, including retries. We don't use DTW token alignment.
    let mut params = WhisperContextParameters::default();
    params.use_gpu(cuda).gpu_device(0);
    if cuda && cfg!(feature = "cuda-flash") {
        params.flash_attn(true);
    }
    params
}

#[test]
fn fused_attention_requires_both_cuda_and_the_opt_in_build() {
    // Check the actual binding defaults as well as our override. A future
    // library default change would invalidate the comparison.
    assert!(!WhisperContextParameters::default().flash_attn);
    let cpu = context_parameters(false);
    assert!(!cpu.use_gpu && !cpu.flash_attn);
    let gpu = context_parameters(true);
    assert!(gpu.use_gpu);
    assert_eq!(gpu.gpu_device, 0);
    assert_eq!(gpu.flash_attn, cfg!(feature = "cuda-flash"));
}

#[test]
fn only_short_cuda_finals_take_the_full_window() {
    for cuda in [false, true] {
        assert_eq!(margin(24_000, false, cuda), 136);
        assert_eq!(margin(6 * 16_000 + 1, true, cuda), 64);
    }
    assert_eq!(margin(6 * 16_000, true, false), 136);
    assert_eq!(margin(6 * 16_000, true, true), 1500);
}

#[test]
fn long_final_only_changes_the_first_single_window_cuda_pass() {
    let configured = LongFinal::NoTimestamps;
    for samples in [
        95_999, 96_000, 96_001, 144_000, 400_000, 447_999, 448_000, 720_000,
    ] {
        for cuda in [false, true] {
            for done in [false, true] {
                let mut standard = LongFinal::default();
                assert!(!standard.take_no_timestamps(samples, done, cuda));
                let mut pass = configured;
                let eligible = matches!(samples, 96_001 | 144_000 | 400_000 | 447_999);
                assert_eq!(
                    pass.take_no_timestamps(samples, done, cuda),
                    cuda && done && eligible
                );
                assert!(!pass.take_no_timestamps(samples, done, cuda));
            }
        }
    }
}

#[test]
fn wide_context_is_bounded_to_interim_cuda_snapshots() {
    for samples in [
        9_600, 23_999, 24_000, 30_000, 38_400, 38_401, 96_000, 96_001,
    ] {
        for done in [false, true] {
            for cuda in [false, true] {
                let base = margin(samples, done, cuda);
                let standard = PartialContext::default().adjust(base, samples, done, cuda);
                assert_eq!(standard, base);
                let wide = PartialContext::Wide.adjust(base, samples, done, cuda);
                match (cuda, done, samples) {
                    (true, false, 24_000 | 30_000 | 38_400) => assert_eq!(wide, 384),
                    _ => assert_eq!(wide, base),
                }
            }
        }
    }
}

impl Recognizer {
    pub fn load(path: &str) -> Result<Self, String> {
        Self::load_with_gpu(path, false)
    }

    /// Require Whisper's first visible GPU to be an initializable CUDA device.
    /// A CPU-only build cannot silently satisfy a CUDA deployment.
    pub fn load_with_gpu(path: &str, cuda: bool) -> Result<Self, String> {
        if path.contains('\0') || !std::path::Path::new(path).is_file() {
            return Err("Expected a local whisper.cpp model file".into());
        }
        // whisper.cpp emits token-level debug traces independently of the
        // per-decode print_* flags. Route both native loggers to whisper-rs
        // before creating any model. Neither logging backend is enabled.
        static SILENCE: std::sync::Once = std::sync::Once::new();
        SILENCE.call_once(whisper_rs::install_logging_hooks);
        if cuda {
            check_cuda()?;
        }
        let context = WhisperContext::new_with_params(path, context_parameters(cuda))
            .map_err(|e| format!("Loading speech model failed: {e}"))?;
        let state = context
            .create_state()
            .map_err(|e| format!("Creating speech decoder failed: {e}"))?;
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(4)) as i32;
        Ok(Self {
            state,
            threads,
            cuda,
            partial_context: PartialContext::default(),
            long_final: LongFinal::default(),
        })
    }

    /// Select the partial policy once when constructing a worker.
    #[must_use]
    pub fn with_partial_context(mut self, context: PartialContext) -> Self {
        self.partial_context = context;
        self
    }

    /// Leave timing tokens enabled on partials, short finals and retries.
    #[must_use]
    pub fn with_long_final(mut self, policy: LongFinal) -> Self {
        self.long_final = policy;
        self
    }

    /// Decode a complete 24 kHz mono hypothesis. The caller replaces the
    /// previous transcript with the result, never appends two hypotheses.
    pub fn transcribe(&mut self, pcm24: &[i16]) -> Result<String, String> {
        self.transcribe_segment(pcm24, true)
    }

    /// A partial prioritizes bounded decode time. A short final with an
    /// incomplete ending can afford one wider-context correction.
    pub fn transcribe_segment(&mut self, pcm24: &[i16], done: bool) -> Result<String, String> {
        if pcm24.len() > MAX_SAMPLES {
            return Err("Local speech segment exceeds 45 seconds".into());
        }
        if pcm24.is_empty() {
            return Ok(String::new());
        }
        let mut mono = Vec::new();
        resample(pcm24, &mut mono);
        self.recognize(&mono, done, None)
    }

    /// Process a cumulative segment without copying its PCM or repeating
    /// stable FIR work. A final drops all per-turn buffers even on error.
    pub fn decode_segment(&mut self, segment: &mut Segment, done: bool) -> Result<String, String> {
        self.decode_with_cancel(segment, done, None)
    }

    /// A disconnect or deadline can abandon a running encoder or decoder.
    /// The callback is synchronous and polled at Whisper's graph boundaries.
    pub fn decode_with_cancel(
        &mut self,
        segment: &mut Segment,
        done: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<String, String> {
        #[cfg(feature = "onset-cadence")]
        segment.align_onset(self.cuda, done);
        let result = self.recognize(segment.prepare(), done, cancel);
        if done {
            *segment = Segment::default();
        }
        result
    }

    fn recognize(
        &mut self,
        mono: &[f32],
        done: bool,
        cancel: Option<&AtomicBool>,
    ) -> Result<String, String> {
        if mono.is_empty() {
            return Ok(String::new());
        }
        // Short segments need enough silence on the right for the model to
        // stop. A 64-frame margin often generated a loop or dropped the last
        // noun. A revised final still has to pass the normal commitment rules.
        let initial = margin(mono.len(), done, self.cuda);
        let initial = self
            .partial_context
            .adjust(initial, mono.len(), done, self.cuda);
        let mut policy = self.long_final;
        let mut decode = |padding| {
            let no_timestamps = policy.take_no_timestamps(mono.len(), done, self.cuda);
            self.decode(mono, padding, cancel, no_timestamps)
        };
        let text = decode(initial)?;
        if mono.len() <= 6 * 16_000 {
            if let Some(stop) = super::repeated_stop(&text) {
                return Ok(stop.to_owned());
            }
            if let Some(words) = super::repeated_phrase(&text) {
                if done {
                    let retry = decode(384)?;
                    if super::confirms_phrase(&words, &retry) {
                        return Ok(retry);
                    }
                }
                return Ok(String::new());
            }
        }
        if !super::repeated_tail(&text) {
            // A reduced acoustic window sometimes truncates the final noun.
            // Retry only on evidence of a cut-off, and never promote a
            // substantially different hypothesis into a command.
            if done && mono.len() <= 6 * 16_000 && super::dangling(&text) {
                let retry = decode(384)?;
                if super::extends_fragment(&text, &retry) {
                    return Ok(retry);
                }
            }
            return Ok(text);
        }
        // One wider pass, only on suspicious output. Never turn a loop into
        // a command by cutting off its repeated tail.
        if mono.len() < 28 * 16_000 {
            let retry = decode(384)?;
            if !super::repeated_tail(&retry) && super::repeated_phrase(&retry).is_none() {
                return Ok(retry);
            }
        }
        Ok(String::new())
    }

    fn decode(
        &mut self,
        mono: &[f32],
        padding: usize,
        cancel: Option<&AtomicBool>,
        no_timestamps: bool,
    ) -> Result<String, String> {
        let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
        if no_timestamps {
            params.set_no_timestamps(true);
        }
        if let Some(flag) = cancel {
            if flag.load(Ordering::Relaxed) {
                return Err("Speech inference cancelled".into());
            }
            // SAFETY: whisper_full_with_state polls the callback synchronously.
            // The flag outlives full(), is read atomically and is never mutated
            // via this raw pointer. Avoid allocating a boxed closure per pass.
            unsafe {
                params.set_abort_callback(Some(aborted));
                params.set_abort_callback_user_data(std::ptr::from_ref(flag).cast_mut().cast());
            }
        }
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
        if mono.len() < 28 * 16_000 {
            let frames = mono.len().div_ceil(320) + padding;
            params.set_audio_ctx(frames.clamp(160, 1500) as i32);
            params.set_single_segment(true);
            // Timestamp tokens give Whisper a stopping cue on short partials.
            // Without a budget, a repeating hypothesis can stall later input.
            params.set_max_tokens((mono.len() / 1600 + 10) as i32);
        }
        self.state
            .full(params, mono)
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

unsafe extern "C" fn aborted(data: *mut std::ffi::c_void) -> bool {
    // SAFETY: the only caller is the synchronous callback set in decode().
    unsafe { (*data.cast::<AtomicBool>()).load(Ordering::Relaxed) }
}

fn check_cuda() -> Result<(), String> {
    use whisper_rs::whisper_rs_sys as sys;
    // SAFETY: GGML owns its static device registry and C strings. Probe the
    // same first GPU Whisper selects, free only our temporary backend handle.
    unsafe {
        let gpu =
            sys::ggml_backend_dev_by_type(sys::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU);
        if gpu.is_null() {
            return Err("CUDA speech requires a visible NVIDIA GPU".into());
        }
        let name = sys::ggml_backend_dev_name(gpu);
        if name.is_null()
            || !std::ffi::CStr::from_ptr(name)
                .to_bytes()
                .starts_with(b"CUDA")
        {
            return Err("First visible speech device is not CUDA".into());
        }
        let probe = sys::ggml_backend_dev_init(gpu, std::ptr::null());
        if probe.is_null() {
            return Err("Could not initialize the CUDA speech device".into());
        }
        sys::ggml_backend_free(probe);
    }
    Ok(())
}
