//! One bounded queue and one isolated speech process. Only the supervisor
//! touches the pipes. Barge-in drops the turn's private PCM receiver, so
//! draining a partially read response never delivers it to the next turn.
use std::{
    env,
    path::PathBuf,
    process::Stdio,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, Command},
    sync::{mpsc, oneshot},
    task::JoinHandle,
    time::timeout,
};

const FAILURE: &str =
    "Local speech worker failed. Check the Piper model, Python and installed packages.";
const DEADLINE: Duration = Duration::from_secs(20);
pub const MAX_PHRASE: usize = 16_384;
pub const KOKORO_VOICES: [&str; 6] = [
    "af_heart",
    "af_bella",
    "af_sarah",
    "af_sky",
    "am_michael",
    "am_adam",
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Provider {
    Piper,
    Kokoro,
}

impl Provider {
    fn frame(self, text: String, voice: Option<&str>, speed: f64) -> Result<String, String> {
        if text.is_empty() || text.len() > MAX_PHRASE {
            return Err("Invalid local speech phrase length.".into());
        }
        match self {
            Self::Piper if voice.is_none() && speed == 1.0 => Ok(text),
            Self::Piper => Err("Piper does not accept voice or speed selection.".into()),
            Self::Kokoro => {
                let name = voice.unwrap_or(KOKORO_VOICES[0]);
                if !(0.65..=1.5).contains(&speed)
                    || !KOKORO_VOICES.contains(&name)
                    || text.contains('\0')
                {
                    return Err("Invalid Kokoro voice request.".into());
                }
                Ok(format!("{name}\0{speed}\0{text}"))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Device {
    Cpu,
    Cuda,
}

pub struct Piper {
    provider: Provider,
    requests: mpsc::Sender<Request>,
    supervisor: JoinHandle<()>,
}

impl Drop for Piper {
    fn drop(&mut self) {
        self.supervisor.abort();
    }
}

struct Request {
    text: String,
    queued: Instant,
    output: mpsc::Sender<Response>,
}

/// Signed 16-bit little-endian mono samples at 24 kHz and one terminal
/// status per phrase. Dropping the receiver cancels that phrase.
pub enum Response {
    Pcm(Vec<u8>),
    End(Result<(), String>),
}

impl Piper {
    /// The optional standalone client overlaps CPU startup with opening the UI.
    pub fn configured() -> Result<Option<Self>, String> {
        let Some((command, timings)) = Self::command(Device::Cpu)? else {
            return Ok(None);
        };
        Self::start(command, timings).map(Some)
    }

    /// A gateway must not advertise a voice until its worker is ready.
    pub async fn load(device: Device) -> Result<Self, String> {
        if let Some(python) = env::var_os("RT_KOKORO_PYTHON") {
            let command = kokoro_command(device, python.into())?;
            let (tx, rx) = oneshot::channel();
            let worker = Self::launch_provider(command, false, device, Some(tx), Provider::Kokoro)?;
            let error = "Kokoro CUDA startup failed. Check the offline model, voice, English language data and PyTorch CUDA installation.";
            rx.await.map_err(|_| error)?.map_err(|_| error)?;
            return Ok(worker);
        }
        let (command, timings) = Self::command(device)?
            .ok_or("Set RT_PIPER_PYTHON and RT_PIPER_MODEL for gateway speech.")?;
        let (tx, rx) = oneshot::channel();
        let piper = Self::launch(command, timings, device, Some(tx))?;
        let startup = rx.await.map_err(|_| FAILURE)?;
        if startup.is_err() && device == Device::Cuda {
            return Err(
                "Piper CUDA startup failed. Check the model, onnxruntime-gpu, CUDA and cuDNN."
                    .into(),
            );
        }
        startup?;
        Ok(piper)
    }

    fn command(device: Device) -> Result<Option<(Command, bool)>, String> {
        if env::var_os("RT_KOKORO_PYTHON").is_some() {
            return Err("RT_KOKORO_PYTHON is only supported by the CUDA gateway.".into());
        }
        let Some(model) = env::var_os("RT_PIPER_MODEL").map(PathBuf::from) else {
            return Ok(None);
        };
        let python = env::var_os("RT_PIPER_PYTHON")
            .map(PathBuf::from)
            .ok_or("Specify RT_PIPER_PYTHON for the local voice.")?;
        if !python.is_absolute()
            || !python.is_file()
            || !model.is_absolute()
            || !model.is_file()
            || !model.with_added_extension("json").is_file()
        {
            return Err("Expected absolute paths to the Piper Python executable and model with adjacent .json config.".into());
        }
        let threads = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(2)
            .min(4);
        let mut command = Command::new(python);
        command
            .env_clear()
            .env("OPENBLAS_NUM_THREADS", "1")
            .env("OMP_NUM_THREADS", "1")
            .args(["-I", "-u", "-c", include_str!("piper.py")])
            .arg(model)
            .arg(threads.to_string());
        if device == Device::Cuda {
            // Preserve device isolation and container-mounted driver paths
            // without passing gateway credentials to the model process.
            for key in ["CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"] {
                if let Some(value) = env::var_os(key) {
                    command.env(key, value);
                }
            }
            command.args(["--cuda", "--frame-ack"]);
        }
        let timings = env::var("RT_PIPER_TIMINGS").as_deref() == Ok("1");
        Ok(Some((command, timings)))
    }

    fn start(command: Command, timings: bool) -> Result<Self, String> {
        Self::launch(command, timings, Device::Cpu, None)
    }

    fn launch(
        command: Command,
        timings: bool,
        device: Device,
        startup: Option<oneshot::Sender<Result<(), String>>>,
    ) -> Result<Self, String> {
        Self::launch_provider(command, timings, device, startup, Provider::Piper)
    }

    fn launch_provider(
        mut command: Command,
        timings: bool,
        device: Device,
        startup: Option<oneshot::Sender<Result<(), String>>>,
        provider: Provider,
    ) -> Result<Self, String> {
        let child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .map_err(|_| "Cannot launch local speech worker.")?;
        let (requests, jobs) = mpsc::channel(1);
        let supervisor = tokio::spawn(serve(
            command, child, jobs, timings, device, startup, provider,
        ));
        Ok(Self {
            provider,
            requests,
            supervisor,
        })
    }

    pub async fn request(&self, text: String) -> Result<mpsc::Receiver<Response>, String> {
        self.request_voice(text, None, 1.0).await
    }

    pub async fn request_voice(
        &self,
        text: String,
        voice: Option<&str>,
        speed: f64,
    ) -> Result<mpsc::Receiver<Response>, String> {
        let text = self.provider.frame(text, voice, speed)?;
        let (output, rx) = mpsc::channel(4);
        self.requests
            .send(Request {
                text,
                queued: Instant::now(),
                output,
            })
            .await
            .map_err(|_| FAILURE)?;
        Ok(rx)
    }
}

fn kokoro_command(device: Device, python: PathBuf) -> Result<Command, String> {
    if device != Device::Cuda {
        return Err("Kokoro requires a CUDA gateway build.".into());
    }
    if ["RT_PIPER_PYTHON", "RT_PIPER_MODEL", "RT_PIPER_TIMINGS"]
        .iter()
        .any(|key| env::var_os(key).is_some())
    {
        return Err("Unset Piper settings before using RT_KOKORO_PYTHON.".into());
    }
    let home = env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/root"));
    if !python.is_absolute() || !python.is_file() || !home.is_absolute() || !home.is_dir() {
        return Err("Expected absolute Kokoro Python and home paths.".into());
    }
    let mut command = Command::new(python);
    command
        .env_clear()
        .env("HOME", home)
        .env("PATH", "/usr/bin:/bin")
        .env("HF_HUB_OFFLINE", "1")
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("OMP_NUM_THREADS", "1")
        .env("OPENBLAS_NUM_THREADS", "1")
        .args(["-I", "-u", "-c", include_str!("kokoro.py")]);
    for key in ["CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"] {
        if let Some(value) = env::var_os(key) {
            command.env(key, value);
        }
    }
    Ok(command)
}

async fn ready(
    mut child: Child,
    timings: bool,
    device: Device,
    provider: Provider,
) -> Result<Child, String> {
    let start = Instant::now();
    let expected: &[u8] = match (device, provider) {
        (Device::Cpu, Provider::Piper) => b"RTPIPER1",
        (Device::Cuda, Provider::Piper) => b"RTPIPER1RTCUDAV1",
        (Device::Cuda, Provider::Kokoro) => b"RTKOKOV1RTCUDAV1",
        _ => return Err(FAILURE.into()),
    };
    let mut marker = [0; 16];
    let marker = &mut marker[..expected.len()];
    let output = child.stdout.as_mut().ok_or(FAILURE)?;
    timeout(DEADLINE, output.read_exact(marker))
        .await
        .map_err(|_| "Local voice startup timed out.")?
        .map_err(|_| FAILURE)?;
    if marker != expected {
        return Err(FAILURE.into());
    }
    if timings {
        eprintln!("piper ready_ms={}", start.elapsed().as_millis());
    }
    Ok(child)
}

async fn serve(
    mut command: Command,
    child: Child,
    mut jobs: mpsc::Receiver<Request>,
    timings: bool,
    device: Device,
    startup: Option<oneshot::Sender<Result<(), String>>>,
    provider: Provider,
) {
    // Start loading before any request. A missing dependency cannot spin in
    // a restart loop. A failed launch consumes at most one retry per request.
    let mut worker = ready(child, timings, device, provider).await;
    if let Some(tx) = startup {
        let _ = tx.send(worker.as_ref().map(|_| ()).map_err(Clone::clone));
    }
    // On H200 a short interrupted CUDA phrase takes ~260 ms, whereas
    // reloading the model takes over two seconds. Delivery stops immediately.
    let drain = match device {
        Device::Cpu => Duration::from_millis(120),
        Device::Cuda if provider == Provider::Kokoro => Duration::from_secs(2),
        Device::Cuda => Duration::from_millis(400),
    };
    while let Some(job) = jobs.recv().await {
        // Reserve the final status before sending PCM. Even with a stalled
        // listener, a timeout or malformed frame can never block recovery.
        let Ok(end) = job.output.try_reserve() else {
            continue;
        };
        let result = match &mut worker {
            Ok(child) => synthesize(child, &job, timings, drain, device).await,
            Err(error) => Err(error.clone()),
        };
        let reset = result.is_err();
        end.send(Response::End(result));
        if reset {
            // Drop (kill) the broken stream before replacing it. Never retry
            // a phrase that might already have produced audible output.
            drop(worker);
            worker = match command.spawn() {
                Ok(child) => ready(child, timings, device, provider).await,
                Err(_) => Err(FAILURE.into()),
            };
        }
    }
}

async fn synthesize(
    child: &mut Child,
    job: &Request,
    timings: bool,
    drain: Duration,
    device: Device,
) -> Result<(), String> {
    let start = Instant::now();
    let request = timeout(DEADLINE, send_phrase(child, job, timings, start, device));
    tokio::pin!(request);
    // Keep polling the SAME read_exact across cancellation. Restarting it on
    // a partially consumed frame would desynchronize every subsequent turn.
    let result = tokio::select! {
        biased;
        _ = job.output.closed() => {
            let drained = timeout(drain, &mut request).await;
            if timings {
                eprintln!("piper cancelled=true drained={}", matches!(drained, Ok(Ok(Ok(())))));
            }
            drained.map_err(|_| "Interrupted local voice did not drain.")?
        }
        result = &mut request => result,
    };
    result.map_err(|_| "Local synthesis timed out.")?
}

async fn send_phrase(
    child: &mut Child,
    job: &Request,
    timings: bool,
    start: Instant,
    device: Device,
) -> Result<(), String> {
    let input = child.stdin.as_mut().ok_or(FAILURE)?;
    input
        .write_u32_le(job.text.len() as u32)
        .await
        .map_err(|_| FAILURE)?;
    input
        .write_all(job.text.as_bytes())
        .await
        .map_err(|_| FAILURE)?;
    let output = child.stdout.as_mut().ok_or(FAILURE)?;
    let mut total = 0;
    loop {
        let mut len = output.read_u32_le().await.map_err(|_| FAILURE)? as usize;
        if len == 0 {
            return if total > 0 {
                Ok(())
            } else {
                Err("No audio from local voice.".into())
            };
        }
        if !len.is_multiple_of(2) || len > 48_000 * 60 - total {
            return Err("Invalid voice stream length.".into());
        }
        while len > 0 {
            // Read only 20 ms for the first packet. Keep bulk transfers large
            // afterwards to avoid flooding the shared session event loop.
            let mut chunk = vec![0; len.min(if total == 0 { 960 } else { 9600 })];
            output.read_exact(&mut chunk).await.map_err(|_| FAILURE)?;
            if timings && total == 0 && !job.output.is_closed() {
                eprintln!(
                    "piper queue_ms={} synth_ms={} phrase_to_pcm_ms={}",
                    start.duration_since(job.queued).as_millis(),
                    start.elapsed().as_millis(),
                    job.queued.elapsed().as_millis()
                );
            }
            len -= chunk.len();
            total += chunk.len();
            // A cancelled receiver immediately releases a backpressured send.
            // Finish reading its remaining frames into the void.
            if !job.output.is_closed() {
                let _ = job.output.send(Response::Pcm(chunk)).await;
            }
        }
        // Piper yields one frame per sentence. A single byte on the private
        // pipe allows CUDA to skip the rest of an interrupted multi-sentence
        // request without losing the worker or desynchronizing its framing.
        if device == Device::Cuda {
            input
                .write_u8(u8::from(!job.output.is_closed()))
                .await
                .map_err(|_| FAILURE)?;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kokoro_accepts_only_known_voices_and_piper_keeps_plain_framing() {
        assert_eq!(Provider::Piper.frame("hi".into(), None, 1.0).unwrap(), "hi");
        assert_eq!(
            Provider::Kokoro.frame("hi".into(), None, 1.0).unwrap(),
            "af_heart\x001\0hi"
        );
        for name in KOKORO_VOICES {
            assert!(Provider::Piper.frame("hi".into(), Some(name), 1.0).is_err());
            let text = "a".repeat(MAX_PHRASE);
            assert_eq!(
                Provider::Kokoro
                    .frame(text.clone(), Some(name), 1.25)
                    .unwrap(),
                format!("{name}\x001.25\0{text}")
            );
        }
        for name in [
            "",
            "../voice",
            "af_heart ",
            "af_sky\0hi",
            "af_bella,am_adam",
        ] {
            assert!(Provider::Kokoro
                .frame("hi".into(), Some(name), 1.0)
                .is_err());
        }
        assert!(Provider::Kokoro.frame("x\0z".into(), None, 1.0).is_err());
        for speed in [0.64, 1.51, f64::NAN, f64::INFINITY] {
            assert!(Provider::Kokoro.frame("hi".into(), None, speed).is_err());
        }
        for speed in [0.65, 1.5] {
            assert!(Provider::Kokoro.frame("hi".into(), None, speed).is_ok());
            assert!(Provider::Piper.frame("hi".into(), None, speed).is_err());
        }
        assert!(kokoro_command(Device::Cpu, PathBuf::from("/unused")).is_err());
    }

    #[tokio::test]
    async fn kokoro_cuda_handshake_per_phrase_selection_and_stop() {
        // Exercise the actual worker with fake modules. No CUDA, model weights,
        // downloads or Python dependencies are needed for the regression.
        const MODEL: &str = r#"
import sys
from types import SimpleNamespace as S
case = sys.argv[1]
cuda = S(is_available=lambda: True, synchronize=lambda: None,
         memory_allocated=lambda: 20, reset_peak_memory_stats=lambda: None,
         max_memory_allocated=lambda: 20 if case == "idle" else 22)
sys.modules["torch"] = S(cuda=cuda, inference_mode=lambda: lambda f: f,
                         is_tensor=lambda x: False)
class Samples:
    def __init__(self, pcm):
        self.pcm, self.size = pcm, len(pcm)//2
    def reshape(self, n): return self
    def __mul__(self, n): return self
    def astype(self, dtype):
        assert dtype == "<i2"
        return self
    def tobytes(self): return self.pcm
sys.modules["numpy"] = S(asarray=lambda audio, dtype: audio, float32=object(),
    isfinite=lambda x: S(all=lambda: True), clip=lambda x, a, b: x, rint=lambda x:x,
    frombuffer=lambda buf,dtype: buf, any=any)
class Pipeline:
    def __init__(self, lang_code, repo_id, device):
        assert (lang_code,repo_id,device)==("a","hexgrad/Kokoro-82M","cuda")
        self.model = S(parameters=lambda: iter([S(is_cuda=case != "cpu")]))
        self.i = 0
    def __call__(self, text, voice, speed):
        assert speed == (1.35 if text == "cancel" else 1.0)
        print("third-party output must not reach the wire")
        self.i += 1
        if text == "Ready.":
            assert voice == "af_heart"
            yield None,None,Samples(bytes([0 if case == "silent" else 1, 0]))
        elif text == "cancel":
            assert voice == "af_bella"
            yield None,None,Samples(bytes([self.i,0])*60000)
            raise RuntimeError("cancelled second sentence")
        else:
            assert voice == "af_heart"
            yield None,None,Samples(bytes([self.i,0]))
sys.modules["kokoro"] = S(KPipeline=Pipeline)
"#;
        let script = format!("{MODEL}\n{}", include_str!("kokoro.py"));
        for case in ["cpu", "silent", "idle", "ok"] {
            let mut command = Command::new("python3");
            command.args(["-I", "-u", "-c", &script, case]);
            let (tx, rx) = oneshot::channel();
            let worker =
                Piper::launch_provider(command, false, Device::Cuda, Some(tx), Provider::Kokoro)
                    .unwrap();
            let result = rx.await.unwrap();
            if case != "ok" {
                assert!(result.is_err());
                continue;
            }
            result.unwrap();
            let mut old = worker
                .request_voice("cancel".into(), Some("af_bella"), 1.35)
                .await
                .unwrap();
            assert!(matches!(next(&mut old).await, Response::Pcm(_)));
            drop(old);
            let mut fresh = counter(&worker, "fresh", 3).await;
            assert!(matches!(next(&mut fresh).await, Response::End(Ok(()))));
        }
    }

    // No model, audio device or network. The counter makes a restart visible
    // even when the abandoned PCM happens to equal the next phrase.
    const WORKER: &str = r#"
import struct, sys, time
i, o = sys.stdin.buffer, sys.stdout.buffer
o.write(b"RTPIPER1")
n = 0
while header := i.read(4):
    text = i.read(struct.unpack("<I", header)[0])
    n += 1
    if text == b"bad":
        o.write(struct.pack("<I", 3))
        continue
    if text == b"bulk":
        o.write(struct.pack("<I", 30000) + bytes(30000) + bytes(4))
        continue
    o.write(struct.pack("<IH", 2, n))
    if text == b"stall":
        time.sleep(30)
    if text == b"cuda-tail":
        time.sleep(0.22)
    if text == b"tail":
        o.write(b"\x02\x00")
        time.sleep(0.025)
        o.write(b"\x00\x00\xff\xff")
    o.write(bytes(4))
"#;

    fn fixture() -> Piper {
        let mut command = Command::new("python3");
        command.args(["-I", "-u", "-c", WORKER]);
        Piper::start(command, false).unwrap()
    }

    async fn next(rx: &mut mpsc::Receiver<Response>) -> Response {
        timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("A stalled worker must be replaced")
            .expect("Missing phrase status")
    }

    async fn counter(piper: &Piper, text: &str, expected: u8) -> mpsc::Receiver<Response> {
        let mut rx = piper.request(text.into()).await.unwrap();
        let Response::Pcm(chunk) = next(&mut rx).await else {
            panic!("Missing first PCM")
        };
        assert_eq!(chunk, [expected, 0]);
        rx
    }

    #[tokio::test]
    async fn interruption_discards_partial_frame_and_reuses_hot_worker() {
        let piper = fixture();
        drop(counter(&piper, "tail", 1).await);
        let mut rx = counter(&piper, "new", 2).await;
        assert!(matches!(next(&mut rx).await, Response::End(Ok(()))));
    }

    #[tokio::test]
    async fn cuda_barge_in_drains_a_short_response_without_a_model_reload() {
        let worker = WORKER.replace("RTPIPER1", "RTPIPER1RTCUDAV1").replace(
            "    if text == b\"stall\":",
            "    i.read(1)\n    if text == b\"stall\":",
        );
        let mut command = Command::new("python3");
        command.args(["-I", "-u", "-c", &worker]);
        let piper = Piper::launch(command, false, Device::Cuda, None).unwrap();
        drop(counter(&piper, "cuda-tail", 1).await);
        let mut rx = counter(&piper, "new", 2).await;
        assert!(matches!(next(&mut rx).await, Response::End(Ok(()))));
    }

    #[tokio::test]
    async fn cuda_cancellation_skips_remaining_sentences_and_keeps_the_same_worker() {
        // A receiver cannot consume a whole 100 kB sentence before it drops.
        // A stale continue byte would hit the slow tail. A worker replacement
        // would reset the counter, changing the next response.
        const MODEL: &str = r#"
import builtins, sys, time
from unittest.mock import MagicMock, mock_open
class Voice:
    def __init__(self, **kwargs):
        self.turn = 0
    def synthesize(self, text):
        self.turn += 1
        for n in range(2):
            if text == "cancel" and n == 1:
                time.sleep(20)
            samples = MagicMock()
            samples.__len__.return_value = 50000 if text == "cancel" else 1
            samples.astype.return_value.tobytes.return_value = bytes([self.turn, n]) * len(samples)
            yield MagicMock(sample_rate=24000, audio_int16_array=samples)
sys.modules["numpy"] = MagicMock()
sys.modules["onnxruntime"] = MagicMock()
sys.modules["piper_tts"] = MagicMock()
sys.modules["piper_tts"].PiperVoice = Voice
builtins.open = mock_open(read_data="{}")
"#;
        let script = format!("{MODEL}\n{}", include_str!("piper.py"))
            .replace("b\"RTPIPER1\"", "b\"RTPIPER1RTCUDAV1\"");
        let mut command = Command::new("python3");
        command.args(["-I", "-u", "-c", &script, "fixture", "4", "--frame-ack"]);
        let piper = Piper::launch(command, false, Device::Cuda, None).unwrap();
        let mut old = piper.request("cancel".into()).await.unwrap();
        assert!(matches!(next(&mut old).await, Response::Pcm(_)));
        drop(old);
        let mut fresh = counter(&piper, "new", 2).await;
        assert!(matches!(next(&mut fresh).await, Response::Pcm(x) if x == [2, 1]));
        assert!(matches!(next(&mut fresh).await, Response::End(Ok(()))));
    }

    #[tokio::test]
    async fn stuck_cancelled_inference_does_not_block_next_turn() {
        let piper = fixture();
        drop(counter(&piper, "stall", 1).await);
        let mut rx = counter(&piper, "new", 1).await;
        assert!(matches!(next(&mut rx).await, Response::End(Ok(()))));
    }

    #[tokio::test]
    async fn malformed_frame_fails_one_phrase_and_replaces_worker() {
        let piper = fixture();
        assert!(piper.request("a".repeat(16_385)).await.is_err());
        let mut bad = piper.request("bad".into()).await.unwrap();
        assert!(matches!(next(&mut bad).await, Response::End(Err(_))));
        let mut rx = counter(&piper, "new", 1).await;
        assert!(matches!(next(&mut rx).await, Response::End(Ok(()))));
    }

    #[tokio::test]
    async fn cuda_requires_work_on_the_named_provider_before_ready() {
        // The real startup code runs against a fake ORT session. Registration
        // alone, a CPU fallback and CUDA-only copies must each fail closed.
        const MODEL: &str = r#"
import builtins, io, json, sys
from types import SimpleNamespace
case = sys.argv[-1]
real_open = builtins.open
def read(path, *args, **kwargs):
    if path == "fixture.json":
        return io.StringIO("{}")
    return real_open(path, *args, **kwargs)
builtins.open = read
gpu, cpu = "CUDAExecutionProvider", "CPUExecutionProvider"
class Session:
    def __init__(self, model, options, providers, provider_options):
        assert options.enable_profiling and providers == [gpu]
        assert provider_options == [{"cudnn_conv_algo_search": "HEURISTIC"}]
        self.trace = options.profile_file_prefix + ".json"
        self.fallback = True
    def disable_fallback(self):
        self.fallback = False
    def get_providers(self):
        return [cpu] if case == "fallback" else [gpu, cpu]
    def end_profiling(self):
        op = "MemcpyToHost" if case == "copy" else "Conv"
        provider = cpu if case == "cpu" else gpu
        with open(self.trace, "w") as sink:
            json.dump([{"cat":"Node", "args":{"op_name":op, "provider":provider}}], sink)
        return self.trace
class Voice:
    def __init__(self, config, session):
        assert not session.fallback
    def synthesize(self, phrase):
        assert phrase == "Ready."
        if case != "empty":
            yield SimpleNamespace(audio_int16_array=[0, 0])
sys.modules["numpy"] = SimpleNamespace()
sys.modules["onnxruntime"] = SimpleNamespace(
    SessionOptions=SimpleNamespace, InferenceSession=Session,
    get_available_providers=lambda: [cpu] if case == "missing" else [gpu, cpu])
sys.modules["piper_tts"] = SimpleNamespace(
    PiperVoice=Voice, PiperConfig=SimpleNamespace(from_dict=dict))
"#;
        let script = format!("{MODEL}\n{}", include_str!("piper.py"));
        for case in ["missing", "fallback", "copy", "cpu", "empty", "gpu"] {
            let mut command = Command::new("python3");
            command.args(["-I", "-u", "-c", &script, "fixture", "4", "--cuda", case]);
            let (tx, rx) = oneshot::channel();
            let _piper = Piper::launch(command, false, Device::Cuda, Some(tx)).unwrap();
            let ready = timeout(Duration::from_secs(5), rx).await.unwrap().unwrap();
            assert_eq!(ready.is_ok(), case == "gpu", "{case}");
        }
    }

    #[tokio::test]
    async fn actual_python_pipe_framing_handles_short_and_long_inputs_without_eof() {
        // Stub the optional model, leaving the real Python I/O code intact.
        // A second BufferedReader around stdin would block on the first byte
        // until EOF. A single raw write can truncate a large output on a pipe.
        const MODEL: &str = r#"
import builtins, sys
from unittest.mock import MagicMock, mock_open
samples = MagicMock()
samples.__len__.return_value = 50000
samples.astype.return_value.tobytes.return_value = bytes(100000)
audio = MagicMock(sample_rate=24000, audio_int16_array=samples)
sys.modules["numpy"] = MagicMock()
sys.modules["onnxruntime"] = MagicMock()
sys.modules["piper_tts"] = MagicMock()
sys.modules["piper_tts"].PiperVoice.return_value.synthesize.return_value = [audio]
builtins.open = mock_open(read_data="{}")
"#;
        let script = format!("{MODEL}\n{}", include_str!("piper.py"));
        let mut command = Command::new("python3");
        command.args(["-I", "-u", "-c", &script, "fixture", "4"]);
        let piper = Piper::start(command, false).unwrap();
        for size in [1, 16_384, 3] {
            let mut rx = piper.request("a".repeat(size)).await.unwrap();
            let mut bytes = 0;
            loop {
                match next(&mut rx).await {
                    Response::Pcm(chunk) => bytes += chunk.len(),
                    Response::End(result) => {
                        result.unwrap();
                        break;
                    }
                }
            }
            assert_eq!(bytes, 100_000);
        }
    }

    #[tokio::test]
    async fn python_releases_each_frame_and_preserves_pcm_across_sample_rates() {
        // Track ownership without NumPy, a model or noisy process RSS checks.
        // The generator checks before yielding another frame and before returning.
        const MODEL: &str = r#"
import builtins, struct, sys, weakref
from types import SimpleNamespace
from unittest.mock import MagicMock, mock_open

refs = []
def track(item):
    refs.append(weakref.ref(item))
    return item

class Packet(bytearray):
    pass

class Samples(list):
    def astype(self, dtype, copy):
        assert dtype == "<i2" and not copy
        return self

    def tobytes(self):
        return track(Packet(struct.pack("<" + "h" * len(self), *map(int, self))))

def arange(*args):
    if len(args) == 1:
        return track(Samples(range(args[0])))
    assert args == (0, 3, 0.5)
    return track(Samples(i / 2 for i in range(6)))

def interp(x, xp, values):
    assert xp == [0, 1, 2]
    # Linear interpolation with a constant right edge, as in numpy.interp.
    def at(pos):
        i = int(pos)
        return values[i] + (pos - i) * (values[min(i + 1, 2)] - values[i])
    return track(Samples(at(pos) for pos in x))

class Audio:
    def __init__(self, rate, values):
        self.sample_rate = rate
        self.audio_int16_array = track(Samples(values))

class Voice:
    def __init__(self, **kwargs):
        pass

    def synthesize(self, phrase):
        empty = (24000, [])
        native = (24000, [-32768, -1, 0, 1, 32767])
        half = (12000, [-4, 6, -8])
        frames = {"native": [native], "half": [half], "empty": [empty],
                  "mixed": [empty, native, empty, half, empty]}
        for rate, values in frames[phrase]:
            yield track(Audio(rate, values))
            assert all(ref() is None for ref in refs), "retained frame"
            refs.clear()

sys.modules["numpy"] = SimpleNamespace(arange=arange, interp=interp)
sys.modules["onnxruntime"] = MagicMock()
sys.modules["piper_tts"] = SimpleNamespace(PiperConfig=MagicMock(), PiperVoice=Voice)
builtins.open = mock_open(read_data="{}")
"#;
        let script = format!("{MODEL}\n{}", include_str!("piper.py"));
        let mut command = Command::new("python3");
        command.args(["-I", "-u", "-c", &script, "fixture", "4"]);
        let piper = Piper::start(command, false).unwrap();
        let native = vec![0u8, 128, 255, 255, 0, 0, 1, 0, 255, 127];
        let half = vec![252u8, 255, 1, 0, 6, 0, 255, 255, 248, 255, 248, 255];
        for (phrase, expected) in [
            ("native", vec![native.clone()]),
            ("half", vec![half.clone()]),
            ("mixed", vec![native, half]),
        ] {
            let mut rx = piper.request(phrase.into()).await.unwrap();
            for bytes in expected {
                let Response::Pcm(chunk) = next(&mut rx).await else {
                    panic!("Missing PCM for {phrase}")
                };
                assert_eq!(chunk, bytes);
            }
            assert!(matches!(next(&mut rx).await, Response::End(Ok(()))));
        }
        let mut empty = piper.request("empty".into()).await.unwrap();
        assert!(matches!(
            next(&mut empty).await,
            Response::End(Err(error)) if error == "No audio from local voice."
        ));
    }

    #[tokio::test]
    async fn small_first_packet_then_bulk_pcm_preserves_byte_count() {
        let piper = fixture();
        let mut rx = piper.request("bulk".into()).await.unwrap();
        let mut sizes = vec![];
        loop {
            match next(&mut rx).await {
                Response::Pcm(chunk) => sizes.push(chunk.len()),
                Response::End(result) => {
                    result.unwrap();
                    break;
                }
            }
        }
        assert_eq!(sizes, [960, 9600, 9600, 9600, 240]);
    }
}
