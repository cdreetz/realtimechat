//! Development-only authenticated browser controller for the real Rust gateway.
mod lab_gate;
mod lab_reply;
mod lab_tools;
use axum::{
    extract::{
        ws::{Message, WebSocket, WebSocketUpgrade},
        State,
    },
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::get,
    Router,
};
use futures_util::{SinkExt, StreamExt};
use lab_gate::{Event, Gate, Settings};
use lab_reply::{Qwen, ReplyTuning, Request, TurnCapture};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    env, fs,
    process::Stdio,
    time::{Duration, Instant},
};
use subtle::ConstantTimeEq;
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    process::{Child, Command},
    sync::{mpsc, watch},
    task::JoinHandle,
    time::timeout,
};
use tokio_tungstenite::{
    connect_async,
    tungstenite::{client::IntoClientRequest, Message as Frame},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
// The Mac launcher binds an ephemeral, private speech socket before starting
// this client. Browser messages can never select a speech host or port.
static MLX_PORT: std::sync::OnceLock<u16> = std::sync::OnceLock::new();

fn speech_url(query: &str) -> String {
    let port = MLX_PORT.get().copied().unwrap_or(9041);
    format!("ws://127.0.0.1:{port}/v1/realtime?{query}")
}

fn available_models(with_api: bool) -> Vec<&'static str> {
    let mut ids = lab_reply::models(with_api);
    if MLX_PORT.get().is_some() {
        ids.retain(|&id| id != lab_reply::MODEL);
    }
    ids
}

#[derive(Clone)]
struct App {
    browser: String,
    gateway: String,
    chat_key: Option<String>,
    qwen: Qwen,
    openai: Option<String>,
}
#[derive(Clone, Serialize, Deserialize)]
struct Tuning {
    #[serde(flatten)]
    tools: lab_tools::ToolSettings,
    #[serde(flatten)]
    gate: Settings,
    #[serde(flatten)]
    reply: ReplyTuning,
    #[serde(flatten)]
    extra: Extra,
}

// Match the laptop profile that recovered quiet speech. Saved A/B settings
// still take precedence when a browser reconnects.
impl Default for Tuning {
    fn default() -> Self {
        Self {
            tools: lab_tools::ToolSettings::default(),
            gate: Settings {
                endpoint_ms: 350,
                barge: true,
                threshold: 0.45,
                onset_ms: 160,
                min_rms: 0.001,
                onset_gap_ms: 32,
                ..Settings::default()
            },
            reply: ReplyTuning::default(),
            extra: Extra::default(),
        }
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
struct Extra {
    interrupt_actions: bool,
    barge_ms: u32,
    barge_threshold: f32,
    min_chars: usize,
    partial_interval_ms: u32,
}
impl Default for Extra {
    fn default() -> Self {
        Self {
            // Six 32 ms frames let a short "stop" cut off playback. Keep
            // the confidence floor above idle speech to reject weak echoes.
            interrupt_actions: true,
            barge_ms: 180,
            barge_threshold: 0.65,
            min_chars: 2,
            partial_interval_ms: 80,
        }
    }
}
impl Tuning {
    fn interrupts(&self, output: &Output) -> bool {
        self.gate.barge && self.extra.interrupt_actions && output.progress.active()
    }

    fn speech_gate(&self, during_playback: bool) -> Settings {
        let mut gate = self.gate.clone();
        if during_playback {
            gate.onset_ms = self.extra.barge_ms;
            gate.threshold = self.extra.barge_threshold;
        }
        gate
    }

    fn valid(&self) -> bool {
        let e = &self.extra;
        self.gate.valid()
            && self.tools.valid()
            && self.reply.valid()
            && (100..=750).contains(&e.barge_ms)
            && (0.45..=0.98).contains(&e.barge_threshold)
            && (1..=20).contains(&e.min_chars)
            && e.partial_interval_ms <= 1000
    }
    fn schema() -> Vec<Value> {
        let mut v = vec![
            json!({"key":"interrupt_actions","label":"Interrupt tools on a new transcript","group":"Interruption","type":"boolean"}),
            json!({"key":"barge_ms","label":"Speech to interrupt (ms)","group":"Interruption","min":100,"max":750,"step":10}),
            json!({"key":"barge_threshold","label":"Interruption confidence","group":"Interruption","min":0.45,"max":0.98,"step":0.01}),
            json!({"key":"min_chars","label":"Minimum recognized letters","group":"Transcript","min":1,"max":20,"step":1}),
            json!({"key":"partial_interval_ms","label":"Partial update interval (ms)","group":"Transcript","min":0,"max":1000,"step":20}),
        ];
        for s in [
            Settings::schema(),
            ReplyTuning::schema(),
            lab_tools::ToolSettings::schema(),
        ] {
            v.extend(s.as_array().unwrap().iter().cloned())
        }
        v
    }
}
fn event(value: Value) -> Message {
    Message::Text(value.to_string().into())
}
async fn post(ws: &mut WebSocket, msg: Value) -> Result<()> {
    timeout(Duration::from_secs(4), ws.send(event(msg))).await??;
    Ok(())
}

// One monotonic server clock covers the whole turn. Speech has no wall-clock
// timestamps from the microphone. Estimate the end from the silent 32 ms
// frames that actually reached the endpoint detector, not the configured
// threshold or the browser's unrelated performance clock.
#[derive(Clone, Copy)]
struct Timing {
    turn: u64,
    source: &'static str,
    origin: Instant,
}

impl Timing {
    fn at(self, at: Instant, event: &str, mut fields: Value) -> Value {
        fields["type"] = json!("timing");
        fields["turn"] = json!(self.turn);
        fields["source"] = json!(self.source);
        fields["event"] = json!(event);
        fields["ms"] = json!(at.saturating_duration_since(self.origin).as_millis());
        fields
    }

    fn now(self, event: &str, fields: Value) -> Value {
        self.at(Instant::now(), event, fields)
    }
}
struct Vad(Child);
impl Vad {
    async fn new() -> Result<Self> {
        let mut child = Command::new(env::var("RT_LAB_PYTHON")?)
            .env_clear()
            .env("OMP_NUM_THREADS", "1")
            .args(["-I", "lab/silero.py"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .kill_on_drop(true)
            .spawn()?;
        if timeout(
            Duration::from_secs(18),
            child.stdout.as_mut().unwrap().read_u32_le(),
        )
        .await??
            != u32::from_le_bytes(*b"VAD1")
        {
            return Err("VAD startup".into());
        }
        Ok(Self(child))
    }
    async fn reset(&mut self) -> Result<()> {
        let mut frame = [0; 2048];
        frame[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        self.0.stdin.as_mut().unwrap().write_all(&frame).await?;
        Ok(())
    }
    async fn predict(&mut self, data: &[u8]) -> Result<f32> {
        self.0.stdin.as_mut().unwrap().write_all(data).await?;
        Ok(timeout(
            Duration::from_secs(2),
            self.0.stdout.as_mut().unwrap().read_f32_le(),
        )
        .await??)
    }
}
fn upsample(raw: &[u8]) -> Vec<i16> {
    let pcm = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x).clamp(-1., 1.) * 32767.)
        .collect::<Vec<_>>();
    (0..768)
        .map(|i| {
            let n = i * 2 / 3;
            let r = (i * 2 % 3) as f32 / 3.;
            (pcm[n] * (1. - r) + pcm[(n + 1).min(511)] * r) as i16
        })
        .collect()
}

type Asr =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;
async fn asr(key: &str) -> Result<Asr> {
    let mut request = speech_url("intent=transcription").into_client_request()?;
    request
        .headers_mut()
        .insert("Authorization", format!("Bearer {key}").parse()?);
    let (mut ws, _) = connect_async(request).await?;
    ws.send(Frame::Text(json!({"type":"session.update","session":{"type":"transcription","audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null}}}}).to_string().into())).await?;
    Ok(ws)
}
#[derive(Default)]
struct Output {
    progress: lab_reply::Progress,
    timing: Option<Timing>,
    mute: Option<watch::Sender<bool>>,
    shared: bool,
    replies: Option<mpsc::Sender<Value>>,
    handle: Option<JoinHandle<()>>,
    receiver: Option<mpsc::Receiver<Message>>,
    completed: Option<tokio::sync::oneshot::Receiver<std::result::Result<lab_reply::Turn, String>>>,
    remember: bool,
}
impl Drop for Output {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            h.abort()
        }
    }
}
// Each confirmed pause owns its ASR socket until its final arrives. The
// next utterance gets a different socket immediately, even during a tool.
const MAX_WAITING: usize = 6;
struct Finalizing {
    input: Input,
    committed: Instant,
    socket: Asr,
}

struct Input {
    timing: Timing,
    text: String,
    image: Option<String>,
    shared: bool,
    attach: bool,
    capture: Option<TurnCapture>,
    queued: Option<Instant>,
    muted: bool,
}
impl Input {
    fn frame(&mut self, frame: Value) {
        if let Some(capture) = &mut self.capture {
            if capture.frame.is_none() {
                capture.frame = Some(frame);
            }
        }
    }
}

async fn final_transcript(pending: &mut Finalizing) -> Option<String> {
    let deadline = tokio::time::Instant::from_std(pending.committed + Duration::from_secs(8));
    loop {
        match tokio::time::timeout_at(deadline, pending.socket.next()).await {
            Ok(Some(Ok(Frame::Text(raw)))) => {
                let msg = serde_json::from_str::<Value>(&raw).ok()?;
                if msg["type"] != "transcript" {
                    return None;
                }
                if msg["final"] == true {
                    return Some(msg["text"].as_str()?.trim().to_owned());
                }
            }
            Ok(Some(Ok(Frame::Ping(_) | Frame::Pong(_)))) => (),
            _ => return None,
        }
    }
}

#[derive(Default)]
struct Inbox {
    finalizing: VecDeque<Finalizing>,
    waiting: VecDeque<Input>,
}
impl Inbox {
    fn len(&self) -> usize {
        self.waiting.len() + self.finalizing.len()
    }
    fn inputs(&mut self) -> impl Iterator<Item = &mut Input> {
        self.waiting
            .iter_mut()
            .chain(self.finalizing.iter_mut().map(|p| &mut p.input))
    }
}

async fn request_capture(ws: &mut WebSocket, timing: Timing) -> Result<TurnCapture> {
    let started = Instant::now();
    post(ws, timing.at(started, "screen_request", json!({}))).await?;
    post(ws, json!({"type":"turn_capture","turn":timing.turn})).await?;
    Ok(TurnCapture {
        started,
        frame: None,
    })
}

struct Session {
    sharing: bool,
    each_turn: bool,
    inbox: Inbox,
    turn: u64,
    cfg: Tuning,
    history: Vec<lab_reply::Turn>,
    chat_key: Option<String>,
    qwen: Qwen,
    openai: Option<String>,
    model: &'static str,
    image: Option<String>,
    output: Output,
    playing: bool,
    mic: bool,
    gate: Gate,
    raw: Vec<u8>,
    // Cumulative across mute, playback and interruption. The browser can
    // correlate this sample index with its own capture and click clock.
    samples_received: u64,
    vad: Vad,
    asr: Option<Asr>,
    last: Instant,
    key: String,
}
impl Session {
    fn auto_capture(&self) -> bool {
        self.sharing && self.each_turn && self.cfg.tools.view_window_enabled && self.image.is_none()
    }

    async fn reset_mic(&mut self) -> Result<()> {
        self.raw.clear();
        self.asr = None;
        self.gate.reset();
        self.vad.reset().await
    }
    async fn reset(&mut self, ws: &mut WebSocket) -> Result<()> {
        let mut inbox = std::mem::take(&mut self.inbox);
        for input in inbox.inputs() {
            post(
                ws,
                input.timing.now(
                    "interrupted",
                    json!({"stage": if input.queued.is_some() {"queue"} else {"asr"}}),
                ),
            )
            .await?;
        }
        self.reset_mic().await
    }
    async fn interrupt_voice(&mut self, ws: &mut WebSocket) -> Result<()> {
        for prior in self.inbox.inputs() {
            prior.muted = true;
        }
        if let Some(mute) = &self.output.mute {
            if !mute.send_replace(true) {
                if let Some(timing) = self.output.timing {
                    post(ws, timing.now("voice_interrupted", json!({}))).await?;
                }
            }
        }
        if self.playing || self.output.handle.is_some() {
            post(ws, json!({"type":"silence"})).await?;
            self.playing = false;
        }
        Ok(())
    }
    async fn clear(&mut self, ws: &mut WebSocket) -> Result<()> {
        let prior = self.output.timing;
        self.output = Output::default();
        self.playing = false;
        if let Some(timing) = prior {
            post(ws, timing.now("interrupted", json!({}))).await?;
        }
        post(ws, json!({"type":"clear"})).await
    }
    async fn typed(
        &mut self,
        ws: &mut WebSocket,
        text: String,
        sample: bool,
        frame: Option<Value>,
    ) -> Result<()> {
        if text.trim().is_empty()
            || text.chars().count() > 2000
            || (self.image.is_some() && !sample && text.len() > 1024)
        {
            return post(ws, json!({"type":"error","text":"Use a shorter question."})).await;
        }
        let received = Instant::now();
        self.turn += 1;
        let timing = Timing {
            turn: self.turn,
            source: if sample { "sample" } else { "typed" },
            origin: received,
        };
        let shared = self.sharing && !sample;
        let attach = !sample && self.auto_capture();
        let input = Input {
            timing,
            text,
            shared,
            attach,
            image: if sample { None } else { self.image.take() },
            capture: attach.then(|| TurnCapture {
                started: received,
                frame: Some(frame.unwrap_or(Value::Null)),
            }),
            queued: None,
            muted: false,
        };
        self.clear(ws).await?;
        self.reset(ws).await?;
        self.dispatch(ws, input).await
    }

    // The session is the sole writer to the browser tool channel. Drop the
    // old receiver before any replacement can send input. Recognition and
    // share state survive. The new turn gets a fresh image and distinct IDs.
    async fn supersede(&mut self, ws: &mut WebSocket, by: u64) -> Result<()> {
        let Some(timing) = self.output.timing else {
            return Ok(());
        };
        let progress = self.output.progress.clone();
        self.output = Output::default();
        self.playing = false;
        let (turn, receipts) = progress.interrupted();
        self.history.push(turn);
        self.trim_history();
        post(
            ws,
            json!({"type":"superseded","turn":timing.turn,"by_turn":by,"receipts":receipts}),
        )
        .await?;
        post(
            ws,
            timing.now("interrupted", json!({"stage":"tools","by_turn":by})),
        )
        .await
    }

    // A final accepted transcript can cut through a long-running tool loop.
    // A VAD onset alone only mutes playback. Do not discard other ASR finals.
    async fn handoff(&mut self, ws: &mut WebSocket) -> Result<bool> {
        if self.inbox.waiting.is_empty() || !self.cfg.interrupts(&self.output) {
            return Ok(false);
        }
        let next = self.inbox.waiting.pop_front().unwrap();
        self.supersede(ws, next.timing.turn).await?;
        self.dispatch(ws, next).await?;
        Ok(true)
    }

    // Exactly one turn owns the tool channel and history.
    async fn dispatch(&mut self, ws: &mut WebSocket, input: Input) -> Result<()> {
        let Input {
            timing,
            text,
            image,
            shared,
            attach,
            mut capture,
            queued,
            muted,
        } = input;
        let sample = timing.source == "sample";
        let shared = self.sharing && shared;
        let submitted = Instant::now();
        let delay = queued.map_or(0, |t| submitted.duration_since(t).as_millis());
        post(
            ws,
            timing.at(submitted, "submitted", json!({"queue_ms":delay})),
        )
        .await?;
        post(
            ws,
            json!({"type":"transcript","text":text,"turn":timing.turn,"source":timing.source}),
        )
        .await?;
        if !shared || !self.each_turn || !self.cfg.tools.view_window_enabled {
            capture = None;
        } else if attach && capture.is_none() {
            // The previous action may have changed the desktop while waiting.
            // Request a new image after the previous tool receipt.
            capture = Some(request_capture(ws, timing).await?);
        }
        let (send_reply, replies) = mpsc::channel(4);
        let browser = lab_tools::Browser {
            sharing: shared,
            replies,
        };
        self.trim_history();
        if image.is_some() {
            post(ws, json!({"type":"image","active":false})).await?
        }
        post(
            ws,
            json!({"type":"state","state":if sample{"Synthesizing"}else{"Thinking"}}),
        )
        .await?;
        let progress = lab_reply::Progress::default();
        let req = Request {
            progress: progress.clone(),
            tools: self.cfg.tools.clone(),
            model: self.model,
            qwen: self.qwen,
            chat_key: if self.model == lab_reply::MODEL {
                self.chat_key.clone()
            } else {
                Some(self.openai.clone().ok_or("OpenAI unavailable")?)
            },
            timing,
            text,
            image,
            capture,
            voice: self.cfg.gate.voice.clone(),
            sample,
            history: self.history.clone(),
            token: self.key.clone(),
            tuning: self.cfg.reply.clone(),
        };
        let (tx, rx) = mpsc::channel(24);
        let (done, result) = tokio::sync::oneshot::channel();
        let (mute, voice) = watch::channel(muted);
        let handle = tokio::spawn(async move {
            let _ = done.send(lab_reply::answer_with_voice(req, browser, tx, voice).await);
        });
        self.output = Output {
            progress,
            timing: Some(timing),
            mute: Some(mute),
            shared,
            replies: Some(send_reply),
            handle: Some(handle),
            receiver: Some(rx),
            completed: Some(result),
            remember: !sample,
        };
        Ok(())
    }
    async fn control(&mut self, ws: &mut WebSocket, mut msg: Value) -> Result<()> {
        let active = msg["active"].as_bool() == Some(true);
        match msg["type"].as_str().unwrap_or_default() {
            "model" => {
                let selected = available_models(self.openai.is_some())
                    .into_iter()
                    .find(|&id| msg["model"] == id);
                if selected.is_none()
                    || self.mic
                    || self.output.handle.is_some()
                    || self.inbox.len() != 0
                    || self.image.is_some()
                {
                    return post(ws, json!({"type":"model","model":self.model,"error":
                        if selected.is_none() {"This model is unavailable."} else {"Finish this turn, mute the mic and remove any pending image first."}})).await;
                }
                self.model = selected.unwrap();
                self.sharing = false;
                self.each_turn = false;
                self.history.clear();
                self.reset(ws).await?;
                post(ws, json!({"type":"model","model":self.model})).await?;
            }
            "settings" => {
                let Ok(cfg) = serde_json::from_value::<Tuning>(msg) else {
                    return post(ws, json!({"type":"error","text":"Invalid control value."})).await;
                };
                if !cfg.valid() {
                    return post(
                        ws,
                        json!({"type":"error","text":"Settings outside the allowed range."}),
                    )
                    .await;
                }
                self.cfg = cfg;
                if !self.auto_capture() {
                    for input in self.inbox.inputs() {
                        input.attach = false;
                        input.capture = None;
                    }
                }
                self.trim_history();
                post(ws, json!({"type":"settings","tuning":self.cfg})).await?;
            }
            "stop" => {
                self.forget_view();
                self.mic = false;
                self.sharing = false;
                self.each_turn = false;
                self.image = None;
                self.clear(ws).await?;
                self.reset(ws).await?;
                post(ws, json!({"type":"image","active":false})).await?;
                self.state(ws).await?
            }
            "mic" => {
                self.mic = active;
                self.reset_mic().await?;
                self.state(ws).await?
            }
            "playback" => {
                self.playing = active;
                if !self.cfg.gate.barge && self.asr.is_none() {
                    self.reset_mic().await?
                }
            }
            "share" => {
                let starting = active && !self.sharing;
                if !active {
                    self.forget_view();
                    if self.sharing {
                        self.reset(ws).await?;
                    }
                }
                self.sharing = active;
                // Old tabs and clients without an explicit opt-in stay on demand.
                self.each_turn = active && msg["each_turn"] == true;
                if !self.each_turn {
                    for input in self.inbox.inputs() {
                        input.attach = false;
                        input.capture = None;
                    }
                }
                if starting {
                    let mode = if self.each_turn {
                        "Attaching the shared view to each turn."
                    } else {
                        "Sharing on request."
                    };
                    post(ws, json!({"type":"note","text":format!("{mode} Pointing and input require an entire screen. Check the controls beside Stop sharing.")})).await?;
                }
                if !active && self.output.shared {
                    self.clear(ws).await?;
                    self.state(ws).await?;
                }
            }
            "turn_frame" if self.auto_capture() => {
                // A frame can beat the ASR result or arrive while the model
                // task is awaiting it. Never let a late frame supply a new turn.
                let id = msg["turn"].as_u64();
                if let Some(input) = self.inbox.inputs().find(|i| Some(i.timing.turn) == id) {
                    input.frame(msg["capture"].take());
                } else if self
                    .output
                    .timing
                    .is_some_and(|t| t.source == "speech" && Some(t.turn) == id)
                {
                    if let Some(channel) = &self.output.replies {
                        let _ = channel.try_send(msg);
                    }
                }
            }
            "frame" | "marker_result" | "click_result" | "action_result" => {
                // A superseded browser task may still complete. Its reply must
                // never occupy a slot in the replacement's bounded channel.
                let current = self.output.timing.is_some_and(|t| {
                    let first = 1_000_000 + t.turn * 100;
                    msg["id"]
                        .as_u64()
                        .is_some_and(|id| (first + 1..=first + 16).contains(&id))
                });
                if let Some(channel) = self.output.replies.as_ref().filter(|_| current) {
                    // Timer-only sequences can complete without a shared screen.
                    if msg["type"] == "marker_result"
                        || msg["type"] == "action_result"
                        || self.sharing
                    {
                        let _ = channel.try_send(msg);
                    }
                }
            }
            "image" => {
                let data = msg["image"].as_str().unwrap_or_default();
                if !data.is_empty() && (!data.starts_with("/9j/") || data.len() > 491520) {
                    return post(ws, json!({"type":"error","text":"Choose a smaller JPEG."})).await;
                }
                self.image = (!data.is_empty()).then(|| data.to_owned());
                post(ws, json!({"type":"image","active":self.image.is_some()})).await?
            }
            "text" | "sample" => {
                self.typed(
                    ws,
                    msg["text"].as_str().unwrap_or_default().to_owned(),
                    msg["type"] == "sample",
                    msg.get_mut("capture").map(Value::take),
                )
                .await?
            }
            _ => {}
        }
        Ok(())
    }
    async fn state(&self, ws: &mut WebSocket) -> Result<()> {
        post(
            ws,
            json!({"type":"state","state":if self.mic{"Listening"}else{"Ready"}}),
        )
        .await
    }
    async fn audio(&mut self, ws: &mut WebSocket, bytes: &[u8]) -> Result<()> {
        self.samples_received = self
            .samples_received
            .saturating_add((bytes.len() / 4) as u64);
        if !self.mic || bytes.len() > 32768 || !bytes.len().is_multiple_of(4) {
            return Ok(());
        }
        // Playback is the only echo source. Thinking, tools and ASR finals
        // must never suspend the mic or force a higher onset threshold.
        if self.playing && !self.cfg.gate.barge && self.asr.is_none() {
            return Ok(());
        }
        self.raw.extend(bytes);
        while self.raw.len() >= 2048 {
            let chunk = self.raw.drain(..2048).collect::<Vec<_>>();
            let p = self.vad.predict(&chunk).await?;
            post(ws, json!({"type":"level","prob":p})).await?;
            let s = self.cfg.speech_gate(self.playing && self.asr.is_none());
            let events = self.gate.feed(&upsample(&chunk), p, &s);
            let detected = Instant::now();
            for ev in events {
                match ev {
                    Event::Start => {
                        if self.cfg.gate.barge {
                            self.interrupt_voice(ws).await?
                        }
                        self.asr = Some(asr(&self.key).await?);
                        post(ws, json!({"type":"state","state":"Transcribing"})).await?;
                    }
                    Event::Audio(samples) => {
                        if let Some(a) = &mut self.asr {
                            let data: Vec<u8> =
                                samples.into_iter().flat_map(i16::to_le_bytes).collect();
                            for part in data.chunks(24000) {
                                a.send(Frame::Binary(part.to_vec().into())).await?
                            }
                        }
                    }
                    Event::Commit { quiet_ms } => {
                        if let Some(mut a) = self.asr.take() {
                            a.send(Frame::Text(
                                r#"{"type":"input_audio_buffer.commit","segment":1}"#.into(),
                            ))
                            .await?;
                            let committed = Instant::now();
                            self.turn += 1;
                            let timing = Timing {
                                turn: self.turn,
                                source: "speech",
                                origin: detected - Duration::from_millis(quiet_ms.into()),
                            };
                            let sample_end = self.samples_received.saturating_sub(
                                (self.raw.len() / 4) as u64 + u64::from(quiet_ms) * 16,
                            );
                            post(
                                ws,
                                timing.at(
                                    timing.origin,
                                    "speech_end",
                                    json!({"estimated":true,"sample_end":sample_end}),
                                ),
                            )
                            .await?;
                            post(ws, timing.at(detected, "endpoint", json!({
                                "quiet_ms": quiet_ms, "reason": if quiet_ms >= s.endpoint_ms {"silence"} else {"limit"}
                            }))).await?;
                            post(ws, timing.at(committed, "asr_commit", json!({}))).await?;
                            self.vad.reset().await?;
                            if self.inbox.len() >= MAX_WAITING {
                                post(ws, timing.now("error", json!({"stage":"queue"}))).await?;
                                post(ws, json!({"type":"error","turn":timing.turn,"text":"Six voice requests are waiting. This one was not submitted."})).await?;
                                continue;
                            }
                            let attach = self.auto_capture();
                            let capture = if attach
                                && self.output.handle.is_none()
                                && self.inbox.len() == 0
                            {
                                Some(request_capture(ws, timing).await?)
                            } else {
                                None
                            };
                            self.inbox.finalizing.push_back(Finalizing {
                                committed,
                                socket: a,
                                input: Input {
                                    timing,
                                    text: String::new(),
                                    image: self.image.take(),
                                    shared: self.sharing,
                                    attach,
                                    capture,
                                    muted: false,
                                    queued: None,
                                },
                            });
                            // Keep the unprocessed tail of this mic callback.
                            // Gate::feed has reset and can detect the next onset.
                        }
                    }
                }
            }
        }
        Ok(())
    }

    async fn partial(
        &mut self,
        ws: &mut WebSocket,
        frame: Option<std::result::Result<Frame, tokio_tungstenite::tungstenite::Error>>,
    ) -> Result<()> {
        let msg = match frame {
            Some(Ok(Frame::Text(raw))) => serde_json::from_str::<Value>(&raw).ok(),
            Some(Ok(Frame::Ping(_) | Frame::Pong(_))) => return Ok(()),
            _ => None,
        };
        if let Some(m) = msg.filter(|m| m["type"] == "transcript" && m["final"] == false) {
            if self.last.elapsed().as_millis() >= self.cfg.extra.partial_interval_ms as u128 {
                self.last = Instant::now();
                post(ws, json!({"type":"partial","text":m["text"]})).await?;
            }
        } else {
            self.reset_mic().await?;
            post(ws,json!({"type":"error","text":"Speech recognition stopped. Please repeat that request."})).await?;
            self.state(ws).await?;
        }
        Ok(())
    }

    async fn recognition(&mut self, ws: &mut WebSocket, text: Option<String>) -> Result<()> {
        let Finalizing {
            mut input,
            committed,
            ..
        } = self.inbox.finalizing.pop_front().unwrap();
        let timing = input.timing;
        let Some(text) = text else {
            post(ws, timing.now("error", json!({"stage":"asr"}))).await?;
            post(
                ws,
                json!({"type":"error","turn":timing.turn,"text":"Recognition failed. Try again."}),
            )
            .await?;
            return self.state(ws).await;
        };
        let now = Instant::now();
        let delay = now.duration_since(committed).as_millis();
        post(
            ws,
            timing.at(now, "asr_final", json!({"duration_ms":delay})),
        )
        .await?;
        post(
            ws,
            json!({"type":"metrics","turn":timing.turn,"values":{"Final wait (ms)":delay}}),
        )
        .await?;
        if text.chars().filter(|c| c.is_alphanumeric()).count() < self.cfg.extra.min_chars
            || matches!(
                text.to_ascii_lowercase().as_str(),
                "[blank_audio]" | "[silence]" | "(silence)" | "[music]"
            )
        {
            post(
                ws,
                timing.now("done", json!({"status":"ignored_transcript"})),
            )
            .await?;
            return self.state(ws).await;
        }
        if text.chars().count() > 2000 || (input.image.is_some() && text.len() > 1024) {
            post(ws, timing.now("error", json!({"stage":"asr"}))).await?;
            post(
                ws,
                json!({"type":"error","turn":timing.turn,"text":"Use a shorter question."}),
            )
            .await?;
            return self.state(ws).await;
        }
        input.text = text;
        if self.inbox.waiting.is_empty() && self.cfg.interrupts(&self.output) {
            self.supersede(ws, timing.turn).await?;
            input.capture = None;
            return self.dispatch(ws, input).await;
        }
        if self.output.handle.is_some() {
            input.queued = Some(now);
            input.capture = None;
            post(
                ws,
                timing.now("queued", json!({"position":self.inbox.waiting.len()+1})),
            )
            .await?;
            post(
                ws,
                json!({"type":"queued","turn":timing.turn,"text":input.text}),
            )
            .await?;
            self.inbox.waiting.push_back(input);
            self.handoff(ws).await?;
            Ok(())
        } else {
            self.dispatch(ws, input).await
        }
    }

    fn trim_history(&mut self) {
        lab_reply::trim_history(
            &mut self.history,
            self.cfg.reply.history_turns,
            self.cfg.tools.screenshot_history,
        );
    }
    fn forget_view(&mut self) {
        for turn in &mut self.history {
            turn.expire_images();
        }
    }
    async fn finish(&mut self, ws: &mut WebSocket) -> Result<()> {
        let result = self.output.completed.take().unwrap().await;
        if let Some(timing) = self.output.timing {
            let status = if matches!(result, Ok(Ok(_))) {
                "done"
            } else {
                "error"
            };
            post(ws, timing.now(status, json!({}))).await?;
        }
        match result {
            Ok(Ok(turn)) => {
                if self.output.remember {
                    self.history.push(turn);
                    self.trim_history();
                }
            }
            Ok(Err(reason)) => post(ws, json!({"type":"error","text":reason})).await?,
            Err(_) => {
                post(
                    ws,
                    json!({"type":"error","text":"Gateway could not complete the turn."}),
                )
                .await?
            }
        }
        let turn = self.output.timing.map(|t| t.turn);
        self.output = Output::default();
        post(ws, json!({"type":"answer_done","turn":turn})).await?;
        if let Some(input) = self.inbox.waiting.pop_front() {
            return self.dispatch(ws, input).await;
        }
        self.state(ws).await
    }
    async fn run(&mut self, ws: &mut WebSocket) -> Result<()> {
        let local = MLX_PORT.get().is_some();
        post(
            ws,
            json!({
                "type":"ready", "tools":true, "each_turn":true, "model":self.model,
                "models":available_models(self.openai.is_some()),
                "custom_qwen":!local && self.qwen != Qwen::Vllm,
                "qwen_engine":if local { "offline" } else { self.qwen.name() },
                "tts":if local { "Kokoro-82M (MLX)" } else { "Kokoro-82M" },
                "asr":if local { "Whisper large-v3-turbo (MLX)" } else { "Whisper large-v3-turbo" },
                "tuning":self.cfg, "schema":Tuning::schema()
            }),
        )
        .await?;
        post(ws, json!({"type":"note","text":"View Window captures a shared view. Show Click points. Draw annotates. Sharing, mouse and keyboard control are off."})).await?;
        loop {
            tokio::select! {
                msg = ws.recv() => match msg {
                    Some(Ok(Message::Text(msg))) => self.control(ws, serde_json::from_str(&msg)?).await?,
                    Some(Ok(Message::Binary(data))) => self.audio(ws, &data).await?,
                    Some(Ok(Message::Ping(_) | Message::Pong(_))) => {},
                    _ => break,
                },
                frame = async { self.asr.as_mut().unwrap().next().await }, if self.asr.is_some() => {
                    self.partial(ws, frame).await?;
                },
                text = async { final_transcript(self.inbox.finalizing.front_mut().unwrap()).await }, if !self.inbox.finalizing.is_empty() => {
                    self.recognition(ws, text).await?;
                },
                item = async { self.output.receiver.as_mut().unwrap().recv().await }, if self.output.receiver.is_some() => {
                    // A transcript can arrive before the previous model has
                    // decided to call a tool. Recheck before forwarding a call.
                    if item.is_some() && self.handoff(ws).await? {
                        continue;
                    }
                    match item {
                        Some(Message::Binary(_)) if self.output.mute.as_ref().is_some_and(|m| *m.borrow()) => (),
                        Some(message) => timeout(Duration::from_secs(4), ws.send(message)).await??,
                        None => self.finish(ws).await?,
                    }
                }
            }
        }
        Ok(())
    }
}
async fn upgrade(
    State(app): State<App>,
    headers: HeaderMap,
    upgrade: WebSocketUpgrade,
) -> Response {
    let header = |name: &str| {
        headers
            .get(name)
            .and_then(|s| s.to_str().ok())
            .unwrap_or("")
    };
    let host = header("host");
    let origin = header("origin");
    let protocols = header("sec-websocket-protocol")
        .split(',')
        .map(str::trim)
        .collect::<Vec<_>>();
    if !host
        .strip_prefix("127.0.0.1:")
        .is_some_and(|s| s.parse::<u16>().is_ok())
        || origin != format!("http://{host}")
        || protocols.len() != 2
        || protocols[0] != "lab"
        || !bool::from(protocols[1].as_bytes().ct_eq(app.browser.as_bytes()))
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    upgrade
        .protocols(["lab"])
        .max_message_size(540000)
        .on_upgrade(move |mut ws| async move {
            let local = MLX_PORT.get().is_some();
            if local {
                println!("MLX_OPEN");
            }
            if let Ok(vad) = Vad::new().await {
                let mut s = Session {
                    sharing: false,
                    each_turn: false,
                    inbox: Inbox::default(),
                    turn: 0,
                    cfg: Tuning {
                        reply: app.qwen.defaults(),
                        ..Tuning::default()
                    },
                    history: vec![],
                    image: None,
                    output: Output::default(),
                    playing: false,
                    mic: false,
                    gate: Gate::default(),
                    raw: vec![],
                    samples_received: 0,
                    vad,
                    asr: None,
                    last: Instant::now(),
                    key: app.gateway,
                    chat_key: app.chat_key,
                    qwen: app.qwen,
                    model: available_models(app.openai.is_some())[0],
                    openai: app.openai,
                };
                let _ = s.run(&mut ws).await;
            }
            if local {
                println!("MLX_CLOSE");
            }
        })
}
fn file(path: &str, content: &str) -> Response {
    let Ok(data) = fs::read(path) else {
        return StatusCode::NOT_FOUND.into_response();
    };
    ([("content-type",content.to_owned()),("cache-control","no-store".into()),("referrer-policy","no-referrer".into()),("content-security-policy","default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self' ws://127.0.0.1:* http://127.0.0.1:*; frame-ancestors 'none'; object-src 'none'".into())],data).into_response()
}
#[tokio::main]
async fn main() -> Result<()> {
    let browser = env::var("RT_LAB_TOKEN")?;
    let gateway = env::var("RT_GATEWAY_TOKEN")?;
    if let Some(port) = env::var_os("RT_LAB_MLX_PORT") {
        let port = port
            .to_str()
            .ok_or("Invalid MLX port")?
            .parse::<std::num::NonZeroU16>()?;
        MLX_PORT.set(port.get()).map_err(|_| "Already configured")?;
    }
    let local = MLX_PORT.get().is_some();
    let qwen = Qwen::configured()?;
    let chat_key = if local || qwen == Qwen::Native {
        None
    } else {
        Some(env::var("RT_QWEN_KEY")?)
    };
    let openai = env::var("OPENAI_API_KEY_RT")
        .ok()
        .filter(|k| !k.trim().is_empty());
    if chat_key
        .as_ref()
        .is_some_and(|key| key.len() != 64 || key == &gateway || key == &browser)
        || browser.len() != 64
        || gateway.len() != 64
        || browser == gateway
    {
        return Err("Invalid credentials".into());
    }
    if local && openai.is_none() {
        return Err("Local MLX speech mode requires an OpenAI chat key".into());
    }
    let app = Router::new()
        .route(
            "/",
            get(|| async { file("lab/index.html", "text/html; charset=utf-8") }),
        )
        .route(
            "/lab.js",
            get(|| async { file("lab/lab.js", "text/javascript") }),
        )
        .route(
            "/pointer.js",
            get(|| async { file("lab/pointer.js", "text/javascript") }),
        )
        .route(
            "/timing.js",
            get(|| async { file("lab/timing.js", "text/javascript") }),
        )
        .route(
            "/timing.css",
            get(|| async { file("lab/timing.css", "text/css") }),
        )
        .route("/ws", get(upgrade))
        .with_state(App {
            qwen,
            openai,
            browser,
            gateway,
            chat_key,
        });
    let port = env::var("RT_LAB_PORT")
        .unwrap_or_else(|_| "8123".into())
        .parse::<u16>()?;
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    if local {
        // A dropped launcher pipe must never leave a detached chat client.
        std::thread::spawn(|| {
            let _ = std::io::Read::read(&mut std::io::stdin(), &mut [0]);
            std::process::exit(0);
        });
        println!("MLX_READY {}", listener.local_addr()?.port());
    }
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod interruption_tests {
    use super::*;

    #[test]
    fn default_playback_gate_accepts_short_speech_but_not_a_transient() {
        let tuning = Tuning::default();
        assert!(tuning.gate.barge && tuning.valid());
        let settings = tuning.speech_gate(true);
        assert!(settings.threshold > tuning.speech_gate(false).threshold);
        let mut gate = Gate::default();
        let voice = [1_000; 768];
        let quiet = [0; 768];
        assert!(gate.feed(&voice, 0.99, &settings).is_empty());
        for _ in 0..8 {
            assert!(gate.feed(&quiet, 0.99, &settings).is_empty());
        }
        for _ in 0..5 {
            assert!(gate.feed(&voice, 0.73, &settings).is_empty());
        }
        assert_eq!(
            gate.feed(&voice, 0.73, &settings).first(),
            Some(&Event::Start)
        );
    }
}
