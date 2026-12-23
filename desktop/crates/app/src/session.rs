//! The single writer to the inference engine. No provider or desktop I/O
//! runs on this path. All workers are bounded and tied to the socket lifetime.
mod chrome;
mod feedback;
mod local;
mod overlap;
mod point;
mod tracking;
use crate::{
    model,
    realtime::{self, Audio},
    tasks, Config,
};
use axum::extract::ws::{Message, WebSocket};
use futures_util::{SinkExt, StreamExt};
use rt_engine::{
    vad::{Vad, VadEvent, FRAME_SAMPLES},
    Effect, Engine, Input,
};
use rt_protocol::Action;
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::VecDeque,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, RwLock,
    },
    time::{Duration, Instant},
};
use tokio::{
    sync::mpsc::{self, Sender},
    task::JoinHandle,
    time::MissedTickBehavior,
};

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Client {
    MicPrepare {
        id: u64,
    },
    MicCancel {
        id: u64,
    },
    MicStart {
        id: u64,
    },
    Mic {
        enabled: bool,
    },
    Tts {
        enabled: bool,
    },
    Text {
        text: String,
        #[serde(rename = "final")]
        done: bool,
    },
    Approve {
        id: u64,
        allow: bool,
    },
    Task(TaskCommand),
    Heartbeat {
        id: u64,
    },
    AckStop {
        id: String,
    },
    Stop,
}

// Decode the fields alongside the optional server revision, keeping each
// operation strict even though serde flatten cannot deny unknown fields.
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum TaskCommand {
    Submit {
        objective: String,
        revision: Option<String>,
    },
    Cancel {
        id: u64,
        revision: Option<String>,
    },
    Retry {
        id: u64,
        revision: Option<String>,
    },
    Forget {
        id: u64,
        revision: Option<String>,
    },
}

impl TaskCommand {
    fn into_request(self) -> (tasks::Request, Option<String>) {
        use tasks::Request;
        match self {
            Self::Submit {
                objective,
                revision,
            } => (Request::Submit { objective }, revision),
            Self::Cancel { id, revision } => (Request::Cancel { id }, revision),
            Self::Retry { id, revision } => (Request::Retry { id }, revision),
            Self::Forget { id, revision } => (Request::Forget { id }, revision),
        }
    }
}

pub enum Destination {
    File(Box<rt_host::DesktopFile>),
    Insertion(Box<rt_host::Insertion>),
    Control {
        app: rt_protocol::App,
        handle: String,
    },
}

pub enum Event {
    LocalAnswer {
        id: u64,
        text: String,
        speech: Option<String>,
        available: bool,
    },
    MailOpened {
        id: u64,
        result: Result<String, String>,
    },
    Frame {
        id: u64,
        result: Result<String, String>,
    },
    Point {
        wire_id: u64,
        result: Result<point::Review, String>,
    },
    Transcript {
        generation: u64,
        text: String,
        done: bool,
    },
    PrivatePartial {
        generation: u64,
        text: String,
        decoded_samples: usize,
    },
    MicError {
        generation: u64,
        error: String,
    },
    MicLost {
        generation: u64,
    },
    MicReady {
        generation: u64,
    },
    Speech {
        generation: u64,
        chunk: Vec<u8>,
    },
    SpeechError {
        generation: u64,
        error: String,
    },
    Model(Input),
    Destination {
        id: u64,
        result: Result<Destination, String>,
    },
    TaskError(String),
    Controls {
        id: u64,
        controls: rt_host::WindowControls,
    },
    Selection {
        id: u64,
        result: Result<u8, String>,
    },
    WindowResult {
        id: u64,
        detail: String,
        windows: rt_host::WindowSession,
    },
    TrackedHost {
        id: u64,
        detail: String,
        pin: Option<rt_host::WindowPin>,
    },
    Host {
        id: u64,
        result: Result<String, String>,
    },
}

struct Worker<T> {
    sender: Sender<T>,
    task: JoinHandle<()>,
}
impl<T> Drop for Worker<T> {
    fn drop(&mut self) {
        self.task.abort()
    }
}

// An exact final can release a whole speculative answer in one push. Keep
// enough room for the 16 KiB model budget plus local summaries and spacing.
// Only the speech worker owns this backlog. Cancelling it drops both queues.
const VOICE_BACKLOG_BYTES: usize = 24 * 1024;
const VOICE_BATCH_BYTES: usize = 384;
const VOICE_SLOTS: usize = 8;

// This lease belongs to one authenticated socket. Older controllers never
// send a heartbeat and therefore never arm it. Only the session writes the
// deadline. A delayed writer or blocking host job also checks it before use.
const HEARTBEAT_TIMEOUT: Duration = Duration::from_secs(6);

#[derive(Default)]
struct Heartbeat {
    deadline: RwLock<Option<Instant>>,
}

impl Heartbeat {
    fn expired(&self) -> bool {
        self.deadline
            .read()
            .unwrap()
            .is_some_and(|deadline| Instant::now() >= deadline)
    }

    fn renew(&self, now: Instant) -> bool {
        let mut deadline = self.deadline.write().unwrap();
        if deadline.is_some_and(|until| now >= until) {
            return false;
        }
        *deadline = Some(now + HEARTBEAT_TIMEOUT);
        true
    }
}

struct SpeechWorker {
    worker: Worker<String>,
    pending: VecDeque<String>,
    bytes: usize,
}

impl SpeechWorker {
    fn new(worker: Worker<String>) -> Self {
        Self {
            worker,
            pending: VecDeque::new(),
            bytes: 0,
        }
    }

    fn enqueue(&mut self, text: String) -> Result<(), &'static str> {
        if text.is_empty() {
            return Ok(());
        }
        if text.len() > VOICE_BACKLOG_BYTES - self.bytes {
            return Err("Speech backlog limit reached. Remaining text is on screen.");
        }
        // Preserve the first phrase's low latency. Batch tiny sentences and
        // numbered lists only while synthesis is behind the producer.
        if let Some(last) = self.pending.back_mut() {
            if last.len() + 1 + text.len() <= VOICE_BATCH_BYTES
                && self.bytes + text.len() < VOICE_BACKLOG_BYTES
            {
                last.push(' ');
                last.push_str(&text);
                self.bytes += 1 + text.len();
                return Ok(());
            }
        }
        self.bytes += text.len();
        self.pending.push_back(text);
        self.flush()
    }

    fn flush(&mut self) -> Result<(), &'static str> {
        // Poll only immediately available slots. Never wait for PCM, network
        // I/O or channel capacity on the input and interruption path.
        while !self.pending.is_empty() {
            let permit = match self.worker.sender.try_reserve() {
                Ok(permit) => permit,
                Err(mpsc::error::TrySendError::Full(_)) => break,
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    return Err("Speech worker stopped. Remaining text is on screen.");
                }
            };
            let text = self.pending.pop_front().unwrap();
            self.bytes -= text.len();
            permit.send(text);
        }
        Ok(())
    }
}

enum Observation {
    Tracked(Option<rt_host::WindowPin>),
    Windows(rt_host::WindowSession),
    Controls(rt_host::WindowControls),
}

struct Operation {
    id: u64,
    wire_id: u64,
    action: Action,
    early: bool,
    start: Instant,
    work: Option<JoinHandle<()>>,
    cancelled: Arc<AtomicBool>,
    destination: Option<Box<rt_host::Insertion>>,
    press: Option<Box<rt_host::WindowPress>>,
    sharing: bool,
    file: Option<Box<rt_host::DesktopFile>>,
    frame: Option<String>,
    point: point::Stage,
    // Only a successful, explicitly requested launch can unlock one placement.
    placement: Option<(rt_protocol::App, rt_protocol::Layout)>,
}
impl Drop for Operation {
    fn drop(&mut self) {
        self.cancelled.store(true, Ordering::Release);
        if let Some(work) = &self.work {
            work.abort()
        }
    }
}
impl Operation {
    fn next_wire_id() -> Option<u64> {
        static NEXT_WIRE_ID: AtomicU64 = AtomicU64::new(1);
        NEXT_WIRE_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                (n < (1 << 53)).then_some(n + 1)
            })
            .ok()
    }
    fn expired(&self) -> bool {
        self.start.elapsed() >= Duration::from_secs(45)
            || self.point.expired()
            || self.press.as_ref().is_some_and(|p| p.remaining().is_zero())
    }
    fn update(&self, status: &str, detail: &str) -> Value {
        let action = match &self.action {
            Action::Point { .. } if self.point.is_press() => json!({"kind":"press_visual"}),
            Action::ActivateControl { app, .. } | Action::PressNamedControl { app, .. } => {
                json!({"kind":"activate_control","app":app})
            }
            other => json!(other),
        };
        json!({"type":"action","id":self.wire_id,"action":action,"early":self.early,
            "status":status,"detail":detail,"ms":self.start.elapsed().as_millis()})
    }
}

struct EarlyChrome {
    id: u64,
    wire: u64,
    mode: rt_protocol::ChromeMode,
    // The final may drop the question before the native call returns.
    // Keep the foreground operation pending until the real receipt.
    foreground: Option<u64>,
    result: Option<(Result<String, String>, u64)>,
}

#[derive(Default)]
struct Turn {
    // Tracks partial ingress separately from any work left after finalization.
    input: String,
    output: String,
    results: Vec<Value>,
    typed: bool,
    voice: bool,
    finalized: bool,
    local: Option<local::Query>,
    forecast: Option<local::Forecast>,
    waiting: Option<Instant>,
    first_audio: bool,
    speech_failed: bool,
    first_action: bool,
    chrome_lead: Option<crate::parallel::ChromeLead>,
    private_chrome_lead: Option<chrome::Observation>,
    creation: chrome::CreationHistory,
    // A malformed search can already contain a sender. Keeping it local
    // is independent of recognizing a valid Chrome activation prefix.
    mail_private: bool,
    mail_context: bool,
    mail_revised: bool,
    early_chrome: Option<EarlyChrome>,
    question_only: bool,
    withhold_speculation: bool,
    launch_fragment: bool,
    decode_cutoff: Option<usize>,
    reply_changed: bool,
    inspected: Option<rt_protocol::App>,
}

#[derive(Default, Debug, PartialEq)]
enum SpeechLink {
    #[default]
    Active,
    Reconnecting,
    Waiting {
        quiet: usize,
    },
}

/// Owned by the controller, independently of one cancellable ASR socket.
/// No audio may cross a reconnect, even when the TCP handshake succeeds.
#[derive(Default)]
struct Recovery {
    link: SpeechLink,
    attempts: usize,
    connected: Option<Instant>,
    deadline: Option<Instant>,
}

impl Recovery {
    const RETRIES_MS: [u64; 4] = [100, 250, 500, 1000];
    const RECOVERY_LIMIT: Duration = Duration::from_secs(12);
    const STABLE: Duration = Duration::from_secs(10);

    fn lost(&mut self, now: Instant) -> Option<Duration> {
        if self.link == SpeechLink::Active
            && self
                .connected
                .take()
                .is_some_and(|at| now.duration_since(at) >= Self::STABLE)
        {
            self.attempts = 0;
        }
        let delay = Duration::from_millis(*Self::RETRIES_MS.get(self.attempts)?);
        let end = *self.deadline.get_or_insert(now + Self::RECOVERY_LIMIT);
        if now + delay >= end {
            return None;
        }
        self.attempts += 1;
        self.link = SpeechLink::Reconnecting;
        Some(delay)
    }

    fn opened(&mut self, now: Instant) -> bool {
        self.connected = Some(now);
        if self.link == SpeechLink::Reconnecting {
            self.link = SpeechLink::Waiting { quiet: 0 };
            return true;
        }
        false
    }

    fn pause(&mut self, silent: bool) -> bool {
        let SpeechLink::Waiting { quiet } = &mut self.link else {
            return false;
        };
        *quiet = if silent { *quiet + 1 } else { 0 };
        if *quiet < 600 / rt_engine::vad::FRAME_MS {
            return false;
        }
        self.link = SpeechLink::Active;
        self.deadline = None;
        true
    }
}

struct Session {
    cfg: Arc<Config>,
    engine: Engine,
    tx: Sender<Event>,
    outbound: Sender<Message>,
    disconnected: bool,
    heartbeat: Arc<Heartbeat>,
    // Internal HTTP sequence and the receipt for this one delivery.
    awaiting_stop: Option<(u64, String)>,
    clock: Instant,
    started: Instant,
    asr_generation: u64,
    speech_generation: u64,
    vad: Vad,
    playback: feedback::Playback,
    recovery: Recovery,
    mic_request: u64,
    prepared: Option<realtime::PreparedMic>,
    mic: Option<Worker<Audio>>,
    tts: bool,
    speech: Option<SpeechWorker>,
    plan: Option<(u64, JoinHandle<()>)>,
    active: Option<Operation>,
    parallel: Option<Operation>,
    mail: Option<local::Mail>,
    pending_city: Option<(Instant, crate::weather::When)>,
    pins: tracking::Pins<rt_host::WindowPin>,
    windows: rt_host::WindowSession,
    controls: Option<rt_host::WindowControls>,
    history: Vec<Value>,
    turn: Turn,
}
impl Drop for Session {
    fn drop(&mut self) {
        self.active.take();
        self.parallel.take();
        self.cancel_plan();
        rt_host::clear_controls();
    }
}

impl Session {
    fn new(cfg: Arc<Config>, tx: Sender<Event>, outbound: Sender<Message>) -> Self {
        Self {
            engine: Engine::new(cfg.chat.is_some())
                .with_live_guidance(cfg.live)
                .with_available_tools(cfg.mac_app(), cfg.screen_review(), cfg.forecasts)
                .with_launch_guidance(cfg.limited),
            cfg,
            tx,
            outbound,
            disconnected: false,
            heartbeat: Arc::default(),
            awaiting_stop: None,
            clock: Instant::now(),
            started: Instant::now(),
            asr_generation: 0,
            speech_generation: 0,
            vad: Vad::default(),
            playback: feedback::Playback::default(),
            recovery: Recovery::default(),
            mic_request: 0,
            prepared: None,
            mic: None,
            tts: false,
            speech: None,
            plan: None,
            active: None,
            parallel: None,
            mail: None,
            pending_city: None,
            pins: tracking::Pins::default(),
            windows: rt_host::WindowSession::default(),
            controls: None,
            history: Vec::new(),
            turn: Turn::default(),
        }
    }
}

pub async fn run(
    socket: WebSocket,
    cfg: Arc<Config>,
    mut emergency: tokio::sync::watch::Receiver<u64>,
) {
    let (mut sink, mut stream) = socket.split();
    let (tx, mut events) = mpsc::channel(64);
    let (outbound, mut output) = mpsc::channel(96);
    let lifetime = cfg.lifetime.clone();
    let mut snapshots = cfg.tasks.as_ref().map(tasks::Tasks::snapshots);
    let mut task_status = cfg.tasks.as_ref().and_then(tasks::Tasks::status);
    let mut inference = cfg.inference.clone();
    let mut s = Session::new(cfg, tx, outbound);
    let heartbeat = s.heartbeat.clone();
    let mut writer = s.cfg.lifetime.spawn(async move {
        while let Some(frame) = output.recv().await {
            if lifetime.revoked() || heartbeat.expired() || sink.send(frame).await.is_err() {
                return;
            }
        }
    });
    let mut ready = json!({"type":"ready","heartbeat":true,"platform":std::env::consts::OS,"live":s.cfg.live,"limited":s.cfg.limited,"local_asr":s.cfg.local_asr(),
        "remote":s.cfg.remote,"tasks":s.cfg.tasks.is_some(),"server_tasks":task_status.is_some(),"voice":s.has_asr(),"tts":s.cfg.key.is_some() || s.cfg.piper.is_some(),"agent":s.cfg.chat.is_some(),
        "model":s.cfg.chat.as_ref().map(|m|crate::pipeline::identifier(&m.model)).unwrap_or("Local commands"),
        "api_voice":!s.cfg.remote && s.cfg.key.is_some() && s.cfg.piper.is_none(),
        "screen_review":s.cfg.screen_review(),"gmail_search":s.cfg.bundled_mac(),
        "visual_buttons":s.cfg.screen_review() && !s.cfg.limited && s.cfg.remote && s.cfg.chat.as_ref().is_some_and(model::Planner::can_point),
        "forecasts":s.cfg.forecasts,"pipeline":s.cfg.pipeline()});
    if s.cfg.remote {
        ready["mic_prepare"] = json!(true);
    }
    if s.cfg.voice_quiet_gate {
        ready["voice_quiet_gate_ms"] = json!(rt_engine::VOICE_QUIET_GATE_MS);
    }
    s.emit(ready);
    if let Some(rx) = &mut snapshots {
        s.emit(rx.event());
    }
    if let Some(rx) = &mut task_status {
        s.emit(json!({"type":"task_status","state":*rx.borrow_and_update()}));
    }
    if let Some(rx) = &mut inference {
        s.emit(rx.borrow_and_update().event());
    }
    let mut time = tokio::time::interval(Duration::from_millis(16));
    time.set_missed_tick_behavior(MissedTickBehavior::Skip);
    while s.controller_live() {
        tokio::select! {
            biased;
            _ = emergency.changed() => {
                let id = *emergency.borrow_and_update();
                s.native_stop(id);
            },
            _ = &mut writer => break,
            _ = time.tick() => s.tick(),
            update = async { inference.as_mut().unwrap().changed().await }, if inference.is_some() => {
                if update.is_err() {
                    inference = None;
                } else {
                    s.emit(inference.as_mut().unwrap().borrow_and_update().event());
                }
            },
            update = async { task_status.as_mut().unwrap().changed().await }, if task_status.is_some() => {
                if update.is_err() {
                    task_status = None;
                    s.emit(json!({"type":"task_status","state":"disabled"}));
                } else {
                    s.emit(json!({"type":"task_status","state":*task_status.as_mut().unwrap().borrow_and_update()}));
                }
            },
            update = async { snapshots.as_mut().unwrap().changed().await }, if snapshots.is_some() => {
                if update.is_err() {
                    snapshots = None;
                    s.error("Task store unavailable. Background processing stopped.");
                } else {
                    s.emit(snapshots.as_mut().unwrap().event());
                }
            },
            // A buffered Stop or disconnect takes priority over a host
            // result that might dispatch the next pending mutation.
            message = stream.next() => match message {
                Some(Ok(Message::Text(raw))) => match serde_json::from_str(&raw) {
                    Ok(command) => s.client(command),
                    Err(_) => s.error("Invalid client message."),
                },
                Some(Ok(Message::Binary(frame))) => {
                    if s.awaiting_stop.is_none() {
                        s.frame(&frame)
                    }
                },
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => (),
                _ => break,
            },
            Some(event) = events.recv() => s.handle(event),
        }
    }
    writer.abort();
}

impl Session {
    fn controller_live(&mut self) -> bool {
        if self.disconnected || self.cfg.lifetime.revoked() {
            return false;
        }
        if self.heartbeat.expired() {
            self.disconnect();
            return false;
        }
        true
    }

    fn disconnect(&mut self) {
        self.disconnected = true;
        self.pins = tracking::Pins::default();
        self.active.take();
        self.parallel.take();
        self.mail.take();
        self.turn.forecast.take();
        self.cancel_plan();
        self.prepared = None;
        self.mic = None;
        self.speech = None;
    }

    fn send(&mut self, frame: Message) {
        if self.controller_live() && self.outbound.try_send(frame).is_err() {
            self.disconnect();
        }
    }

    fn emit(&mut self, value: Value) {
        self.send(Message::Text(value.to_string().into()));
    }
    fn error(&mut self, message: &str) {
        self.emit(json!({"type":"error","message":message}));
    }
    fn state(&mut self, state: &str) {
        self.emit(json!({"type":"state","state":state}));
    }
    fn rest(&mut self) {
        self.state(if self.mic.is_some() {
            "listening"
        } else {
            "idle"
        });
    }
    fn metric(&mut self, label: &str) {
        self.emit(json!({"type":"metric","label":label,"ms":self.started.elapsed().as_millis()}));
    }
    fn tick(&mut self) {
        if !self.controller_live() {
            return;
        }
        self.pins.expire();
        if self
            .recovery
            .deadline
            .is_some_and(|end| Instant::now() >= end)
        {
            self.fail_mic("Speech did not recover. Check the server and start the mic again.");
            return;
        }
        // Model completion does not imply speech completion. Continue
        // draining until cancellation or the last queued phrase.
        if let Some(worker) = &mut self.speech {
            if let Err(error) = worker.flush() {
                self.fail_voice(error);
            }
        }
        if std::mem::take(&mut self.turn.reply_changed) {
            self.emit(json!({"type":"reply","text":self.turn.output,"final":false}));
        }
        if self
            .turn
            .waiting
            .is_some_and(|t| t.elapsed() > Duration::from_secs(8))
        {
            self.fail_mic("Speech completion timed out. Start the mic to reconnect.");
        }
        if self
            .controls
            .as_ref()
            .is_some_and(rt_host::WindowControls::expired)
        {
            self.controls = None;
            if self.active.as_ref().is_some_and(|op| op.sharing) {
                self.finish_action(
                    Err("Controls expired. Inspect the window again.".into()),
                    true,
                );
            }
        }
        if self
            .active
            .as_ref()
            .is_some_and(|op| op.work.is_none() && op.expired())
        {
            self.finish_action(Err("Approval expired.".into()), true);
        }
        self.expire_mail();
        self.drive(Input::Tick);
    }

    // A selected event can reach admission before the Stop watch is polled.
    // Order admission against the HTTP handler. Never hold this lock while
    // spawning a task, publishing a result or awaiting a worker.
    fn stop_pending(&self) -> bool {
        self.awaiting_stop.is_some() || self.cfg.controller.lock().unwrap().pending.is_some()
    }

    fn task(&mut self, command: TaskCommand) {
        if !self.controller_live() {
            return;
        }
        // Serialize a nonblocking queue insertion with Stop. Cancelling an
        // existing job remains legal throughout the input barrier.
        let guard = if matches!(command, TaskCommand::Cancel { .. }) {
            None
        } else {
            let state = self.cfg.controller.lock().unwrap();
            if self.awaiting_stop.is_some() || state.pending.is_some() {
                return;
            }
            Some(state)
        };
        let (request, revision) = command.into_request();
        let result = self
            .cfg
            .tasks
            .as_ref()
            .ok_or_else(|| "Background tasks require a configured planner.".to_string())
            .and_then(|tasks| tasks.request(request, revision));
        drop(guard);
        match result {
            Ok(reply) => {
                let tx = self.tx.clone();
                self.cfg.lifetime.spawn(async move {
                    if let Err(e) = reply
                        .await
                        .unwrap_or_else(|_| Err("Task service stopped.".into()))
                    {
                        let _ = tx.send(Event::TaskError(e)).await;
                    }
                });
            }
            Err(e) => self.error(&e),
        }
    }

    fn native_stop(&mut self, sequence: u64) {
        if !self.controller_live() {
            return;
        }
        // A delayed login can observe the same Stop as an earlier controller.
        // Require a fresh receipt before admitting input on this connection.
        let id = format!("{:032x}", rand::random::<u128>());
        self.emit(json!({"type":"native_stop","id":id}));
        self.awaiting_stop = Some((sequence, id));
        self.stop_foreground();
    }

    fn stop_foreground(&mut self) {
        self.stop_mic();
        self.drive(Input::Interrupt);
    }

    fn client(&mut self, command: Client) {
        // A receipt or approval may already be in the socket's read buffer
        // when the launcher closes. Unlike Stop, shutdown is irreversible.
        if !self.controller_live() {
            return;
        }
        match command {
            // Keep the connection alive across native Stop. Only AckStop
            // can release its input barrier or acknowledge the HTTP request.
            Client::Heartbeat { id } => {
                if self.heartbeat.renew(Instant::now()) {
                    self.emit(json!({"type":"heartbeat","id":id}));
                } else {
                    self.disconnect();
                }
            }
            Client::AckStop { id } => {
                if let Some((sequence, receipt)) = &self.awaiting_stop {
                    if receipt == &id && self.cfg.controller.lock().unwrap().acknowledge(*sequence)
                    {
                        self.awaiting_stop = None;
                    }
                }
            }
            // Preferences and cancelling a worker remain valid across Stop.
            Client::Tts { enabled } => {
                self.tts = enabled && (self.cfg.key.is_some() || self.cfg.piper.is_some());
                if !self.tts {
                    self.drop_voice();
                }
            }
            Client::Task(request @ TaskCommand::Cancel { .. }) => self.task(request),
            _ if self.awaiting_stop.is_some() => (),
            Client::Task(request) => self.task(request),
            Client::Stop => self.stop_foreground(),
            Client::MicPrepare { id } => {
                if self.cfg.remote
                    && self.mic.is_none()
                    && id > self.mic_request
                    && id < (1 << 53)
                    && !self.stop_pending()
                {
                    self.mic_request = id;
                    self.prepared = None;
                    self.prepared = Some(realtime::PreparedMic::new(self.cfg.clone()));
                }
            }
            Client::MicCancel { id } => {
                if id == self.mic_request {
                    self.prepared = None;
                }
            }
            Client::MicStart { id } => {
                if id == self.mic_request && !self.stop_pending() {
                    if let Some(prepared) = self.prepared.take() {
                        self.enable_mic(Some(prepared));
                    }
                }
            }
            Client::Mic { enabled: true } => {
                self.prepared = None;
                self.enable_mic(None);
            }
            Client::Mic { enabled: false } => {
                self.stop_mic();
                if self.turn.voice {
                    self.drive(Input::Interrupt)
                }
                self.rest();
            }
            Client::Text { text, done } => {
                self.prepared = None;
                if self.mic.is_some() {
                    self.stop_mic()
                }
                if !self.turn.typed {
                    self.drive(Input::SpeechStart);
                    self.turn.typed = true;
                }
                self.transcript(text, done);
            }
            Client::Approve { id, allow } => {
                if self.mail.as_ref().is_some_and(|m| m.id == id) {
                    self.review_mail(allow);
                    return;
                }
                if self
                    .active
                    .as_ref()
                    .is_some_and(|op| op.wire_id == id && op.work.is_none())
                {
                    if self.active.as_ref().is_some_and(Operation::expired) {
                        self.finish_action(Err("Approval expired.".into()), true)
                    } else if allow {
                        if self
                            .active
                            .as_ref()
                            .is_some_and(|op| matches!(op.action, Action::Point { .. }))
                        {
                            self.advance_point()
                        } else if self
                            .active
                            .as_ref()
                            .is_some_and(|op| matches!(op.action, Action::Look { .. }))
                        {
                            self.run_vision()
                        } else if self.active.as_ref().is_some_and(|op| op.sharing) {
                            self.choose_control()
                        } else {
                            self.dispatch()
                        }
                    } else {
                        self.finish_action(Err("Declined.".into()), true)
                    }
                }
            }
        }
    }

    fn handle(&mut self, event: Event) {
        if !self.controller_live() {
            return;
        }
        match event {
            Event::LocalAnswer {
                id,
                text,
                speech,
                available,
            } if !self.stop_pending() => {
                self.complete_forecast(id, text, speech, available);
            }
            Event::MailOpened { id, result } if !self.stop_pending() => {
                self.complete_mail(id, result);
            }
            // A hypothesis can already be queued when the local VAD
            // seals the turn, before the remote worker sees its commit.
            Event::PrivatePartial {
                generation,
                text,
                decoded_samples,
            } if generation == self.asr_generation
                && self.cfg.remote
                && self.recovery.link == SpeechLink::Active
                && self.turn.voice
                && self.turn.waiting.is_none() =>
            {
                // Scope the cursor to this one original hypothesis. Derived
                // commands, later ticks and legacy events never inherit it.
                self.turn.decode_cutoff = Some(decoded_samples);
                self.transcript(text, false);
                self.turn.decode_cutoff = None;
            }
            Event::Transcript {
                generation,
                text,
                done,
            } if generation == self.asr_generation
                && self.recovery.link == SpeechLink::Active
                && self.turn.voice
                && (done || !self.cfg.remote || self.turn.waiting.is_none()) =>
            {
                self.transcript(text, done)
            }
            Event::MicError { generation, error } if generation == self.asr_generation => {
                self.fail_mic(&error)
            }
            Event::MicLost { generation }
                if generation == self.asr_generation && self.mic.is_some() =>
            {
                self.recover_mic();
            }
            Event::MicReady { generation }
                if generation == self.asr_generation && self.mic.is_some() =>
            {
                if self.recovery.opened(Instant::now()) {
                    self.vad.reset();
                    self.emit(json!({"type":"speech_link","state":"waiting"}));
                }
            }
            Event::Speech { generation, chunk }
                if generation == self.speech_generation && self.tts =>
            {
                if !self.turn.first_audio {
                    self.turn.first_audio = true;
                    self.metric("First audio");
                }
                if self.mic.is_some() {
                    self.playback.sent(&chunk, Instant::now());
                }
                self.send(Message::Binary(chunk.into()));
            }
            Event::SpeechError { generation, error } if generation == self.speech_generation => {
                self.fail_voice(&error);
            }
            // Never present a planner's simulated success as host evidence.
            // Preserve tool rounds, but summarize preview work locally.
            Event::Model(Input::ModelText { .. })
                if self.turn.inspected.is_some()
                    || (!self.cfg.live && !self.turn.results.is_empty()) => {}
            // A planner that has seen untrusted window labels loses all
            // authority except proposing one user-reviewed press.
            Event::Model(Input::ModelDone { id, calls }) => {
                if approved_sequence(self.turn.inspected, &calls) {
                    self.drive(Input::ModelDone { id, calls });
                } else {
                    self.drive(Input::ModelError{id,error:"Invalid action sequence. Inspect controls before proposing one activation.".into()});
                }
            }
            Event::Model(input) => self.drive(input),
            Event::TaskError(error) => self.error(&error),
            Event::Point { wire_id, result } => self.review_point(wire_id, result),
            Event::Frame { id, result }
                if self.active.as_ref().is_some_and(|op| {
                    op.id == id
                        && op.work.is_some()
                        && op.frame.is_none()
                        && matches!(op.action, Action::Look { .. })
                        && !op.cancelled.load(Ordering::Acquire)
                }) && self.cfg.live
                    && !self.stop_pending() =>
            {
                self.review_frame(result)
            }
            Event::Destination { id, result }
                if self
                    .active
                    .as_ref()
                    .is_some_and(|op| op.id == id && op.work.is_some())
                    && !self.stop_pending() =>
            {
                let op = self.active.as_mut().unwrap();
                let detail = match (result, &op.action) {
                    (Err(error), _) => return self.finish_action(Err(error), false),
                    (Ok(Destination::File(file)), Action::DesktopFile { .. }) => {
                        let detail = file.description();
                        op.file = Some(file);
                        detail
                    }
                    (Ok(Destination::Insertion(target)), Action::TypeText { .. }) => {
                        op.destination = Some(target);
                        "Confirm this insertion at the current caret. Editing or switching documents invalidates this request.".to_owned()
                    }
                    (
                        Ok(Destination::Control { app, handle }),
                        Action::PressNamedControl { app: expected, .. },
                    ) if app == *expected => {
                        let detail = match rt_host::describe_control(app, &handle) {
                            Ok(detail) => detail,
                            Err(error) => return self.finish_action(Err(error), false),
                        };
                        // Only the retained native target can be approved. No
                        // second name lookup after the user reviews the label.
                        op.action = Action::ActivateControl { app, handle };
                        detail
                    }
                    _ => return self.finish_action(Err("Target changed.".into()), false),
                };
                op.work = None;
                op.start = Instant::now();
                let message = op.update("approval", &detail);
                self.emit(message);
            }
            Event::Controls { id, controls } if self.current_control_job(id, false) => {
                self.review_controls(controls)
            }
            Event::Selection { id, result } if self.current_control_job(id, true) => match result {
                Err(error) => self.finish_action(Err(error), false),
                Ok(number) => self.review_press(number, true),
            },
            Event::WindowResult {
                id,
                detail,
                windows,
            } if self.active.as_ref().is_some_and(|op| {
                op.id == id
                    && op.action.uses_window_session()
                    && !op.cancelled.load(Ordering::Acquire)
            }) && self.cfg.live
                && !self.stop_pending()
                && self.controller_live() =>
            {
                self.windows = windows;
                self.finish_action(Ok(detail), false)
            }
            Event::TrackedHost { id, detail, pin } => self.tracked_result(id, detail, pin),
            Event::Host { id, result }
                if self.parallel.as_ref().is_some_and(|op| op.id == id) && !self.stop_pending() =>
            {
                let op = self.parallel.take().unwrap();
                let next = op.placement.filter(|(app, _)| {
                    result.is_ok()
                        && !op.cancelled.load(Ordering::Acquire)
                        && op.action == (Action::OpenApp { app: *app })
                });
                let status = if result.is_ok() { "done" } else { "failed" };
                let wire = op.wire_id;
                let verified = result.is_ok() && !op.cancelled.load(Ordering::Acquire);
                let at = self.clock.elapsed().as_millis() as u64;
                let mut foreground = None;
                if let Some(early) = self
                    .turn
                    .early_chrome
                    .as_mut()
                    .filter(|c| c.id == id && c.wire == wire)
                {
                    let receipt = if !verified && result.is_ok() {
                        Err("The Chrome launch was interrupted.".into())
                    } else {
                        result.clone()
                    };
                    early.result = Some((receipt, at));
                    foreground = early.foreground.take();
                }
                self.emit(op.update(status, &result.unwrap_or_else(|error| error)));
                drop(op);
                if let Some(id) = foreground {
                    self.finish_early_chrome(id);
                    return;
                }
                if let Some((app, layout)) = next {
                    self.place_after_launch(app, layout, wire);
                }
                let following = self.parallel.as_ref().map(|op| op.wire_id);
                self.engine.parallel_result(wire, verified, following, at);
            }
            Event::Host { id, result } if self.active.as_ref().is_some_and(|op| op.id == id) => {
                self.finish_action(result, false)
            }
            _ => (),
        }
    }

    fn transcript(&mut self, mut text: String, done: bool) {
        // Withhold guesses over a transient before task, mail, action and
        // model routing. An empty revision still withdraws stale work. An
        // explicit Stop always takes precedence, even after a short sound.
        if self.turn.voice
            && rt_engine::stop_phrase(&text).is_none()
            && (self.vad.brief_burst() || feedback::annotation(&text))
        {
            text.clear();
        }
        if self.turn.voice && !done {
            self.vad.partial(&text);
        }
        if self.turn.input.is_empty() && !text.is_empty() {
            self.metric("First transcript")
        }
        self.turn.input.clone_from(&text);
        self.turn.withhold_speculation = false;
        self.turn.launch_fragment = self.cfg.remote
            && self.turn.voice
            && !done
            && crate::parallel::launch_fragment(&text, self.turn.launch_fragment);
        self.turn.finalized = done;
        self.emit(json!({"type":"transcript","text":text,"final":done}));
        // The scheduler owns this final even if recognition has changed
        // into a task, mail search, split question or a different command.
        // It must settle or withdraw the same move before any other route.
        if done && self.engine.pending_chrome_endpoint() {
            self.turn.typed = false;
            self.turn.voice &= !text.trim().is_empty();
            self.turn.waiting = None;
            self.pending_city = None;
            self.state("thinking");
            self.drive(Input::Transcript {
                text,
                is_final: true,
            });
            self.turn.voice = false;
            return;
        }
        // A later ASR rewrite can drop the mailbox words while retaining a
        // sender. Keep it local for this turn, including a rewritten task.
        let dictation = self.engine.is_dictation(&text);
        let mail_partial = !done && !dictation && crate::mail_intent::sensitive(&text);
        self.turn.mail_private |= mail_partial;
        let mail_lead = mail_partial
            .then(|| crate::parallel::mail_chrome_lead(&text))
            .flatten();
        self.turn.mail_context |= mail_lead.is_some();
        let mail_only = self.turn.mail_private
            && !text.trim().is_empty()
            && !(done && rt_engine::chrome_request(&text) == Some(rt_protocol::ChromeMode::Open));
        // A visual button request can contain words like "weather". Keep
        // it out of speculative chat and persisted background objectives.
        let visual = !mail_only && !dictation && rt_engine::visual_request(&text);
        let background = if visual || mail_only {
            None
        } else {
            tasks::background(&text)
        };
        if self.turn.voice && !self.stop_pending() {
            self.track_chrome(&text, done, visual || background.is_some(), mail_lead);
        }
        if done {
            self.turn.typed = false;
            // A final-only spoken Stop must still reach Interrupted as a
            // voice command. Silence and explicit background work also
            // interrupt the foreground, but should leave the mic listening.
            self.turn.voice &= !text.trim().is_empty() && background.is_none();
            self.turn.waiting = None;
            self.state("thinking");
        }
        if let Some(objective) = background {
            if done {
                self.drive(Input::Interrupt);
                self.task(TaskCommand::Submit {
                    revision: None,
                    objective: objective.to_owned(),
                });
            } else {
                // Revoke any speculative request from an earlier hypothesis.
                self.drive(Input::Transcript {
                    text: String::new(),
                    is_final: false,
                });
            }
            return;
        }
        if !visual && !self.stop_pending() && self.route_local(&text, done, mail_only) {
            if done {
                self.turn.voice = false;
            }
            return;
        }
        if !self.stop_pending() && self.route_overlap(&text, done, visual) {
            if done {
                self.turn.voice = false;
            }
            return;
        }
        self.drive(Input::Transcript {
            text,
            is_final: done,
        });
        if done {
            self.turn.voice = false;
        }
    }

    fn has_asr(&self) -> bool {
        self.cfg.key.is_some() || self.cfg.local_asr()
    }

    fn enable_mic(&mut self, prepared: Option<realtime::PreparedMic>) {
        if self.turn.typed {
            self.drive(Input::Interrupt)
        }
        if self.mic.is_none() {
            self.start_mic(prepared);
        }
        self.rest();
    }

    fn start_mic(&mut self, prepared: Option<realtime::PreparedMic>) {
        if !self.has_asr() {
            self.fail_mic("No recognizer configured.");
            return;
        }
        self.spawn_recognizer(Duration::ZERO, prepared);
        self.emit(json!({"type":"mic","enabled":true}));
    }

    fn recover_mic(&mut self) {
        // A lost speech link cannot hear a Stop. Revoke the entire foreground
        // turn, including speculation, approvals and already scheduled audio.
        // Keep the user's current microphone grant only during bounded retry.
        self.emit(json!({"type":"speech_link","state":"reconnecting"}));
        self.turn.voice = false;
        self.drive(Input::Interrupt);
        self.vad.reset();
        let Some(delay) = self.recovery.lost(Instant::now()) else {
            self.fail_mic(
                "Speech disconnected repeatedly. Check the server and start the mic again.",
            );
            return;
        };
        if self.controller_live() {
            self.spawn_recognizer(delay, None);
        }
    }

    fn spawn_recognizer(&mut self, delay: Duration, prepared: Option<realtime::PreparedMic>) {
        self.asr_generation += 1;
        let generation = self.asr_generation;
        // The cloud stream serializes commits by item. Allow one bounded
        // recognition timeout of incoming frames while a prior chunk seals.
        // A local native decoder consumes snapshots continuously instead.
        let (sender, frames) = mpsc::channel(if self.cfg.local_asr() { 96 } else { 410 });
        let tx = self.tx.clone();
        let cfg = self.cfg.clone();
        let task = self.cfg.lifetime.spawn(async move {
            if !delay.is_zero() {
                tokio::time::sleep(delay).await;
            }
            let failure = if cfg.remote {
                match realtime::remote_transcribe(cfg, generation, frames, tx.clone(), prepared)
                    .await
                {
                    Err(realtime::RemoteFailure::Lost) => Event::MicLost { generation },
                    Err(realtime::RemoteFailure::Fatal(error)) => {
                        Event::MicError { generation, error }
                    }
                    Ok(()) => return,
                }
            } else {
                match realtime::transcribe(cfg, generation, frames, tx.clone()).await {
                    Err(error) => Event::MicError { generation, error },
                    Ok(()) => return,
                }
            };
            let _ = tx.send(failure).await;
        });
        self.mic = Some(Worker { sender, task });
    }

    fn stop_mic(&mut self) {
        self.disable_mic(None);
    }

    fn disable_mic(&mut self, spoken: Option<&'static str>) {
        self.asr_generation += 1;
        self.prepared = None;
        self.mic = None;
        self.recovery = Recovery::default();
        self.vad.reset();
        self.playback = feedback::Playback::default();
        self.emit(match spoken {
            Some(phrase) => {
                json!({"type":"mic","enabled":false,"reason":"spoken_stop","phrase":phrase})
            }
            None => json!({"type":"mic","enabled":false}),
        });
    }

    fn fail_mic(&mut self, reason: &str) {
        // After an endpoint, turn.voice is false while a tool can still be
        // waiting on approval. A broken private Stop path must revoke it too.
        let interrupt = self.turn.voice || (self.cfg.remote && self.mic.is_some());
        self.stop_mic();
        if interrupt {
            self.drive(Input::Interrupt)
        }
        self.error(reason);
    }

    fn feed_mic(&mut self, audio: Audio) {
        if !self.controller_live() {
            return;
        }
        if let Some(worker) = &self.mic {
            match worker.sender.try_send(audio) {
                Ok(()) => (),
                // A terminal event is already on its way from this worker.
                // Don't turn a retryable disconnect into a queue overflow.
                Err(mpsc::error::TrySendError::Closed(_)) if self.cfg.remote => (),
                Err(_) => self.fail_mic("Speech recognition fell behind. Start the mic to retry."),
            }
        }
    }

    fn frame(&mut self, bytes: &[u8]) {
        if self.mic.is_none() || !self.controller_live() {
            return;
        }
        if bytes.len() != FRAME_SAMPLES * 2 {
            self.fail_mic("Expected 20 ms of mono 24 kHz PCM.");
            return;
        }
        if self.recovery.link == SpeechLink::Reconnecting {
            return;
        }
        let mut frame = [0i16; FRAME_SAMPLES];
        for (sample, bytes) in frame.iter_mut().zip(bytes.as_chunks::<2>().0) {
            *sample = i16::from_le_bytes(*bytes);
        }
        if matches!(self.recovery.link, SpeechLink::Waiting { .. }) {
            // A frame and the controller tick can become ready together.
            if self
                .recovery
                .deadline
                .is_some_and(|end| Instant::now() >= end)
            {
                self.fail_mic("Speech did not recover. Check the server and start the mic again.");
                return;
            }
            if self.recovery.pause(self.vad.quiet_frame(&frame)) {
                self.vad.reset();
                self.emit(json!({"type":"speech_link","state":"ready"}));
            }
            return;
        }
        let sending = self.vad.speaking();
        let playback = self.playback.filter(&mut frame, Instant::now());
        let event = self.vad.push_during_playback(&frame, playback);
        // A pause can begin and end entirely between recognition results.
        // Expire only pending evidence, never a dispatched window receipt.
        if self.turn.private_chrome_lead.is_some()
            && self
                .vad
                .active_decode_ms(self.vad.segment_samples())
                .is_none()
        {
            self.turn.private_chrome_lead = None;
        }
        if sending {
            if matches!(event, Some(VadEvent::Continue)) {
                self.feed_mic(Audio::Continue);
            }
            self.feed_mic(Audio::Pcm(frame.to_vec()));
            if self.mic.is_none() {
                return;
            }
        }
        match event {
            Some(VadEvent::Start { preroll }) => {
                // A new segment can beat the previous provider final. Replace
                // its socket so even an out-of-order commit cannot leak across.
                if self.turn.waiting.is_some() {
                    self.start_mic(None);
                }
                self.drive(Input::SpeechStart);
                self.turn.voice = true;
                self.engine.mark_voice();
                self.feed_mic(Audio::Pcm(preroll));
            }
            Some(VadEvent::End) => {
                self.turn.waiting = Some(Instant::now());
                self.feed_mic(Audio::Commit);
                self.chrome_endpoint();
            }
            Some(VadEvent::Continue) | None => (),
        }
    }

    // Only the normal local VAD endpoint can admit this one early follow-up.
    // Enqueue Commit first so a saturated or closed recognizer cannot act.
    fn chrome_endpoint(&mut self) {
        if !self.cfg.remote
            || self.cfg.limited
            || !self.turn.voice
            || self.turn.typed
            || self.turn.finalized
            || self.turn.first_action
            || self.turn.withhold_speculation
            || self.turn.waiting.is_none()
            || self.turn.early_chrome.is_some()
            || self.recovery.link != SpeechLink::Active
            || self.mic.as_ref().is_none_or(|mic| mic.sender.is_closed())
            || self.active.is_some()
            || self.parallel.is_some()
            || self.plan.is_some()
            || self.mail.is_some()
            || self.turn.forecast.is_some()
            || self.stop_pending()
            || !self.controller_live()
        {
            return;
        }
        let Some(source) = self.engine.previous_chrome_source() else {
            return;
        };
        if self.cfg.live
            && (!self.cfg.mac_app()
                || self.cfg.lifetime.host.available_permits() == 0
                || self
                    .pins
                    .chrome(source)
                    .is_none_or(rt_host::WindowPin::expired))
        {
            return;
        }
        let now = self.clock.elapsed().as_millis() as u64;
        let effects = self.engine.private_chrome_endpoint(now, &self.vad);
        self.apply_effects(effects, Some(source));
    }

    fn drop_voice(&mut self) {
        self.speech_generation += 1;
        self.speech = None;
        self.playback = feedback::Playback::default();
    }

    fn fail_voice(&mut self, message: &str) {
        // Never restart mid-answer after dropping earlier speech. Reset
        // this latch only with the rest of the turn on the next onset.
        self.turn.speech_failed = true;
        self.drop_voice();
        self.error(message);
    }

    fn prepare_voice(&mut self) {
        if self.tts && !self.turn.speech_failed && self.speech.is_none() {
            let generation = self.speech_generation;
            let (sender, phrases) = mpsc::channel(VOICE_SLOTS);
            let tx = self.tx.clone();
            let cfg = self.cfg.clone();
            let task = self.cfg.lifetime.spawn(async move {
                if let Err(error) = realtime::synthesize(cfg, generation, phrases, tx.clone()).await
                {
                    let _ = tx.send(Event::SpeechError { generation, error }).await;
                }
            });
            self.speech = Some(SpeechWorker::new(Worker { sender, task }));
        }
    }

    fn speak(&mut self, text: String) {
        self.prepare_voice();
        if let Some(worker) = &mut self.speech {
            if let Err(error) = worker.enqueue(text) {
                self.fail_voice(error);
            }
        }
    }

    fn cancel_plan(&mut self) {
        if let Some((_, task)) = self.plan.take() {
            task.abort()
        }
    }

    fn cancel_early_action(&mut self, id: u64) {
        // The engine has already retired this ID. Do not report an action
        // result or reset the turn that will dispatch the corrected request.
        if let Some(op) = self.active.take_if(|op| op.id == id && op.early) {
            // A blocking host call can outlive its async wrapper. Publish
            // cancellation before aborting it or starting a replacement.
            op.cancelled.store(true, Ordering::Release);
            let update = op.update(
                "cancelled",
                "Request changed. An action already sent to the OS may finish.",
            );
            drop(op);
            self.emit(update);
        }
    }

    fn start_parallel(&mut self, action: Action) {
        self.launch_parallel(action, false);
    }

    fn track_chrome(
        &mut self,
        text: &str,
        done: bool,
        background: bool,
        mail_lead: Option<crate::parallel::ChromeLead>,
    ) {
        use rt_protocol::ChromeMode;
        let previous = self.turn.chrome_lead.take();
        let eligible = !background
            && !self.engine.is_dictation(text)
            && rt_engine::stop_phrase(text).is_none();
        if self.cfg.remote && !done && mail_lead.is_none() {
            self.turn.creation.observe(text);
            // A guessed search noun breaks the observation pair below.
            // Other revisions block early activation for the whole turn.
            self.turn.mail_revised |= chrome::vetoed(text)
                || (self.turn.mail_context && !crate::mail_intent::interrupted_search(text));
        }
        let ordinary = eligible && !self.turn.mail_private;
        let new_window = (ordinary && self.cfg.remote && !self.cfg.limited)
            .then(|| crate::parallel::new_chrome_lead(text, self.cfg.chat.is_some()))
            .flatten();
        let lead = ordinary
            .then(|| crate::parallel::chrome_lead(text, self.cfg.chat.is_some()))
            .flatten();
        if let Some(early) = &self.turn.early_chrome {
            // A final may drop the question entirely. In that case the
            // foreground engine reuses the receipt below, never a new launch.
            let same = match early.mode {
                ChromeMode::Open => {
                    lead.is_some_and(|candidate| candidate.complete)
                        || (eligible && mail_lead.is_some_and(|candidate| candidate.complete))
                        || (eligible && done && local::confirms_mail_launch(text))
                }
                mode => {
                    new_window.is_some_and(|(now, candidate)| now == mode && candidate.complete)
                }
            };
            if !same && !(done && eligible && rt_engine::chrome_request(text) == Some(early.mode)) {
                self.withdraw_chrome();
            }
            return;
        }
        if done || self.turn.first_action || self.active.is_some() || self.parallel.is_some() {
            self.turn.private_chrome_lead = None;
            return;
        }
        let candidate = new_window
            .filter(|_| !self.turn.creation.vetoed())
            .or_else(|| {
                mail_lead
                    .filter(|_| eligible && !self.turn.mail_revised)
                    .map(|candidate| (ChromeMode::Open, candidate))
            });
        let mode = self.confirm_private_chrome(candidate).or_else(|| {
            let (now, before) = (lead.as_ref()?, previous?);
            now.extends(&before).then_some(ChromeMode::Open)
        });
        self.turn.chrome_lead = lead;
        let Some(mode) = mode else { return };
        if self.cfg.live && self.cfg.lifetime.host.available_permits() == 0 {
            return;
        }
        self.launch_parallel(Action::Chrome { mode }, true);
        if let Some(op) = &self.parallel {
            self.turn.early_chrome = Some(EarlyChrome {
                id: op.id,
                wire: op.wire_id,
                mode,
                foreground: None,
                result: None,
            });
        }
    }

    fn withdraw_chrome(&mut self) {
        let Some(early) = &mut self.turn.early_chrome else {
            return;
        };
        let detail = if early.mode == rt_protocol::ChromeMode::Pair {
            "Request changed. Chrome may have opened up to two windows. Check them before retrying."
        } else {
            "Request changed. Chrome may already have opened."
        };
        if let Some(op) = self.parallel.take_if(|op| op.id == early.id) {
            early.result = Some((Err(detail.into()), self.clock.elapsed().as_millis() as u64));
            let update = op.update("cancelled", detail);
            drop(op);
            self.emit(update);
        } else if early.mode != rt_protocol::ChromeMode::Open || self.turn.mail_private {
            // A completed creation can't be undone. A retraction must
            // invalidate its follow-up authority even if ASR oscillates.
            if let Some((receipt, _)) = &mut early.result {
                *receipt = Err(detail.into());
            }
        }
    }

    fn launch_parallel(&mut self, action: Action, early: bool) {
        if !crate::parallel::committed(&action) {
            return;
        }
        // An earlier ASR hypothesis may have already launched the same app.
        // Never retry a withdrawn or completed early action on finalization.
        // An explicit final request for a different app or Chrome mode
        // supersedes a plain activation. Keep the old receipt separate.
        let corrected = !early
            && self.turn.finalized
            && self.turn.early_chrome.is_some()
            && !matches!(
                action,
                Action::Chrome {
                    mode: rt_protocol::ChromeMode::Open
                }
            );
        if (self.turn.first_action && !corrected) || self.active.is_some() {
            if self.parallel.is_none()
                && self
                    .active
                    .as_ref()
                    .is_some_and(|op| op.action == action && op.work.is_some() && op.early)
            {
                self.parallel = self.active.take();
            }
            return;
        }
        self.spawn_parallel(action, early, None, true, None);
    }

    fn spawn_parallel(
        &mut self,
        action: Action,
        early: bool,
        placement: Option<(rt_protocol::App, rt_protocol::Layout)>,
        count_start: bool,
        source: Option<rt_engine::WindowSource>,
    ) {
        if !self.controller_live() || self.stop_pending() {
            return;
        }
        let Some(cancelled) = self.cfg.begin_operation() else {
            return;
        };
        let Some(wire_id) = Operation::next_wire_id() else {
            return self.disconnect();
        };
        // Engine IDs count up from 1. Split launches use a disjoint high
        // range so even a queued result after Stop cannot match a new job.
        let op = Operation {
            id: u64::MAX - wire_id,
            wire_id,
            action,
            early,
            start: Instant::now(),
            work: None,
            cancelled,
            destination: None,
            press: None,
            sharing: false,
            file: None,
            frame: None,
            point: point::Stage::default(),
            placement,
        };
        if self.cfg.limited && (!launch_only(&op.action) || op.placement.is_some()) {
            self.emit(op.update("failed", self.engine.launch_restriction()));
        } else if self.parallel.is_some() || self.active.is_some() {
            self.emit(op.update(
                "failed",
                "A launch is still in progress. Try again after it finishes.",
            ));
        } else {
            let target = if matches!(op.action, Action::SnapWindow { .. }) {
                tracking::Target::Follow(source)
            } else {
                tracking::Target::Direct
            };
            self.active = Some(op);
            self.dispatch_with_metrics(count_start, target);
            self.parallel = self.active.take();
        }
    }

    fn reset(&mut self) {
        if !self.turn.finalized {
            self.withdraw_chrome();
        }
        self.cancel_forecast();
        self.cancel_mail();
        self.cancel_plan();
        self.drop_voice();
        if let Some(op) = self.active.take() {
            if op.action.uses_window_controls() {
                self.controls = None;
            }
            op.cancelled.store(true, Ordering::Release);
            self.emit(op.update(
                "cancelled",
                if op.work.is_some() {
                    "Stopped waiting. An action already sent to the OS may finish."
                } else {
                    "Approval cancelled."
                },
            ));
        }
        rt_host::clear_controls();
        self.turn = Turn::default();
        self.started = Instant::now();
        self.emit(json!({"type":"clear_audio"}));
    }

    fn drive(&mut self, input: Input) {
        self.drive_at(input, self.clock.elapsed().as_millis() as u64);
    }

    fn finish_early_chrome(&mut self, id: u64) {
        if self.stop_pending() || !self.controller_live() {
            return;
        }
        let Some(early) = self.turn.early_chrome.as_mut() else {
            return;
        };
        let Some((result, at)) = early.result.take() else {
            early.foreground = Some(id);
            return;
        };
        if result.is_ok() {
            self.pins.promote_chrome(early.wire, id);
        }
        // Preserve the host timestamp, even if dictation took another
        // several seconds to commit after the early launch completed.
        self.drive_at(
            Input::ActionResult {
                id,
                ok: result.is_ok(),
                detail: result.unwrap_or_else(|error| error),
            },
            at,
        );
    }

    fn drive_at(&mut self, input: Input, now: u64) {
        // A weak launch guess can defer planning, never change desktop
        // evidence, bypass Stop, or suppress delivery of a transcript.
        if !self.controller_live()
            || (matches!(input, Input::Tick)
                && (self.turn.withhold_speculation || self.turn.launch_fragment))
        {
            return;
        }
        let committing_question = matches!(
            input,
            Input::IndependentQuestion { .. } | Input::LocalQuestion
        );
        let awaiting_move = self.engine.pending_chrome_endpoint();
        let effects = match input {
            Input::Tick if self.cfg.voice_quiet_gate => {
                self.engine.tick_with_quiet_gate(now, &self.vad)
            }
            Input::Transcript {
                text,
                is_final: false,
            } => {
                let original = self.cfg.remote
                    && self.turn.voice
                    && !self.turn.finalized
                    && !self.turn.withhold_speculation
                    && self.turn.input == text
                    && self.mic.is_some()
                    && self.turn.waiting.is_none()
                    && self.recovery.link == SpeechLink::Active
                    && self.parallel.is_none()
                    && !self.stop_pending();
                if let Some(cutoff) = self.turn.decode_cutoff.take().filter(|_| original) {
                    self.engine
                        .private_speech_partial(text, now, &self.vad, cutoff)
                } else {
                    self.engine.invalidate_chrome_endpoint();
                    self.engine.push(
                        Input::Transcript {
                            text,
                            is_final: false,
                        },
                        now,
                    )
                }
            }
            other => self.engine.push(other, now),
        };
        if committing_question {
            // bind_parallel_window only accepts the wire selected by the
            // final split. A preview that finished before the split still
            // has its original receipt, including its original timestamp.
            if let Some(early) = &self.turn.early_chrome {
                if let Some((result, at)) = &early.result {
                    self.engine
                        .parallel_result(early.wire, result.is_ok(), None, *at);
                }
            }
        }
        if awaiting_move
            && effects
                .iter()
                .any(|e| matches!(e, Effect::Reset { .. } | Effect::Error { .. }))
        {
            // A successful receipt can beat a correction or barge-in. Drop
            // its native pin too, even though the engine revoked its source.
            self.pins.forget_chrome();
        }
        self.apply_effects(effects, None);
    }

    fn apply_effects(&mut self, effects: Vec<Effect>, endpoint: Option<rt_engine::WindowSource>) {
        let mut failed = false;
        for effect in effects {
            if !self.controller_live() {
                return;
            }
            match effect {
                Effect::LocalQuestion { id } => self.local_question(id),
                Effect::Reset { .. } => {
                    self.adopt_placement();
                    // Keep a final, directly requested launch independent of
                    // the next question. Never detach an approval or a tool.
                    // An early dispatch can have since been confirmed by
                    // the final transcript. Keep its original receipt ID and
                    // early timestamp. A partial alone can never detach.
                    if self.turn.finalized
                        && self.parallel.is_none()
                        && self.active.as_ref().is_some_and(|op| {
                            op.work.is_some()
                                && !op.cancelled.load(Ordering::Acquire)
                                && match op.action {
                                    Action::Chrome { mode } => {
                                        rt_engine::chrome_request(&self.turn.input) == Some(mode)
                                    }
                                    Action::OpenApp { app } => {
                                        model::access(&self.turn.input)
                                            == model::Access::Launch(app)
                                    }
                                    _ => false,
                                }
                        })
                    {
                        if let Some(Operation {
                            action: Action::OpenApp { app },
                            start,
                            ..
                        }) = &self.active
                        {
                            // The app may still be opening. Retain its name
                            // for clarification, never a verified target.
                            let at = start.duration_since(self.clock).as_millis() as u64;
                            self.engine.hint_unverified_launch(*app, at);
                        }
                        self.parallel = self.active.take();
                    }
                    self.reset();
                    self.state("hearing");
                    // Overlap TLS and the voice handshake with incoming speech.
                    // No phrase is submitted until the scheduler commits it.
                    self.prepare_voice();
                }
                Effect::Interrupted => {
                    self.pending_city = None;
                    self.pins = tracking::Pins::default();
                    self.cancel_mail();
                    if let Some(op) = self.parallel.take() {
                        op.cancelled.store(true, Ordering::Release);
                        self.emit(op.update(
                            "cancelled",
                            "Stopped waiting. An action already sent to the OS may finish.",
                        ));
                    }
                    self.controls = None;
                    self.windows = rt_host::WindowSession::default();
                    if self.turn.voice && self.mic.is_some() {
                        self.disable_mic(rt_engine::stop_phrase(&self.turn.input));
                    }
                    self.reset();
                    self.rest();
                }
                Effect::Preview { actions } => {
                    self.emit(json!({"type":"preview","actions":actions}))
                }
                Effect::CancelPlan { id } => {
                    if self.plan.as_ref().is_some_and(|p| p.0 == id) {
                        self.cancel_plan()
                    }
                }
                Effect::CancelAction { id } => self.cancel_early_action(id),
                Effect::Plan { id, text, .. } => {
                    if self.stop_pending() {
                        return;
                    }
                    self.cancel_plan();
                    let Some(model) = self.cfg.chat.clone() else {
                        continue;
                    };
                    let access = if self.turn.question_only {
                        model::Access::Conversation
                    } else {
                        model::access(&text)
                    };
                    if let model::Access::Launch(app) = access {
                        self.engine.bind_launch(id, app);
                    }
                    let messages = if access != model::Access::Conversation {
                        model::messages(&self.history, &text, &self.turn.results, self.cfg.live)
                    } else if self.turn.question_only {
                        // This topic was checked to stand on its own. Prior
                        // desktop results and prompts stay on this device.
                        model::conversation(&[], &text)
                    } else {
                        model::conversation(&self.history, &text)
                    };
                    let tx = self.tx.clone();
                    self.metric("Model start");
                    self.plan = Some((
                        id,
                        self.cfg.lifetime.spawn(async move {
                            let input = match model.generate(id, messages, access, &tx).await {
                                Ok(calls) => Input::ModelDone { id, calls },
                                Err(error) => Input::ModelError { id, error },
                            };
                            let _ = tx.send(Event::Model(input)).await;
                        }),
                    ));
                }
                Effect::Execute { id, action, early } => {
                    if let (Action::Chrome { mode }, Some(prior)) =
                        (&action, &self.turn.early_chrome)
                    {
                        if *mode == prior.mode {
                            self.finish_early_chrome(id);
                            continue;
                        }
                        if prior.mode != rt_protocol::ChromeMode::Open {
                            self.drive(Input::ActionResult {
                                id,
                                ok: false,
                                detail: chrome::CHANGED.to_owned(),
                            });
                            continue;
                        }
                    }
                    // A model result or transcript can win select! just before
                    // /stop publishes its watch update on another thread.
                    let Some(cancelled) = self.cfg.begin_operation() else {
                        return;
                    };
                    // Engine counters restart on reconnect. An approval from a
                    // previous panel must not match a new operation. IDs remain
                    // exact JS integers, and exhaustion fails closed.
                    let Some(wire_id) = Operation::next_wire_id() else {
                        self.disconnected = true;
                        return;
                    };
                    let approval = match &action {
                        Action::Point { .. } if self.cfg.live => Some(self.point_consent()),
                        Action::Look{question} if self.cfg.live => {
                            if self.cfg.chat.as_ref().is_some_and(|p| !p.accepts_images()) {
                                Some(Err("This planner only accepts text. Choose a vision-capable planner for screen questions. No image was captured.".into()))
                            } else if question.len() > 1024 || self.cfg.chat.is_none() {
                                Some(Err("Configure a vision-capable planner and ask a short screen question.".into()))
                            } else if self.cfg.bundled_mac() && !self.cfg.screen_review() {
                                Some(Err("No screenshot taken. On macOS 14 or later, open Check setup → Screen Recording, allow this app, then quit and reopen it.".into()))
                            } else {
                                Some(Ok("Capture the main display once for local review? Check for private information. A separate approval is required to share the image.".into()))
                            }
                        }
                        Action::TypeText{..} => Some(Ok("Confirm this exact insertion.".to_string())),
                        Action::PressNamedControl {app, label, role} => {
                            Some(Ok(format!("Preview only. Requested {app:?} · {} “{label}”. No controls were read.",
                                role.as_deref().unwrap_or("control"))))
                        }
                        Action::InspectUi{app} => Some(Ok(format!("Share visible control labels from {app:?} with the configured planner for this turn?"))),
                        Action::ActivateControl{app,handle} => Some(rt_host::describe_control(*app,handle)),
                        _ => None,
                    };
                    let control = match &action {
                        Action::PressControl { number } => Some(*number),
                        _ => {
                            self.controls = None;
                            None
                        }
                    };
                    let op = Operation {
                        id,
                        wire_id,
                        action,
                        early,
                        start: Instant::now(),
                        work: None,
                        cancelled,
                        destination: None,
                        press: None,
                        sharing: false,
                        file: None,
                        frame: None,
                        point: point::Stage::default(),
                        placement: None,
                    };
                    let reserve = matches!(
                        op.action,
                        Action::TypeText { .. }
                            | Action::PressNamedControl { .. }
                            | Action::DesktopFile { .. }
                    );
                    let endpoint_move = endpoint.is_some()
                        && early
                        && self.engine.pending_chrome_endpoint()
                        && self.engine.placement_source(id) == endpoint
                        && matches!(
                            op.action,
                            Action::Chrome {
                                mode: rt_protocol::ChromeMode::Follow(
                                    rt_protocol::Layout::Left | rt_protocol::Layout::Right
                                )
                            }
                        );
                    let invalid_window = (endpoint.is_some() && !endpoint_move)
                        || (op.action.local_only()
                            && ((early && !endpoint_move) || !self.engine.private_input()));
                    let prohibited = self.cfg.limited && !launch_only(&op.action);
                    self.active = Some(op);
                    if prohibited {
                        let detail = self.engine.launch_restriction();
                        self.finish_action(Err(detail.into()), false);
                        continue;
                    }
                    if invalid_window {
                        self.finish_action(
                            Err("Window commands require an explicit final request.".into()),
                            true,
                        );
                        continue;
                    }
                    if let Some(number) = control.filter(|_| self.cfg.live) {
                        self.review_press(number, false);
                        continue;
                    }
                    if reserve && self.cfg.live && !early {
                        self.prepare_target();
                        continue;
                    }
                    match approval {
                        Some(Ok(detail)) if !early => {
                            self.emit(self.active.as_ref().unwrap().update("approval", &detail))
                        }
                        Some(Ok(_)) => self.finish_action(
                            Err("Sensitive commands require a final transcript.".into()),
                            true,
                        ),
                        Some(Err(e)) => self.finish_action(Err(e), false),
                        None => self.dispatch(),
                    }
                }
                Effect::Reply { text } => {
                    let first = self.turn.output.is_empty();
                    self.turn.output.push_str(&text);
                    if first {
                        self.metric("First token");
                        self.emit(json!({"type":"reply","text":self.turn.output,"final":false}));
                    } else {
                        self.turn.reply_changed = true;
                    }
                }
                Effect::Speak { text } => self.speak(text),
                Effect::Error { message } => {
                    failed = true;
                    self.error(&message);
                }
                Effect::Done if failed => {
                    // Error and Done arrive in one scheduler step. Fence late
                    // PCM and interrupt the panel's partial reply without
                    // committing it to history or turning off the microphone.
                    self.reset();
                    // Existing controllers use a final frame as their turn
                    // boundary, including after a rejected tool sequence.
                    self.emit(json!({"type":"reply","text":"","final":true,"interrupted":true}));
                    self.rest();
                }
                Effect::Done => {
                    self.turn.reply_changed = false;
                    self.turn.results.clear();
                    rt_host::clear_controls();
                    self.emit(json!({"type":"reply","text":self.turn.output,"final":true}));
                    if !self.turn.output.is_empty() && !self.engine.private_input() {
                        // Keep only completed turns. Cancelled speculative tokens
                        // and speech that never arrived do not become user history.
                        self.history.push(json!({"role":"user","content":self.turn.input.chars().take(2048).collect::<String>()}));
                        self.history.push(json!({"role":"assistant","content":self.turn.output.chars().take(2048).collect::<String>()}));
                        if self.history.len() > 12 {
                            self.history.drain(0..2);
                        }
                    }
                    self.rest();
                }
            }
        }
    }

    /// Resolve the exact control or editable target before showing consent. Waiting
    /// for the serialized host never blocks mic or Stop. A late result is
    /// fenced by its operation ID, even across immediate barge-in.
    fn prepare_target(&mut self) {
        if !self.controller_live() {
            return;
        }
        let heartbeat = self.heartbeat.clone();
        let op = self.active.as_mut().unwrap();
        let id = op.id;
        let target = op.action.clone();
        let cancel = op.cancelled.clone();
        let gate = self.cfg.lifetime.host.clone();
        let tx = self.tx.clone();
        op.work = Some(self.cfg.lifetime.spawn(async move {
            let flag = cancel.clone();
            let work = async move {
                let permit = gate
                    .acquire_owned()
                    .await
                    .map_err(|_| "Host unavailable.")?;
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    if flag.load(Ordering::Acquire) || heartbeat.expired() {
                        return Err("Operation cancelled.".into());
                    }
                    match target {
                        Action::DesktopFile { corner } => {
                            rt_host::DesktopFile::reserve(corner, &flag)
                                .map(Box::new)
                                .map(Destination::File)
                        }
                        Action::PressNamedControl { app, label, role } => {
                            rt_host::prepare_control(app, &label, role.as_deref(), &flag)
                                .map(|handle| Destination::Control { app, handle })
                        }
                        Action::TypeText { app, .. } => rt_host::prepare_insertion(app, &flag)
                            .map(Box::new)
                            .map(Destination::Insertion),
                        _ => Err("Unsupported review target.".into()),
                    }
                })
                .await
                .map_err(|_| "Desktop worker failed.")?
            };
            let result = match tokio::time::timeout(Duration::from_secs(5), work).await {
                Ok(result) => result,
                Err(_) => {
                    cancel.store(true, Ordering::Release);
                    Err("Timed out checking the target.".into())
                }
            };
            let _ = tx.send(Event::Destination { id, result }).await;
        }));
    }

    fn current_control_job(&mut self, id: u64, sharing: bool) -> bool {
        self.cfg.live
            && !self.stop_pending()
            && self.controller_live()
            && self.active.as_ref().is_some_and(|op| {
                op.id == id
                    && op.sharing == sharing
                    && op.work.is_some()
                    && matches!(op.action, Action::InspectWindow { .. })
                    && !op.cancelled.load(Ordering::Acquire)
            })
    }

    fn review_controls(&mut self, controls: rt_host::WindowControls) {
        let op = self.active.as_mut().unwrap();
        let summary = controls.summary();
        if !matches!(op.action, Action::InspectWindow { goal: Some(_), .. }) {
            self.controls = Some(controls);
            return self.finish_action(Ok(summary), false);
        }
        if !controls.has_choices() {
            return self.finish_action(Err(summary), false);
        }
        let Some(model) = self.cfg.chat.as_ref() else {
            return self.finish_action(
                Err(
                    "No planner configured. Inspect the window and choose a control by number."
                        .into(),
                ),
                false,
            );
        };
        op.work = None;
        op.sharing = true;
        op.start = Instant::now();
        let mut update = op.update(
            "approval",
            &format!(
                "Share the goal and these labels from {} with {} to suggest one control?",
                controls.owner(),
                model.display_label()
            ),
        );
        update["controls"] = controls.rows();
        update["owner"] = json!(controls.owner());
        self.controls = Some(controls);
        self.emit(update);
    }

    fn choose_control(&mut self) {
        if !self.controller_live() || self.stop_pending() {
            return;
        }
        let Some(op) = &mut self.active else { return };
        let Action::InspectWindow {
            goal: Some(goal), ..
        } = &op.action
        else {
            return;
        };
        if !op.sharing || op.work.is_some() || op.cancelled.load(Ordering::Acquire) {
            return;
        }
        let Some(controls) = self.controls.as_ref().filter(|c| c.has_choices()) else {
            return self.finish_action(
                Err("Controls expired. Inspect the window again.".into()),
                true,
            );
        };
        let Some(model) = self.cfg.chat.clone() else {
            return self.finish_action(Err("No planner configured.".into()), false);
        };
        let rows = controls.rows();
        let goal = goal.clone();
        let id = op.id;
        let flag = op.cancelled.clone();
        let heartbeat = self.heartbeat.clone();
        let tx = self.tx.clone();
        op.start = Instant::now();
        let update = op.update("running", "Checking which control matches your goal.");
        op.work = Some(self.cfg.lifetime.spawn(async move {
            if flag.load(Ordering::Acquire) || heartbeat.expired() {
                return;
            }
            let result = model.choose_control(goal, rows).await;
            let _ = tx.send(Event::Selection { id, result }).await;
        }));
        self.emit(update);
        self.metric("Model start");
    }

    fn review_press(&mut self, number: u8, proposed: bool) {
        let Some(controls) = self.controls.take() else {
            return self.finish_action(
                Err("Inspect the window first to get current control numbers.".into()),
                false,
            );
        };
        let press = match controls.select(number) {
            Ok(press) => press,
            Err(error) => return self.finish_action(Err(error), false),
        };
        let Some(op) = self.active.as_mut() else {
            return;
        };
        let completed = if proposed {
            let Some(next) = Operation::next_wire_id() else {
                self.disconnect();
                return;
            };
            // A repeated Allow for disclosure must never approve activation.
            let message = op.update(
                "done",
                &format!("Suggested control {number}. Review before pressing."),
            );
            op.wire_id = next;
            op.action = Action::PressControl { number };
            op.work = None;
            op.sharing = false;
            Some(message)
        } else {
            None
        };
        op.start = Instant::now();
        let mut update = op.update("approval", &press.description());
        update["remaining_ms"] = json!(press.remaining().as_millis());
        op.press = Some(Box::new(press));
        if let Some(message) = completed {
            self.emit(message);
        }
        self.emit(update);
    }

    fn run_vision(&mut self) {
        if !self.cfg.live || self.stop_pending() || !self.controller_live() {
            return;
        }
        #[cfg(all(target_os = "macos", not(test)))]
        if let Err(error) = rt_host::interactive_session() {
            return self.finish_action(Err(error), true);
        }
        let Some(planner) = self.cfg.chat.clone() else {
            return;
        };
        let Some(op) = &mut self.active else { return };
        let Action::Look { question } = &op.action else {
            return;
        };
        if op.cancelled.load(Ordering::Acquire) || op.work.is_some() {
            return;
        }
        let question = question.clone();
        let id = op.id;
        let frame = op.frame.take();
        let review = frame.is_none();
        let tx = self.tx.clone();
        let cancelled = op.cancelled.clone();
        let heartbeat = self.heartbeat.clone();
        op.work = Some(self.cfg.lifetime.spawn(async move {
            if cancelled.load(Ordering::Acquire) || heartbeat.expired() {
                return;
            }
            let event = match frame {
                Some(jpeg) => Event::Host {
                    id,
                    result: planner.look(question, jpeg).await,
                },
                None => Event::Frame {
                    id,
                    result: crate::vision::capture().await,
                },
            };
            let _ = tx.send(event).await;
        }));
        let message = op.update(
            "running",
            if review {
                "Preparing a local preview."
            } else {
                "Asking about the reviewed image."
            },
        );
        self.emit(message);
    }

    fn review_frame(&mut self, result: Result<String, String>) {
        let frame = match result {
            Ok(frame) => frame,
            Err(error) => return self.finish_action(Err(error), false),
        };
        let Some(wire_id) = Operation::next_wire_id() else {
            return self.disconnect();
        };
        let Some(planner) = self.cfg.chat.as_ref() else {
            return self.finish_action(Err("Planner unavailable.".into()), false);
        };
        let op = self.active.as_mut().unwrap();
        let captured = op.update("done", "Captured for local review.");
        op.wire_id = wire_id;
        op.work = None;
        op.start = Instant::now();
        let mut message=op.update("approval",&format!("Share this image and your question once with {}? If AI voice is on, the answer may also go to the speech provider.",planner.image_destination()));
        message["frame"] = json!(&frame);
        op.frame = Some(frame);
        self.emit(captured);
        self.emit(message);
    }

    fn dispatch(&mut self) {
        let target = self
            .active
            .as_ref()
            .and_then(|op| self.engine.placement_source(op.id))
            .map_or(tracking::Target::Direct, |key| {
                tracking::Target::Follow(Some(key))
            });
        self.dispatch_with_metrics(true, target)
    }

    fn dispatch_with_metrics(&mut self, count_start: bool, window_target: tracking::Target) {
        if !self.controller_live() {
            return;
        }
        let Some(op) = &mut self.active else { return };
        if op.cancelled.load(Ordering::Acquire) {
            return;
        }
        let target = op.destination.take();
        let file = op.file.take();
        let press = op.press.take();
        let visual = op.point.take_target();
        let action = op.action.clone();
        let id = op.id;
        let cancelled = op.cancelled.clone();
        let early = op.early;
        let running = op.update("running", "");
        self.emit(running);
        if count_start && !self.turn.first_action {
            self.turn.first_action = true;
            self.metric("First action");
        }
        if !self.controller_live() {
            return;
        }
        let heartbeat = self.heartbeat.clone();
        let gate = self.cfg.lifetime.host.clone();
        let tx = self.tx.clone();
        let live = self.cfg.live;
        // A failed refresh must never leave numbers bound to an older list.
        if matches!(action, Action::ListWindows) {
            self.windows = rt_host::WindowSession::default();
        }
        let windows = action.uses_window_session().then(|| self.windows.clone());
        if live && matches!(action, Action::MinimizeWindow { .. }) {
            // The OS may have accepted the write even if Stop overtakes
            // its receipt. Give only this operation the original list.
            self.windows = rt_host::WindowSession::default();
        }
        let tracked = (live && !self.cfg.limited && tracking::app(&action).is_some())
            .then(|| self.pins.claim(&action, window_target));
        let task = self.cfg.lifetime.spawn(async move {
            let result = if live {
                // Acquire before spawn_blocking. Move the permit into the actual
                // call so cancellation never lets two host mutations overlap.
                let flag = cancelled.clone();
                let work = async move {
                    // A missing receipt cannot be fixed by waiting for the
                    // desktop permit. In particular, never fall through to
                    // a fresh named lookup after a failed native capture.
                    let tracked = tracked.transpose()?;
                    // An early command must not sit behind a previous,
                    // cancelled host operation while the user revises it.
                    let permit = if early {
                        gate.try_acquire_owned()
                            .map_err(|_| "Desktop busy. Early action skipped.")?
                    } else {
                        gate.acquire_owned()
                            .await
                            .map_err(|_| "Host unavailable.")?
                    };
                    tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        if flag.load(Ordering::Acquire) || heartbeat.expired() {
                            return Err("Operation cancelled.".into());
                        }
                        if let Some(prior) = tracked {
                            return rt_host::execute_tracked(&action, prior, &flag)
                                .map(|(detail, pin)| (detail, Some(Observation::Tracked(pin))));
                        }
                        if let Some(windows) = windows {
                            if let Action::InspectWindow { target, .. } = &action {
                                let controls = windows.inspect(target, &flag)?;
                                return Ok((
                                    controls.summary(),
                                    Some(Observation::Controls(controls)),
                                ));
                            }
                            if let Action::PressControl { .. } = &action {
                                let press = press.ok_or("No reviewed control.")?;
                                return press.activate(&flag).map(|detail| (detail, None));
                            }
                            return windows.execute(&action, &flag).map(|(detail, state)| {
                                (detail, Some(Observation::Windows(state)))
                            });
                        }
                        if matches!(action, Action::Point { .. }) {
                            visual.ok_or("No reviewed visual target.")?.activate(&flag)
                        } else if matches!(action, Action::DesktopFile { .. }) {
                            file.ok_or("File was not reviewed.")?.open(&flag)
                        } else if matches!(action, Action::TypeText { .. }) {
                            let target = target.ok_or("Insertion point was not verified.")?;
                            rt_host::insert_approved(&action, *target, &flag)
                        } else {
                            rt_host::execute_cancellable(&action, &flag)
                        }
                        .map(|detail| (detail, None))
                    })
                    .await
                    .map_err(|_| "Desktop worker failed.")?
                };
                match tokio::time::timeout(Duration::from_secs(10), work).await {
                    Ok(result) => result,
                    Err(_) => {
                        cancelled.store(true, Ordering::Release);
                        Err("Desktop did not respond. Check the app before retrying.".into())
                    }
                }
            } else {
                Ok(("Preview only. No desktop changes.".into(), None))
            };
            let event = match result {
                Ok((detail, Some(Observation::Tracked(pin)))) => {
                    Event::TrackedHost { id, detail, pin }
                }
                Ok((_, Some(Observation::Controls(controls)))) => Event::Controls { id, controls },
                Ok((detail, Some(Observation::Windows(windows)))) => Event::WindowResult {
                    id,
                    detail,
                    windows,
                },
                other => Event::Host {
                    id,
                    result: other.map(|(detail, _)| detail),
                },
            };
            let _ = tx.send(event).await;
        });
        let active = self.active.as_mut().unwrap();
        active.start = Instant::now();
        active.work = Some(task);
    }

    fn finish_action(&mut self, result: Result<String, String>, cancelled: bool) {
        if !self.controller_live() || self.stop_pending() {
            return;
        }
        let Some(op) = self.active.take() else { return };
        let ok = result.is_ok();
        let raw = result.unwrap_or_else(|e| e);
        let detail = match &op.action {
            Action::InspectUi { app } if ok && self.cfg.live => {
                self.turn.inspected = Some(*app);
                rt_host::summarize_inspection(&raw)
            }
            _ => raw.clone(),
        };
        let mut update = op.update(
            if cancelled {
                "cancelled"
            } else if ok {
                "done"
            } else {
                "failed"
            },
            &detail,
        );
        if self.cfg.live && ok && matches!(op.action, Action::ListWindows) {
            update["windows"] = self.windows.rows();
        }
        if op.action.uses_window_controls() {
            if ok && matches!(op.action, Action::InspectWindow { goal: None, .. }) {
                if let Some(controls) = &self.controls {
                    update["owner"] = json!(controls.owner());
                    update["controls"] = controls.rows();
                }
            } else {
                self.controls = None;
            }
        }
        self.emit(update);
        // A partial can finish moving a window before the final grammar
        // marks the turn private. Keep that receipt out of speculation, too.
        let early_move =
            self.cfg.live && op.early && matches!(op.action, Action::SnapWindow { .. });
        if !early_move && !self.engine.private_input() && !op.action.local_only() {
            self.turn
                .results
                .push(json!({"action":op.action,"result":{"ok":ok,"detail":raw}}));
        }
        self.drive(Input::ActionResult {
            id: op.id,
            ok,
            detail,
        });
    }
}

#[cfg(test)]
pub(crate) fn valid_task(data: &Value) -> bool {
    matches!(
        serde_json::from_value::<Client>(data.clone()),
        Ok(Client::Task(_))
    )
}

fn launch_only(action: &Action) -> bool {
    matches!(
        action,
        Action::OpenApp { .. }
            | Action::Chrome {
                mode: rt_protocol::ChromeMode::Open
            }
            | Action::ListWindows
            | Action::DescribeDesktop
            | Action::Look { .. }
    )
}

fn approved_sequence(inspected: Option<rt_protocol::App>, calls: &[Action]) -> bool {
    if let Some(expected) = inspected {
        return calls.is_empty()
            || matches!(calls,[Action::ActivateControl{app,..}] if *app==expected);
    }
    calls.iter().enumerate().all(|(i, call)| match call {
        action if action.local_only() => false,
        Action::InspectUi { .. } => i + 1 == calls.len(),
        Action::ActivateControl { .. } | Action::PressNamedControl { .. } => false,
        _ => true,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use rt_protocol::App;

    async fn live_fixture(
        limited: bool,
    ) -> (Session, mpsc::Receiver<Event>, mpsc::Receiver<Message>) {
        let cfg = crate::transport_tests::fixture_with_mode(false, false, true, limited).await;
        let (tx, rx) = mpsc::channel(64);
        let (outbound, out) = mpsc::channel(128);
        (Session::new(cfg, tx, outbound), rx, out)
    }
    fn ask(s: &mut Session, text: &str) {
        s.client(Client::Text {
            text: text.to_owned(),
            done: true,
        });
    }
    async fn pump(s: &mut Session, rx: &mut mpsc::Receiver<Event>) {
        s.handle(
            tokio::time::timeout(Duration::from_secs(3), rx.recv())
                .await
                .unwrap()
                .unwrap(),
        );
    }

    #[tokio::test]
    async fn stock_gateway_denies_screen_questions_before_offering_capture() {
        let server = crate::remote::Server::parse(
            "http://127.0.0.1:9041/v1",
            "fixture-token-only".into(),
            "qwen".into(),
            false,
        )
        .unwrap();
        let planner = model::Planner::via_gateway(&server, Some("prime-small-en-v1")).unwrap();
        let cfg =
            crate::transport_tests::fixture_with_planner(true, false, true, true, Some(planner))
                .await;
        let (tx, mut rx) = mpsc::channel(64);
        let (outbound, mut out) = mpsc::channel(128);
        let mut s = Session::new(cfg, tx, outbound);
        ask(&mut s, "What am I looking at?");
        assert!(s.active.is_none() && rx.try_recv().is_err());
        assert!(s.turn.output.contains("only accepts text"));
        while let Ok(Message::Text(payload)) = out.try_recv() {
            assert!(!payload.contains("approval") && !payload.contains("data:image"));
        }
    }

    // cfg(test) capture can only return the bundled OLIVE test card. The
    // production capture helper is absent from this binary.
    #[tokio::test]
    #[ignore = "opt-in billable image question against Prime Inference"]
    async fn prime_reviewed_card() {
        assert_eq!(
            std::env::var("RT_CHAT_BASE_URL").as_deref(),
            Ok("https://api.pinference.ai/api/v1")
        );
        assert_eq!(
            std::env::var("RT_CHAT_MODEL").as_deref(),
            Ok("google/gemma-4-26b-a4b-it")
        );
        let planner = model::Planner::from_env(None).unwrap().unwrap();
        reviewed_card(planner).await;
    }

    #[tokio::test]
    #[ignore = "Requires a private vision gateway over a local SSH tunnel"]
    async fn private_gpu_reviewed_card() {
        let server = crate::remote::Server::from_env(false).unwrap().unwrap();
        assert!(server.base.starts_with("http://127.0.0.1:"));
        assert_eq!(server.model, "qwen");
        assert!(matches!(
            std::env::var("RT_REMOTE_PROFILE").as_deref(),
            Ok("prime-vision-small-en-v1" | "prime-vision-base-en-v1")
        ));
        let planner = model::Planner::remote(&server).unwrap();
        assert!(planner.image_destination().contains("Qwen3-VL"));
        reviewed_card(planner).await;
    }

    async fn reviewed_card(planner: model::Planner) {
        let cfg =
            crate::transport_tests::fixture_with_planner(false, false, true, true, Some(planner))
                .await;
        let (tx, mut rx) = mpsc::channel(64);
        let (outbound, _out) = mpsc::channel(128);
        let mut s = Session::new(cfg, tx, outbound);
        ask(&mut s, "What am I looking at?");
        let capture = s.active.as_ref().unwrap().wire_id;
        s.client(Client::Approve {
            id: capture,
            allow: true,
        });
        pump(&mut s, &mut rx).await;
        let op = s.active.as_ref().unwrap();
        let id = op.wire_id;
        assert_ne!(id, capture);
        assert_eq!(
            op.frame.as_ref().unwrap(),
            &crate::vision::capture().await.unwrap()
        );
        let start = Instant::now();
        s.client(Client::Approve { id, allow: true });
        s.handle(
            tokio::time::timeout(Duration::from_secs(28), rx.recv())
                .await
                .unwrap()
                .unwrap(),
        );
        assert!(s.active.is_none() && s.history.is_empty() && s.turn.results.is_empty());
        assert!(
            s.turn.output.to_ascii_uppercase().contains("OLIVE 748"),
            "missing card code"
        );
        println!(
            "Reviewed synthetic card verified in {} ms from share to answer",
            start.elapsed().as_millis()
        );
    }

    const MIXED: &str = "hey can you open chrome and go to my email and find the last email from jeff so i can write a response.. also can you check on the weather in Texas this weekend";

    #[tokio::test]
    async fn clipped_weather_audio_cannot_guess_a_local_query_or_start_chat() {
        for is_weather in [true, false] {
            let (mut s, _out) = session().await;
            s.drive(Input::SpeechStart);
            s.turn.voice = true;
            s.engine.mark_voice();
            s.transcript("What's the way?".into(), false);
            s.clock -= Duration::from_secs(1);
            s.drive(Input::Tick);
            assert!(s.plan.is_none() && s.turn.forecast.is_none());
            let text = if is_weather {
                "What's the weather in Texas this weekend?"
            } else {
                "What's the way?"
            };
            s.transcript(text.into(), true);
            assert_eq!(s.plan.is_some(), !is_weather);
            assert_eq!(s.turn.forecast.is_some(), is_weather);
        }
    }

    #[tokio::test]
    async fn a_missing_city_accepts_one_short_lived_reply_without_a_planner() {
        for scenario in ["city", "stop", "expiry", "other"] {
            let (mut s, _rx, _out) = live_fixture(true).await;
            ask(&mut s, "What's the weather tomorrow?");
            assert_eq!(s.pending_city.unwrap().1, crate::weather::When::Tomorrow);
            match scenario {
                "stop" => s.client(Client::Stop),
                "expiry" => s.pending_city.as_mut().unwrap().0 -= Duration::from_secs(31),
                "other" => ask(&mut s, "What's two plus two?"),
                _ => {
                    s.client(Client::Text {
                        text: "San Antonio".into(),
                        done: false,
                    });
                    s.drive(Input::Tick);
                    assert!(s.plan.is_none() && s.turn.forecast.is_none());
                }
            }
            ask(&mut s, "San Antonio, Texas.");
            assert_eq!(s.turn.forecast.is_some(), scenario == "city", "{scenario}");
            assert!(s.pending_city.is_none());
            assert_eq!(s.plan.is_some(), scenario != "city");
        }
    }

    #[tokio::test]
    async fn private_routes_cover_accepted_input_and_leave_no_planner_history() {
        for prompt in [
            "Find the last email from Jeff",
            "What's the weather in Dallas?",
            "What's the weather near 123 Main Street?",
            "What's the weather around my house?",
        ] {
            for len in [prompt.len(), 8193, rt_engine::MAX_INPUT_BYTES] {
                let (mut s, _rx, _out) = live_fixture(true).await;
                let text = format!("{prompt:len$}");
                s.client(Client::Text {
                    text: text.clone(),
                    done: false,
                });
                s.drive(Input::Tick);
                assert!(s.plan.is_none());
                ask(&mut s, &text);
                assert!(s.plan.is_none() && s.engine.private_input());
                if prompt.contains("near") || prompt.contains("around") {
                    assert!(s.turn.forecast.is_none());
                }
                ask(&mut s, "Why is the sky blue?");
                assert!(s.history.is_empty() && s.plan.is_some() && s.mail.is_none());
            }
        }
    }

    #[tokio::test]
    async fn literal_dictation_and_general_questions_keep_their_own_routes() {
        for text in [
            "Type in Notes check the weather in Austin tomorrow",
            "Write into Notes: find the latest email from Jeff",
        ] {
            let (mut s, _rx, _out) = live_fixture(false).await;
            ask(&mut s, text);
            assert!(matches!(
                s.active.as_ref().map(|op| &op.action),
                Some(Action::TypeText { .. })
            ));
            assert!(s.mail.is_none() && s.turn.forecast.is_none() && s.plan.is_none());
        }
        for text in [
            "Explain how the weather in Texas is modeled",
            "What's the forecast for sales this weekend?",
        ] {
            let (mut s, _rx, _out) = live_fixture(false).await;
            ask(&mut s, text);
            assert!(s.plan.is_some() && s.turn.forecast.is_none());
        }
    }

    #[tokio::test]
    async fn a_new_turn_revokes_an_approved_search_queued_for_the_host() {
        let (mut s, _rx, _out) = live_fixture(true).await;
        let gate = s.cfg.lifetime.host.clone();
        let permit = gate.acquire().await.unwrap();
        ask(&mut s, "Find the latest email from Jeff.");
        let mail = s.mail.as_ref().unwrap();
        let flag = mail.cancelled.clone();
        s.client(Client::Approve {
            id: mail.id,
            allow: true,
        });
        tokio::task::yield_now().await;
        assert!(s.mail.as_ref().unwrap().work.is_some());
        ask(&mut s, "What is two plus two?");
        assert!(flag.load(Ordering::Acquire) && s.mail.is_none());
        drop(permit);
    }

    #[tokio::test]
    async fn early_chrome_requires_two_growing_spoken_hypotheses() {
        for (first, second) in [
            ("Open Chrome", "Open Chrome and explain gravity"),
            (
                "Open Chrome and explain gravity",
                "Open Chrome and explain gravity.",
            ),
            (
                "Open Chrome and explain gravity",
                "Open Chrome and explain gravitation",
            ),
            (
                "Open Chrome and explain gravity",
                "Launch Chrome and explain gravity today",
            ),
            (
                "Open Chrome and explain gravity",
                "Open Chrome and explain gravity if possible",
            ),
            (
                "Open Chrome and explain gravity",
                "Open Chrome and explain gravity actually stop",
            ),
            (
                "Open Chrome and explain gravity",
                "Open Chrome and explain gravity in my file",
            ),
            (
                "Open Chrome and check the weather",
                "Open Chrome and check the weather in Atlantis",
            ),
            (
                "Open Chrome and check my email",
                "Open Chrome and check my email from Jeff",
            ),
            (
                "Open a new Chrome window and explain gravity",
                "Open a new Chrome window and explain gravity today",
            ),
            (
                "Open two Chrome windows side by side and explain gravity",
                "Open two Chrome windows side by side and explain gravity today",
            ),
            (
                "Explain gravity and also open Chrome",
                "Explain gravity and also open Chrome please",
            ),
        ] {
            let (mut s, _out) = session().await;
            s.drive(Input::SpeechStart);
            s.turn.voice = true;
            s.engine.mark_voice();
            for text in [first, second] {
                s.transcript(text.into(), false);
                assert!(
                    s.parallel.is_none() && s.active.is_none() && !s.turn.first_action,
                    "{text}"
                );
            }
        }
        let (mut s, _out) = session().await;
        for text in [
            "Open Chrome and explain gravity",
            "Open Chrome and explain gravity today",
        ] {
            s.client(Client::Text {
                text: text.into(),
                done: false,
            });
        }
        assert!(s.parallel.is_none() && !s.turn.first_action);
    }

    #[tokio::test]
    async fn short_question_lead_and_unstable_spoken_suffix_have_distinct_outcomes() {
        const SKY: &str = "Open Chrome and explain why the sky is blue.";
        const COMPLETE: &str = "Open Chrome and explain why the sky is blue during the day.";
        for unstable in [false, true] {
            let (mut s, _out) = session().await;
            s.drive(Input::SpeechStart);
            s.turn.voice = true;
            s.engine.mark_voice();
            if unstable {
                // An intervening correction breaks the adjacent prefix pair.
                // Use a known synthetic correction in place of a masked word.
                for partial in [
                    SKY,
                    SKY,
                    "Open Chrome and explain why the sky is blue, wait",
                    COMPLETE,
                    COMPLETE,
                ] {
                    s.transcript(partial.into(), false);
                    assert!(s.parallel.is_none() && !s.turn.first_action);
                }
                s.transcript(COMPLETE.into(), true);
            } else {
                s.transcript("Open Chrome and explain.".into(), false);
                assert!(s.parallel.is_none());
                s.transcript(SKY.into(), false);
            }
            let op = s.parallel.as_ref().expect("one launch");
            assert_eq!(op.early, !unstable);
            assert_eq!(
                op.action,
                Action::Chrome {
                    mode: rt_protocol::ChromeMode::Open
                }
            );
        }
    }

    fn spoken_chrome(s: &mut Session) -> (u64, Arc<AtomicBool>) {
        s.drive(Input::SpeechStart);
        s.turn.voice = true;
        s.engine.mark_voice();
        s.transcript("Open Chrome, and explain gravity.".into(), false);
        assert!(s.parallel.is_none());
        s.transcript("open chrome and explain gravity in".into(), false);
        let op = s.parallel.as_ref().expect("early Chrome launch");
        assert!(op.early && !s.turn.finalized && s.turn.first_action);
        (op.id, op.cancelled.clone())
    }

    #[tokio::test]
    async fn early_chrome_final_reuses_one_receipt_and_isolates_the_question() {
        for finished in [true, false] {
            for text in [
                "Open Chrome.",
                "Open Chrome and explain gravity",
                "Open Chrome and check the weather in Texas this weekend.",
            ] {
                let (mut s, mut out) = session().await;
                let (id, _) = spoken_chrome(&mut s);
                if finished {
                    s.handle(Event::Host {
                        id,
                        result: Ok("Opened once.".into()),
                    });
                }
                s.transcript(text.into(), true);
                assert_eq!(
                    s.parallel.as_ref().map(|op| op.id),
                    (!finished).then_some(id),
                    "{text}"
                );
                if text.contains("gravity") {
                    assert!(s.turn.question_only && s.plan.is_some());
                    assert_eq!(s.turn.input, "explain gravity");
                } else if text.contains("Texas") {
                    assert!(s.turn.forecast.is_some() && s.plan.is_none());
                } else {
                    if finished {
                        assert!(s.turn.output.contains("Opened once"));
                    } else {
                        assert!(s.turn.output.is_empty());
                    }
                }
                assert!(s.active.is_none() && s.turn.results.is_empty());
                let mut running = 0;
                while let Ok(Message::Text(payload)) = out.try_recv() {
                    let msg: Value = serde_json::from_str(&payload).unwrap();
                    if msg["type"] == "action"
                        && msg["status"] == "running"
                        && msg["action"]["kind"] != "forecast"
                    {
                        assert_eq!(msg["action"]["kind"], "chrome");
                        running += 1;
                        assert_eq!(msg["early"], true);
                    }
                }
                assert_eq!(running, 1);
                s.drive(Input::SpeechStart);
                assert_eq!(s.parallel.is_some(), !finished);
                s.client(Client::Stop);
                assert!(s.parallel.is_none());
            }
        }
    }

    #[tokio::test]
    async fn early_chrome_references_require_a_real_success_in_either_order() {
        use rt_engine::WindowSource;
        use rt_protocol::{ChromeMode, Layout};
        for with_question in [false, true] {
            for order in ["early", "late", "failed", "expired", "interrupted"] {
                let (mut s, _out) = session().await;
                let (id, _) = spoken_chrome(&mut s);
                let wire = s.parallel.as_ref().unwrap().wire_id;
                let receipt = || Event::Host {
                    id,
                    result: if order == "failed" {
                        Err("Unverified launch.".into())
                    } else {
                        Ok("Opened Chrome once.".into())
                    },
                };
                if matches!(order, "early" | "expired") {
                    s.handle(receipt());
                    if order == "expired" {
                        s.clock -= Duration::from_secs(31);
                    }
                }
                let text = if with_question {
                    "Open Chrome and explain gravity"
                } else {
                    "Open Chrome."
                };
                s.transcript(text.into(), true);
                if with_question {
                    let plan = s.plan.as_ref().unwrap().0;
                    s.handle(Event::Model(Input::ModelText {
                        id: plan,
                        text: "Gravity pulls masses together.".into(),
                    }));
                    s.handle(Event::Model(Input::ModelDone {
                        id: plan,
                        calls: vec![],
                    }));
                    assert_eq!(s.turn.output, "Gravity pulls masses together.");
                }
                if order == "interrupted" {
                    s.client(Client::Stop);
                }
                if s.parallel.is_some() || order == "interrupted" {
                    s.handle(receipt());
                }
                ask(&mut s, "Move it left.");
                if matches!(order, "early" | "late") {
                    let op = s.active.as_ref().expect("Move the verified Chrome window");
                    assert_eq!(
                        op.action,
                        Action::Chrome {
                            mode: ChromeMode::Follow(Layout::Left)
                        }
                    );
                    match s.engine.placement_source(op.id) {
                        Some(WindowSource::Parallel(n)) if with_question => assert_eq!(wire, n),
                        Some(WindowSource::Foreground(_)) if !with_question => (),
                        other => panic!("wrong source {other:?} for {text}, {order}"),
                    }
                } else {
                    assert!(s.active.is_none() && s.parallel.is_none(), "{text} {order}");
                }
                s.client(Client::Stop);
            }
        }
    }

    #[tokio::test]
    async fn early_chrome_withdrawal_rejects_late_completions_and_oscillation() {
        for case in ["change", "stop", "barge", "retract"] {
            let (mut s, _out) = session().await;
            let (id, cancelled) = spoken_chrome(&mut s);
            match case {
                "barge" => s.drive(Input::SpeechStart),
                "stop" => s.client(Client::Stop),
                "retract" => s.transcript("Don't open Chrome.".into(), true),
                _ => {
                    s.transcript("Open Chrome and explain my email".into(), false);
                    for text in [
                        "Open Chrome and explain gravity",
                        "Open Chrome and explain gravity in",
                    ] {
                        s.transcript(text.into(), false);
                    }
                    s.transcript("Open Chrome.".into(), true);
                    assert!(s.turn.output.contains("Request changed"));
                }
            }
            assert!(
                cancelled.load(Ordering::Acquire) && s.parallel.is_none() && s.active.is_none(),
                "{case}"
            );
            s.handle(Event::Host {
                id,
                result: Ok("late launch".into()),
            });
            assert!(!s.turn.output.contains("late launch"));
        }
    }

    #[tokio::test]
    async fn pending_stop_suppresses_reused_chrome_result() {
        let (mut s, _out) = session().await;
        let (id, _) = spoken_chrome(&mut s);
        s.cfg.controller.lock().unwrap().pending =
            Some((1, tokio::time::Instant::now() + Duration::from_secs(1)));
        s.transcript("Open Chrome.".into(), true);
        s.handle(Event::Host {
            id,
            result: Ok("late result".into()),
        });
        assert!(s.turn.output.is_empty() && s.plan.is_none());
    }

    #[tokio::test]
    async fn early_chrome_waits_for_a_real_topic() {
        let (mut s, _out) = session().await;
        s.drive(Input::SpeechStart);
        s.turn.voice = true;
        s.engine.mark_voice();
        for text in ["Open Chrome and what is", "Open Chrome and what is the"] {
            s.transcript(text.into(), false);
            assert!(!s.turn.first_action);
        }
        s.transcript("Open Chrome and what is the password?".into(), true);
        assert!(s.parallel.is_none() && !s.turn.first_action && s.plan.is_none());
    }

    #[tokio::test]
    async fn corrected_chrome_mode_has_a_separate_final_receipt() {
        for finished in [false, true] {
            let (mut s, _out) = session().await;
            let (old, flag) = spoken_chrome(&mut s);
            if finished {
                s.handle(Event::Host {
                    id: old,
                    result: Ok("Opened once.".into()),
                });
            }
            s.transcript(
                "Open Chrome in a new window and explain gravity".into(),
                true,
            );
            assert!(flag.load(Ordering::Acquire));
            let new = s.parallel.as_ref().unwrap();
            assert_ne!(old, new.id);
            assert!(!new.early);
            assert_eq!(
                new.action,
                Action::Chrome {
                    mode: rt_protocol::ChromeMode::NewWindow
                }
            );
            s.handle(Event::Host {
                id: old,
                result: Ok("late".into()),
            });
            assert!(s.parallel.is_some() && s.plan.is_some() && s.turn.question_only);
        }
    }

    #[tokio::test]
    async fn mixed_weather_requires_an_executable_location_before_launch() {
        for tail in ["tomorrow", "near me", "near me minimize all windows"] {
            let (mut s, _out) = session().await;
            s.drive(Input::SpeechStart);
            s.turn.voice = true;
            s.engine.mark_voice();
            let first = "Open Chrome and check the weather";
            s.transcript(first.into(), false);
            let text = format!("{first} {tail}");
            s.transcript(text.clone(), false);
            s.transcript(text, true);
            assert!(
                s.parallel.is_none() && !s.turn.first_action && s.turn.forecast.is_none(),
                "{tail}"
            );
        }
    }

    #[tokio::test]
    async fn early_chrome_never_checks_a_forecast_before_final() {
        let (mut s, _out) = session().await;
        s.drive(Input::SpeechStart);
        s.turn.voice = true;
        s.engine.mark_voice();
        s.transcript("Open Chrome, also check the weather".into(), false);
        s.transcript("Open Chrome, also check the weather in Texas".into(), false);
        assert!(s.turn.forecast.is_none() && s.plan.is_none());
        let op = s.parallel.as_ref().unwrap();
        assert!(op.early);
        let id = op.id;
        s.transcript(
            "Open Chrome, also check the weather in Texas this weekend.".into(),
            true,
        );
        assert_eq!(s.parallel.as_ref().unwrap().id, id);
        assert!(s.turn.forecast.is_some() && s.plan.is_none());
    }

    #[tokio::test]
    async fn a_forecast_keeps_only_the_matching_early_launch_until_final() {
        for changed in [true, false] {
            let (mut s, _out) = session().await;
            for text in [
                "Open Calculator",
                "Open Calculator and",
                "Open Calculator and check the weath",
            ] {
                s.client(Client::Text {
                    text: text.into(),
                    done: false,
                });
            }
            let op = s.active.as_ref().unwrap();
            let id = op.wire_id;
            let cancelled = op.cancelled.clone();
            let partial = if changed {
                "Open Notes and check the weather in Dallas"
            } else {
                "Open Calculator and check the weather in Dallas"
            };
            s.client(Client::Text {
                text: partial.into(),
                done: false,
            });
            assert_eq!(cancelled.load(Ordering::Acquire), changed);
            assert!(s.turn.forecast.is_none() && s.plan.is_none());
            if !changed {
                ask(
                    &mut s,
                    "Open Calculator, also, check the weather in Dallas.",
                );
                assert_eq!(s.parallel.as_ref().unwrap().wire_id, id);
                assert!(s.turn.forecast.is_some());
            }
            s.client(Client::Stop);
            assert!(cancelled.load(Ordering::Acquire));
        }
    }

    #[tokio::test]
    async fn forecast_speaks_during_review_and_sender_stays_out_of_history() {
        // Single-thread runtime. Inject the forecast before yielding so no
        // socket, app or real audio device gets used by this test.
        let (mut s, _rx, mut out) = live_fixture(true).await;
        s.cfg.lifetime.host.close();
        let mut speech = start_speech(&mut s);
        for prefix in ["Find the last email from Jeff", MIXED] {
            s.transcript(prefix.into(), false);
            s.drive(Input::Tick);
            assert!(s.active.is_none() && s.mail.is_none() && s.plan.is_none());
        }
        s.transcript(MIXED.into(), true);
        let launch = s.parallel.as_ref().unwrap();
        assert!(!launch.early);
        assert_eq!(
            launch.action,
            Action::Chrome {
                mode: rt_protocol::ChromeMode::Open
            }
        );
        let launch_id = launch.id;
        let mail = s.mail.as_ref().unwrap().id;
        let id = s.turn.forecast.as_ref().unwrap().id;
        assert!(s.plan.is_none() && s.engine.private_input());
        let mut approvals = 0;
        while let Ok(Message::Text(payload)) = out.try_recv() {
            let e: Value = serde_json::from_str(&payload).unwrap();
            if e["status"] == "approval" {
                assert_eq!(
                    e["action"],
                    json!({"kind":"gmail_search","text":"From: Jeff"})
                );
                assert_eq!(e["id"], mail);
                approvals += 1;
            }
        }
        assert_eq!(approvals, 1);
        // A typed request already has the review panel in front of it.
        assert!(speech.try_recv().is_err());
        s.handle(Event::LocalAnswer {
            id,
            text: "Austin will be sunny. More details on screen.".into(),
            speech: Some("Austin will be sunny.".into()),
            available: true,
        });
        assert_eq!(speech.try_recv().unwrap(), "Austin will be sunny.");
        assert!(speech.try_recv().is_err());
        assert_eq!(
            s.turn.output,
            "Austin will be sunny. More details on screen."
        );
        assert!(s.history.is_empty() && s.turn.results.is_empty());
        assert!(s.mail.as_ref().unwrap().work.is_none());
        assert_eq!(s.parallel.as_ref().unwrap().id, launch_id);
        s.handle(Event::Host {
            id: launch_id,
            result: Ok("Opened once".into()),
        });
        assert!(s.parallel.is_none() && s.mail.as_ref().unwrap().work.is_none());
        s.client(Client::Approve {
            id: mail,
            allow: false,
        });
        s.client(Client::Approve {
            id: mail,
            allow: true,
        });
        assert!(s.mail.is_none());
    }

    #[tokio::test]
    async fn mail_chrome_typed_activation_requires_an_explicit_first_clause_and_valid_final() {
        for (text, launch) in [
            ("Open Chrome and find the last email from Jeff.", true),
            ("Please launch Google Chrome and find the latest email from Jeff.", true),
            ("Find the last email from Jeff.", false),
            ("Open Gmail in Chrome and find my last message from Jeff.", false),
            ("Check the weather in Texas this weekend. Also open Chrome and find the latest email from Jeff.", false),
        ] {
            let (mut s, _rx, _out) = live_fixture(true).await;
            s.cfg.lifetime.host.close();
            for draft in ["Open Chrome and go to my email", "Open Chrome and go to my email and find the last email"] {
                s.client(Client::Text {
                    text: draft.into(),
                    done: false,
                });
                assert!(s.parallel.is_none() && s.active.is_none() && s.mail.is_none());
            }
            ask(&mut s, text);
            assert_eq!(s.parallel.is_some(), launch, "{text}");
            assert!(s.mail.as_ref().unwrap().work.is_none());
            assert!(s.plan.is_none() && s.engine.private_input() && s.history.is_empty());
            s.client(Client::Stop);
            assert!(s.parallel.is_none() && s.mail.is_none());
        }
    }

    #[tokio::test]
    async fn mail_and_forecast_have_independent_cancellation_and_no_replay() {
        for scenario in [
            "decline",
            "stop",
            "barge",
            "disconnect",
            "expiry",
            "approved",
        ] {
            let (mut s, _rx, _out) = live_fixture(true).await;
            s.cfg.lifetime.host.close();
            ask(&mut s, MIXED);
            let mail = s.mail.as_ref().unwrap().id;
            let forecast = s.turn.forecast.as_ref().unwrap().id;
            let grant = || Client::Approve {
                id: mail,
                allow: true,
            };
            match scenario {
                "decline" => s.client(Client::Approve {
                    id: mail,
                    allow: false,
                }),
                "stop" => s.client(Client::Stop),
                "barge" => s.drive(Input::SpeechStart),
                "disconnect" => s.disconnect(),
                "expiry" => {
                    s.mail.as_mut().unwrap().start -= Duration::from_secs(46);
                    s.client(grant());
                }
                "approved" => {
                    s.client(grant());
                    let work = s.mail.as_ref().unwrap().work.as_ref().unwrap().id();
                    s.client(grant());
                    assert_eq!(s.mail.as_ref().unwrap().work.as_ref().unwrap().id(), work);
                    s.client(Client::Stop);
                }
                _ => unreachable!(),
            }
            s.client(grant());
            assert!(s.mail.is_none());
            s.handle(Event::MailOpened {
                id: mail,
                result: Ok("late result".into()),
            });
            s.handle(Event::LocalAnswer {
                id: forecast,
                text: "forecast".into(),
                speech: None,
                available: true,
            });
            assert!(s.turn.forecast.is_none());
            assert_eq!(
                s.turn.output,
                if matches!(scenario, "decline" | "expiry") {
                    "forecast"
                } else {
                    ""
                }
            );
            assert!(s.history.is_empty());
        }
    }

    #[tokio::test]
    async fn spoken_review_cue_is_live_only_and_stops_with_the_turn() {
        for mode in ["preview", "decline", "stop"] {
            let live = mode != "preview";
            let cfg = crate::transport_tests::fixture_with_mode(false, false, live, live).await;
            cfg.lifetime.host.close();
            let (tx, _rx) = mpsc::channel(8);
            let (outbound, mut out) = mpsc::channel(64);
            let mut s = Session::new(cfg, tx, outbound);
            let mut speech = start_speech(&mut s);
            s.turn.voice = true;
            s.engine.mark_voice();
            s.transcript(MIXED.into(), false);
            assert!(speech.try_recv().is_err() && s.mail.is_none());
            s.transcript(MIXED.into(), true);
            let id = s.turn.forecast.as_ref().unwrap().id;
            let generation = s.speech_generation;
            if live {
                let mail = s.mail.as_ref().unwrap().id;
                assert_eq!(
                    speech.try_recv().unwrap(),
                    "Review the search in the panel."
                );
                if mode == "stop" {
                    s.client(Client::Stop);
                    s.handle(Event::Speech {
                        generation,
                        chunk: vec![1, 0],
                    });
                } else {
                    s.client(Client::Approve {
                        id: mail,
                        allow: false,
                    });
                }
                s.client(Client::Approve {
                    id: mail,
                    allow: true,
                });
            }
            assert!(s.mail.is_none() && speech.try_recv().is_err());
            s.handle(Event::LocalAnswer {
                id,
                text: "Forecast details.".into(),
                speech: Some("Sunny in Austin.".into()),
                available: true,
            });
            if mode == "stop" {
                assert!(s.turn.output.is_empty() && s.parallel.is_none());
            } else {
                assert_eq!(speech.try_recv().unwrap(), "Sunny in Austin.");
                assert_eq!(s.turn.output, "Forecast details.");
            }
            assert!(speech.try_recv().is_err() && s.history.is_empty() && s.plan.is_none());
            while let Ok(frame) = out.try_recv() {
                assert!(!matches!(frame, Message::Binary(_)));
            }
        }
    }

    #[tokio::test]
    async fn spoken_forecast_can_precede_or_follow_an_independent_action() {
        for (text, mail) in [
            ("Open a new Chrome window, and while you're at it, check the weather in Texas this weekend.", false),
            ("Check the weather in Texas this weekend and also open Chrome in a new window.", false),
            ("Check the weather in Texas this weekend. Meanwhile, find the latest email from Jeff.", true),
            ("Find the latest email from Jeff and while you do that, check the weather in Texas this weekend.", true),
        ] {
            let (mut s, _rx, _out) = live_fixture(false).await;
            let gate = s.cfg.lifetime.host.clone();
            let permit = gate.acquire().await.unwrap();
            let mut speech = start_speech(&mut s);
            s.turn.voice = true;
            s.engine.mark_voice();
            s.transcript(text.into(), false);
            s.drive(Input::Tick);
            assert!(s.parallel.is_none() && s.active.is_none() && s.mail.is_none()
                    && s.turn.forecast.is_none() && s.plan.is_none(), "{text}");
            s.transcript(text.into(), true);
            assert!(s.engine.private_input() && s.plan.is_none(), "{text}");
            let id = s.turn.forecast.as_ref().expect(text).id;
            if mail {
                assert_eq!(speech.try_recv().unwrap(), "Review the search in the panel.");
            }
            assert!(speech.try_recv().is_err());
            s.handle(Event::LocalAnswer {
                id, text: "Forecast details.".into(), speech: Some("Sunny in Austin.".into()), available: true,
            });
            assert_eq!(speech.try_recv().unwrap(), "Sunny in Austin.");
            assert!(s.history.is_empty());
            assert_eq!(s.mail.is_some(), mail);
            if mail {
                assert!(s.mail.as_ref().unwrap().work.is_none() && s.parallel.is_none());
            } else {
                assert!(matches!(s.parallel.as_ref().map(|op| &op.action),
                    Some(Action::Chrome {mode: rt_protocol::ChromeMode::NewWindow})));
            }
            s.client(Client::Stop);
            assert!(s.mail.is_none() && s.parallel.is_none());
            gate.close();
            drop(permit);
        }
    }

    #[tokio::test]
    async fn local_questions_never_authorize_related_or_ambiguous_actions() {
        let (mut s, _rx, _out) = live_fixture(false).await;
        for text in [
            "Don't open Chrome and check the weather in Dallas.",
            "Open Gmail and find the last email from Jeff and delete it. Also check the weather in Texas.",
            "Open Calculator and check the forecast for a place I don't know.",
            "Check the weather in Texas and also do not open Chrome.",
            "Check the weather in Texas and while you're at it, open Chrome and minimize all windows.",
            "Find the last email from Jeff and delete it, meanwhile check the weather in Texas.",
            "Check the weather near my house and meanwhile open a new Chrome window.",
            "Find the last email from Jeff and type his email into notes.",
            "What is the weather here?",
        ] {
            ask(&mut s,text);
            assert!(s.active.is_none() && s.plan.is_none() && s.mail.is_none() && s.parallel.is_none() && s.turn.forecast.is_none(),"{text}");
            assert!(!s.turn.output.is_empty() && s.history.is_empty(),"{text}");
        }
        ask(
            &mut s,
            "Open Chrome and check the weather in Austin tomorrow.",
        );
        assert!(s.parallel.is_some() && s.turn.forecast.is_some());
        s.client(Client::Stop);
        assert!(s.parallel.is_none() && s.turn.forecast.is_none());
    }

    #[tokio::test]
    async fn reviewed_frame_is_single_use_private_and_revocable() {
        for scenario in ["share", "stop", "decline", "barge", "disconnect", "expire"] {
            let (mut s, mut rx, _out) = live_fixture(true).await;
            s.history
                .push(json!({"role":"user","content":"never submit this history"}));
            ask(&mut s, "What am I looking at?");
            let id = s.active.as_ref().unwrap().wire_id;
            assert!(s.active.as_ref().unwrap().work.is_none());
            s.client(Client::Approve { id, allow: true });
            pump(&mut s, &mut rx).await;
            let share = s.active.as_ref().unwrap().wire_id;
            assert_ne!(share, id);
            s.client(Client::Approve { id, allow: true });
            assert!(s.active.as_ref().unwrap().work.is_none());
            assert!(s.active.as_ref().unwrap().frame.is_some());
            match scenario {
                "share" => {
                    s.client(Client::Approve {
                        id: share,
                        allow: true,
                    });
                    pump(&mut s, &mut rx).await;
                    assert!(s.turn.output.contains("OLIVE 748"));
                    assert!(s.turn.output.contains("Review card"));
                }
                "stop" => s.client(Client::Stop),
                "barge" => s.drive(Input::SpeechStart),
                "disconnect" => s.disconnect(),
                "expire" => {
                    s.active.as_mut().unwrap().start -= Duration::from_secs(50);
                    s.tick();
                }
                _ => s.client(Client::Approve {
                    id: share,
                    allow: false,
                }),
            }
            s.client(Client::Approve {
                id: share,
                allow: true,
            });
            assert!(s.active.is_none());
            assert!(rx.try_recv().is_err());
            assert_eq!(s.history.len(), 1);
            assert!(s.turn.results.is_empty());
        }
    }

    #[tokio::test]
    async fn vision_rejects_incomplete_oversized_and_tool_responses() {
        let (s, _rx, _out) = live_fixture(true).await;
        for text in ["truncate", "tools", "overflow"] {
            let result = s
                .cfg
                .chat
                .as_ref()
                .unwrap()
                .look(text.into(), crate::vision::capture().await.unwrap())
                .await;
            assert!(result.is_err(), "{text} {result:?}");
        }
    }

    #[tokio::test]
    async fn conversation_finishes_with_native_lane_held_and_stop_revokes_both() {
        for combined in [true, false] {
            let (mut s, mut rx, _out) = live_fixture(false).await;
            // Hold the real semaphore the entire test. No desktop launch
            // is allowed to reach a native API, even on assertion failure.
            let gate = s.cfg.lifetime.host.clone();
            let guard = gate.clone().acquire_owned().await.unwrap();
            if combined {
                ask(&mut s, "Open Chrome and explain gravity");
            } else {
                ask(&mut s, "Open Chrome");
                ask(&mut s, "Why is Earth round?");
            }
            let op = s
                .parallel
                .as_ref()
                .expect("launch is running independently");
            let id = op.id;
            let flag = op.cancelled.clone();
            assert!(!flag.load(Ordering::Acquire));
            pump(&mut s, &mut rx).await;
            pump(&mut s, &mut rx).await;
            assert_eq!(s.turn.output, "Gravity pulls masses together.");
            assert_eq!(s.history.len(), 2);
            assert!(!json!(&s.history).to_string().contains("Chrome"));
            assert!(s.parallel.is_some());
            if combined {
                s.client(Client::Stop);
                assert!(flag.load(Ordering::Acquire));
            }
            s.handle(Event::Host {
                id,
                result: Ok("late launch".into()),
            });
            assert!(s.parallel.is_none());
            assert!(!s.turn.output.contains("launch"));
            gate.close();
            drop(guard);
        }
    }
    #[tokio::test]
    async fn missing_native_identity_cannot_become_a_fresh_lookup() {
        for path in [
            "same",
            "pronoun",
            "split",
            "already_open",
            "adopted",
            "stop",
        ] {
            let (mut s, mut rx, _out) = live_fixture(false).await;
            // No test command can acquire this gate. A fallthrough would
            // produce a different error and cannot reach the desktop.
            s.cfg.lifetime.host.close();
            let launch = "Open Calculator";
            let together = "Open Calculator and move it left";
            let mixed = "Open Calculator and move it left and explain gravity";
            let unpinned = |id| Event::TrackedHost {
                id,
                detail: "Launch verified".into(),
                pin: None,
            };
            match path {
                "same" => ask(&mut s, together),
                "split" => ask(&mut s, mixed),
                "already_open" | "adopted" => {
                    s.client(Client::Text {
                        text: launch.into(),
                        done: false,
                    });
                    s.client(Client::Text {
                        text: "Open Calculator and".into(),
                        done: false,
                    });
                }
                _ => ask(&mut s, launch),
            }
            let id = s.active.as_ref().or(s.parallel.as_ref()).unwrap().id;
            if path == "stop" {
                s.client(Client::Stop);
                s.handle(unpinned(id));
                assert!(s.active.is_none() && s.parallel.is_none());
                continue;
            }
            if path == "adopted" {
                ask(&mut s, mixed);
                assert_eq!(s.parallel.as_ref().unwrap().id, id);
            }
            s.handle(unpinned(id));
            match path {
                "pronoun" => ask(&mut s, "Move it left"),
                "already_open" => ask(&mut s, mixed),
                _ => (),
            }
            let op = s.active.as_ref().or(s.parallel.as_ref()).unwrap();
            assert!(matches!(
                op.action,
                Action::SnapWindow {
                    app: App::Calculator,
                    ..
                }
            ));
            let movement = op.id;
            assert_ne!(movement, id);
            // A late second launch result cannot satisfy the new action.
            s.handle(unpinned(id));
            let error = tokio::time::timeout(Duration::from_secs(2), async {
                while let Some(event) = rx.recv().await {
                    if let Event::Host { id, result } = event {
                        if id == movement {
                            return result.unwrap_err();
                        }
                    }
                }
                panic!("missing host result for {path}");
            })
            .await
            .unwrap();
            assert_eq!(error, rt_host::WINDOW_CHANGED_MESSAGE, "{path}");
        }
    }

    #[tokio::test]
    async fn only_a_confirmed_launch_releases_the_exact_followup() {
        for scenario in ["ok", "failure", "stop", "stop_after", "limited"] {
            let (mut s, mut rx, _out) = live_fixture(scenario == "limited").await;
            let gate = s.cfg.lifetime.host.clone();
            let _guard = gate.clone().acquire_owned().await.unwrap();
            // No live API can run even when the test unwinds.
            gate.close();
            ask(
                &mut s,
                "Open Calculator and move it left and explain gravity",
            );
            assert!(s.turn.question_only);
            assert_eq!(s.turn.input, "explain gravity");
            if scenario == "limited" {
                assert!(s.parallel.is_none() && s.active.is_none());
                continue;
            }
            let launch = s.parallel.as_ref().unwrap();
            let flag = launch.cancelled.clone();
            let id = launch.id;
            assert_eq!(
                launch.action,
                Action::OpenApp {
                    app: App::Calculator
                }
            );
            let receipt = |id| Event::Host {
                id,
                result: Ok("local only".into()),
            };
            s.handle(receipt(1));
            assert_eq!(s.parallel.as_ref().unwrap().id, id);
            if scenario == "stop" {
                s.client(Client::Stop);
                assert!(flag.load(Ordering::Acquire));
                s.handle(receipt(id));
                assert!(s.parallel.is_none() && s.plan.is_none());
                continue;
            }
            if scenario == "failure" {
                s.handle(Event::Host {
                    id,
                    result: Err("unconfirmed".into()),
                });
                assert!(s.parallel.is_none());
            } else {
                s.handle(receipt(id));
                let next = s.parallel.as_ref().unwrap();
                assert_eq!(
                    next.action,
                    Action::SnapWindow {
                        app: App::Calculator,
                        layout: rt_protocol::Layout::Left
                    }
                );
                let next_id = next.id;
                let flag = next.cancelled.clone();
                assert_ne!(id, next_id);
                s.handle(receipt(id));
                assert_eq!(s.parallel.as_ref().unwrap().id, next_id);
                if scenario == "stop_after" {
                    s.client(Client::Stop);
                    assert!(flag.load(Ordering::Acquire));
                }
                s.handle(receipt(next_id));
                assert!(s.parallel.is_none());
                if scenario == "stop_after" {
                    assert!(s.plan.is_none());
                    continue;
                }
            }
            for _ in 0..4 {
                if s.history.len() == 2 {
                    break;
                }
                pump(&mut s, &mut rx).await;
            }
            assert_eq!(s.turn.output, "Gravity pulls masses together.");
            assert_eq!(s.history.len(), 2);
            for private in ["Calculator", "local only", "unconfirmed"] {
                assert!(!json!(&s.history).to_string().contains(private));
            }
        }
    }

    #[tokio::test]
    async fn split_question_references_only_the_verified_window_on_the_next_turn() {
        use rt_protocol::Layout;
        let open = Action::OpenApp {
            app: App::Calculator,
        };
        let move_to = |layout| Action::SnapWindow {
            app: App::Calculator,
            layout,
        };
        let left = move_to(Layout::Left);
        let receipt = |id| Event::Host {
            id,
            result: Ok("verified".into()),
        };
        let answer = |s: &mut Session| {
            let id = s.plan.as_ref().unwrap().0;
            s.handle(Event::Model(Input::ModelText {
                id,
                text: "Gravity pulls masses together.".into(),
            }));
            s.handle(Event::Model(Input::ModelDone { id, calls: vec![] }));
            assert_eq!(s.turn.output, "Gravity pulls masses together.");
        };
        for (order, early) in [
            ("answer", 0),
            ("host", 0),
            ("answer", 1),
            ("host", 1),
            ("host", 2),
            ("expired", 2),
            ("failure", 1),
            ("stop", 0),
        ] {
            let (mut s, _rx, _out) = live_fixture(false).await;
            let gate = s.cfg.lifetime.host.clone();
            let _guard = gate.clone().acquire_owned().await.unwrap();
            gate.close();
            // Inject host and planner events synchronously. Even on panic the
            // closed gate prevents any real desktop operation.
            s.drive(Input::SpeechStart);
            s.turn.voice = true;
            s.engine.mark_voice();
            for (prefix, expected) in [
                ("Open Calculator", &open),
                ("Open Calculator and move it left", &left),
            ]
            .into_iter()
            .take(early)
            {
                s.transcript(prefix.into(), false);
                s.transcript(format!("{prefix} and"), false);
                let op = s.active.as_ref().unwrap();
                assert!(op.early);
                assert_eq!(&op.action, expected);
                let id = op.id;
                s.handle(receipt(id));
            }
            s.transcript(
                "Open Calculator and move it left and explain gravity".into(),
                true,
            );
            assert!(s.turn.question_only && s.active.is_none());
            if order != "host" {
                answer(&mut s);
            }
            if early == 0 {
                let op = s.parallel.as_ref().unwrap();
                assert_eq!(op.action, open);
                let id = op.id;
                s.handle(receipt(id));
            }
            if early < 2 {
                let op = s.parallel.as_ref().unwrap();
                assert_eq!(op.action, left);
                let id = op.id;
                if order == "stop" {
                    let flag = op.cancelled.clone();
                    s.client(Client::Stop);
                    assert!(flag.load(Ordering::Acquire));
                } else if order == "failure" {
                    s.handle(Event::Host {
                        id,
                        result: Err("unconfirmed".into()),
                    });
                }
                // In the failure and Stop cases this success is stale.
                s.handle(receipt(id));
            }
            assert!(s.active.is_none() && s.parallel.is_none());
            if order == "host" {
                answer(&mut s);
            } else if order == "expired" {
                s.clock -= Duration::from_secs(31);
            }
            ask(&mut s, "Move it to the top right.");
            assert!(s.parallel.is_none() && s.plan.is_none());
            if matches!(order, "answer" | "host") {
                let op = s.active.as_ref().unwrap();
                assert!(!op.early && op.work.is_some());
                assert_eq!(op.action, move_to(Layout::TopRight));
            } else {
                assert!(s.active.is_none() && !s.turn.first_action);
                assert!(s.turn.output.contains("Which app should I move?"));
                assert_eq!(s.turn.output.contains("Calculator"), order == "failure");
            }
        }
    }

    const FOLLOW: &str = "Move it right.";

    // Simulate the two-turn split launch + private follow-up, advancing
    // the clock with the PCM. No native operations or network recognition.
    async fn endpoint_trial(case: &str) -> (Session, mpsc::Receiver<Message>, u64) {
        let cfg = crate::transport_tests::fixture_with_mode(
            case != "other_asr",
            false,
            case == "no_pin",
            case == "limited",
        )
        .await;
        cfg.lifetime.host.close();
        let (tx, _events) = mpsc::channel(64);
        let (out, output) = mpsc::channel(128);
        let mut s = Session::new(cfg, tx, out);
        s.drive(Input::SpeechStart);
        s.turn.voice = true;
        s.engine.mark_voice();
        s.transcript(
            "Open a new Chrome window on the left and explain gravity.".into(),
            true,
        );
        let launch = s.parallel.as_ref().map(|op| (op.id, op.wire_id));
        if let Some((id, _)) = launch {
            s.handle(Event::Host {
                id,
                result: if case == "failed" {
                    Err("Unverified".into())
                } else {
                    Ok("Placed".into())
                },
            });
        }
        let id = s.plan.as_ref().unwrap().0;
        s.handle(Event::Model(Input::ModelText {
            id,
            text: "Gravity pulls objects together.".into(),
        }));
        s.handle(Event::Model(Input::ModelDone { id, calls: vec![] }));
        if case == "expired" {
            s.clock -= Duration::from_secs(31);
        }
        let source = launch.map_or(0, |(_, wire)| wire);
        if case == "typed" {
            for _ in 0..3 {
                s.client(Client::Text {
                    text: FOLLOW.into(),
                    done: false,
                });
                s.clock -= Duration::from_millis(200);
            }
            return (s, output, source);
        }
        let (sender, mut frames) = mpsc::channel(128);
        s.mic = Some(Worker {
            sender,
            task: tokio::spawn(std::future::pending()),
        });
        let tone: Vec<u8> = (0..FRAME_SAMPLES)
            .flat_map(|i| if i % 48 < 24 { 3000i16 } else { -3000i16 }.to_le_bytes())
            .collect();
        let quiet = [0; FRAME_SAMPLES * 2];
        for (i, (sound, silence)) in [(40, 0), (10, 0), (6, 4)].into_iter().enumerate() {
            for _ in 0..sound {
                s.frame(&tone);
            }
            for _ in 0..silence {
                s.frame(&quiet);
            }
            s.clock -= Duration::from_millis(20 * (sound + silence));
            s.handle(Event::PrivatePartial {
                generation: s.asr_generation,
                decoded_samples: s.vad.segment_samples(),
                text: FOLLOW.into(),
            });
            assert!(s.active.is_none() && s.turn.waiting.is_none(), "{case} {i}");
        }
        match case {
            "legacy" => s.transcript(FOLLOW.into(), false),
            "revised" => s.transcript("Move it left.".into(), false),
            "routed" => s.transcript("Check the weather in Texas.".into(), false),
            "resumed" => s.frame(&tone),
            "closed" => frames.close(),
            "stop_pending" => s.awaiting_stop = Some((1, "test".into())),
            _ => (),
        }
        for _ in 0..25 {
            if s.turn.waiting.is_some() {
                break;
            }
            assert!(s.active.is_none());
            s.clock -= Duration::from_millis(20);
            s.frame(&quiet);
        }
        assert!(s.turn.waiting.is_some(), "{case}");
        let mut commits = 0;
        while let Ok(frame) = frames.try_recv() {
            commits += usize::from(matches!(frame, Audio::Commit));
        }
        assert_eq!(commits, usize::from(case != "closed"));
        (s, output, source)
    }

    #[tokio::test]
    async fn chrome_endpoint_spends_one_verified_receipt_in_either_completion_order() {
        for case in ["before", "after", "host_failure"] {
            let (mut s, _out, source) = endpoint_trial(case).await;
            let op = s.active.as_ref().expect("move at VAD End");
            assert!(op.early && op.work.is_some() && !s.turn.finalized);
            assert_eq!(
                op.action,
                Action::Chrome {
                    mode: rt_protocol::ChromeMode::Follow(rt_protocol::Layout::Right)
                }
            );
            let id = op.id;
            assert_eq!(
                s.engine.placement_source(id),
                Some(rt_engine::WindowSource::Parallel(source))
            );
            let receipt = || Event::Host {
                id,
                result: if case == "host_failure" {
                    Err("Changed window".into())
                } else {
                    Ok("Moved once.".into())
                },
            };
            let history = s.history.len();
            if case != "after" {
                s.handle(receipt());
            }
            assert!(s.turn.output.is_empty() && s.engine.pending_chrome_endpoint());
            s.handle(Event::Transcript {
                generation: s.asr_generation,
                text: FOLLOW.into(),
                done: true,
            });
            if case == "after" {
                assert_eq!(s.active.as_ref().unwrap().id, id);
                s.handle(receipt());
            }
            s.handle(receipt());
            assert!(s.active.is_none() && s.parallel.is_none() && s.plan.is_none());
            assert!(!s.engine.pending_chrome_endpoint() && !s.turn.output.is_empty());
            assert_eq!(s.history.len(), history);
            assert_eq!(s.engine.stats().actions, 1);
        }
    }

    #[tokio::test]
    async fn chrome_endpoint_requires_fresh_uninterrupted_private_speech() {
        for case in [
            "typed",
            "limited",
            "other_asr",
            "no_pin",
            "expired",
            "failed",
            "legacy",
            "revised",
            "routed",
            "resumed",
            "closed",
            "stop_pending",
        ] {
            let (mut s, _out, _) = endpoint_trial(case).await;
            assert!(s.active.is_none() && s.parallel.is_none(), "{case}");
            assert!(!s.engine.pending_chrome_endpoint(), "{case}");
            if matches!(case, "legacy" | "typed" | "other_asr") {
                s.transcript(FOLLOW.into(), true);
                assert!(!s.active.as_ref().unwrap().early, "{case}");
            }
        }
    }

    #[tokio::test]
    async fn chrome_endpoint_rejects_late_or_rerouted_finals_without_new_work() {
        for changed in [
            "Stop.",
            "Move it left.",
            "Open Calculator and explain gravity.",
            "Check the weather in Texas.",
            "Search Gmail for the last email from Jane.",
            "Work in the background on this new task.",
        ] {
            let (mut s, _out, _) = endpoint_trial("before").await;
            let op = s.active.as_ref().unwrap();
            let (id, cancelled) = (op.id, op.cancelled.clone());
            let history = s.history.len();
            s.handle(Event::Transcript {
                generation: s.asr_generation,
                text: changed.into(),
                done: true,
            });
            assert!(cancelled.load(Ordering::Acquire), "{changed}");
            s.handle(Event::Host {
                id,
                result: Ok("Stale".into()),
            });
            assert!(s.active.is_none() && s.parallel.is_none() && s.plan.is_none());
            assert!(s.mail.is_none() && s.turn.forecast.is_none());
            assert!(s.turn.output.is_empty() && !s.engine.pending_chrome_endpoint());
            assert_eq!(s.history.len(), history);
            assert_eq!(s.mic.is_none(), changed == "Stop.");
            ask(&mut s, FOLLOW);
            assert!(s.active.is_none() && s.parallel.is_none(), "{changed}");
        }
    }

    #[tokio::test]
    async fn stable_spoken_placement_requires_an_active_private_stream() {
        const REQUEST: &str = "Open Calculator and move it left.";
        let frame: Vec<u8> = (0..FRAME_SAMPLES)
            .flat_map(|i| if i % 48 < 24 { 3000i16 } else { -3000i16 }.to_le_bytes())
            .collect();
        for scenario in [
            "early",
            "stopped",
            "lost",
            "waiting",
            "stale",
            "other_asr",
            "no_frames",
            "legacy",
            "replayed",
            "behind",
            "future",
            "progress_stalls",
        ] {
            let cfg = crate::transport_tests::fixture_with_mode(
                scenario != "other_asr",
                false,
                true,
                false,
            )
            .await;
            cfg.lifetime.host.close();
            let (tx, _events) = mpsc::channel(64);
            let (out, _output) = mpsc::channel(128);
            let mut s = Session::new(cfg, tx, out);
            let (sender, _frames) = mpsc::channel(128);
            s.mic = Some(Worker {
                sender,
                task: tokio::spawn(std::future::pending()),
            });
            let generation = s.asr_generation;
            let receive = |text: &str| Event::Transcript {
                generation,
                text: text.into(),
                done: false,
            };
            for _ in 0..12 {
                s.frame(&frame);
            }
            assert!(s.turn.voice);
            s.handle(receive("Open Calculator."));
            s.handle(receive("Open Calculator and"));
            let id = s.active.as_ref().unwrap().id;
            s.handle(Event::Host {
                id,
                result: Ok("Verified".into()),
            });
            let first = s.vad.segment_samples() + 10 * FRAME_SAMPLES;
            let observe = |s: &mut Session| {
                if scenario != "no_frames" {
                    for _ in 0..10 {
                        s.frame(&frame);
                    }
                }
                s.clock -= Duration::from_millis(200);
                let samples = s.vad.segment_samples();
                let decoded_samples = match scenario {
                    "replayed" => first,
                    "behind" => samples - 13 * FRAME_SAMPLES,
                    "future" => samples + FRAME_SAMPLES,
                    _ => samples,
                };
                if scenario == "legacy"
                    || (scenario == "progress_stalls" && samples == first + 10 * FRAME_SAMPLES)
                {
                    s.handle(receive(REQUEST));
                } else {
                    s.handle(Event::PrivatePartial {
                        generation,
                        text: REQUEST.into(),
                        decoded_samples,
                    });
                }
                assert_eq!(s.turn.decode_cutoff, None);
            };
            observe(&mut s);
            observe(&mut s);
            assert!(s.active.is_none());
            match scenario {
                "stopped" => s.client(Client::Stop),
                "lost" => s.handle(Event::MicLost { generation }),
                "waiting" => s.turn.waiting = Some(Instant::now()),
                "stale" => s.asr_generation += 1,
                _ => (),
            }
            observe(&mut s);
            if scenario != "early" {
                assert!(s.active.is_none() && s.plan.is_none(), "{scenario}");
                assert_eq!(s.engine.stats().actions, 1, "{scenario}");
                if matches!(
                    scenario,
                    "legacy" | "replayed" | "behind" | "future" | "progress_stalls"
                ) {
                    s.handle(Event::Transcript {
                        generation,
                        text: "Open Calculator and move it right.".into(),
                        done: true,
                    });
                    let op = s.active.as_ref().unwrap();
                    assert!(
                        !op.early
                            && matches!(
                                op.action,
                                Action::SnapWindow {
                                    app: App::Calculator,
                                    layout: rt_protocol::Layout::Right
                                }
                            ),
                        "{scenario}"
                    );
                }
                continue;
            }
            let op = s.active.as_ref().unwrap();
            assert!(
                op.early
                    && matches!(
                        op.action,
                        Action::SnapWindow {
                            app: App::Calculator,
                            layout: rt_protocol::Layout::Left
                        }
                    )
            );
            let id = op.id;
            s.handle(Event::Host {
                id,
                result: Ok("Verified.".into()),
            });
            assert!(!s
                .turn
                .results
                .iter()
                .any(|item| item["action"]["kind"] == "snap_window"));
            s.handle(receive("Open Calculator and move it left and..."));
            s.handle(Event::Transcript {
                generation,
                text: "Open Calculator and move it left and explain gravity.".into(),
                done: true,
            });
            assert!(s.active.is_none() && s.parallel.is_none() && s.plan.is_some());
            assert_eq!(s.engine.stats().actions, 2);
            assert_eq!(s.turn.input, "explain gravity.");
        }
    }

    #[tokio::test]
    async fn a_question_after_an_ambiguous_boundary_cannot_promote_a_move() {
        // These differ by one punctuation mark in a cumulative hypothesis.
        // A trailing pause can become a correction. A later independent
        // question neither authorizes a new move nor repeats an early one.
        for (boundary, early) in [(" and", true), (" and...", false)] {
            let (mut s, _rx, _out) = live_fixture(false).await;
            let gate = s.cfg.lifetime.host.clone();
            let _guard = gate.clone().acquire_owned().await.unwrap();
            gate.close();
            s.drive(Input::SpeechStart);
            s.turn.voice = true;
            s.engine.mark_voice();
            s.transcript("Open calculator.".into(), false);
            s.transcript("Open calculator and".into(), false);
            let launch = s.active.as_ref().unwrap();
            assert_eq!(
                launch.action,
                Action::OpenApp {
                    app: App::Calculator
                }
            );
            let receipt = |id| Event::Host {
                id,
                result: Ok("verified".into()),
            };
            s.handle(receipt(launch.id));
            let prefix = "Open calculator and move it left";
            let placement = Action::SnapWindow {
                app: App::Calculator,
                layout: rt_protocol::Layout::Left,
            };
            s.transcript(format!("{prefix}."), false);
            s.transcript(format!("{prefix}{boundary}"), false);
            assert_eq!(s.active.is_some(), early);
            if let Some(op) = &s.active {
                assert_eq!(op.action, placement);
                s.handle(receipt(op.id));
            }
            for suffix in ["explain.", "explain gravity."] {
                s.transcript(format!("{prefix} and {suffix}"), false);
                s.clock -= Duration::from_millis(500);
                s.drive(Input::Tick);
                assert!(s.active.is_none() && s.parallel.is_none() && s.plan.is_none());
            }
            s.transcript(format!("{prefix} and explain gravity."), true);
            assert!(s.active.is_none() && s.turn.question_only && s.plan.is_some());
            assert_eq!(
                s.parallel.as_ref().map(|op| &op.action),
                (!early).then_some(&placement)
            );
        }
    }

    #[tokio::test]
    async fn feedback_does_not_speculate_before_it_has_a_topic() {
        let (mut s, _out) = session().await;
        s.drive(Input::SpeechStart);
        s.transcript("Open Notes and answer me".into(), false);
        s.clock -= Duration::from_secs(2);
        s.drive(Input::Tick);
        assert!(s.plan.is_none() && s.active.is_none());
        s.transcript("Open Notes and answer me about my password".into(), true);
        assert!(s.plan.is_none() && s.active.is_none() && s.parallel.is_none());
    }

    #[tokio::test]
    async fn chrome_correction_never_replays_a_completed_builtin_launch() {
        for ok in [true, false] {
            let (mut s, _out) = session().await;
            let (_, flag) = spoken_chrome(&mut s);
            s.transcript("Open Calculator".into(), false);
            s.transcript("Open Calculator and".into(), false);
            assert!(flag.load(Ordering::Acquire));
            let id = s.active.as_ref().unwrap().id;
            s.handle(Event::Host {
                id,
                result: if ok {
                    Ok("done".into())
                } else {
                    Err("failed".into())
                },
            });
            s.transcript("Open Calculator and explain gravity".into(), true);
            assert!(s.turn.question_only && s.plan.is_some());
            assert!(s.active.is_none() && s.parallel.is_none());
        }
    }

    #[tokio::test]
    async fn mixed_question_omits_prior_turn_on_the_wire() {
        let (mut s, mut rx, _out) = live_fixture(false).await;
        s.cfg.lifetime.host.close();
        s.history
            .push(json!({"role":"user","content":"Open Notes"}));
        s.history
            .push(json!({"role":"assistant","content":"fixture host receipt"}));
        ask(
            &mut s,
            "Open Calculator and move it left and explain gravity",
        );
        for _ in 0..4 {
            if s.history.len() == 4 {
                break;
            }
            pump(&mut s, &mut rx).await;
        }
        assert_eq!(s.turn.output, "Gravity pulls masses together.");
        assert_eq!(s.history.len(), 4);
    }

    #[tokio::test]
    async fn punctuation_cannot_hide_a_withdrawal_inside_a_mixed_partial() {
        for suffix in [
            "actually, launch Calculator",
            "scratch that.",
            "I mean, stop",
        ] {
            let (mut s, _rx, _out) = live_fixture(false).await;
            s.cfg.lifetime.host.close();
            s.drive(Input::SpeechStart);
            s.turn.voice = true;
            s.engine.mark_voice();
            s.transcript("Open Notes".into(), false);
            s.transcript("Open Notes and".into(), false);
            let flag = s.active.as_ref().unwrap().cancelled.clone();
            s.transcript(format!("Open Notes and explain gravity, {suffix}"), false);
            assert!(flag.load(Ordering::Acquire), "{suffix}");
            assert!(s.active.is_none() && s.parallel.is_none() && s.plan.is_none());
        }
    }

    #[tokio::test]
    async fn preserve_but_never_replay_an_early_launch_during_a_question() {
        for scenario in ["pending", "done", "failed", "withdrawn"] {
            let (mut s, _rx, _out) = live_fixture(false).await;
            s.cfg.lifetime.host.close();
            s.drive(Input::SpeechStart);
            s.turn.voice = true;
            s.engine.mark_voice();
            s.transcript("Open Calculator".into(), false);
            s.transcript("Open Calculator and".into(), false);
            let id = s.active.as_ref().unwrap().id;
            if scenario == "withdrawn" {
                s.transcript("Open Calc".into(), false);
            } else if scenario != "pending" {
                let result = if scenario == "done" {
                    Ok("local success".into())
                } else {
                    Err("local failure".into())
                };
                s.handle(Event::Host { id, result });
            }
            s.transcript("Open Calculator and move it left and expl".into(), false);
            assert!(s.plan.is_none() && s.parallel.is_none());
            s.transcript(
                "Open Calculator and move it left and explain gravity".into(),
                true,
            );
            assert!(s.turn.question_only && s.plan.is_some());
            assert!(s.active.is_none() && s.turn.results.is_empty());
            match scenario {
                "pending" => assert_eq!(s.parallel.as_ref().unwrap().id, id),
                "done" => assert!(matches!(
                    s.parallel.as_ref().unwrap().action,
                    Action::SnapWindow {
                        app: App::Calculator,
                        layout: rt_protocol::Layout::Left
                    }
                )),
                _ => assert!(s.parallel.is_none()),
            }
        }
    }

    #[tokio::test]
    async fn guidance_describes_the_mode_that_is_actually_running() {
        let (mut s, _rx, _out) = live_fixture(true).await;
        ask(&mut s, "What can you help me with?");
        assert!(
            s.turn.output.starts_with("Launch only is on."),
            "{}",
            s.turn.output
        );
        assert!(!s.turn.output.contains("arrange supported apps"));
    }

    #[tokio::test]
    async fn unconfirmed_launch_is_only_a_hint_for_a_noisy_move_followup() {
        let (mut s, _rx, _out) = live_fixture(false).await;
        // The host cannot run. Inject the failed receipt synchronously.
        s.cfg.lifetime.host.close();
        ask(&mut s, "Open Calculator.");
        let id = s.active.as_ref().unwrap().id;
        s.handle(Event::Host {
            id,
            result: Err("Focus unconfirmed.".into()),
        });
        let history = s.history.clone();
        let text = "Okay, move it to the top right.";
        s.client(Client::Text {
            text: text.into(),
            done: false,
        });
        assert!(s.active.is_none() && s.plan.is_none() && s.turn.output.is_empty());
        ask(&mut s, text);
        assert!(s.turn.output.contains("couldn’t confirm Calculator"));
        assert!(s.turn.output.contains("Move Calculator to the top right"));
        s.client(Client::Stop);
        ask(&mut s, "Move it left.");
        assert!(s.turn.output.contains("Which app"));
        assert!(!s.turn.output.contains("Calculator"));
        assert!(s.active.is_none() && s.plan.is_none());
        assert_eq!(s.engine.stats().actions, 1);
        assert_eq!(s.history, history);
    }

    #[tokio::test]
    async fn movement_recovery_keeps_spoken_continuations_local() {
        for (prefix, confirmed) in [
            ("Now", false),
            ("Now,", false),
            ("And then", false),
            ("Now", true),
            ("Now,", true),
            ("And then", true),
        ] {
            let (mut s, _rx, _out) = live_fixture(false).await;
            s.cfg.lifetime.host.close();
            ask(&mut s, "Open the calculator.");
            let id = s.active.as_ref().unwrap().id;
            s.handle(Event::Host {
                id,
                result: if confirmed {
                    Ok("Verified.".into())
                } else {
                    Err("Focus unconfirmed.".into())
                },
            });
            let history = s.history.clone();
            let mut speech = start_speech(&mut s);
            s.turn.voice = true;
            s.engine.mark_voice();
            let command = format!("{prefix} move it to the top right.");
            for partial in [format!("{prefix} move it"), command.clone()] {
                s.transcript(partial, false);
                s.clock -= Duration::from_secs(2);
                s.drive(Input::Tick);
                assert!(s.active.is_none() && s.plan.is_none() && s.turn.output.is_empty());
            }
            s.transcript(command, true);
            assert_eq!(s.engine.stats().speculations, 0);
            assert_eq!(s.history, history);
            assert!(s.plan.is_none());
            if confirmed {
                let op = s.active.as_ref().unwrap();
                assert!(!op.early);
                assert_eq!(
                    op.action,
                    Action::SnapWindow {
                        app: App::Calculator,
                        layout: rt_protocol::Layout::TopRight,
                    }
                );
                assert_eq!(s.engine.stats().actions, 2);
                continue;
            }
            assert!(s.turn.output.contains("Which app should I move?"));
            assert!(s.turn.output.contains("Move Calculator to the top right."));
            assert!(speech.try_recv().is_ok());
            assert!(s.engine.private_input() && s.active.is_none());
            assert_eq!(s.engine.stats().actions, 1);
        }
    }

    #[tokio::test]
    async fn movement_recovery_never_relaxes_other_prefixes_or_borrows_stale_focus() {
        for (text, invalidation) in [
            ("Now move it to the top right.", "expired"),
            ("Now, move it to the top right.", "stop"),
            ("And then move it to the top right.", "other"),
            ("And move it to the top right.", ""),
            ("Now, move the active window to the top right.", ""),
            ("Now. Move it to the top right.", ""),
            ("And then move it to the top, right.", ""),
            ("Now move it right and open Notes.", ""),
            ("Now move it right, actually left.", ""),
            ("Now move it right now.", ""),
        ] {
            let (mut s, _rx, _out) = live_fixture(false).await;
            s.cfg.lifetime.host.close();
            ask(&mut s, "Open Calculator.");
            let id = s.active.as_ref().unwrap().id;
            s.handle(Event::Host {
                id,
                result: Ok("Verified.".into()),
            });
            match invalidation {
                "expired" => s.clock -= Duration::from_secs(31),
                "stop" => s.client(Client::Stop),
                "other" => ask(&mut s, "What can you do?"),
                _ => {}
            }
            ask(&mut s, text);
            assert!(s.active.is_none() && s.parallel.is_none(), "{text}");
            assert_eq!(s.engine.stats().actions, 1, "{text}");
            assert!(s.plan.is_none(), "{text}");
        }
    }

    #[tokio::test]
    async fn movement_recovery_requires_focus_before_the_new_utterance() {
        for order in ["verified", "pending", "failure", "late", "stop", "expired"] {
            let (mut s, _rx, _out) = live_fixture(false).await;
            // No OS calls. Exercise the original three turns and inject
            // focus receipts on either side of the user's speech onset.
            s.cfg.lifetime.host.close();
            ask(&mut s, "Can you see my desktop?");
            let list = s.active.as_ref().unwrap();
            assert_eq!(list.action, Action::ListWindows);
            s.handle(Event::WindowResult {
                id: list.id,
                detail: "No visible app windows found.".into(),
                windows: rt_host::WindowSession::default(),
            });
            ask(&mut s, "Open the calculator.");
            let id = s.active.as_ref().unwrap().id;
            let verified = || Event::Host {
                id,
                result: Ok("Verified.".into()),
            };
            if order == "verified" {
                s.handle(verified());
            }
            let history = s.history.clone();
            s.drive(Input::SpeechStart);
            s.engine.mark_voice();
            s.turn.voice = true;
            s.transcript("Move it to the top".into(), false);
            assert!(s.active.is_none() && s.plan.is_none());
            match order {
                "failure" => s.handle(Event::Host {
                    id,
                    result: Err("Focus unconfirmed.".into()),
                }),
                "late" => s.handle(verified()),
                "expired" => s.clock -= Duration::from_secs(31),
                "stop" => {
                    s.client(Client::Stop);
                    s.handle(verified());
                    s.drive(Input::SpeechStart);
                }
                _ => {}
            }
            s.transcript("Move it to the top right.".into(), true);
            assert!(s.plan.is_none());
            assert_eq!(s.engine.stats().rounds, 0);
            assert_eq!(s.history, history);
            if order == "verified" {
                let op = s.active.as_ref().unwrap();
                assert!(!op.early);
                assert_eq!(
                    op.action,
                    Action::SnapWindow {
                        app: App::Calculator,
                        layout: rt_protocol::Layout::TopRight,
                    }
                );
                continue;
            }
            assert!(s.active.is_none() && s.engine.private_input());
            assert!(s.turn.output.contains("Which app should I move?"));
            assert_eq!(
                s.turn.output.contains("Move Calculator to the top right."),
                matches!(order, "pending" | "failure" | "late")
            );
            // A detached host reply is never adopted by a later turn.
            s.handle(verified());
            ask(&mut s, "Move it left.");
            assert!(!s.turn.output.contains("Calculator"));
            assert!(s.active.is_none() && s.plan.is_none());
            assert_eq!(s.engine.stats().actions, 2);
        }
    }

    #[tokio::test]
    async fn movement_recovery_discards_a_corrected_launch() {
        let (mut s, _rx, _out) = live_fixture(false).await;
        s.cfg.lifetime.host.close();
        for text in ["Open Calculator", "Open Calculator and"] {
            s.client(Client::Text {
                text: text.into(),
                done: false,
            });
        }
        let withdrawn = s.active.as_ref().unwrap().id;
        ask(&mut s, "Open Calculator, actually open Notes.");
        let replacement = s.active.as_ref().unwrap().id;
        assert_ne!(withdrawn, replacement);
        s.drive(Input::SpeechStart);
        for id in [withdrawn, replacement] {
            s.handle(Event::Host {
                id,
                result: Ok("Late receipt.".into()),
            });
        }
        s.transcript("Move it to the top right.".into(), true);
        assert!(s.turn.output.contains("Which app should I move?"));
        assert!(!s.turn.output.contains("Calculator") && !s.turn.output.contains("Notes"));
        assert!(s.active.is_none() && s.plan.is_none() && s.parallel.is_none());
        assert_eq!(s.engine.stats().actions, 2);
    }

    #[tokio::test]
    async fn mac_movement_guidance_matches_the_control_mode_and_speech() {
        for (live, limited, mode) in [
            (false, false, "Preview only."),
            (true, true, "Launch only."),
        ] {
            for text in [
                "Move Calculator left.",
                "Move XClock to the top right.",
                "Move it to the top right.",
                "Can you move this window to the left?",
            ] {
                let cfg =
                    crate::transport_tests::fixture_with_mode(false, false, live, limited).await;
                cfg.lifetime.host.close();
                let (tx, mut rx) = mpsc::channel(8);
                let (outbound, mut out) = mpsc::channel(32);
                let mut s = Session::new(cfg, tx, outbound);
                s.engine = Engine::new(true)
                    .with_live_guidance(live)
                    .with_available_tools(true, false, true)
                    .with_launch_guidance(limited);
                let mut speech = start_speech(&mut s);
                s.transcript(text.into(), true);
                if !live && s.active.is_some() {
                    pump(&mut s, &mut rx).await;
                }
                let answer = &s.turn.output;
                assert!(answer.starts_with(mode), "{text}: {answer}");
                assert!(answer.contains("Session settings") && answer.contains("Accessibility"));
                assert!(answer.contains("Check setup") && answer.contains("Live control"));
                assert!(answer.contains("Apply and restart") && !answer.contains("turn off"));
                assert!(!answer.contains("XClock"));
                assert_eq!(&speech.try_recv().unwrap(), answer);
                assert!(s.active.is_none() && s.plan.is_none());
                assert_eq!(s.engine.stats().rounds, 0);
                while let Ok(Message::Text(frame)) = out.try_recv() {
                    let event: Value = serde_json::from_str(&frame).unwrap();
                    if limited && event["type"] == "action" {
                        assert_eq!(event["status"], "failed");
                        assert_eq!(event["detail"], answer.as_str());
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn launch_only_denies_tiling_movement_and_file_lookup_before_dispatch() {
        let (mut s, _rx, _out) = live_fixture(true).await;
        let gate = s.cfg.lifetime.host.clone();
        gate.close();
        for text in [
            "Open a new Chrome window",
            "Open two Chrome windows side by side",
            "Open a new Chrome window on the left",
            "Open Chrome and put it on the right",
            "Move Chrome to the top right",
            "Open the file on the top right of my desktop",
            "Move Calculator left",
        ] {
            ask(&mut s, text);
            assert!(s.active.is_none(), "{text}");
            assert!(
                s.turn.output.contains("Launch only."),
                "{text} {}",
                s.turn.output
            );
        }
        assert!(!launch_only(&Action::Chrome {
            mode: rt_protocol::ChromeMode::NewWindow
        }));
        assert!(!launch_only(&Action::Chrome {
            mode: rt_protocol::ChromeMode::Follow(rt_protocol::Layout::Left)
        }));
        ask(
            &mut s,
            "Open two Chrome windows side by side and explain gravity",
        );
        assert!(s.parallel.is_none());
    }
    async fn session() -> (Session, mpsc::Receiver<Message>) {
        session_with_speech(false).await
    }

    async fn session_with_speech(remote: bool) -> (Session, mpsc::Receiver<Message>) {
        let cfg = crate::transport_tests::fixture_with_speech(remote).await;
        let (tx, _) = mpsc::channel(1);
        let (outbound, output) = mpsc::channel(64);
        (Session::new(cfg, tx, outbound), output)
    }

    fn mic_fixture(s: &mut Session) -> mpsc::Receiver<Audio> {
        let (sender, receiver) = mpsc::channel(80);
        s.mic = Some(Worker {
            sender,
            task: tokio::spawn(std::future::pending()),
        });
        receiver
    }

    fn mic_tone(period: usize, level: i16) -> Vec<u8> {
        (0..FRAME_SAMPLES)
            .flat_map(|i| {
                if i % period < period / 2 {
                    level
                } else {
                    -level
                }
                .to_le_bytes()
            })
            .collect()
    }

    #[tokio::test]
    async fn feedback_does_not_cancel_speech_or_send_echo_to_asr() {
        let (mut s, mut output) = session().await;
        let mut frames = mic_fixture(&mut s);
        s.tts = true;
        let generation = s.speech_generation;
        s.handle(Event::Speech {
            generation,
            chunk: mic_tone(48, 5500).repeat(20),
        });
        assert!(matches!(output.try_recv(), Ok(Message::Text(_))));
        assert!(matches!(output.try_recv(), Ok(Message::Binary(_))));
        for _ in 0..8 {
            s.frame(&mic_tone(48, 1700));
        }
        for _ in 0..5 {
            s.frame(&mic_tone(80, 550));
        }
        assert!(frames.try_recv().is_err() && output.try_recv().is_err());
        assert_eq!(s.speech_generation, generation);
        // A distinct human-like onset can still interrupt in three frames.
        for _ in 0..3 {
            s.frame(&mic_tone(80, 3600));
        }
        assert!(s.turn.voice && s.speech_generation != generation);
        let Audio::Pcm(preroll) = frames.try_recv().unwrap() else {
            panic!("expected a fresh mic segment")
        };
        assert!(!preroll.iter().any(|v| v.abs() == 1700));
    }

    #[tokio::test]
    async fn feedback_short_bursts_and_markers_never_reach_the_planner_or_actions() {
        for (n, text) in [
            (3, "What are you doing?"),
            (3, "Open Calculator."),
            (8, "[BLANK_AUDIO]"),
            (8, "..."),
            (3, "Stop."),
        ] {
            let (mut s, mut out) = session_with_speech(true).await;
            let _frames = mic_fixture(&mut s);
            for _ in 0..n {
                s.frame(&mic_tone(48, 3000));
            }
            assert!(s.turn.voice);
            for _ in 0..25 {
                s.frame(&[0; FRAME_SAMPLES * 2]);
            }
            assert!(s.turn.waiting.is_some());
            s.handle(Event::Transcript {
                generation: s.asr_generation,
                text: text.to_owned(),
                done: true,
            });
            assert_eq!(s.mic.is_none(), text == "Stop.");
            assert!(s.turn.waiting.is_none() && !s.turn.voice);
            assert!(s.active.is_none() && s.plan.is_none() && s.history.is_empty());
            while let Ok(Message::Text(data)) = out.try_recv() {
                let item: Value = serde_json::from_str(&data).unwrap();
                assert!(!matches!(
                    item["type"].as_str(),
                    Some("action" | "reply" | "error")
                ));
            }
        }
    }

    #[tokio::test]
    async fn only_confirmed_early_launch_survives_the_next_question() {
        for confirmed in [true, false] {
            let (mut s, _output) = session().await;
            // All assertions run before any yield, with preview operations.
            for text in ["Open Calculator", "Open Calculator and"] {
                s.client(Client::Text {
                    text: text.into(),
                    done: false,
                });
            }
            let early = s.active.as_ref().unwrap();
            assert!(early.early);
            let id = early.wire_id;
            let flag = early.cancelled.clone();
            if confirmed {
                ask(&mut s, "Open Calculator");
            } else {
                // A newer partial that happens to match a standalone launch
                // must remain revocable until the transcript is final.
                s.client(Client::Text {
                    text: "Open Calculator".into(),
                    done: false,
                });
            }
            assert_eq!(s.active.as_ref().unwrap().wire_id, id);
            s.drive(Input::SpeechStart);
            assert_eq!(
                s.parallel.as_ref().map(|op| op.wire_id),
                confirmed.then_some(id)
            );
            assert_eq!(flag.load(Ordering::Acquire), !confirmed);
            s.client(Client::Stop);
            assert!(flag.load(Ordering::Acquire));
            assert!(s.parallel.is_none());
        }
    }

    #[tokio::test]
    async fn correction_cancels_only_the_early_host_operation_and_keeps_the_turn() {
        for corrected_on_final in [false, true] {
            let (mut s, mut output) = session().await;
            let (tx, mut events) = mpsc::channel(4);
            s.tx = tx;
            let text = |text: &str, done| Client::Text {
                text: text.to_owned(),
                done,
            };
            // No yield on the single-threaded runtime until after replacement.
            // The first preview task cannot publish a result before cancellation.
            s.client(text("Open Terminal", false));
            s.client(text("Open Terminal and", false));
            let early = s.active.as_ref().expect("early launch");
            assert!(early.early && early.work.is_some());
            assert_eq!(early.action, Action::OpenApp { app: App::Terminal });
            let (id, wire_id, flag) = (early.id, early.wire_id, early.cancelled.clone());
            let speech = s.speech_generation;
            s.cancel_early_action(id + 1);
            assert!(!flag.load(Ordering::Acquire));
            while output.try_recv().is_ok() {}

            let correction = "Open Terminal, actually open Calculator";
            s.client(text(correction, corrected_on_final));
            assert!(flag.load(Ordering::Acquire));
            if !corrected_on_final {
                assert!(s.active.is_none() && s.turn.typed);
                s.client(text(correction, true));
            }
            assert_eq!(s.speech_generation, speech);
            assert_eq!(s.engine.stats().turns, 1);
            assert_eq!(s.turn.input, correction);
            assert!(s.turn.first_action && s.turn.results.is_empty());
            let replacement = s.active.as_ref().expect("corrected launch");
            assert!(!replacement.early);
            assert_eq!(
                replacement.action,
                Action::OpenApp {
                    app: App::Calculator
                }
            );
            let (next, wire_next) = (replacement.id, replacement.wire_id);
            assert_ne!(next, id);
            assert_ne!(wire_next, wire_id);
            let mut actions = Vec::new();
            while let Ok(frame) = output.try_recv() {
                let Message::Text(raw) = frame else {
                    panic!("unexpected audio")
                };
                let event = serde_json::from_str::<Value>(&raw).unwrap();
                match event["type"].as_str().unwrap() {
                    "action" => actions.push(event),
                    "transcript" | "preview" | "state" => (),
                    _ => panic!("unexpected reset or output during correction"),
                }
            }
            assert_eq!(actions.len(), 2);
            assert_eq!(actions[0]["id"], wire_id);
            assert_eq!(actions[0]["status"], "cancelled");
            assert_eq!(actions[0]["early"], true);
            assert!(actions[0]["detail"]
                .as_str()
                .unwrap()
                .contains("OS may finish"));
            assert_eq!(actions[1]["id"], wire_next);
            assert_eq!(actions[1]["status"], "running");

            // A delayed completion from a nonabortable OS call cannot close
            // the replacement. Nor can a cancel aimed at a committed action.
            s.handle(Event::Host {
                id,
                result: Ok("old result".into()),
            });
            s.cancel_early_action(next);
            assert_eq!(s.active.as_ref().unwrap().id, next);
            assert!(s.turn.results.is_empty() && output.try_recv().is_err());
            let result = tokio::time::timeout(Duration::from_secs(2), events.recv())
                .await
                .unwrap()
                .unwrap();
            assert!(matches!(&result, Event::Host { id, .. } if *id == next));
            s.handle(result);
            assert!(s.active.is_none() && s.plan.is_none());
            assert_eq!(s.history.len(), 2);
            assert_eq!(s.history[0]["content"], correction);
            assert_eq!(s.history[1]["content"], "Preview only. No desktop changes.");
        }
    }

    #[tokio::test]
    async fn microphone_preparation_is_private_single_use_and_stop_fenced() {
        let (mut local, _events) = session().await;
        local.client(Client::MicPrepare { id: 1 });
        assert!(local.prepared.is_none());
        let (mut s, mut events) = session_with_speech(true).await;
        for id in [0, 1 << 53] {
            s.client(Client::MicPrepare { id });
            assert!(s.prepared.is_none());
        }
        s.client(Client::MicPrepare { id: 1 });
        s.client(Client::MicPrepare { id: 2 });
        s.client(Client::MicCancel { id: 1 });
        s.client(Client::MicStart { id: 1 });
        s.frame(&[0; FRAME_SAMPLES * 2]);
        assert!(s.prepared.is_some() && s.mic.is_none() && events.try_recv().is_err());
        s.client(Client::MicCancel { id: 2 });
        s.client(Client::MicPrepare { id: 2 });
        s.client(Client::MicStart { id: 2 });
        assert!(s.prepared.is_none() && s.mic.is_none());
        s.client(Client::MicPrepare { id: 3 });
        s.native_stop(1);
        assert!(s.prepared.is_none());
        s.client(Client::MicPrepare { id: 4 });
        s.client(Client::MicStart { id: 3 });
        assert!(s.prepared.is_none() && s.mic.is_none());
        s.awaiting_stop = None;
        s.client(Client::MicPrepare { id: 5 });
        s.client(Client::MicStart { id: 5 });
        assert!(s.mic.is_some() && s.prepared.is_none());
        let generation = s.asr_generation;
        s.client(Client::MicStart { id: 5 });
        assert_eq!(s.asr_generation, generation);
        s.client(Client::Stop);
        s.client(Client::MicStart { id: 5 });
        assert!(s.mic.is_none());
    }

    #[test]
    fn flapping_speech_is_bounded_even_when_each_handshake_succeeds() {
        let mut r = Recovery::default();
        let mut now = Instant::now();
        assert!(!r.opened(now));
        for ms in [100, 250, 500, 1000] {
            assert_eq!(r.lost(now), Some(Duration::from_millis(ms)));
            now += Duration::from_millis(ms);
            assert!(r.opened(now));
            for _ in 0..29 {
                assert!(!r.pause(true));
            }
            assert!(!r.pause(false));
            for _ in 0..29 {
                assert!(!r.pause(true));
            }
            assert!(r.pause(true));
            assert!(r.deadline.is_none());
            now += Duration::from_secs(2);
        }
        assert_eq!(r.lost(now), None);
    }

    #[test]
    fn stable_recovery_renews_budget_but_waiting_does_not() {
        let t = Instant::now();
        let mut r = Recovery::default();
        assert!(r.lost(t).is_some());
        assert!(r.opened(t + Duration::from_secs(1)));
        assert_eq!(r.lost(t + Duration::from_millis(11750)), None);
        assert_eq!(r.deadline, Some(t + Duration::from_secs(12)));

        let mut r = Recovery::default();
        assert!(r.lost(t).is_some());
        let connected = t + Duration::from_millis(200);
        assert!(r.opened(connected));
        assert!((0..30).any(|_| r.pause(true)));
        let again = connected + Duration::from_secs(10);
        assert_eq!(r.lost(again), Some(Duration::from_millis(100)));
        assert_eq!(r.deadline, Some(again + Duration::from_secs(12)));
    }

    #[tokio::test]
    async fn expired_recovery_cannot_be_revived_by_quiet_or_late_events() {
        for stop in ["panel", "tick", "frame"] {
            let (mut s, mut output) = session_with_speech(true).await;
            s.spawn_recognizer(Duration::from_secs(60), None);
            let initial = s.asr_generation;
            s.handle(Event::MicLost {
                generation: initial,
            });
            let generation = s.asr_generation;
            assert_ne!(initial, generation);
            s.handle(Event::MicReady {
                generation: initial,
            });
            assert_eq!(s.recovery.link, SpeechLink::Reconnecting);
            s.handle(Event::MicReady { generation });
            for _ in 0..29 {
                s.frame(&[0; FRAME_SAMPLES * 2]);
            }
            s.recovery.deadline = Some(Instant::now());
            match stop {
                "panel" => s.client(Client::Stop),
                "tick" => s.tick(),
                _ => s.frame(&[0; FRAME_SAMPLES * 2]),
            }
            assert!(s.mic.is_none() && s.recovery.deadline.is_none());
            while output.try_recv().is_ok() {}
            s.handle(Event::MicReady { generation });
            s.handle(Event::MicLost { generation });
            s.handle(Event::Transcript {
                generation,
                text: "Open notes".into(),
                done: true,
            });
            assert!(s.mic.is_none() && output.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn private_link_loss_revokes_post_endpoint_approval() {
        for fatal in [false, true] {
            let (mut s, _output) = session_with_speech(true).await;
            s.spawn_recognizer(Duration::from_secs(60), None);
            s.drive(Input::SpeechStart);
            s.turn.voice = true;
            s.transcript("type into notes: hello".into(), true);
            assert!(!s.turn.voice);
            let op = s.active.as_ref().expect("approval");
            let (id, cancelled) = (op.wire_id, op.cancelled.clone());
            let generation = s.asr_generation;
            s.handle(if fatal {
                Event::MicError {
                    generation,
                    error: "Rejected".into(),
                }
            } else {
                Event::MicLost { generation }
            });
            assert_eq!(s.mic.is_none(), fatal);
            assert!(cancelled.load(Ordering::Acquire));
            s.client(Client::Approve { id, allow: true });
            assert!(s.active.is_none() && s.turn.results.is_empty());
        }
    }

    fn request_stop(cfg: &Arc<Config>) -> impl std::future::Future<Output = crate::StatusCode> {
        let mut headers = crate::HeaderMap::new();
        headers.insert(
            crate::header::AUTHORIZATION,
            format!("Bearer {}", cfg.token).parse().unwrap(),
        );
        crate::stop(headers, crate::State(cfg.clone()))
    }

    #[tokio::test]
    async fn native_stop_fences_host_work_before_the_session_polls_its_watch() {
        for case in ["approval", "running", "model"] {
            let (mut s, mut output) = session().await;
            let cfg = s.cfg.clone();
            let _lease = crate::Controller::claim(&cfg.controller, &cfg.lifetime).unwrap();
            let mut emergency = cfg.stop.subscribe();
            let command = |text: &str| Client::Text {
                text: text.into(),
                done: true,
            };
            s.client(command(match case {
                "approval" => "type into notes: hello",
                "running" => "Open Notes",
                _ => "Use the open_app tool to launch the calculator.",
            }));
            if case != "model" {
                let op = s.active.as_ref().unwrap();
                assert_eq!(op.work.is_some(), case == "running");
                assert!(!op.cancelled.load(Ordering::Acquire));
            }
            while output.try_recv().is_ok() {}

            // Poll the real handler through publication, without yielding to
            // the session or any preview workers until the receipt is sent.
            let stop = request_stop(&cfg);
            tokio::pin!(stop);
            assert!(futures_util::poll!(stop.as_mut()).is_pending());
            assert!(emergency.has_changed().unwrap());
            assert!(s.awaiting_stop.is_none());
            if case == "model" {
                let id = s.plan.as_ref().unwrap().0;
                s.handle(Event::Model(Input::ModelDone {
                    id,
                    calls: vec![Action::OpenApp {
                        app: App::Calculator,
                    }],
                }));
                assert_eq!(s.engine.stats().actions, 1);
                assert!(s.active.is_none());
            } else {
                let op = s.active.as_ref().unwrap();
                assert!(op.cancelled.load(Ordering::Acquire));
                if case == "approval" {
                    let id = op.wire_id;
                    s.client(Client::Approve { id, allow: true });
                    assert!(s.active.as_ref().unwrap().work.is_none());
                } else {
                    let id = op.id;
                    s.handle(Event::Host {
                        id,
                        result: Ok("late".into()),
                    });
                    assert!(s.active.is_some() && s.history.is_empty());
                    assert!(s.turn.results.is_empty() && s.plan.is_none());
                }
            }
            assert!(output.try_recv().is_err(), "{case}");

            let sequence = *emergency.borrow_and_update();
            s.native_stop(sequence);
            assert!(s.active.is_none());
            let id = s.awaiting_stop.as_ref().unwrap().1.clone();
            s.client(Client::AckStop { id });
            assert_eq!(stop.await, crate::StatusCode::NO_CONTENT);
            s.client(command("Open Calculator"));
            let fresh = s.active.as_ref().unwrap();
            assert!(fresh.work.is_some() && !fresh.cancelled.load(Ordering::Acquire));
        }
    }

    #[tokio::test]
    async fn native_stop_fences_queue_changes_but_admits_cancellation() {
        let (mut s, mut output) = session().await;
        let cfg = s.cfg.clone();
        let _lease = crate::Controller::claim(&cfg.controller, &cfg.lifetime).unwrap();
        let mut emergency = cfg.stop.subscribe();
        let stop = request_stop(&cfg);
        tokio::pin!(stop);
        assert!(futures_util::poll!(stop.as_mut()).is_pending());
        assert!(emergency.has_changed().unwrap() && s.awaiting_stop.is_none());

        // No queue is configured. Every admitted request reaches the same
        // synchronous error path without touching disk or a real provider.
        let submit = || TaskCommand::Submit {
            objective: "test".into(),
            revision: None,
        };
        s.client(Client::Task(submit()));
        s.client(Client::Task(TaskCommand::Retry {
            id: 1,
            revision: None,
        }));
        s.client(Client::Task(TaskCommand::Forget {
            id: 1,
            revision: None,
        }));
        assert!(output.try_recv().is_err());
        s.transcript("Work in the background on test".into(), true);
        while let Ok(frame) = output.try_recv() {
            let Message::Text(raw) = frame else {
                panic!("unexpected audio")
            };
            assert_ne!(
                serde_json::from_str::<Value>(&raw).unwrap()["type"],
                "error"
            );
        }
        let cancel = || TaskCommand::Cancel {
            id: 1,
            revision: None,
        };
        s.client(Client::Task(cancel()));
        let error = output.try_recv().unwrap();
        assert!(matches!(&error, Message::Text(t) if t.contains("Background tasks require")));
        let sequence = *emergency.borrow_and_update();
        s.native_stop(sequence);
        while output.try_recv().is_ok() {}
        s.client(Client::Task(submit()));
        assert!(output.try_recv().is_err());
        s.client(Client::Task(cancel()));
        assert_eq!(output.try_recv().unwrap(), error);
        let id = s.awaiting_stop.as_ref().unwrap().1.clone();
        s.client(Client::AckStop { id });
        assert_eq!(stop.await, crate::StatusCode::NO_CONTENT);
        s.client(Client::Task(submit()));
        assert_eq!(output.try_recv().unwrap(), error);
    }

    #[test]
    fn heartbeat_deadline_starts_on_opt_in_and_cannot_be_revived() {
        let lease = Heartbeat::default();
        assert!(!lease.expired());
        assert!(lease.deadline.read().unwrap().is_none());
        let start = Instant::now();
        assert!(lease.renew(start));
        assert!(lease.renew(start + Duration::from_secs(5)));
        assert!(!lease.renew(start + Duration::from_secs(11)));
        assert!(!lease.renew(start + Duration::from_secs(12)));
        assert_eq!(
            *lease.deadline.read().unwrap(),
            Some(start + Duration::from_secs(11))
        );
    }

    #[tokio::test]
    async fn heartbeat_expiry_precedes_tick_approval_and_host_completion() {
        for event in ["tick", "heartbeat", "approve", "completion", "publish"] {
            let (mut s, mut output) = session().await;
            s.client(Client::Heartbeat { id: 1 });
            s.client(Client::Text {
                text: "type into notes: hello".into(),
                done: true,
            });
            let op = s.active.as_ref().expect("expected pending approval");
            let (id, wire_id) = (op.id, op.wire_id);
            let flag = op.cancelled.clone();
            while output.try_recv().is_ok() {}
            *s.heartbeat.deadline.write().unwrap() = Some(Instant::now());
            match event {
                "tick" => s.tick(),
                "heartbeat" => s.client(Client::Heartbeat { id: 2 }),
                "approve" => s.client(Client::Approve {
                    id: wire_id,
                    allow: true,
                }),
                "completion" => s.handle(Event::Host {
                    id,
                    result: Ok("late".into()),
                }),
                "publish" => s.finish_action(Ok("late".into()), false),
                _ => unreachable!(),
            }
            assert!(s.disconnected, "{event}");
            assert!(flag.load(Ordering::Acquire), "{event}");
            assert!(s.active.is_none() && s.turn.results.is_empty(), "{event}");
            assert!(output.try_recv().is_err(), "{event}");
            assert!(!s.cfg.lifetime.revoked(), "{event}");
        }
    }

    #[tokio::test]
    async fn heartbeat_does_not_change_or_restart_the_active_plan() {
        let (mut s, mut output) = session().await;
        s.client(Client::Text {
            text: "What is a comet?".into(),
            done: true,
        });
        let id = s.plan.as_ref().unwrap().0;
        while output.try_recv().is_ok() {}
        s.client(Client::Heartbeat { id: 42 });
        assert_eq!(s.plan.as_ref().unwrap().0, id);
        assert_eq!(s.turn.input, "What is a comet?");
        let Message::Text(raw) = output.try_recv().unwrap() else {
            panic!("expected a heartbeat echo")
        };
        assert_eq!(
            serde_json::from_str::<Value>(&raw).unwrap(),
            json!({"type":"heartbeat","id":42})
        );
        assert!(output.try_recv().is_err());
        *s.heartbeat.deadline.write().unwrap() = Some(Instant::now());
        s.handle(Event::Model(Input::ModelText {
            id,
            text: "late".into(),
        }));
        assert!(s.disconnected && s.plan.is_none());
        assert!(s.turn.output.is_empty());
        assert!(output.try_recv().is_err());
    }

    // Hold the receiver idle to deterministically simulate a slow synthesizer.
    fn start_speech(s: &mut Session) -> mpsc::Receiver<String> {
        s.client(Client::Tts { enabled: false });
        s.drive(Input::SpeechStart);
        s.client(Client::Tts { enabled: true });
        let (sender, receiver) = mpsc::channel(VOICE_SLOTS);
        let task = tokio::spawn(std::future::pending());
        s.speech = Some(SpeechWorker::new(Worker { sender, task }));
        receiver
    }

    #[tokio::test]
    async fn revoked_session_discards_queued_model_and_controller_input() {
        let (mut s, mut output) = session().await;
        s.client(Client::Tts { enabled: false });
        s.client(Client::Text {
            text: "Use the open_app tool to launch the calculator.".into(),
            done: true,
        });
        let id = s.plan.as_ref().expect("expected a planner request").0;
        while output.try_recv().is_ok() {}
        // Simulate revocation between the socket or model becoming ready and
        // processing the selected event. The worker has not been polled yet.
        s.cfg.lifetime.revoke();
        s.handle(Event::Model(Input::ModelDone {
            id,
            calls: vec![Action::OpenApp {
                app: App::Calculator,
            }],
        }));
        s.awaiting_stop = Some((5, "receipt".into()));
        s.client(Client::AckStop {
            id: "receipt".into(),
        });
        assert!(s.awaiting_stop.is_some());
        s.awaiting_stop = None;
        s.client(Client::Mic { enabled: true });
        s.client(Client::Text {
            text: "Open Terminal".into(),
            done: true,
        });
        assert!(s.mic.is_none());
        assert!(s.active.is_none());
        assert!(!s.disconnected);
        assert!(output.try_recv().is_err());
        s.plan.take().unwrap().1.await.unwrap();
    }

    #[tokio::test]
    async fn speculative_burst_drains_in_order_after_model_done() {
        let (mut s, _output) = session().await;
        let mut receiver = start_speech(&mut s);
        let query = "Explain photosynthesis?";
        s.transcript(query.into(), false);
        let effects = s.engine.push(Input::Tick, 1000);
        let [Effect::Plan {
            id,
            speculative: true,
            ..
        }] = effects.as_slice()
        else {
            panic!("expected speculative request");
        };
        let text = (0..640)
            .map(|i| format!("Item {i} café."))
            .collect::<Vec<_>>()
            .join(" ");
        s.drive(Input::ModelText {
            id: *id,
            text: text.clone(),
        });
        s.drive(Input::ModelDone {
            id: *id,
            calls: vec![],
        });
        assert!(receiver.is_empty());
        s.transcript(query.into(), true);
        assert_eq!(s.engine.stats().reused, 1);
        assert_eq!(s.turn.output, text);
        assert_eq!(receiver.len(), VOICE_SLOTS);
        assert!(s.speech.as_ref().unwrap().bytes > 0);
        let mut spoken = Vec::new();
        while let Ok(phrase) = receiver.try_recv() {
            assert!(phrase.len() <= VOICE_BATCH_BYTES);
            spoken.push(phrase);
            s.tick();
        }
        assert_eq!(spoken[0], "Item 0 café.");
        assert_eq!(spoken.join(" "), text);
        assert_eq!(s.speech.as_ref().unwrap().bytes, 0);
        assert!(!s.turn.speech_failed);
    }

    #[tokio::test]
    async fn planner_failure_interrupts_playback_and_preserves_only_completed_turns() {
        let (mut s, mut output) = session().await;
        let history = vec![
            json!({"role":"user","content":"Earlier question"}),
            json!({"role":"assistant","content":"Earlier answer"}),
        ];
        s.history.clone_from(&history);
        let (sender, _frames) = mpsc::channel(1);
        s.mic = Some(Worker {
            sender,
            task: tokio::spawn(std::future::pending()),
        });
        let mut old = start_speech(&mut s);
        let generation = s.speech_generation;
        s.transcript("Give a forecast?".into(), true);
        let id = s.plan.as_ref().unwrap().0;
        s.handle(Event::Model(Input::ModelText {
            id,
            text: "Cloudy today. Tomorrow".into(),
        }));
        assert_eq!(old.try_recv().unwrap(), "Cloudy today.");
        s.handle(Event::Speech {
            generation,
            chunk: vec![1, 0],
        });
        s.handle(Event::Model(Input::ModelText {
            id,
            text: " it will".into(),
        }));
        assert!(s.turn.reply_changed);
        let mut playing = false;
        while let Ok(frame) = output.try_recv() {
            playing |= matches!(frame, Message::Binary(_));
        }
        assert!(playing);

        s.handle(Event::Model(Input::ModelError {
            id,
            error: "Lost planner stream.".into(),
        }));
        assert!(s.speech.is_none() && old.is_closed() && old.is_empty());
        assert!(s.mic.is_some() && s.plan.is_none());
        assert_eq!(s.history, history);
        s.handle(Event::Speech {
            generation,
            chunk: vec![2, 0],
        });
        s.handle(Event::Model(Input::ModelDone { id, calls: vec![] }));
        s.tick();
        let mut events = Vec::new();
        while let Ok(frame) = output.try_recv() {
            let Message::Text(text) = frame else {
                panic!("stale audio crossed the failure");
            };
            events.push(serde_json::from_str::<Value>(&text).unwrap());
        }
        assert_eq!(
            events,
            [
                json!({"type":"error","message":"Lost planner stream."}),
                json!({"type":"clear_audio"}),
                json!({"type":"reply","text":"","final":true,"interrupted":true}),
                json!({"type":"state","state":"listening"}),
            ]
        );

        let mut fresh = start_speech(&mut s);
        s.transcript("What is two plus two?".into(), true);
        let next = s.plan.as_ref().unwrap().0;
        s.handle(Event::Model(Input::ModelText {
            id: next,
            text: "Four".into(),
        }));
        s.handle(Event::Model(Input::ModelDone {
            id: next,
            calls: vec![],
        }));
        assert_eq!(fresh.try_recv().unwrap(), "Four");
        assert!(fresh.is_empty());
        assert_eq!(s.history.len(), 4);
        assert_eq!(s.history[..2], history);
        assert_eq!(s.history[2]["content"], "What is two plus two?");
        assert_eq!(s.history[3]["content"], "Four");
    }

    #[tokio::test]
    async fn stop_with_a_full_queue_discards_pending_and_late_audio() {
        let (mut s, mut output) = session().await;
        let blocked = start_speech(&mut s);
        let generation = s.speech_generation;
        for _ in 0..64 {
            s.speak("Old.".into());
        }
        assert!(s.speech.as_ref().unwrap().bytes > 0);
        s.client(Client::Stop);
        assert!(blocked.is_closed());
        assert!(s.speech.is_none());
        let mut fresh = start_speech(&mut s);
        s.handle(Event::Speech {
            generation,
            chunk: vec![1, 0],
        });
        s.handle(Event::SpeechError {
            generation,
            error: "stale".into(),
        });
        s.tick();
        s.speak("New.".into());
        assert_eq!(fresh.try_recv().unwrap(), "New.");
        assert!(fresh.is_empty());
        s.handle(Event::Speech {
            generation: s.speech_generation,
            chunk: vec![2, 0],
        });
        let mut heard = Vec::new();
        while let Ok(frame) = output.try_recv() {
            if let Message::Binary(bytes) = frame {
                heard.extend_from_slice(&bytes);
            }
        }
        assert_eq!(heard, [2, 0]);
    }

    #[tokio::test]
    async fn speech_error_or_capacity_limit_silences_only_this_turn() {
        let (mut s, _output) = session().await;
        for fail_provider in [true, false] {
            let blocked = start_speech(&mut s);
            if fail_provider {
                s.handle(Event::SpeechError {
                    generation: s.speech_generation,
                    error: "provider failed".into(),
                });
            } else {
                for _ in 0..VOICE_SLOTS + VOICE_BACKLOG_BYTES / 256 {
                    s.speak("x".repeat(256));
                }
                assert_eq!(s.speech.as_ref().unwrap().bytes, VOICE_BACKLOG_BYTES);
                s.speak("Overflow".into());
            }
            assert!(blocked.is_closed());
            assert!(s.turn.speech_failed);
            s.speak("Never read just the end.".into());
            assert!(s.speech.is_none());
            let mut fresh = start_speech(&mut s);
            s.speak("Recovered.".into());
            assert_eq!(fresh.try_recv().unwrap(), "Recovered.");
        }
    }

    #[test]
    fn local_window_commands_are_outbound_only() {
        for action in [
            Action::ListWindows,
            Action::InspectWindow {
                target: "window 1".into(),
                goal: Some("find undo".into()),
            },
            Action::PressControl { number: 1 },
            Action::FocusWindow {
                target: "window 2".into(),
            },
            Action::MinimizeWindow {
                target: "window 2".into(),
            },
            Action::PlaceWindow {
                target: "slack".into(),
                layout: rt_protocol::Layout::Left,
            },
        ] {
            let json = json!(&action);
            assert!(json["kind"].is_string());
            assert!(serde_json::from_value::<Action>(json).is_err());
            assert!(!approved_sequence(None, std::slice::from_ref(&action)));
            assert!(!approved_sequence(Some(App::Browser), &[action]));
        }
    }

    #[test]
    fn untrusted_controls_can_only_propose_one_matching_press() {
        let app = App::Notes;
        let inspect = Action::InspectUi { app };
        let press = Action::ActivateControl {
            app,
            handle: "untrusted".into(),
        };
        let other = Action::FocusApp { app: App::Terminal };
        assert!(approved_sequence(None, &[other.clone(), inspect.clone()]));
        assert!(!approved_sequence(None, &[inspect, other.clone()]));
        assert!(!approved_sequence(None, std::slice::from_ref(&press)));
        assert!(!approved_sequence(Some(app), std::slice::from_ref(&other)));
        assert!(!approved_sequence(
            Some(App::Editor),
            std::slice::from_ref(&press)
        ));
        assert!(approved_sequence(Some(app), std::slice::from_ref(&press)));
        assert!(approved_sequence(Some(app), &[]));
        assert!(!approved_sequence(Some(app), &[press.clone(), press]));
    }
}
