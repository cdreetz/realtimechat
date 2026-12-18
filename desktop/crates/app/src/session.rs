//! The single writer to the inference engine. No provider or desktop I/O
//! runs on this path. All workers are bounded and tied to the socket lifetime.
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
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc,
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
    Task(tasks::Request),
    Stop,
}

pub enum Event {
    Transcript {
        generation: u64,
        text: String,
        done: bool,
    },
    MicError {
        generation: u64,
        error: String,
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
        result: Result<Box<rt_host::Insertion>, String>,
    },
    TaskError(String),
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

struct Operation {
    id: u64,
    wire_id: u64,
    action: Action,
    early: bool,
    start: Instant,
    work: Option<JoinHandle<()>>,
    cancelled: Arc<AtomicBool>,
    destination: Option<Box<rt_host::Insertion>>,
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
    fn update(&self, status: &str, detail: &str) -> Value {
        let action = match &self.action {
            Action::ActivateControl { app, .. } => json!({"kind":"activate_control","app":app}),
            other => json!(other),
        };
        json!({"type":"action","id":self.wire_id,"action":action,"early":self.early,
            "status":status,"detail":detail,"ms":self.start.elapsed().as_millis()})
    }
}

#[derive(Default)]
struct Turn {
    // Tracks partial ingress separately from any work left after finalization.
    input: String,
    output: String,
    results: Vec<Value>,
    typed: bool,
    voice: bool,
    waiting: Option<Instant>,
    first_audio: bool,
    first_action: bool,
    reply_changed: bool,
    inspected: Option<rt_protocol::App>,
}

struct Session {
    cfg: Arc<Config>,
    engine: Engine,
    tx: Sender<Event>,
    outbound: Sender<Message>,
    disconnected: bool,
    clock: Instant,
    started: Instant,
    asr_generation: u64,
    speech_generation: u64,
    vad: Vad,
    mic: Option<Worker<Audio>>,
    tts: bool,
    speech: Option<Worker<String>>,
    plan: Option<(u64, JoinHandle<()>)>,
    active: Option<Operation>,
    history: Vec<Value>,
    turn: Turn,
}
impl Drop for Session {
    fn drop(&mut self) {
        self.active.take();
        self.cancel_plan();
        rt_host::clear_controls();
    }
}

pub async fn run(socket: WebSocket, cfg: Arc<Config>) {
    let (mut sink, mut stream) = socket.split();
    let (tx, mut events) = mpsc::channel(64);
    let (outbound, mut output) = mpsc::channel(96);
    let mut writer = tokio::spawn(async move {
        while let Some(frame) = output.recv().await {
            if sink.send(frame).await.is_err() {
                return;
            }
        }
    });
    let mut emergency = cfg.stop.subscribe();
    let mut snapshots = cfg.tasks.as_ref().map(|t| t.snapshots.clone());
    let mut s = Session {
        engine: Engine::new(cfg.chat.is_some()),
        cfg,
        tx,
        outbound,
        disconnected: false,
        clock: Instant::now(),
        started: Instant::now(),
        asr_generation: 0,
        speech_generation: 0,
        vad: Vad::default(),
        mic: None,
        tts: false,
        speech: None,
        plan: None,
        active: None,
        history: Vec::new(),
        turn: Turn::default(),
    };
    s.emit(
        json!({"type":"ready","platform":std::env::consts::OS,"live":s.cfg.live,"local_asr":s.cfg.local_asr(),
        "tasks":s.cfg.tasks.is_some(),"voice":s.has_asr(),"tts":s.cfg.key.is_some() || s.cfg.piper.is_some(),"agent":s.cfg.chat.is_some(),
        "model":s.cfg.chat.as_ref().map(|m|m.model.as_str()).unwrap_or("Local commands")}),
    );
    if let Some(rx) = &mut snapshots {
        s.emit(json!({"type":"tasks","items":*rx.borrow_and_update()}));
    }
    let mut time = tokio::time::interval(Duration::from_millis(16));
    time.set_missed_tick_behavior(MissedTickBehavior::Skip);
    while !s.disconnected {
        tokio::select! {
            biased;
            _ = emergency.changed() => s.client(Client::Stop),
            _ = &mut writer => break,
            _ = time.tick() => s.tick(),
            update = async { snapshots.as_mut().unwrap().changed().await }, if snapshots.is_some() => {
                if update.is_err() {
                    snapshots = None;
                    s.error("Task store unavailable. Background processing stopped.");
                } else {
                    s.emit(json!({"type":"tasks","items":*snapshots.as_mut().unwrap().borrow_and_update()}));
                }
            },
            // A buffered Stop or disconnect takes priority over a host
            // result that might dispatch the next pending mutation.
            message = stream.next() => match message {
                Some(Ok(Message::Text(raw))) => match serde_json::from_str(&raw) {
                    Ok(command) => s.client(command),
                    Err(_) => s.error("Invalid client message."),
                },
                Some(Ok(Message::Binary(frame))) => s.frame(&frame),
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => (),
                _ => break,
            },
            Some(event) = events.recv() => s.handle(event),
        }
    }
    writer.abort();
}

impl Session {
    fn send(&mut self, frame: Message) {
        if self.outbound.try_send(frame).is_err() {
            self.disconnected = true;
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
            .active
            .as_ref()
            .is_some_and(|op| op.work.is_none() && op.start.elapsed() >= Duration::from_secs(45))
        {
            self.finish_action(Err("Approval expired.".into()), true);
        }
        self.drive(Input::Tick);
    }

    fn task(&mut self, request: tasks::Request) {
        let Some(tasks) = &self.cfg.tasks else {
            self.error("Background tasks require a configured planner.");
            return;
        };
        match tasks.request(request) {
            Ok(reply) => {
                let tx = self.tx.clone();
                tokio::spawn(async move {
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

    fn client(&mut self, command: Client) {
        match command {
            Client::Task(request) => self.task(request),
            Client::Stop => {
                self.stop_mic();
                self.drive(Input::Interrupt);
            }
            Client::Mic { enabled: true } => {
                if self.turn.typed {
                    self.drive(Input::Interrupt)
                }
                if self.mic.is_none() {
                    self.start_mic();
                }
                self.rest();
            }
            Client::Mic { enabled: false } => {
                self.stop_mic();
                if self.turn.voice {
                    self.drive(Input::Interrupt)
                }
                self.rest();
            }
            Client::Tts { enabled } => {
                self.tts = enabled && (self.cfg.key.is_some() || self.cfg.piper.is_some());
                if !self.tts {
                    self.drop_voice();
                }
            }
            Client::Text { text, done } => {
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
                if self
                    .active
                    .as_ref()
                    .is_some_and(|op| op.wire_id == id && op.work.is_none())
                {
                    if self
                        .active
                        .as_ref()
                        .is_some_and(|op| op.start.elapsed() >= Duration::from_secs(45))
                    {
                        self.finish_action(Err("Approval expired.".into()), true)
                    } else if allow {
                        self.dispatch()
                    } else {
                        self.finish_action(Err("Declined.".into()), true)
                    }
                }
            }
        }
    }

    fn handle(&mut self, event: Event) {
        match event {
            Event::Transcript {
                generation,
                text,
                done,
            } if generation == self.asr_generation && self.turn.voice => {
                self.transcript(text, done)
            }
            Event::MicError { generation, error } if generation == self.asr_generation => {
                self.fail_mic(&error)
            }
            Event::Speech { generation, chunk }
                if generation == self.speech_generation && self.tts =>
            {
                if !self.turn.first_audio {
                    self.turn.first_audio = true;
                    self.metric("First audio");
                }
                self.send(Message::Binary(chunk.into()));
            }
            Event::SpeechError { generation, error } if generation == self.speech_generation => {
                self.drop_voice();
                self.error(&error);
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
            Event::Destination { id, result }
                if self.active.as_ref().is_some_and(|op| op.id == id) =>
            {
                match result {
                    Err(error) => self.finish_action(Err(error), false),
                    Ok(target) => {
                        let op = self.active.as_mut().unwrap();
                        op.destination = Some(target);
                        op.work = None;
                        op.start = Instant::now();
                        let message=op.update("approval","Confirm this insertion at the current caret. Editing or switching documents invalidates this request.");
                        self.emit(message);
                    }
                }
            }
            Event::Host { id, result } if self.active.as_ref().is_some_and(|op| op.id == id) => {
                self.finish_action(result, false)
            }
            _ => (),
        }
    }

    fn transcript(&mut self, text: String, done: bool) {
        if self.turn.voice && !done {
            self.vad.partial(&text);
        }
        if self.turn.input.is_empty() && !text.is_empty() {
            self.metric("First transcript")
        }
        self.turn.input.clone_from(&text);
        self.emit(json!({"type":"transcript","text":text,"final":done}));
        if done {
            self.turn.typed = false;
            self.turn.voice = false;
            self.turn.waiting = None;
            self.state("thinking");
        }
        if let Some(objective) = tasks::background(&text) {
            if done {
                self.drive(Input::Interrupt);
                self.task(tasks::Request::Submit {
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
        self.drive(Input::Transcript {
            text,
            is_final: done,
        });
    }

    fn has_asr(&self) -> bool {
        self.cfg.key.is_some() || self.cfg.local_asr()
    }

    fn start_mic(&mut self) {
        if !self.has_asr() {
            self.fail_mic("No recognizer configured.");
            return;
        }
        self.asr_generation += 1;
        let generation = self.asr_generation;
        // The cloud stream serializes commits by item. Allow one bounded
        // recognition timeout of incoming frames while a prior chunk seals.
        // A local native decoder consumes snapshots continuously instead.
        let (sender, frames) = mpsc::channel(if self.cfg.local_asr() { 96 } else { 410 });
        let tx = self.tx.clone();
        let cfg = self.cfg.clone();
        let task = tokio::spawn(async move {
            if let Err(error) = realtime::transcribe(cfg, generation, frames, tx.clone()).await {
                let _ = tx.send(Event::MicError { generation, error }).await;
            }
        });
        self.mic = Some(Worker { sender, task });
        self.emit(json!({"type":"mic","enabled":true}));
    }

    fn stop_mic(&mut self) {
        self.asr_generation += 1;
        self.mic = None;
        self.vad.reset();
        self.emit(json!({"type":"mic","enabled":false}));
    }

    fn fail_mic(&mut self, reason: &str) {
        self.stop_mic();
        if self.turn.voice {
            self.drive(Input::Interrupt)
        }
        self.error(reason);
    }

    fn feed_mic(&mut self, audio: Audio) {
        if self
            .mic
            .as_ref()
            .is_some_and(|m| m.sender.try_send(audio).is_err())
        {
            self.fail_mic("Speech recognition fell behind. Start the mic to retry.");
        }
    }

    fn frame(&mut self, bytes: &[u8]) {
        if self.mic.is_none() {
            return;
        }
        if bytes.len() != FRAME_SAMPLES * 2 {
            self.fail_mic("Expected 20 ms of mono 24 kHz PCM.");
            return;
        }
        let mut frame = [0i16; FRAME_SAMPLES];
        for (sample, bytes) in frame.iter_mut().zip(bytes.chunks_exact(2)) {
            *sample = i16::from_le_bytes([bytes[0], bytes[1]]);
        }
        let sending = self.vad.speaking();
        let event = self.vad.push(&frame);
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
                    self.start_mic();
                }
                self.drive(Input::SpeechStart);
                self.turn.voice = true;
                self.engine.mark_voice();
                self.feed_mic(Audio::Pcm(preroll));
            }
            Some(VadEvent::End) => {
                self.turn.waiting = Some(Instant::now());
                self.feed_mic(Audio::Commit);
            }
            Some(VadEvent::Continue) | None => (),
        }
    }

    fn drop_voice(&mut self) {
        self.speech_generation += 1;
        self.speech = None;
    }

    fn prepare_voice(&mut self) {
        if self.tts && self.speech.is_none() {
            let generation = self.speech_generation;
            let (sender, phrases) = mpsc::channel(8);
            let tx = self.tx.clone();
            let cfg = self.cfg.clone();
            let task = tokio::spawn(async move {
                if let Err(error) = realtime::synthesize(cfg, generation, phrases, tx.clone()).await
                {
                    let _ = tx.send(Event::SpeechError { generation, error }).await;
                }
            });
            self.speech = Some(Worker { sender, task });
        }
    }

    fn speak(&mut self, text: String) {
        if !self.tts {
            return;
        }
        self.prepare_voice();
        if self.speech.as_ref().unwrap().sender.try_send(text).is_err() {
            self.drop_voice();
            self.error("Voice queue full. Remaining text is on screen.");
        }
    }

    fn cancel_plan(&mut self) {
        if let Some((_, task)) = self.plan.take() {
            task.abort()
        }
    }

    fn reset(&mut self) {
        self.cancel_plan();
        self.drop_voice();
        if let Some(op) = self.active.take() {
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
        let now = self.clock.elapsed().as_millis() as u64;
        for effect in self.engine.push(input, now) {
            if self.disconnected {
                return;
            }
            match effect {
                Effect::Reset { .. } => {
                    self.reset();
                    self.state("hearing");
                    // Overlap TLS and the voice handshake with incoming speech.
                    // No phrase is submitted until the scheduler commits it.
                    self.prepare_voice();
                }
                Effect::Interrupted => {
                    if self.turn.voice && self.mic.is_some() {
                        self.stop_mic();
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
                Effect::Plan { id, text, .. } => {
                    self.cancel_plan();
                    let Some(model) = self.cfg.chat.clone() else {
                        continue;
                    };
                    let access = model::access(&text);
                    let messages = if access != model::Access::Conversation {
                        model::messages(&self.history, &text, &self.turn.results, self.cfg.live)
                    } else {
                        model::conversation(&self.history, &text)
                    };
                    let tx = self.tx.clone();
                    self.metric("Model start");
                    self.plan = Some((
                        id,
                        tokio::spawn(async move {
                            let input = match model.generate(id, messages, access, &tx).await {
                                Ok(calls) => Input::ModelDone { id, calls },
                                Err(error) => Input::ModelError { id, error },
                            };
                            let _ = tx.send(Event::Model(input)).await;
                        }),
                    ));
                }
                Effect::Execute { id, action, early } => {
                    // Engine counters restart on reconnect. An approval from a
                    // previous panel must not match a new operation. IDs remain
                    // exact JS integers, and exhaustion fails closed.
                    static NEXT_WIRE_ID: AtomicU64 = AtomicU64::new(1);
                    let Ok(wire_id) =
                        NEXT_WIRE_ID.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                            (n < (1 << 53)).then_some(n + 1)
                        })
                    else {
                        self.disconnected = true;
                        return;
                    };
                    let approval = match &action {
                        Action::TypeText{..} => Some(Ok("Confirm this exact insertion.".to_string())),
                        Action::InspectUi{app} => Some(Ok(format!("Share visible control labels from {app:?} with the configured planner for this turn?"))),
                        Action::ActivateControl{app,handle} => Some(rt_host::describe_control(*app,handle)),
                        _ => None,
                    };
                    let op = Operation {
                        id,
                        wire_id,
                        action,
                        early,
                        start: Instant::now(),
                        work: None,
                        cancelled: Arc::new(AtomicBool::new(false)),
                        destination: None,
                    };
                    let reserve = if let Action::TypeText { app, .. } = &op.action {
                        Some(*app)
                    } else {
                        None
                    };
                    self.active = Some(op);
                    if let Some(app) = reserve.filter(|_| self.cfg.live && !early) {
                        self.prepare_insertion(app);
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
                Effect::Error { message } => self.error(&message),
                Effect::Done => {
                    self.turn.reply_changed = false;
                    self.turn.results.clear();
                    rt_host::clear_controls();
                    self.emit(json!({"type":"reply","text":self.turn.output,"final":true}));
                    if !self.turn.output.is_empty() {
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

    /// Resolve the exact editable target before showing consent. Waiting
    /// for the serialized host never blocks mic or Stop. A late result is
    /// fenced by its operation ID, even across immediate barge-in.
    fn prepare_insertion(&mut self, app: rt_protocol::App) {
        let op = self.active.as_mut().unwrap();
        let id = op.id;
        let cancel = op.cancelled.clone();
        let gate = self.cfg.host.clone();
        let tx = self.tx.clone();
        op.work = Some(tokio::spawn(async move {
            let flag = cancel.clone();
            let work = async move {
                let permit = gate
                    .acquire_owned()
                    .await
                    .map_err(|_| "Host unavailable.")?;
                tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    rt_host::prepare_insertion(app, &flag).map(Box::new)
                })
                .await
                .map_err(|_| "Desktop worker failed.")?
            };
            let result = match tokio::time::timeout(Duration::from_secs(5), work).await {
                Ok(result) => result,
                Err(_) => {
                    cancel.store(true, Ordering::Release);
                    Err("Timed out checking the insertion point.".into())
                }
            };
            let _ = tx.send(Event::Destination { id, result }).await;
        }));
    }

    fn dispatch(&mut self) {
        if self.disconnected {
            return;
        }
        let Some(op) = &mut self.active else { return };
        let target = op.destination.take();
        let action = op.action.clone();
        let id = op.id;
        let cancelled = op.cancelled.clone();
        let early = op.early;
        let running = op.update("running", "");
        self.emit(running);
        if !self.turn.first_action {
            self.turn.first_action = true;
            self.metric("First action");
        }
        if self.disconnected {
            return;
        }
        let gate = self.cfg.host.clone();
        let tx = self.tx.clone();
        let live = self.cfg.live;
        let task = tokio::spawn(async move {
            let result = if live {
                // Acquire before spawn_blocking. Move the permit into the actual
                // call so cancellation never lets two host mutations overlap.
                let flag = cancelled.clone();
                let work = async move {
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
                        if matches!(action, Action::TypeText { .. }) {
                            let target = target.ok_or("Insertion point was not verified.")?;
                            rt_host::insert_approved(&action, *target, &flag)
                        } else {
                            rt_host::execute_cancellable(&action, &flag)
                        }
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
                Ok("Preview only. No desktop changes.".into())
            };
            let _ = tx.send(Event::Host { id, result }).await;
        });
        let active = self.active.as_mut().unwrap();
        active.start = Instant::now();
        active.work = Some(task);
    }

    fn finish_action(&mut self, result: Result<String, String>, cancelled: bool) {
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
        self.emit(op.update(
            if cancelled {
                "cancelled"
            } else if ok {
                "done"
            } else {
                "failed"
            },
            &detail,
        ));
        self.turn
            .results
            .push(json!({"action":op.action,"result":{"ok":ok,"detail":raw}}));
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

fn approved_sequence(inspected: Option<rt_protocol::App>, calls: &[Action]) -> bool {
    if let Some(expected) = inspected {
        return calls.is_empty()
            || matches!(calls,[Action::ActivateControl{app,..}] if *app==expected);
    }
    calls.iter().enumerate().all(|(i, call)| match call {
        Action::InspectUi { .. } => i + 1 == calls.len(),
        Action::ActivateControl { .. } => false,
        _ => true,
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    use rt_protocol::App;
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
