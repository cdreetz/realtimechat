//! The single writer to the inference engine. No provider or desktop I/O
//! runs on this path. All workers are bounded and tied to the socket lifetime.
use crate::{
    model,
    realtime::{self, Audio},
    Config,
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
    sync::Arc,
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
    action: Action,
    early: bool,
    start: Instant,
    work: Option<JoinHandle<()>>,
}
impl Drop for Operation {
    fn drop(&mut self) {
        if let Some(work) = &self.work {
            work.abort()
        }
    }
}
impl Operation {
    fn update(&self, status: &str, detail: &str) -> Value {
        json!({"type":"action","id":self.id,"action":self.action,"early":self.early,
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
        self.cancel_plan();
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
        "voice":s.has_asr(),"tts":s.cfg.key.is_some(),"agent":s.cfg.chat.is_some(),
        "model":s.cfg.chat.as_ref().map(|m|m.model.as_str()).unwrap_or("Local commands")}),
    );
    let mut time = tokio::time::interval(Duration::from_millis(30));
    time.set_missed_tick_behavior(MissedTickBehavior::Skip);
    while !s.disconnected {
        tokio::select! {
            _ = &mut writer => break,
            Some(event) = events.recv() => s.handle(event),
            _ = time.tick() => s.tick(),
            message = stream.next() => match message {
                Some(Ok(Message::Text(raw))) => match serde_json::from_str(&raw) {
                    Ok(command) => s.client(command),
                    Err(_) => s.error("Invalid client message."),
                },
                Some(Ok(Message::Binary(frame))) => s.frame(&frame),
                Some(Ok(Message::Ping(_) | Message::Pong(_))) => (),
                _ => break,
            }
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

    fn client(&mut self, command: Client) {
        match command {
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
                self.tts = enabled && self.cfg.key.is_some();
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
                    .is_some_and(|op| op.id == id && op.work.is_none())
                {
                    if allow {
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
            Event::Model(input) => self.drive(input),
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
        let (sender, frames) = mpsc::channel(96);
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
                self.feed_mic(Audio::Pcm(preroll));
            }
            Some(VadEvent::End) => {
                self.turn.waiting = Some(Instant::now());
                self.feed_mic(Audio::Commit);
            }
            None => (),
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
            self.emit(op.update(
                "cancelled",
                if op.work.is_some() {
                    "Stopped waiting. An action already sent to the OS may finish."
                } else {
                    "Approval cancelled."
                },
            ));
        }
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
                    let messages =
                        model::messages(&self.history, &text, &self.turn.results, self.cfg.live);
                    let tx = self.tx.clone();
                    self.metric("Model start");
                    self.plan = Some((
                        id,
                        tokio::spawn(async move {
                            let input = match model.generate(id, messages, &tx).await {
                                Ok(calls) => Input::ModelDone { id, calls },
                                Err(error) => Input::ModelError { id, error },
                            };
                            let _ = tx.send(Event::Model(input)).await;
                        }),
                    ));
                }
                Effect::Execute { id, action, early } => {
                    let approval = matches!(action, Action::TypeText { .. });
                    let op = Operation {
                        id,
                        action,
                        early,
                        start: Instant::now(),
                        work: None,
                    };
                    if approval {
                        self.emit(op.update("approval", "Confirm this exact insertion."));
                    }
                    self.active = Some(op);
                    if !approval {
                        self.dispatch()
                    }
                }
                Effect::Reply { text } => {
                    self.turn.output.push_str(&text);
                    self.emit(json!({"type":"reply","text":self.turn.output,"final":false}));
                }
                Effect::Speak { text } => self.speak(text),
                Effect::Error { message } => self.error(&message),
                Effect::Done => {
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

    fn dispatch(&mut self) {
        if self.disconnected {
            return;
        }
        let Some(op) = &self.active else { return };
        let action = op.action.clone();
        let id = op.id;
        self.emit(op.update("running", ""));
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
                let Ok(permit) = gate.acquire_owned().await else {
                    return;
                };
                let work = tokio::task::spawn_blocking(move || {
                    let _permit = permit;
                    rt_host::execute(&action)
                });
                match tokio::time::timeout(Duration::from_secs(10), work).await {
                    Ok(Ok(result)) => result,
                    Ok(Err(_)) => Err("Desktop worker failed.".into()),
                    Err(_) => Err("Desktop did not respond. Check the app before retrying.".into()),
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
        let detail = result.unwrap_or_else(|e| e);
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
            .push(json!({"action":op.action,"result":{"ok":ok,"detail":detail}}));
        self.drive(Input::ActionResult {
            id: op.id,
            ok,
            detail,
        });
    }
}
