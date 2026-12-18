//! Authorized realtime transcription. A single warm model is shared, while
//! every websocket owns its utterance, resampled prefix and cancellation.
#![cfg(feature = "asr")]

use axum::extract::ws::{Message, WebSocket};
use rt_local_asr::{Recognizer, Segment};
use serde_json::{json, Value};
use std::{
    future::Future,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};
use tokio::{
    sync::{Mutex, Semaphore},
    time::{sleep_until, timeout, timeout_at, Instant},
};

const RATE: usize = 24_000;
const MAX_SEGMENT: usize = 25 * RATE;
const MAX_PENDING: usize = 2 * RATE;
const MAX_FRAME: usize = 32 * 1024;
const MODEL_BUDGET: Duration = Duration::from_secs(7);
const FRAGMENT_IDLE: Duration = Duration::from_secs(8);
const SOCKET_LIMIT: usize = 8;

type Decode = dyn FnMut(&mut Segment, bool, &AtomicBool) -> Result<String, String> + Send;

#[derive(Clone)]
pub struct Asr {
    model: Arc<Mutex<Box<Decode>>>,
    sessions: Arc<Semaphore>,
}

#[derive(Debug, PartialEq)]
enum Fault {
    Closed,
    Invalid,
    Busy,
    Inference,
}

impl Asr {
    /// Load once before binding the authorized route. CUDA builds require an
    /// initializable NVIDIA device. CPU mode exists for development and tests.
    pub fn load(path: &str) -> Result<Self, String> {
        let mut model = Recognizer::load_with_gpu(path, cfg!(feature = "cuda"))?;
        Ok(Self::new(Box::new(move |segment, done, cancel| {
            model.decode_with_cancel(segment, done, Some(cancel))
        })))
    }

    fn new(model: Box<Decode>) -> Self {
        Self {
            model: Arc::new(Mutex::new(model)),
            sessions: Arc::new(Semaphore::new(SOCKET_LIMIT)),
        }
    }

    /// The authorized upgrade must also cap frame and message sizes at 32 KiB
    /// to bound tungstenite's allocation before a message reaches this method.
    pub async fn serve(&self, mut socket: WebSocket) {
        let result = match self.sessions.try_acquire() {
            Ok(_permit) => self.transcribe(&mut socket).await,
            Err(_) => Err(Fault::Busy),
        };
        let code = match result {
            Err(Fault::Busy) => "speech_overloaded",
            Err(Fault::Invalid) => "invalid_speech_input",
            Err(Fault::Inference) => "speech_failed",
            Err(Fault::Closed) | Ok(()) => return,
        };
        // Never forward provider diagnostics, model paths, audio or hypotheses
        // on failure. Dropping this socket discards its entire pending segment.
        let _ = send(&mut socket, json!({"type":"error","error":{"code":code}})).await;
    }

    async fn transcribe(&self, socket: &mut WebSocket) -> Result<(), Fault> {
        let opened = Instant::now();
        #[cfg(feature = "asr-timing")]
        let socket_id = {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
            NEXT.fetch_add(1, Ordering::Relaxed)
        };
        let mut input = Input::default();
        let mut segment = Segment::default();
        let setup = opened + Duration::from_secs(8);
        while !input.configured {
            timeout_at(setup, input.read(socket))
                .await
                .map_err(|_| Fault::Invalid)??;
        }
        loop {
            while !segment.due(input.committed()) {
                input.read(socket).await?;
                input.append_to(&mut segment)?;
            }

            // Preserve FIFO position during incoming frames. Acquire before
            // spawning so cancelled waiters cannot fill the blocking pool.
            #[cfg(feature = "asr-timing")]
            let eligible = Instant::now();
            let deadline = input
                .commit_deadline
                .unwrap_or_else(|| Instant::now() + MODEL_BUDGET);
            let mut model = input
                .drain(socket, self.model.clone().lock_owned(), deadline, None)
                .await?;
            #[cfg(feature = "asr-timing")]
            let acquired = Instant::now();
            input.append_to(&mut segment)?;
            let done = input.committed();
            let cancel = Cancel::default();
            let flag = cancel.0.clone();
            #[cfg(feature = "asr-timing")]
            let queued = Instant::now();
            let task = tokio::task::spawn_blocking(move || {
                #[cfg(feature = "asr-timing")]
                let started = Instant::now();
                let result = model(&mut segment, done, &flag);
                #[cfg(feature = "asr-timing")]
                let result = (result, started, Instant::now());
                (segment, result)
            });
            let (next, result) = input
                .drain(socket, task, deadline, (!done).then_some(&cancel))
                .await?
                .map_err(|_| Fault::Inference)?;
            #[cfg(feature = "asr-timing")]
            let (result, started, finished) = result;
            segment = next;
            #[cfg(feature = "asr-timing")]
            let timing = Timing {
                socket_id,
                opened,
                eligible,
                acquired,
                queued,
                started,
                finished,
                joined: Instant::now(),
                done,
                blank: result.as_ref().is_ok_and(|s| s.trim().is_empty()),
            };
            // A pending commit supersedes any in-flight partial. Re-decode
            // with final semantics, including acoustic corrections.
            if !done && input.committed() {
                #[cfg(feature = "asr-timing")]
                timing.report(&input, false);
                continue;
            }
            let text = result.map_err(|_| Fault::Inference)?;
            if text.len() > 16 * 1024 {
                return Err(Fault::Inference);
            }
            // Avoid giving the client an actionable but obsolete partial
            // when decoding has fallen more than half a second behind.
            let fresh = done || input.pending.len() <= RATE / 2;
            if fresh {
                send(socket, json!({"type":"transcript","segment":input.completed + 1,"text":text,"final":done})).await?;
            }
            #[cfg(feature = "asr-timing")]
            timing.report(&input, fresh);
            if done {
                // Only a final resets state. The client waits for that final
                // before sending audio from the next acoustic segment.
                input = Input {
                    configured: true,
                    completed: input.completed + 1,
                    ..Input::default()
                };
            } else {
                input.append_to(&mut segment)?;
            }
        }
    }
}

// Test builds only. Record completed passes, including discarded hypotheses.
// Timestamps are relative to socket admission. No wall clock, addresses,
// credentials, PCM, transcript content, or upstream diagnostics.
#[cfg(feature = "asr-timing")]
struct Timing {
    socket_id: u64,
    opened: Instant,
    eligible: Instant,
    acquired: Instant,
    queued: Instant,
    started: Instant,
    finished: Instant,
    joined: Instant,
    done: bool,
    blank: bool,
}

#[cfg(feature = "asr-timing")]
impl Timing {
    fn record(&self, input: &Input, sent: bool, end: Instant) -> Value {
        let ms = |start: Instant, stop: Instant| (stop - start).as_micros() as f64 / 1000.;
        let first = input.first_pcm.unwrap_or(self.opened);
        json!({
            "socket": self.socket_id,
            "segment": input.completed + 1,
            "first_pcm_ms": ms(self.opened, first),
            "eligible_ms": ms(self.opened, self.eligible),
            "lock_ms": ms(self.eligible, self.acquired),
            "spawn_ms": ms(self.queued, self.started),
            "decode_ms": ms(self.started, self.finished),
            "join_ms": ms(self.finished, self.joined),
            "send_ms": if sent { ms(self.joined, end) } else { 0. },
            "end_ms": ms(self.opened, end),
            "samples": input.received - input.pending.len(),
            "pending_ms": input.pending.len() * 1000 / RATE,
            "stale": u8::from(!self.done && input.pending.len() > RATE / 2),
            "superseded": u8::from(!self.done && input.committed()),
            "blank": u8::from(self.blank),
            "done": u8::from(self.done),
            "sent": u8::from(sent),
        })
    }

    fn report(&self, input: &Input, sent: bool) {
        use std::io::Write;
        let row = self.record(input, sent, Instant::now());
        let _ = writeln!(std::io::stderr().lock(), "{row}");
    }
}

async fn send(socket: &mut WebSocket, event: Value) -> Result<(), Fault> {
    timeout(
        Duration::from_secs(1),
        socket.send(Message::Text(event.to_string().into())),
    )
    .await
    .map_err(|_| Fault::Closed)?
    .map_err(|_| Fault::Closed)
}

#[derive(Default)]
struct Cancel(Arc<AtomicBool>);

impl Drop for Cancel {
    fn drop(&mut self) {
        // spawn_blocking cannot itself be aborted once native inference starts.
        self.0.store(true, Ordering::Relaxed);
    }
}

#[derive(Default)]
struct Input {
    configured: bool,
    completed: u64,
    received: usize,
    pending: Vec<i16>,
    fragment_deadline: Option<Instant>,
    commit_deadline: Option<Instant>,
    #[cfg(feature = "asr-timing")]
    first_pcm: Option<Instant>,
}

impl Input {
    fn committed(&self) -> bool {
        self.commit_deadline.is_some()
    }

    async fn read(&mut self, socket: &mut WebSocket) -> Result<(), Fault> {
        // Quiet before speech is unlimited. Once a fragment starts, only
        // new PCM extends its deadline, even during model contention.
        let packet = if let Some(end) = self.fragment_deadline {
            timeout_at(end, socket.recv())
                .await
                .map_err(|_| Fault::Invalid)?
        } else {
            socket.recv().await
        };
        let msg = packet.ok_or(Fault::Closed)?.map_err(|_| Fault::Closed)?;
        self.receive(msg)
    }

    fn receive(&mut self, message: Message) -> Result<(), Fault> {
        self.receive_at(message, Instant::now())
    }

    fn receive_at(&mut self, message: Message, now: Instant) -> Result<(), Fault> {
        // timeout_at polls ready I/O first. A buffered Ping or late commit
        // must not revive an expired grant for this fragment.
        if self.fragment_deadline.is_some_and(|end| now >= end) {
            return Err(Fault::Invalid);
        }
        match message {
            Message::Close(_) => return Err(Fault::Closed),
            Message::Ping(_) | Message::Pong(_) => (),
            Message::Text(text) if text.len() <= 4096 => {
                let data: Value = serde_json::from_str(&text).map_err(|_| Fault::Invalid)?;
                match data["type"].as_str() {
                    Some("session.update") if !self.configured => {
                        let session = &data["session"];
                        let audio = &session["audio"]["input"];
                        if session["type"] != "transcription"
                            || audio["format"]["type"] != "audio/pcm"
                            || audio["format"]["rate"] != RATE
                            || audio.get("turn_detection") != Some(&Value::Null)
                        {
                            return Err(Fault::Invalid);
                        }
                        self.configured = true;
                    }
                    Some("input_audio_buffer.commit")
                        if self.received > 0
                            && !self.committed()
                            && data["segment"].as_u64() == Some(self.completed + 1) =>
                    {
                        self.fragment_deadline = None;
                        self.commit_deadline = Some(now + MODEL_BUDGET);
                    }
                    _ => return Err(Fault::Invalid),
                }
            }
            Message::Binary(bytes) if self.configured && !self.committed() => {
                if bytes.is_empty() || bytes.len() > MAX_FRAME || !bytes.len().is_multiple_of(2) {
                    return Err(Fault::Invalid);
                }
                let count = bytes.len() / 2;
                if self.received + count > MAX_SEGMENT {
                    return Err(Fault::Invalid);
                }
                if self.pending.len() + count > MAX_PENDING {
                    return Err(Fault::Busy);
                }
                #[cfg(feature = "asr-timing")]
                self.first_pcm.get_or_insert(now);
                self.fragment_deadline = Some(now + FRAGMENT_IDLE);
                self.received += count;
                self.pending.extend(
                    bytes
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .copied()
                        .map(i16::from_le_bytes),
                );
            }
            _ => return Err(Fault::Invalid),
        }
        Ok(())
    }

    fn append_to(&mut self, segment: &mut Segment) -> Result<(), Fault> {
        segment.push(&self.pending).map_err(|_| Fault::Invalid)?;
        self.pending.clear();
        Ok(())
    }

    async fn drain<T>(
        &mut self,
        socket: &mut WebSocket,
        work: impl Future<Output = T>,
        deadline: Instant,
        partial: Option<&Cancel>,
    ) -> Result<T, Fault> {
        tokio::pin!(work);
        loop {
            tokio::select! {
                biased;
                _ = sleep_until(deadline) => return Err(Fault::Busy),
                result = &mut work => return Ok(result),
                event = self.read(socket) => {
                    event?;
                    if let Some(flag) = partial {
                        if self.committed() {
                            flag.0.store(true, Ordering::Relaxed);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
