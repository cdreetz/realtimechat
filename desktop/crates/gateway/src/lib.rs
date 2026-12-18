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
        let mut input = Input::default();
        let mut segment = Segment::default();
        let setup = Instant::now() + Duration::from_secs(8);
        while !input.configured {
            timeout_at(setup, input.read(socket))
                .await
                .map_err(|_| Fault::Invalid)??;
        }
        loop {
            while !segment.due(input.committed()) {
                // A microphone may be enabled and quiet indefinitely. Once
                // audio starts, abandon a stalled or uncommitted fragment.
                if input.received == 0 {
                    input.read(socket).await?;
                } else {
                    timeout(Duration::from_secs(8), input.read(socket))
                        .await
                        .map_err(|_| Fault::Invalid)??;
                }
                input.append_to(&mut segment)?;
            }

            // Preserve FIFO position during incoming frames. Acquire before
            // spawning so cancelled waiters cannot fill the blocking pool.
            let deadline = input
                .commit_deadline
                .unwrap_or_else(|| Instant::now() + MODEL_BUDGET);
            let mut model = input
                .drain(socket, self.model.clone().lock_owned(), deadline, None)
                .await?;
            input.append_to(&mut segment)?;
            let done = input.committed();
            let cancel = Cancel::default();
            let flag = cancel.0.clone();
            let task = tokio::task::spawn_blocking(move || {
                let result = model(&mut segment, done, &flag);
                (segment, result)
            });
            let (next, result) = input
                .drain(socket, task, deadline, (!done).then_some(&cancel))
                .await?
                .map_err(|_| Fault::Inference)?;
            segment = next;
            // A pending commit supersedes any in-flight partial. Re-decode
            // with final semantics, including acoustic corrections.
            if !done && input.committed() {
                continue;
            }
            let text = result.map_err(|_| Fault::Inference)?;
            if text.len() > 16 * 1024 {
                return Err(Fault::Inference);
            }
            // Avoid giving the client an actionable but obsolete partial
            // when decoding has fallen more than half a second behind.
            if done || input.pending.len() <= RATE / 2 {
                send(socket, json!({"type":"transcript","segment":input.completed + 1,"text":text,"final":done})).await?;
            }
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
    commit_deadline: Option<Instant>,
}

impl Input {
    fn committed(&self) -> bool {
        self.commit_deadline.is_some()
    }

    async fn read(&mut self, socket: &mut WebSocket) -> Result<(), Fault> {
        let msg = socket
            .recv()
            .await
            .ok_or(Fault::Closed)?
            .map_err(|_| Fault::Closed)?;
        self.receive(msg)
    }

    fn receive(&mut self, message: Message) -> Result<(), Fault> {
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
                        self.commit_deadline = Some(Instant::now() + MODEL_BUDGET);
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
                self.received += count;
                self.pending.extend(
                    bytes
                        .chunks_exact(2)
                        .map(|p| i16::from_le_bytes([p[0], p[1]])),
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
