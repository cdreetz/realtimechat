//! One phrase per request. Stop is a transport disconnect, including while
//! waiting for the first sample or for a backpressured network write.
use axum::extract::ws::{Message, WebSocket};
use futures_util::{
    stream::{SplitSink, SplitStream},
    SinkExt, StreamExt,
};
use rt_speech::{Device, Piper, Response, KOKORO_VOICES, MAX_PHRASE};
use serde::Deserialize;
use std::{future::Future, sync::Arc};
use tokio::{
    sync::{mpsc, Semaphore},
    time::{timeout, Duration},
};

const SOCKET_LIMIT: usize = 8;
const PHRASE_TIMEOUT: Duration = Duration::from_secs(25);
const WRITE_TIMEOUT: Duration = Duration::from_secs(3);
const DONE: &str = r#"{"type":"done"}"#;
const ERROR: &str = r#"{"type":"error"}"#;

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum Client {
    Speak {
        text: String,
        #[serde(default, deserialize_with = "voice_name")]
        voice: Option<String>,
        #[serde(default = "normal_speed")]
        speed: f64,
    },
}

fn voice_name<'de, D: serde::Deserializer<'de>>(input: D) -> Result<Option<String>, D::Error> {
    let name = String::deserialize(input)?;
    if !KOKORO_VOICES.contains(&name.as_str()) {
        return Err(serde::de::Error::custom("Unsupported voice"));
    }
    Ok(Some(name))
}

fn normal_speed() -> f64 {
    1.0
}

type Phrase = (String, Option<String>, f64);

fn decode(raw: &str) -> Result<Phrase, ()> {
    // Escaped JSON can take six bytes per decoded byte.
    if raw.len() > 6 * MAX_PHRASE + 64 {
        return Err(());
    }
    let Client::Speak { text, voice, speed } = serde_json::from_str(raw).map_err(|_| ())?;
    if !(0.65..=1.5).contains(&speed)
        || text.len() > MAX_PHRASE
        || text.trim().is_empty()
        || text.contains('\0')
    {
        return Err(());
    }
    Ok((text, voice, speed))
}

type Sender = SplitSink<WebSocket, Message>;
type Audio = Result<mpsc::Receiver<Response>, String>;

async fn receive(input: &mut SplitStream<WebSocket>) -> Option<Result<Phrase, ()>> {
    loop {
        match input.next().await?.ok()? {
            Message::Close(_) => return None,
            Message::Ping(_) | Message::Pong(_) => continue,
            Message::Text(raw) => return Some(decode(raw.as_str())),
            Message::Binary(_) => return Some(Err(())),
        }
    }
}

async fn send(output: &mut Sender, frame: Message) -> Result<(), ()> {
    timeout(WRITE_TIMEOUT, output.send(frame))
        .await
        .map_err(|_| ())?
        .map_err(|_| ())
}

#[derive(Clone)]
pub struct Voice {
    worker: Arc<Piper>,
    sessions: Arc<Semaphore>,
}

impl Voice {
    pub async fn load() -> Result<Self, String> {
        let device = if cfg!(feature = "cuda") {
            Device::Cuda
        } else {
            Device::Cpu
        };
        Ok(Self {
            worker: Arc::new(Piper::load(device).await?),
            sessions: Arc::new(Semaphore::new(SOCKET_LIMIT)),
        })
    }

    pub async fn serve(&self, socket: WebSocket) {
        let (mut output, input) = socket.split();
        let Ok(_permit) = self.sessions.try_acquire() else {
            let _ = send(&mut output, Message::Text(ERROR.into())).await;
            return;
        };
        Self::exchange(output, input, |(text, voice, speed)| async move {
            self.worker
                .request_voice(text, voice.as_deref(), speed)
                .await
        })
        .await;
    }

    async fn exchange<F: Future<Output = Audio>>(
        mut output: Sender,
        mut input: SplitStream<WebSocket>,
        synthesize: impl Fn(Phrase) -> F,
    ) {
        loop {
            let Some(request) = receive(&mut input).await else {
                return;
            };
            let Ok(text) = request else {
                break;
            };
            // A disconnect drops this specific request's receiver. Never
            // forward a cancelled tail into another connection's PCM.
            let phrase = synthesize(text);
            let result = tokio::select! {
                biased;
                next = receive(&mut input) => match next {
                    None => return,
                    Some(_) => Err(()), // No pipelining without phrase IDs.
                },
                status = timeout(PHRASE_TIMEOUT, Self::stream(phrase, &mut output)) => {
                    status.unwrap_or(Err(()))
                }
            };
            if result.is_err() {
                break;
            }
            if send(&mut output, Message::Text(DONE.into())).await.is_err() {
                return;
            }
        }
        // No worker diagnostics, model paths or user text cross the wire.
        let _ = send(&mut output, Message::Text(ERROR.into())).await;
    }

    async fn stream(phrase: impl Future<Output = Audio>, output: &mut Sender) -> Result<(), ()> {
        let mut audio = phrase.await.map_err(|_| ())?;
        while let Some(frame) = audio.recv().await {
            match frame {
                Response::Pcm(chunk) => send(output, Message::Binary(chunk.into())).await?,
                Response::End(status) => return status.map_err(|_| ()),
            }
        }
        Err(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{extract::ws::WebSocketUpgrade, routing::get, Router};
    use tokio_tungstenite::{connect_async, tungstenite::Message as Frame};

    #[tokio::test]
    async fn disconnect_drops_stalled_audio_and_reconnect_starts_fresh() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}/", listener.local_addr().unwrap());
        let (tx, mut requests) = mpsc::channel(1);
        let app = Router::new().route(
            "/",
            get(move |ws: WebSocketUpgrade| async move {
                ws.on_upgrade(move |socket| async move {
                    let (output, input) = socket.split();
                    Voice::exchange(output, input, move |(text, _, _)| {
                        let tx = tx.clone();
                        async move {
                            let (pcm, audio) = mpsc::channel(2);
                            tx.send((text, pcm)).await.unwrap();
                            Ok(audio)
                        }
                    })
                    .await
                })
            }),
        );
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let say = |text: &str| {
            let json = serde_json::json!({"type":"speak", "text":text});
            Frame::Text(json.to_string().into())
        };
        timeout(Duration::from_secs(5), async {
            let (mut old, _) = connect_async(url.as_str()).await.unwrap();
            old.send(say("old")).await.unwrap();
            let (text, stalled) = requests.recv().await.unwrap();
            assert_eq!(text, "old");
            old.close(None).await.unwrap();
            stalled.closed().await;
            assert!(stalled.send(Response::Pcm(vec![1, 0])).await.is_err());

            let (mut fresh, _) = connect_async(url.as_str()).await.unwrap();
            for n in [2, 3] {
                fresh.send(say("new")).await.unwrap();
                let (text, pcm) = requests.recv().await.unwrap();
                assert_eq!(text, "new");
                let bytes = vec![n, 0];
                pcm.send(Response::Pcm(bytes.clone())).await.unwrap();
                pcm.send(Response::End(Ok(()))).await.unwrap();
                let frame = fresh.next().await.unwrap().unwrap();
                assert_eq!(frame, Frame::Binary(bytes.into()));
                assert_eq!(
                    fresh.next().await.unwrap().unwrap(),
                    Frame::Text(DONE.into())
                );
            }
            fresh.send(say("blocked")).await.unwrap();
            let (_, blocked) = requests.recv().await.unwrap();
            fresh.send(say("extra")).await.unwrap();
            blocked.closed().await;
            assert_eq!(
                fresh.next().await.unwrap().unwrap(),
                Frame::Text(ERROR.into())
            );
        })
        .await
        .expect("voice connection did not release an interrupted request");
        server.abort();
    }

    #[test]
    fn accepts_one_nonempty_phrase_with_a_utf8_byte_limit() {
        let phrase = "🙂".repeat(MAX_PHRASE / 4);
        let request = |text: &str| serde_json::json!({"type":"speak", "text":text}).to_string();
        assert_eq!(
            decode(&request(&phrase)).unwrap(),
            (phrase.clone(), None, 1.0)
        );
        for name in KOKORO_VOICES {
            let json = serde_json::json!({"type":"speak","text":"hi","voice":name});
            assert_eq!(
                decode(&json.to_string()).unwrap(),
                ("hi".to_owned(), Some(name.to_owned()), 1.0)
            );
        }
        for speed in [0.6, 0.65, 1.2, 1.5, 1.6] {
            let json = serde_json::json!({"type":"speak","text":"hi","speed":speed});
            assert_eq!(
                decode(&json.to_string()).is_ok(),
                (0.65..=1.5).contains(&speed)
            );
        }
        for invalid in [" ", "\0", &format!("{phrase}!")] {
            assert!(decode(&request(invalid)).is_err());
        }
        for invalid in [
            r#"{"type":"speak","text":"first","text":"next"}"#,
            r#"{"type":"speak","text":"ok","model":"another"}"#,
            r#"{"type":"speak","text":12}"#,
            r#"{"type":"speak","text":"hi","voice":null}"#,
            r#"{"type":"speak","text":"hi","voice":"unknown"}"#,
            r#"{"type":"speak","text":"hi","voice":"af_heart","voice":"af_sky"}"#,
            r#"{"type":"done"}"#,
        ] {
            assert!(decode(invalid).is_err());
        }
    }
}
