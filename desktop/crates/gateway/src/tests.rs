use super::*;
use axum::{extract::ws::WebSocketUpgrade, routing::get, Router};
use futures_util::{SinkExt, StreamExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_tungstenite::{
    connect_async, tungstenite::Message as Frame, MaybeTlsStream, WebSocketStream,
};

type Client = WebSocketStream<MaybeTlsStream<TcpStream>>;
const COMMIT: &str = r#"{"type":"input_audio_buffer.commit","segment":1}"#;

fn setup(rate: u32) -> String {
    json!({"type":"session.update","session":{"type":"transcription","audio":{"input":{
        "format":{"type":"audio/pcm","rate":rate},"transcription":{"model":"test"},
        "turn_detection":null
    }}}})
    .to_string()
}

#[test]
fn strict_handshake_and_segment_order() {
    let mut input = Input::default();
    let frame = Message::Binary(vec![0, 128, 255, 127, 255, 255].into());
    let commit = Message::Text(COMMIT.into());
    let session = Message::Text(setup(24000).into());
    for bad in [
        frame.clone(),
        commit.clone(),
        Message::Text(setup(16000).into()),
        Message::Text(setup(24000).replace("null", "{}").into()),
    ] {
        assert_eq!(input.receive(bad), Err(Fault::Invalid));
    }
    input.receive(session.clone()).unwrap();
    for bad in [
        session,
        commit.clone(),
        Message::Binary(vec![1].into()),
        Message::Binary(vec![0; MAX_FRAME + 2].into()),
        Message::Text(r#"{"type":"input_audio_buffer.append"}"#.into()),
    ] {
        assert_eq!(input.receive(bad), Err(Fault::Invalid));
    }
    input.receive(frame.clone()).unwrap();
    assert_eq!(
        input.receive(Message::Text(COMMIT.replace('1', "2").into())),
        Err(Fault::Invalid)
    );
    assert_eq!(input.pending, [i16::MIN, i16::MAX, -1]);
    input.receive(commit.clone()).unwrap();
    assert_eq!(input.receive(commit), Err(Fault::Invalid));
    assert_eq!(input.receive(frame), Err(Fault::Invalid));
}

#[test]
fn bound_both_backlog_and_total_duration_without_truncation() {
    let mut input = Input {
        configured: true,
        ..Input::default()
    };
    let frame = Message::Binary(vec![0; RATE].into()); // 500 ms
    for _ in 0..4 {
        input.receive(frame.clone()).unwrap();
    }
    assert_eq!(input.receive(frame.clone()), Err(Fault::Busy));
    assert_eq!(input.pending.len(), MAX_PENDING);
    let mut segment = Segment::default();
    input.append_to(&mut segment).unwrap();
    for _ in 4..50 {
        input.receive(frame.clone()).unwrap();
        input.append_to(&mut segment).unwrap();
    }
    assert_eq!(input.receive(frame), Err(Fault::Invalid));
    assert_eq!(segment.snapshot(true).unwrap().len(), MAX_SEGMENT);
}

async fn connect(asr: Asr) -> Client {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let app = Router::new().route(
        "/",
        get(move |ws: WebSocketUpgrade| async move {
            ws.max_message_size(MAX_FRAME)
                .max_frame_size(MAX_FRAME)
                .on_upgrade(move |socket| async move { asr.serve(socket).await })
        }),
    );
    let listener = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let (mut ws, _) = connect_async(format!("ws://{address}/")).await.unwrap();
    listener.abort();
    ws.send(Frame::Text(setup(24000).into())).await.unwrap();
    ws
}

async fn pcm(ws: &mut Client, count: usize) {
    ws.send(Frame::Binary(vec![0; count * 2].into()))
        .await
        .unwrap();
}

async fn read(ws: &mut Client) -> Value {
    let event = timeout(Duration::from_secs(8), ws.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    serde_json::from_slice(&event.into_data()).unwrap()
}

#[tokio::test]
async fn cumulative_partials_one_final_then_fresh_segment() {
    let mut ws = connect(Asr::new(Box::new(|segment, done, _| {
        Ok(segment.snapshot(done).unwrap().len().to_string())
    })))
    .await;
    for (n, total) in [(14400, "14400"), (4800, "19200")] {
        pcm(&mut ws, n).await;
        assert_eq!(
            read(&mut ws).await,
            json!({"type":"transcript","segment":1,"text":total,"final":false})
        );
    }
    for (segment, n, total) in [(1, 480, "19680"), (2, 7200, "7200")] {
        pcm(&mut ws, n).await;
        ws.send(Frame::Text(
            json!({"type":"input_audio_buffer.commit","segment":segment})
                .to_string()
                .into(),
        ))
        .await
        .unwrap();
        assert_eq!(
            read(&mut ws).await,
            json!({"type":"transcript","segment":segment,"text":total,"final":true})
        );
    }
}

#[tokio::test]
async fn superseded_or_disconnected_work_stops_before_next_decode() {
    for disconnect in [false, true] {
        let (tx, mut rx) = tokio::sync::mpsc::channel(2);
        let asr = Asr::new(Box::new(move |segment, done, cancel| {
            let samples = segment.snapshot(done).unwrap();
            if done {
                return Ok(samples.len().to_string());
            }
            tx.blocking_send("started").unwrap();
            let end = std::time::Instant::now() + Duration::from_secs(3);
            while !cancel.load(Ordering::Relaxed) {
                assert!(
                    std::time::Instant::now() < end,
                    "stale decoder was never cancelled"
                );
                std::thread::park_timeout(Duration::from_millis(1));
            }
            tx.blocking_send("cancelled").unwrap();
            Err("stale output".into())
        }));
        let mut ws = connect(asr.clone()).await;
        pcm(&mut ws, 14400).await;
        assert_eq!(
            timeout(Duration::from_secs(2), rx.recv()).await.unwrap(),
            Some("started")
        );
        if disconnect {
            drop(ws);
            ws = connect(asr).await;
        }
        pcm(&mut ws, 4800).await;
        pcm(&mut ws, 4800).await;
        ws.send(Frame::Text(COMMIT.into())).await.unwrap();
        assert_eq!(
            timeout(Duration::from_secs(2), rx.recv()).await.unwrap(),
            Some("cancelled")
        );
        let total = if disconnect { "9600" } else { "24000" };
        assert_eq!(
            read(&mut ws).await,
            json!({"type":"transcript","segment":1,"text":total,"final":true})
        );
    }
}

#[tokio::test]
async fn model_errors_are_redacted_and_close_the_session() {
    let mut ws = connect(Asr::new(Box::new(|_, _, _| Err("private detail".into())))).await;
    pcm(&mut ws, 14400).await;
    assert_eq!(
        read(&mut ws).await,
        json!({"type":"error","error":{"code":"speech_failed"}})
    );
    assert!(!matches!(ws.next().await, Some(Ok(Frame::Text(_)))));
}

#[tokio::test]
#[ignore = "Requires RT_TEST_WHISPER_MODEL and RT_TEST_PCM24 (short English 24 kHz s16le)"]
async fn real_stream_recognition() {
    let loading = Instant::now();
    let model = Asr::load(&std::env::var("RT_TEST_WHISPER_MODEL").unwrap()).unwrap();
    let load_ms = loading.elapsed().as_millis();
    let bytes = std::fs::read(std::env::var("RT_TEST_PCM24").unwrap()).unwrap();
    assert!(bytes.len().is_multiple_of(2) && bytes.len() >= 28800);
    let mut ws = connect(model).await;
    let mut frames = bytes.chunks(960);
    let start = Instant::now();
    let mut clock = tokio::time::interval(Duration::from_millis(20));
    let mut commit = None;
    let mut first_text = None;
    let mut partials = 0;
    loop {
        let event = tokio::select! {
            _ = clock.tick(), if commit.is_none() => {
                if let Some(frame) = frames.next() {
                    ws.send(Frame::Binary(frame.to_vec().into())).await.unwrap();
                } else {
                    commit = Some(Instant::now());
                    ws.send(Frame::Text(COMMIT.into())).await.unwrap();
                }
                continue;
            }
            event = read(&mut ws) => event,
        };
        assert_eq!(event["type"], "transcript");
        let nonempty = !event["text"].as_str().unwrap().trim().is_empty();
        if event["final"] == true {
            assert!(nonempty);
            let final_ms = commit.expect("final before commit").elapsed().as_millis();
            let first_ms = first_text.expect("no useful partial before commit");
            println!("load_ms={load_ms} partials={partials} first_text_ms={first_ms} commit_to_final_ms={final_ms}");
            break;
        }
        if nonempty && commit.is_none() {
            first_text.get_or_insert_with(|| start.elapsed().as_millis());
        }
        partials += 1;
    }
}
