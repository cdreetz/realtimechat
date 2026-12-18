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
fn partial_context_requires_an_explicit_cuda_opt_in() {
    use std::ffi::OsStr;
    for cuda in [false, true] {
        assert_eq!(partial_context(None, cuda), Ok(PartialContext::Standard));
        for invalid in [
            "",
            "WIDE",
            " wide",
            "wide ",
            "384",
            "default",
            "private-value",
        ] {
            let error = partial_context(Some(OsStr::new(invalid)), cuda).unwrap_err();
            assert_eq!(error, "Use RT_ASR_PARTIAL_CONTEXT=wide or leave it unset.");
        }
    }
    let wide = Some(OsStr::new("wide"));
    assert_eq!(partial_context(wide, true), Ok(PartialContext::Wide));
    assert!(partial_context(wide, false).is_err());
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        assert!(partial_context(Some(OsStr::from_bytes(b"\xff")), true).is_err());
    }
}

#[test]
fn long_final_requires_an_explicit_cuda_opt_in() {
    use std::ffi::OsStr;
    for cuda in [false, true] {
        assert_eq!(long_final(None, cuda), Ok(LongFinal::Standard));
        for invalid in [
            "",
            "NO_TIMESTAMPS",
            " no_timestamps",
            "no_timestamps ",
            "1",
            "standard",
        ] {
            let error = long_final(Some(OsStr::new(invalid)), cuda).unwrap_err();
            assert_eq!(
                error,
                "Use RT_ASR_LONG_FINAL=no_timestamps or leave it unset."
            );
        }
    }
    let enabled = Some(OsStr::new("no_timestamps"));
    assert_eq!(long_final(enabled, true), Ok(LongFinal::NoTimestamps));
    assert!(long_final(enabled, false).is_err());
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        assert!(long_final(Some(OsStr::from_bytes(b"\xff")), true).is_err());
    }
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
fn keepalive_cannot_extend_a_partial_or_shorten_the_final_budget() {
    let opened = Instant::now();
    let mut input = Input::default();
    input
        .receive_at(Message::Text(setup(24000).into()), opened)
        .unwrap();
    let first = opened + Duration::from_secs(60);
    let ping = Message::Ping(vec![42].into());
    let pong = Message::Pong(vec![42].into());
    let frame = Message::Binary(vec![0; 960].into());
    let commit = Message::Text(COMMIT.into());
    input.receive_at(ping.clone(), first).unwrap();
    assert!(input.fragment_deadline.is_none());
    input.receive_at(frame.clone(), first).unwrap();
    for second in 1..8 {
        let when = first + Duration::from_secs(second);
        input.receive_at(ping.clone(), when).unwrap();
        input.receive_at(pong.clone(), when).unwrap();
        assert_eq!(input.fragment_deadline, Some(first + FRAGMENT_IDLE));
    }
    let last = first + Duration::from_millis(7900);
    input.receive_at(frame.clone(), last).unwrap();
    assert_eq!(input.fragment_deadline, Some(last + FRAGMENT_IDLE));
    let mut sealed = Input {
        configured: true,
        ..Input::default()
    };
    sealed.receive_at(frame.clone(), last).unwrap();
    let end = last + Duration::from_secs(8);
    for packet in [ping, pong.clone(), frame, commit.clone()] {
        assert_eq!(input.receive_at(packet, end), Err(Fault::Invalid));
    }
    let accepted = end - Duration::from_millis(1);
    sealed.receive_at(commit, accepted).unwrap();
    sealed.receive_at(pong, end).unwrap();
    assert!(sealed.fragment_deadline.is_none());
    assert_eq!(sealed.commit_deadline, Some(accepted + MODEL_BUDGET));
}

#[cfg(feature = "asr-timing")]
#[test]
fn numeric_timing_separates_queue_decode_lag_and_send() {
    let opened = Instant::now();
    let at = |ms| opened + Duration::from_millis(ms);
    let mut input = Input {
        configured: true,
        ..Input::default()
    };
    let pcm = |n: usize| Message::Binary(vec![1; n * 2].into());
    input.receive_at(pcm(14400), at(20)).unwrap();
    let eligible_samples = input.received;
    input.receive_at(pcm(480), at(610)).unwrap();
    input.append_to(&mut Segment::default()).unwrap();
    let timing = Timing {
        socket_id: 3,
        opened,
        eligible: at(600),
        eligible_samples,
        snapshot: input.timing.snapshot(input.received),
        acquired: at(620),
        queued: at(621),
        started: at(625),
        finished: at(1200),
        joined: at(1202),
        done: false,
        blank: true,
    };
    input.receive_at(pcm(12480), at(1190)).unwrap();
    let row = serde_json::to_value(timing.record(&mut input, false, at(1203))).unwrap();
    assert_eq!(
        row,
        json!({
            "socket":3,"segment":1,"pass":1,"partial":0,"first_pcm_ms":20.0,
            "last_pcm_ms":610.0,"max_gap_ms":590.0,"eligible_ms":600.0,
            "lock_ms":20.0,"spawn_ms":4.0,"decode_ms":575.0,"join_ms":2.0,
            "queue_ms":25.0,"age_ms":15.0,"send_ms":0.0,"end_ms":1203.0,
            "samples":14880,"new_samples":14880,"eligible_samples":14400,
            "lock_samples":480,"pending_samples":12480,"pending_ms":520,
            "stale":1,"superseded":0,"blank":1,"done":0,"sent":0
        })
    );
    input
        .receive_at(Message::Text(COMMIT.into()), at(1201))
        .unwrap();
    let row = serde_json::to_value(timing.record(&mut input, false, at(1203))).unwrap();
    assert_eq!(row["superseded"], 1);
    input.append_to(&mut Segment::default()).unwrap();
    let final_timing = Timing {
        eligible_samples: input.received,
        snapshot: input.timing.snapshot(input.received),
        eligible: at(1203),
        acquired: at(1203),
        queued: at(1203),
        started: at(1204),
        finished: at(1234),
        joined: at(1235),
        done: true,
        blank: false,
        ..timing
    };
    let row = serde_json::to_value(final_timing.record(&mut input, true, at(1242))).unwrap();
    assert_eq!(row["pass"], 2);
    assert_eq!(row["partial"], 0);
    assert_eq!(row["age_ms"], 14.0);
    assert_eq!(row["max_gap_ms"], 580.0);
    assert_eq!(row["send_ms"], 7.0);
    assert_eq!(row["samples"], 27360);
    assert_eq!(row["new_samples"], 12480);
    assert_eq!(row["sent"], 1);
    assert_eq!(row["superseded"], 0);
    assert_eq!(row["done"], 1);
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

// A Pong acknowledges all preceding PCM while the worker is still held.
async fn consumed(ws: &mut Client) {
    let tag = vec![1, 2, 3];
    ws.send(Frame::Ping(tag.clone().into())).await.unwrap();
    let pong = timeout(Duration::from_secs(2), ws.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(pong, Frame::Pong(tag.into()));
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
    for (n, total) in [(14400, 14400), (4800, 19200)] {
        pcm(&mut ws, n).await;
        assert_eq!(
            read(&mut ws).await,
            json!({"type":"transcript","segment":1,"text":total.to_string(),
                   "final":false,"decoded_samples":total})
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
async fn decoded_samples_excludes_inflight_pcm_and_restarts_per_segment() {
    let (started, wait) = tokio::sync::oneshot::channel();
    let mut started = Some(started);
    let (release, hold) = std::sync::mpsc::channel();
    let mut ws = connect(Asr::new(Box::new(move |segment, done, _| {
        let samples = segment.snapshot(done).unwrap();
        if let Some(signal) = started.take() {
            signal.send(samples.len()).unwrap();
            hold.recv_timeout(Duration::from_secs(5)).unwrap();
        }
        // Repeated text still carries fresh progress.
        Ok("test".into())
    })))
    .await;
    pcm(&mut ws, 14400).await;
    assert_eq!(
        timeout(Duration::from_secs(2), wait)
            .await
            .unwrap()
            .unwrap(),
        14400
    );
    pcm(&mut ws, 4800).await;
    consumed(&mut ws).await;
    release.send(()).unwrap();
    for count in [14400, 19200] {
        assert_eq!(
            read(&mut ws).await,
            json!({"type":"transcript","segment":1,"text":"test",
                   "final":false,"decoded_samples":count})
        );
    }
    ws.send(Frame::Text(COMMIT.into())).await.unwrap();
    assert_eq!(
        read(&mut ws).await,
        json!({"type":"transcript","segment":1,"text":"test","final":true})
    );
    pcm(&mut ws, 14400).await;
    assert_eq!(
        read(&mut ws).await,
        json!({"type":"transcript","segment":2,"text":"test",
               "final":false,"decoded_samples":14400})
    );
}

#[tokio::test]
async fn cancel_only_beyond_half_a_second_and_keep_the_entire_segment() {
    // An aborted native call can fail or complete successfully at its last
    // graph boundary. Neither outcome may publish a stale transcript.
    for (extra, abort_error) in [(0, false), (1, false), (1, true)] {
        let (started, wait) = tokio::sync::oneshot::channel();
        let mut started = Some(started);
        let (release, hold) = std::sync::mpsc::channel();
        let mut ws = connect(Asr::new(Box::new(move |segment, done, cancel| {
            let samples = segment.snapshot(done).unwrap();
            if let Some(signal) = started.take() {
                assert!(!done);
                signal.send(()).unwrap();
                hold.recv_timeout(Duration::from_secs(5)).unwrap();
                assert_eq!(cancel.load(Ordering::Relaxed), extra == 1);
                if abort_error {
                    return Err("private decoder diagnostic".into());
                }
            } else {
                assert!(!cancel.load(Ordering::Relaxed));
            }
            Ok(samples.len().to_string())
        })))
        .await;
        pcm(&mut ws, 14400).await;
        timeout(Duration::from_secs(2), wait)
            .await
            .unwrap()
            .unwrap();
        pcm(&mut ws, 12000).await;
        if extra == 1 {
            pcm(&mut ws, 1).await;
        }
        consumed(&mut ws).await;
        release.send(()).unwrap();
        if extra == 0 {
            assert_eq!(read(&mut ws).await["decoded_samples"], 14400);
        }
        // No new input should be needed to resume an eligible decode.
        let total = 26400 + extra;
        assert_eq!(
            read(&mut ws).await,
            json!({"type":"transcript","segment":1,"text":total.to_string(),
                   "final":false,"decoded_samples":total})
        );
        ws.send(Frame::Text(COMMIT.into())).await.unwrap();
        assert_eq!(
            read(&mut ws).await,
            json!({"type":"transcript","segment":1,"text":total.to_string(),"final":true})
        );
        pcm(&mut ws, 14400).await;
        assert_eq!(
            read(&mut ws).await,
            json!({"type":"transcript","segment":2,"text":"14400",
                   "final":false,"decoded_samples":14400})
        );
    }
}

#[test]
fn late_obsolescence_does_not_hide_a_model_failure() {
    for (obsolete, cancelled) in [(false, false), (false, true), (true, false)] {
        assert_eq!(
            transcript(Err("private".into()), obsolete, cancelled),
            Err(Fault::Inference)
        );
    }
    assert_eq!(transcript(Err("abort".into()), true, true), Ok(None));
    assert_eq!(
        transcript(Ok("x".repeat(16 * 1024 + 1)), true, true),
        Err(Fault::Inference)
    );
}

#[cfg(all(feature = "asr-timing", unix))]
#[tokio::test]
async fn private_trace_counts_only_nonempty_sent_partials_per_segment() {
    use std::os::unix::fs::PermissionsExt;

    let path = std::env::temp_dir().join(format!("rt-asr-{:032x}.jsonl", rand::random::<u128>()));
    let mut asr = Asr::new(Box::new(|segment, done, _| {
        let count = segment.snapshot(done).unwrap().len();
        Ok(if count == 14400 {
            " ".into()
        } else {
            "synthetic private transcript".into()
        })
    }));
    asr.trace = timing::Output::file(&path).unwrap();
    assert!(timing::Output::file(&path).is_err());
    let permissions = path.metadata().unwrap().permissions();
    assert_eq!(permissions.mode() & 0o077, 0);
    let mut ws = connect(asr).await;
    for n in [14400, 4800, 4800] {
        pcm(&mut ws, n).await;
        assert_eq!(read(&mut ws).await["final"], false);
    }
    ws.send(Frame::Text(COMMIT.into())).await.unwrap();
    assert_eq!(read(&mut ws).await["final"], true);
    pcm(&mut ws, 14880).await;
    assert_eq!(read(&mut ws).await["segment"], 2);
    drop(ws);
    let trace = timeout(Duration::from_secs(2), async {
        loop {
            let text = std::fs::read_to_string(&path).unwrap();
            if text.bytes().filter(|b| *b == b'\n').count() == 5 {
                break text;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await;
    std::fs::remove_file(path).unwrap();
    let trace = trace.unwrap();
    assert!(!trace.contains("private"));
    let rows: Vec<Value> = trace
        .lines()
        .map(|s| serde_json::from_str(s).unwrap())
        .collect();
    for (row, (segment, pass, partial)) in
        rows.iter()
            .zip([(1, 1, 0), (1, 2, 1), (1, 3, 2), (1, 4, 0), (2, 1, 1)])
    {
        assert!(row.as_object().unwrap().values().all(Value::is_number));
        assert_eq!(row["segment"], segment);
        assert_eq!(row["pass"], pass);
        assert_eq!(row["partial"], partial);
    }
    assert_eq!(rows[0]["blank"], 1);
    assert_eq!(rows[3]["new_samples"], 0);
    assert_eq!(rows[3]["done"], 1);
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
