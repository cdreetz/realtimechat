//! Exercise the real adapters against loopback services with synthetic data.
//! No provider keys, internet access or desktop permissions needed.
use super::*;
use axum::{extract::Query, routing::post, Json};
use futures_util::{SinkExt, StreamExt};
use serde_json::json;
use std::collections::HashMap;
use tokio_tungstenite::{
    connect_async,
    tungstenite::{client::IntoClientRequest, Message as ClientFrame},
    MaybeTlsStream, WebSocketStream,
};

type Client = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;

async fn fake_speech(
    ws: WebSocketUpgrade,
    Query(params): Query<HashMap<String, String>>,
) -> Response {
    ws.on_upgrade(move |mut socket| async move {
        let mut count=0;
        let mut segment=0;
        let mut script=["Preview only.","No desktop changes."].into_iter();
        while let Some(Ok(Message::Text(raw))) = socket.recv().await {
            let data:Value = serde_json::from_str(&raw).unwrap();
            let reply = match data["type"].as_str().unwrap() {
                "session.update"=>{
                    assert_eq!(params["intent"],"transcription");
                    assert_eq!(data["session"]["audio"]["input"]["format"]["rate"],24000);
                    continue
                }
                "input_audio_buffer.append"=>{
                    count+=1;
                    let part=match count {
                        1=>"Open notes",
                        2=>" and answer me",
                        _=>continue,
                    };
                    json!({"type":"conversation.item.input_audio_transcription.delta","item_id":"a","delta":part})
                }
                "input_audio_buffer.commit"=>{
                    segment+=1;
                    if segment==1 {
                        json!({"type":"conversation.item.input_audio_transcription.completed","item_id":"a","transcript":"Open notes and answer me"})
                    } else {
                        let late=json!({"type":"conversation.item.input_audio_transcription.delta","item_id":"a","delta":" stale text"});
                        socket.send(Message::Text(late.to_string().into())).await.unwrap();
                        json!({"type":"conversation.item.input_audio_transcription.completed","item_id":format!("id-{segment}"),"transcript":"one more question"})
                    }
                },
                "response.create"=>{
                    assert_eq!(data["response"]["input"][0]["content"][0]["text"],script.next().unwrap());
                    socket.send(Message::Text(json!({"type":"response.output_audio.delta","delta":"AAABAA=="}).to_string().into())).await.unwrap();
                    json!({"type":"response.done","response":{"status":"completed"}})
                }
                _=>panic!("Unexpected speech event"),
            };
            if socket.send(Message::Text(reply.to_string().into())).await.is_err(){break}
        }
    })
}

async fn fake_chat(Json(body): Json<Value>) -> impl IntoResponse {
    assert_eq!(body["stream"], true);
    let last = &body["messages"].as_array().unwrap().last().unwrap()["content"];
    if last.is_array() || last == "explain gravity" || last == "Why is Earth round?" {
        assert!(body.get("tools").is_none());
        if last == "explain gravity" {
            assert_eq!(body["messages"].as_array().unwrap().len(), 2);
            assert!(!body.to_string().contains("fixture host receipt"));
        }
        let mut finish = "stop";
        let mut end = "data: [DONE]\n\n";
        let delta = if last.is_array() {
            assert_eq!(body["messages"].as_array().unwrap().len(), 2);
            assert!(last[1]["image_url"]["url"] == crate::vision::capture().await.unwrap());
            match last[0]["text"].as_str().unwrap() {
                "What am I looking at?" => {
                    // Sanitized hosted response, including the extra empty
                    // metadata envelope between finish and the usage trailer.
                    return (
                        [(header::CONTENT_TYPE, "text/event-stream")],
                        include_str!("../../../tests/fixtures/vision-answer.sse").to_owned(),
                    );
                }
                "truncate" => {
                    end = "";
                    json!({"content":"partial"})
                }
                "overflow" => json!({"content":"a".repeat(4097)}),
                "tools" => {
                    finish = "tool_calls";
                    json!({"tool_calls":[{"index":0,"function":{"name":"open_app","arguments":"{\"app\":\"terminal\"}"}}]})
                }
                other => panic!("unexpected question {other}"),
            }
        } else {
            json!({"content":"Gravity pulls masses together."})
        };
        let frame = json!({"choices":[{"delta":delta,"finish_reason":finish}]});
        return (
            [(header::CONTENT_TYPE, "text/event-stream")],
            format!("data: {frame}\n\n{end}"),
        );
    }
    if let Some(user) = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .rev()
        .find(|m| m["role"] == "user")
        .and_then(|m| m["content"].as_str())
        .filter(|s| *s != "Open notes and answer me")
    {
        // Simulate a provider that ignores the offered schemas. A final
        // assistant action is never legal here, even after prior native work.
        if user == "Is my browser the active window?" {
            let tools = body["tools"].as_array().unwrap();
            assert_eq!(tools.len(), 1);
            assert_eq!(tools[0]["function"]["name"], "describe_desktop");
        } else if user == "Use the open_app tool to launch the calculator." {
            let tools = body["tools"].as_array().unwrap();
            assert_eq!(tools.len(), 1);
            let tool = &tools[0]["function"];
            assert_eq!(tool["name"], "open_app");
            assert_eq!(
                tool["parameters"]["properties"]["app"]["enum"],
                json!(["calculator"])
            );
        } else {
            assert!(body.get("tools").is_none());
        }
        let call =
            json!({"index":0,"function":{"name":"open_app","arguments":"{\"app\":\"terminal\"}"}});
        let choice = json!({"delta":{"tool_calls":[call]},"finish_reason":"tool_calls"});
        let frame = json!({"choices":[choice]});
        return (
            [(header::CONTENT_TYPE, "text/event-stream")],
            format!("data: {frame}\n\ndata: [DONE]\n\n"),
        );
    }
    let results: Vec<_> = body["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == "tool")
        .collect();
    let parts = if results.len() == 1 {
        // First a fragmented call, then a second request with actual action results.
        vec![
            json!({"tool_calls":[{"index":0,"function":{"name":"focus_app","arguments":"{\"app\":"}}]}),
            json!({"tool_calls":[{"index":0,"function":{"arguments":"\"notes\"}"}}]}),
        ]
    } else {
        assert_eq!(results.len(), 2);
        assert!(results[1]["content"]
            .as_str()
            .unwrap()
            .contains("Preview only"));
        vec![
            json!({"content":"Preview "}),
            json!({"content":"finished."}),
        ]
    };
    let reason = if results.len() == 1 {
        "tool_calls"
    } else {
        "stop"
    };
    let mut events = String::new();
    for delta in parts {
        events.push_str(&format!(
            "data: {}\r\n\r\n",
            json!({"choices":[{"delta":delta,"finish_reason":null}]})
        ));
    }
    events.push_str(&format!(
        "data: {}\n\ndata: [DONE]\n\n",
        json!({"choices":[{"delta":{},"finish_reason":reason}]})
    ));
    ([(header::CONTENT_TYPE, "text/event-stream")], events)
}

#[tokio::test]
async fn unrequested_provider_actions_never_reach_the_host() {
    let host = fixture().await;
    let mut tab = connect(&host, "private").await;
    assert_eq!(read(&mut tab).await["type"], "ready");
    for text in [
        "Please don't open the terminal.",
        "What happens if I open the editor?",
        "She asked me to open the calculator.",
        "Show me how to open notes.",
        "Maybe we can open the browser later.",
        "Is my browser the active window?",
        "I heard someone say ‘open Notes’.",
        "Open the editor and do not open the terminal.",
        "Write a short poem about winter.",
        "Please write a three sentence reply.",
        "Insert a metaphor into that answer.",
        "Use the open_app tool to launch the calculator.",
    ] {
        command(&mut tab, json!({"type":"text","text":text,"final":true})).await;
        loop {
            let event = read(&mut tab).await;
            assert_ne!(event["type"], "action", "{text} {event}");
            if event["type"] == "error" {
                assert_eq!(
                    event["message"], "Rejected a tool call outside the requested scope.",
                    "{text}"
                );
                break;
            }
        }
    }
}

async fn fixture() -> String {
    fixture_config().await.authority.clone()
}

pub(super) async fn fixture_config() -> Arc<Config> {
    fixture_with_speech(false).await
}

pub(super) async fn fixture_with_speech(remote: bool) -> Arc<Config> {
    fixture_with_options(remote, false).await
}

async fn fixture_with_options(remote: bool, voice_quiet_gate: bool) -> Arc<Config> {
    fixture_with_mode(remote, voice_quiet_gate, false, false).await
}

pub(super) async fn fixture_with_mode(
    remote: bool,
    voice_quiet_gate: bool,
    live: bool,
    limited: bool,
) -> Arc<Config> {
    fixture_with_planner(remote, voice_quiet_gate, live, limited, None).await
}

pub(super) async fn fixture_with_planner(
    remote: bool,
    voice_quiet_gate: bool,
    live: bool,
    limited: bool,
    planner: Option<model::Planner>,
) -> Arc<Config> {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let authority = listener.local_addr().unwrap().to_string();
    let cfg = Config {
        live,
        forecasts: true,
        limited,
        remote,
        voice_quiet_gate,
        piper: None,
        tasks: None,
        stop: watch::channel(0).0,
        key: Some("fake".into()),
        #[cfg(feature = "local-asr")]
        recognizer: None,
        chat: Some(
            planner.unwrap_or_else(|| model::Planner::fixture(format!("http://{authority}/chat"))),
        ),
        worker_label: None,
        inference: None,
        realtime_url: format!("ws://{authority}/speech"),
        asr_model: "fixture".into(),
        voice_model: "voice".into(),
        token: "private".into(),
        authority: authority.clone(),
        controller: Mutex::default(),
        lifetime: Arc::new(Lifetime::new()),
    };
    let cfg = Arc::new(cfg);
    let app = router(cfg.clone())
        .route("/speech", get(fake_speech))
        .route("/chat", post(fake_chat));
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    cfg
}

#[tokio::test]
async fn ready_announces_voice_quiet_gate_only_when_enabled() {
    for enabled in [false, true] {
        let cfg = fixture_with_options(true, enabled).await;
        let mut tab = connect(&cfg.authority, "private").await;
        let ready = read(&mut tab).await;
        assert_eq!(ready["type"], "ready");
        assert_eq!(
            ready.get("voice_quiet_gate_ms").cloned(),
            enabled.then(|| json!(100))
        );
    }
}

#[tokio::test]
async fn speech_socket_stitches_chunks_and_ignores_late_deltas() {
    use realtime::Audio;
    let cfg = fixture_config().await;
    let (tx, rx) = tokio::sync::mpsc::channel(10);
    let (out, mut events) = tokio::sync::mpsc::channel(12);
    let worker = tokio::spawn(realtime::transcribe(cfg, 7, rx, out));
    for boundary in [Audio::Continue, Audio::Commit, Audio::Commit] {
        tx.send(Audio::Pcm(vec![0; 480])).await.unwrap();
        tx.send(Audio::Pcm(vec![0; 480])).await.unwrap();
        tx.send(boundary).await.unwrap();
    }
    for (expected, endpoint) in [
        ("Open notes", false),
        ("Open notes and answer me", false),
        ("Open notes and answer me", false),
        ("Open notes and answer me one more question", true),
        ("one more question", true),
    ] {
        let Some(session::Event::Transcript {
            generation,
            text,
            done,
        }) = timeout(Duration::from_secs(3), events.recv())
            .await
            .unwrap()
        else {
            panic!("expected transcript")
        };
        assert_eq!((generation, text.as_str(), done), (7, expected, endpoint));
    }
    drop(tx);
    worker.await.unwrap().unwrap();
}

async fn open_socket(host: &str) -> Client {
    let mut request = format!("ws://{host}/ws").into_client_request().unwrap();
    request
        .headers_mut()
        .insert("origin", format!("http://{host}").parse().unwrap());
    connect_async(request).await.unwrap().0
}
async fn connect(host: &str, token: &str) -> Client {
    let mut socket = open_socket(host).await;
    command(&mut socket, json!({"type":"auth","token":token})).await;
    socket
}
async fn command(socket: &mut Client, event: Value) {
    socket
        .send(ClientFrame::Text(event.to_string().into()))
        .await
        .unwrap();
}
async fn read(socket: &mut Client) -> Value {
    let item = timeout(Duration::from_secs(3), socket.next())
        .await
        .expect("Missing app event")
        .unwrap()
        .unwrap();
    match item {
        ClientFrame::Text(raw) => serde_json::from_str(&raw).unwrap(),
        ClientFrame::Binary(bytes) => json!({"type":"pcm","data":bytes.as_ref()}),
        _ => panic!("Unexpected frame"),
    }
}

#[tokio::test]
async fn only_authenticated_origin_and_one_controller() {
    let host = fixture().await;
    let err = connect_async(format!("ws://{host}/ws")).await.unwrap_err();
    assert!(err.to_string().contains("403"));
    let mut bad = connect(&host, "wrong").await;
    assert!(!matches!(bad.next().await, Some(Ok(ClientFrame::Text(_)))));
    let mut tab = connect(&host, "private").await;
    assert_eq!(read(&mut tab).await["type"], "ready");
    let mut other = connect(&host, "private").await;
    assert_eq!(read(&mut other).await["type"], "error");
}

#[tokio::test]
async fn heartbeat_echo_is_never_a_native_stop_receipt() {
    let cfg = fixture_config().await;
    let mut panel = connect(&cfg.authority, "private").await;
    let ready = read(&mut panel).await;
    assert_eq!(ready["type"], "ready");
    assert_eq!(ready["heartbeat"], true);
    command(&mut panel, json!({"type":"heartbeat","id":"wrong"})).await;
    assert_eq!(read(&mut panel).await["type"], "error");
    let ping = json!({"type":"heartbeat","id":1});
    command(&mut panel, ping.clone()).await;
    assert_eq!(read(&mut panel).await, ping);

    let stop = reqwest::Client::new()
        .post(format!("http://{}/stop", cfg.authority))
        .bearer_auth("private");
    let pending = tokio::spawn(stop.send());
    let barrier = read(&mut panel).await;
    assert_eq!(barrier["type"], "native_stop");
    command(
        &mut panel,
        json!({"type":"text","text":"Open Terminal","final":true}),
    )
    .await;
    let second = json!({"type":"heartbeat","id":2});
    command(&mut panel, second.clone()).await;
    loop {
        let event = read(&mut panel).await;
        if event["type"] == "heartbeat" {
            assert_eq!(event, second);
            break;
        }
        assert!(matches!(
            event["type"].as_str(),
            Some("state" | "mic" | "clear_audio")
        ));
    }
    assert!(cfg.controller.lock().unwrap().awaiting_receipt());
    assert!(!pending.is_finished());
    command(&mut panel, json!({"type":"ack_stop","id":barrier["id"]})).await;
    assert_eq!(pending.await.unwrap().unwrap().status(), 204);
}

#[tokio::test]
async fn shutdown_closes_controller_and_idle_upgrade_and_refuses_reentry() {
    let cfg = fixture_config().await;
    let host = &cfg.authority;
    let mut pending = open_socket(host).await;
    let mut panel = connect(host, "private").await;
    assert_eq!(read(&mut panel).await["type"], "ready");
    command(
        &mut panel,
        json!({"type":"text","text":"type into notes: hello","final":true}),
    )
    .await;
    loop {
        let event = read(&mut panel).await;
        if event["status"] == "approval" {
            break;
        }
        assert_ne!(event["type"], "error");
    }
    let flag = cfg
        .lifetime
        .active
        .lock()
        .unwrap()
        .last()
        .unwrap()
        .upgrade()
        .unwrap();
    assert!(!flag.load(Ordering::Acquire));
    // Only revoke the fixture. The process-wide host latch would also
    // disable unrelated tests that happen to share this Rust process.
    cfg.lifetime.revoke();
    assert!(flag.load(Ordering::Acquire));
    assert!(cfg.lifetime.host.is_closed());
    assert!(cfg.lifetime.operation_flag().load(Ordering::Acquire));
    cfg.lifetime.revoke();
    for socket in [&mut panel, &mut pending] {
        let frame = timeout(Duration::from_secs(1), socket.next())
            .await
            .expect("waiting on an auth timeout or a client receipt");
        assert!(matches!(
            frame,
            None | Some(Err(_) | Ok(ClientFrame::Close(_)))
        ));
    }
    assert!(cfg.controller.lock().unwrap().receipt.is_none());
    assert!(Controller::claim(&cfg.controller, &cfg.lifetime).is_err());
    // The fixture HTTP listener deliberately stays up to exercise both
    // future upgrades and callbacks first polled after the terminal signal.
    let mut request = format!("ws://{host}/ws").into_client_request().unwrap();
    request
        .headers_mut()
        .insert("origin", format!("http://{host}").parse().unwrap());
    let err = connect_async(request).await.unwrap_err();
    assert!(err.to_string().contains("503"));
    cfg.lifetime
        .while_live(async { panic!("late upgrade was admitted") })
        .await;
}

#[tokio::test]
async fn shutdown_does_not_wait_for_or_accept_a_native_stop_receipt() {
    let cfg = fixture_config().await;
    let mut panel = connect(&cfg.authority, "private").await;
    assert_eq!(read(&mut panel).await["type"], "ready");
    let stop = reqwest::Client::new()
        .post(format!("http://{}/stop", cfg.authority))
        .bearer_auth("private");
    let pending = tokio::spawn(stop.send());
    let barrier = read(&mut panel).await;
    assert_eq!(barrier["type"], "native_stop");
    cfg.lifetime.revoke();
    // Already queued browser messages can arrive together or hit the
    // closed socket. Neither outcome may complete the outstanding Stop.
    for event in [
        json!({"type":"ack_stop","id":barrier["id"]}),
        json!({"type":"text","text":"Open Terminal","final":true}),
    ] {
        let _ = panel
            .send(ClientFrame::Text(event.to_string().into()))
            .await;
    }
    let response = timeout(Duration::from_millis(500), pending)
        .await
        .expect("shutdown waited for the Stop deadline")
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), 503);
    timeout(Duration::from_secs(1), async {
        while let Some(Ok(ClientFrame::Text(raw))) = panel.next().await {
            let event: Value = serde_json::from_str(&raw).unwrap();
            assert!(!matches!(
                event["type"].as_str(),
                Some("action" | "transcript")
            ));
        }
    })
    .await
    .expect("controller remained connected after shutdown");
}

#[tokio::test]
async fn speech_to_early_action_to_planner_to_voice() {
    let host = fixture().await;
    let mut tab = connect(&host, "private").await;
    assert_eq!(read(&mut tab).await["type"], "ready");
    command(&mut tab, json!({"type":"tts","enabled":true})).await;
    command(&mut tab, json!({"type":"mic","enabled":true})).await;
    let pcm: Vec<_> = (0..480)
        .flat_map(|i| {
            (((std::f32::consts::TAU * i as f32 / 96.).sin() * 5000.) as i16).to_le_bytes()
        })
        .collect();
    for _ in 0..8 {
        tab.send(ClientFrame::Binary(pcm.clone().into()))
            .await
            .unwrap()
    }
    // Withhold silence until after dispatch. Audio and model output are gated.
    loop {
        let event = read(&mut tab).await;
        assert!(
            !matches!(event["type"].as_str(), Some("reply" | "pcm" | "error")),
            "{event}"
        );
        if event["status"] == "done" {
            assert_eq!(event["early"], true);
            assert_eq!(event["action"]["kind"], "open_app");
            break;
        }
    }
    for _ in 0..24 {
        tab.send(ClientFrame::Binary(vec![0; 960].into()))
            .await
            .unwrap()
    }
    let (mut committed, mut seen_tool, mut replied, mut heard) = (false, false, false, 0);
    while !replied || heard < 2 {
        let event = read(&mut tab).await;
        match event["type"].as_str().unwrap() {
            "error" => panic!("{event}"),
            "transcript" if event["final"] == true => committed = true,
            "action" if event["status"] == "done" => {
                assert!(committed);
                assert_eq!(event["early"], false);
                assert_eq!(event["action"]["kind"], "focus_app");
                seen_tool = true;
            }
            "reply" if event["final"] == true => {
                assert!(seen_tool);
                assert_eq!(event["text"], "Preview only. No desktop changes.");
                replied = true;
            }
            "pcm" => {
                assert!(seen_tool);
                assert_eq!(event["data"], json!([0, 0, 1, 0]));
                heard += 1;
            }
            _ => (),
        }
    }
    command(&mut tab, json!({"type":"stop"})).await;
    loop {
        if read(&mut tab).await["type"] == "clear_audio" {
            break;
        }
    }
}

#[tokio::test]
async fn native_stop_requires_private_link_and_revokes_approval() {
    let host = fixture().await;
    let mut tab = connect(&host, "private").await;
    assert_eq!(read(&mut tab).await["type"], "ready");
    command(
        &mut tab,
        json!({"type":"text","text":"type into notes: hello","final":true}),
    )
    .await;
    let id = loop {
        let item = read(&mut tab).await;
        if item["status"] == "approval" {
            break item["id"].clone();
        }
        assert_ne!(item["type"], "error", "{item}");
    };
    let http = reqwest::Client::new();
    let stop = || http.post(format!("http://{host}/stop"));
    assert_eq!(stop().send().await.unwrap().status(), 403);
    assert_eq!(
        stop()
            .bearer_auth("private")
            .header("Origin", "https://example.org")
            .send()
            .await
            .unwrap()
            .status(),
        403
    );
    let receipt = tokio::spawn(stop().bearer_auth("private").send());
    let barrier = read(&mut tab).await;
    assert_eq!(barrier["type"], "native_stop");
    loop {
        let item = read(&mut tab).await;
        if item["status"] == "cancelled" {
            assert_eq!(item["id"], id);
            break;
        }
    }
    command(&mut tab, json!({"type":"approve","id":id,"allow":true})).await;
    command(&mut tab, json!({"type":"mic","enabled":true})).await;
    command(
        &mut tab,
        json!({"type":"text","text":"Open Terminal","final":true}),
    )
    .await;
    command(&mut tab, json!({"type":"ack_stop","id":"invalid"})).await;
    command(
        &mut tab,
        json!({"type":"text","text":"Open Browser","final":true}),
    )
    .await;
    loop {
        let item = read(&mut tab).await;
        assert_ne!(item["status"], "running");
        if item["state"] == "idle" {
            break;
        }
    }
    command(&mut tab, json!({"type":"ack_stop","id":barrier["id"]})).await;
    assert_eq!(receipt.await.unwrap().unwrap().status(), 204);
    command(
        &mut tab,
        json!({"type":"text","text":"Open Calculator","final":true}),
    )
    .await;
    loop {
        let item = read(&mut tab).await;
        assert_ne!(item["type"], "error", "{item}");
        assert_ne!(item["enabled"], true, "{item}");
        if item["type"] == "transcript" {
            assert_eq!(item["text"], "Open Calculator");
        }
        if item["type"] == "action" {
            assert_eq!(item["action"]["app"], "calculator");
            if item["status"] == "done" {
                break;
            }
        }
    }
}

#[tokio::test]
async fn native_stop_reports_unresponsive_panel_and_requires_latest_receipt() {
    let host = fixture().await;
    let mut tab = connect(&host, "private").await;
    assert_eq!(read(&mut tab).await["type"], "ready");
    let http = reqwest::Client::new();
    let stop = || {
        http.post(format!("http://{host}/stop"))
            .bearer_auth("private")
            .send()
    };
    let first = tokio::spawn(stop());
    let stale = read(&mut tab).await;
    assert_eq!(stale["type"], "native_stop");
    assert_eq!(first.await.unwrap().unwrap().status(), 503);
    // A delayed receipt after HTTP timeout cannot admit queued commands.
    // An invalid frame elicits a reply even while input is blocked.
    command(&mut tab, json!({"type":"ack_stop","id":stale["id"]})).await;
    command(
        &mut tab,
        json!({"type":"text","text":"Open Terminal","final":true}),
    )
    .await;
    command(&mut tab, json!({"type":"unknown_fence"})).await;
    loop {
        let event = read(&mut tab).await;
        assert!(!matches!(
            event["type"].as_str(),
            Some("transcript" | "action")
        ));
        if event["type"] == "error" {
            assert_eq!(event["message"], "Invalid client message.");
            break;
        }
    }
    let second = tokio::spawn(stop());
    let next = loop {
        let msg = read(&mut tab).await;
        if msg["type"] == "native_stop" {
            break msg;
        }
    };
    assert_ne!(next["id"], stale["id"]);
    command(&mut tab, json!({"type":"ack_stop","id":stale["id"]})).await;
    command(
        &mut tab,
        json!({"type":"text","text":"Open Terminal","final":true}),
    )
    .await;
    command(&mut tab, json!({"type":"ack_stop","id":next["id"]})).await;
    assert_eq!(second.await.unwrap().unwrap().status(), 204);
    command(&mut tab, json!({"type":"mic","enabled":true})).await;
    loop {
        let msg = read(&mut tab).await;
        assert!(
            !matches!(
                msg["type"].as_str(),
                Some("transcript" | "action" | "error")
            ),
            "{msg}"
        );
        if msg["type"] == "mic" && msg["enabled"] == true {
            break;
        }
    }
}

#[tokio::test]
async fn native_stop_repeated_without_the_disconnected_controller_fails_closed() {
    let host = fixture().await;
    let mut first = connect(&host, "private").await;
    assert_eq!(read(&mut first).await["type"], "ready");
    let http = reqwest::Client::new();
    let stop = || {
        http.post(format!("http://{host}/stop"))
            .bearer_auth("private")
            .send()
    };
    let waiting = tokio::spawn(stop());
    assert_eq!(read(&mut first).await["type"], "native_stop");
    drop(first);
    assert_eq!(waiting.await.unwrap().unwrap().status(), 503);
    assert_eq!(stop().await.unwrap().status(), 503);
}

#[tokio::test]
async fn native_stop_disconnect_blocks_replacement_until_the_original_deadline() {
    let cfg = fixture_config().await;
    let host = &cfg.authority;
    let http = reqwest::Client::new();
    let stop = || {
        http.post(format!("http://{host}/stop"))
            .bearer_auth("private")
            .send()
    };
    assert_eq!(stop().await.unwrap().status(), 204);
    let mut first = connect(host, "private").await;
    assert_eq!(read(&mut first).await["type"], "ready");
    let waiting = tokio::spawn(stop());
    let barrier = read(&mut first).await;
    assert_eq!(barrier["type"], "native_stop");
    let deadline = cfg.controller.lock().unwrap().pending.unwrap().1;
    drop(first);
    // Losing the panel must fail the waiting HTTP caller before timeout.
    let response = timeout(STOP_TIMEOUT / 2, waiting)
        .await
        .expect("disconnect did not release the native caller")
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), 503);

    // Pipeline an old receipt and a new action behind replacement auth.
    // Even a valid token must not allow this second connection to act.
    let mut replacement = open_socket(host).await;
    for event in [
        json!({"type":"auth","token":"private"}),
        json!({"type":"ack_stop","id":barrier["id"]}),
        json!({"type":"text","text":"Open Terminal","final":true}),
    ] {
        replacement
            .feed(ClientFrame::Text(event.to_string().into()))
            .await
            .unwrap();
    }
    replacement.flush().await.unwrap();
    let denied = read(&mut replacement).await;
    assert_eq!(denied["type"], "error");
    assert!(denied["message"].as_str().unwrap().contains("Native Stop"));
    // A socket opened inside the blocked interval may delay auth until it
    // expires. With no subsequent Stop, the internal sequence is unchanged.
    // An old receipt must not clear this connection's input barrier.
    let mut delayed = open_socket(host).await;
    tokio::time::sleep_until(deadline).await;
    command(&mut delayed, json!({"type":"auth","token":"private"})).await;
    let old_id = &barrier["id"];
    command(&mut delayed, json!({"type":"ack_stop","id":old_id})).await;
    command(
        &mut delayed,
        json!({"type":"text","text":"Open Terminal","final":true}),
    )
    .await;
    assert_eq!(read(&mut delayed).await["type"], "ready");
    let barrier = read(&mut delayed).await;
    assert_eq!(barrier["type"], "native_stop");
    assert_ne!(&barrier["id"], old_id);
    command(&mut delayed, json!({"type":"ack_stop","id":barrier["id"]})).await;
    command(
        &mut delayed,
        json!({"type":"text","text":"Open Calculator","final":true}),
    )
    .await;
    loop {
        let event = read(&mut delayed).await;
        assert_ne!(event["type"], "error");
        if event["type"] == "transcript" {
            assert_eq!(event["text"], "Open Calculator");
        }
        if event["type"] == "action" {
            assert_eq!(event["action"]["app"], "calculator");
            if event["status"] == "done" {
                break;
            }
        }
    }
    // The recovered controller's own Stop must use a fresh receipt channel.
    let receipt = tokio::spawn(stop());
    loop {
        let event = read(&mut delayed).await;
        if event["type"] == "native_stop" {
            assert_ne!(event["id"], barrier["id"]);
            command(&mut delayed, json!({"type":"ack_stop","id":event["id"]})).await;
            break;
        }
    }
    assert_eq!(receipt.await.unwrap().unwrap().status(), 204);
}

#[test]
fn explicit_task_wire_format() {
    for data in [
        json!({"type":"task","op":"submit","objective":"write a note"}),
        json!({"type":"task","op":"cancel","id":3}),
        json!({"type":"task","op":"retry","id":3}),
        json!({"type":"task","op":"forget","id":3}),
    ] {
        assert!(crate::session::valid_task(&data));
    }
    assert!(!crate::session::valid_task(
        &json!({"type":"task","op":"cancel","id":3,"objective":"bad"})
    ));
}
