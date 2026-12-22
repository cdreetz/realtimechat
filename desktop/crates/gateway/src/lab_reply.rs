//! One cancellable turn against the local gateway. No image crosses turn boundaries.
use crate::lab_tools::{self, View};
use axum::extract::ws::Message;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::{client::IntoClientRequest, Message as Frame};

pub struct Request {
    pub view: Option<View>,
    pub text: String,
    pub image: Option<String>,
    pub voice: String,
    pub sample: bool,
    pub history: Vec<Value>,
    pub token: String,
    pub tuning: ReplyTuning,
}

// One source of truth for the controls, defaults and server-side bounds.
macro_rules! tuning {
    ($($key:ident: $ty:ty = $default:literal, $label:literal, $group:literal, $min:literal, $max:literal, $step:literal;)+) => {
        #[derive(Clone, Debug, Serialize, Deserialize)]
        #[serde(default)]
        pub struct ReplyTuning { $(pub $key: $ty,)+ }

        impl Default for ReplyTuning {
            fn default() -> Self {
                Self { $($key: $default,)+ }
            }
        }

        impl ReplyTuning {
            pub fn valid(&self) -> bool {
                $(($min..=$max).contains(&self.$key))&&+
            }

            pub fn schema() -> Value {
                json!([$({
                    "key": stringify!($key), "label": $label, "group": $group,
                    "min": $min, "max": $max, "step": $step
                }),+])
            }
        }
    }
}

tuning! {
    max_completion_tokens: u32 = 220, "Maximum reply tokens", "Conversation", 32, 1024, 1;
    history_turns: u32 = 6, "Previous turns", "Conversation", 0, 12, 1;
    temperature: f32 = 0.7, "Temperature", "Sampling", 0.0, 2.0, 0.05;
    top_p: f32 = 0.9, "Top P", "Sampling", 0.05, 1.0, 0.01;
    top_k: u32 = 20, "Top K", "Sampling", 0, 100, 1;
    repeat_penalty: f32 = 1.0, "Repetition penalty", "Sampling", 0.5, 2.0, 0.05;
    first_phrase_chars: u32 = 64, "First phrase (characters)", "Voice", 12, 220, 1;
    phrase_chars: u32 = 150, "Later phrases (characters)", "Voice", 24, 400, 1;
    speed: f32 = 1.0, "Speaking speed", "Voice", 0.65, 1.5, 0.05;
}

type Output = mpsc::Sender<Message>;

async fn post(out: &Output, data: Value) -> Result<(), String> {
    out.send(Message::Text(data.to_string().into()))
        .await
        .map_err(|_| "Session closed".into())
}

async fn metric(out: &Output, start: Instant, name: &str) -> Result<(), String> {
    post(
        out,
        json!({"type":"metrics","values":{(name):start.elapsed().as_millis()}}),
    )
    .await
}

fn body(req: &Request) -> Value {
    let t = &req.tuning;
    let mut result = json!({"model":"Qwen3.5-35B-A3B","max_completion_tokens":t.max_completion_tokens,"stream":true,
        "temperature": t.temperature, "top_p": t.top_p, "top_k": t.top_k, "repeat_penalty": t.repeat_penalty});
    result["tools"] = lab_tools::definitions();
    let mut messages =
        vec![json!({"role":"system","content":lab_tools::instructions(req.image.is_some())})];
    if req.image.is_none() {
        for entry in req.history.iter().skip(
            req.history
                .len()
                .saturating_sub(2 * t.history_turns as usize),
        ) {
            if let (Some(role @ ("user" | "assistant")), Some(text)) =
                (entry["role"].as_str(), entry["content"].as_str())
            {
                messages.push(json!({"role":role,"content":text}));
            }
        }
    }
    messages.push(json!({"role":"user","content":req.text}));
    result["messages"] = Value::Array(messages);
    result
}

// Flush a complete sentence while the text model continues decoding.
async fn flush(
    buf: &mut String,
    tx: &mpsc::Sender<String>,
    end: bool,
    first: &mut bool,
    tuning: &ReplyTuning,
) -> Result<(), String> {
    loop {
        let limit = if *first {
            tuning.first_phrase_chars
        } else {
            tuning.phrase_chars
        } as usize;
        let next = buf.char_indices().enumerate().find_map(|(index, (at, c))| {
            let after = at + c.len_utf8();
            let stop = match c {
                '.' => buf[after..].starts_with(char::is_whitespace) || (end && after == buf.len()),
                '!' | '?' | '\n' | '。' | '！' | '？' => true,
                _ => false,
            };
            if stop || (index >= limit && c.is_whitespace()) || index >= 2 * limit {
                Some(after)
            } else {
                None
            }
        });
        let Some(n) = next.or_else(|| (end && !buf.is_empty()).then_some(buf.len())) else {
            return Ok(());
        };
        let text = buf.drain(..n).collect::<String>();
        if !text.trim().is_empty() {
            *first = false;
            tx.send(text.trim().to_owned())
                .await
                .map_err(|_| "Voice stopped")?;
        }
    }
}

async fn generate(
    view: Option<View>,
    req: &Request,
    out: &Output,
    tx: mpsc::Sender<String>,
    start: Instant,
) -> Result<String, String> {
    generate_at(
        "http://127.0.0.1:9041/v1/chat/completions",
        view,
        req,
        out,
        tx,
        start,
    )
    .await
}

async fn generate_at(
    endpoint: &str,
    mut view: Option<View>,
    req: &Request,
    out: &Output,
    tx: mpsc::Sender<String>,
    start: Instant,
) -> Result<String, String> {
    let mut first = true;
    if req.sample {
        let mut sample = req.text.clone();
        flush(&mut sample, &tx, true, &mut first, &req.tuning).await?;
        return Ok(req.text.clone());
    }
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(60))
        .build()
        .map_err(|_| "Could not initialize chat")?;
    let mut payload = body(req);
    let mut vision = false;
    let mut unavailable: Option<&str> = None;
    let mut selected_tool = String::new();
    let mut pending_call: Option<lab_tools::Call> = None;
    let mut speech = String::new();
    let full = loop {
        // A planner may introduce its tool call with prose. Withhold likely
        // pointing preambles until the choice is settled. Regular conversation
        // still streams, including while a display is shared.
        let hold =
            unavailable.is_some() || req.image.is_some() || lab_tools::hold_preamble(&req.text);
        let mut call = lab_tools::Call::default();
        let mut calling = false;
        let mut res = client
            .post(endpoint)
            .bearer_auth(&req.token)
            .json(&payload)
            .send()
            .await
            .map_err(|_| "Could not reach the chat gateway")?;
        if !res.status().is_success() {
            if let Some(tool) = pending_call.take() {
                let (status, reason) = match res.status().as_u16() {
                    429 => (
                        "vision_busy",
                        "The visual tool is busy. Try again in a moment.",
                    ),
                    400 | 413 => (
                        "frame_rejected",
                        "The vision service couldn't accept the image. Try another screenshot.",
                    ),
                    _ => (
                        "vision_unavailable",
                        "The vision service is unavailable. I can't inspect the image right now.",
                    ),
                };
                // Rebuild the text-only context. A failed frame must never
                // be retried on the ordinary chat model.
                payload = body(req);
                tool.unavailable(&mut payload, status, reason);
                post(
                    out,
                    json!({"type":"tool_result","tool":tool.name,"status":status}),
                )
                .await?;
                unavailable = Some(reason);
                vision = false;
                continue;
            }
            return Err(format!("Chat gateway returned {}", res.status()));
        }
        let mut pending = Vec::new();
        let mut full = String::new();
        let mut finished = false;
        'stream: while let Some(chunk) = res.chunk().await.map_err(|_| "Chat stream interrupted")? {
            pending.extend_from_slice(&chunk);
            if pending.len() > 1_048_576 {
                return Err("Chat stream exceeded its limit".into());
            }
            while let Some(n) = pending.iter().position(|c| *c == b'\n') {
                let line: Vec<_> = pending.drain(..=n).collect();
                let Some(data) = std::str::from_utf8(&line)
                    .map_err(|_| "Invalid chat stream")?
                    .strip_prefix("data:")
                else {
                    continue;
                };
                if data.trim() == "[DONE]" {
                    finished = true;
                    break 'stream;
                }
                let event: Value = serde_json::from_str(data).map_err(|_| "Invalid chat event")?;
                if event.get("error").is_some() {
                    return Err("Chat generation failed".into());
                }
                let patch = &event["choices"][0]["delta"];
                if let Some(calls) = patch
                    .get("tool_calls")
                    .filter(|v| !v.is_null() && !v.as_array().is_some_and(Vec::is_empty))
                {
                    if vision {
                        return Err("No further view is available for this question.".into());
                    }
                    call.push(calls)?;
                    calling = true;
                }
                let Some(delta) = patch["content"].as_str().filter(|s| !s.is_empty()) else {
                    continue;
                };
                if full.is_empty() && !vision && !hold && !calling {
                    metric(out, start, "First text (ms)").await?;
                }
                if full.len() + delta.len() > 16_384 {
                    return Err("Reply exceeded its limit".into());
                }
                full.push_str(delta);
                if vision || hold || calling {
                    continue;
                }
                post(out, json!({"type":"delta","text":delta})).await?;
                speech.push_str(delta);
                flush(&mut speech, &tx, false, &mut first, &req.tuning).await?;
            }
        }
        if !finished {
            return Err("Incomplete chat reply".into());
        }
        if let Some(reason) = unavailable {
            // A repeated call is never executed and cannot cause a retry loop.
            let reply = if calling || full.trim().is_empty() {
                reason.to_owned()
            } else {
                full
            };
            metric(out, start, "First text (ms)").await?;
            post(out, json!({"type":"delta","text":reply})).await?;
            speech.push_str(&reply);
            break reply;
        }
        if let Some(hint) = call.requested()? {
            // Do not carry a pending phrase from the planner into the image
            // response. If a preamble was already streamed, separate it.
            speech.clear();
            if !hold && !full.trim().is_empty() {
                post(out, json!({"type":"delta","text":" "})).await?;
            }
            selected_tool = call.name.clone();
            metric(out, start, "View requested (ms)").await?;
            let input = if req.text.len() > 1024 {
                Err(("question_too_long", "Please shorten the screen question."))
            } else if let Some(jpeg) = req.image.as_ref() {
                Ok(jpeg.clone())
            } else if let Some(view) = view.take() {
                post(out, json!({"type":"state","state":"Viewing shared screen"})).await?;
                post(out, json!({"type":"view_window","id":view.id})).await?;
                tokio::time::timeout(Duration::from_secs(5), view.frame)
                    .await
                    .ok()
                    .and_then(Result::ok)
                    .filter(|frame| !frame.is_empty())
                    .ok_or((
                        "frame_unavailable",
                        "I couldn't read the shared view. Please share it again.",
                    ))
            } else {
                Err(("sharing_not_enabled","Screen sharing is off. Choose Share view or attach a screenshot, then ask again."))
            };
            let frame = match input {
                Ok(frame) => frame,
                Err((status, reason)) => {
                    post(
                        out,
                        json!({"type":"tool_result","tool":call.name,"status":status}),
                    )
                    .await?;
                    call.unavailable(&mut payload, status, reason);
                    unavailable = Some(reason);
                    continue;
                }
            };
            metric(out, start, "Frame received (ms)").await?;
            lab_tools::inspect(&mut payload, &hint.question(&req.text), &frame);
            if selected_tool == "show_click" {
                payload["messages"][0]["content"] = json!(format!(
                    "{} The user wants a marker. Return show_click JSON if the target is visible.",
                    payload["messages"][0]["content"].as_str().unwrap()
                ));
            }
            pending_call = Some(call);
            vision = true;
            continue;
        }
        if full.trim().is_empty() {
            return Err("Empty chat reply.".into());
        }
        if vision {
            let (point, reply) = lab_tools::interpret(&full);
            metric(out, start, "First text (ms)").await?;
            let status = if point.is_none() && selected_tool == "show_click" {
                "not_located"
            } else {
                "ok"
            };
            post(
                out,
                json!({"type":"tool_result","tool":selected_tool,"status":status}),
            )
            .await?;
            if let Some(point) = point {
                post(out, point).await?;
            }
            post(out, json!({"type":"delta","text":reply})).await?;
            speech.push_str(&reply);
            break reply;
        }
        if hold {
            metric(out, start, "First text (ms)").await?;
            post(out, json!({"type":"delta","text":full})).await?;
            speech.push_str(&full);
        }
        break full;
    };
    flush(&mut speech, &tx, true, &mut first, &req.tuning).await?;
    drop(tx);
    metric(out, start, "Text complete (ms)").await?;
    Ok(full)
}

fn floats(raw: &[u8]) -> Vec<u8> {
    let mut pcm = Vec::with_capacity(raw.len() * 2);
    for s in raw.chunks_exact(2) {
        let sample = f32::from(i16::from_le_bytes([s[0], s[1]])) / 32768.0;
        pcm.extend_from_slice(&sample.to_le_bytes());
    }
    pcm
}

fn speech_command(req: &Request, text: &str) -> Value {
    let mut command = json!({"type":"speak","text":text,"voice":req.voice});
    if req.tuning.speed != 1.0 {
        // The gateway validates as f64. Preserve the inclusive 0.65 boundary.
        command["speed"] = json!((f64::from(req.tuning.speed) * 10000.).round() / 10000.);
    }
    command
}

async fn speak(
    req: &Request,
    out: &Output,
    mut phrases: mpsc::Receiver<String>,
    start: Instant,
) -> Result<(), String> {
    let mut request = "ws://127.0.0.1:9041/v1/realtime?model=voice"
        .into_client_request()
        .map_err(|_| "Invalid voice endpoint")?;
    request.headers_mut().insert(
        "Authorization",
        format!("Bearer {}", req.token)
            .parse()
            .map_err(|_| "Invalid voice authorization")?,
    );
    let (mut ws, _) = tokio_tungstenite::connect_async(request)
        .await
        .map_err(|_| "Could not connect to voice gateway")?;
    let mut first = true;
    while let Some(text) = phrases.recv().await {
        ws.send(Frame::Text(speech_command(req, &text).to_string().into()))
            .await
            .map_err(|_| "Voice request failed")?;
        let mut total = 0;
        loop {
            match ws.next().await {
                Some(Ok(Frame::Binary(raw))) if !raw.is_empty() && raw.len().is_multiple_of(2) => {
                    total += raw.len();
                    if total > 24_000 * 2 * 120 {
                        return Err("Voice exceeded its limit".into());
                    }
                    if first {
                        metric(out, start, "First audio (ms)").await?;
                        first = false;
                    }
                    out.send(Message::Binary(floats(&raw).into()))
                        .await
                        .map_err(|_| "Session closed")?;
                }
                Some(Ok(Frame::Text(raw)))
                    if total > 0
                        && serde_json::from_str::<Value>(&raw)
                            .is_ok_and(|v| v["type"] == "done") =>
                {
                    break
                }
                Some(Ok(Frame::Ping(_) | Frame::Pong(_))) => continue,
                _ => return Err("Voice reply interrupted".into()),
            }
        }
    }
    metric(out, start, "Audio complete (ms)").await
}

pub async fn answer(mut request: Request, emit: Output) -> Result<String, String> {
    if !request.tuning.valid() {
        return Err("Invalid reply settings".into());
    }
    if request.text.trim().is_empty() || request.text.len() > 16_384 {
        return Err("Invalid text length".into());
    }
    let start = Instant::now();
    let (tx, rx) = mpsc::channel(16);
    let view = request.view.take();
    let turn = async {
        let (answer, ()) = tokio::try_join!(
            generate(view, &request, &emit, tx, start),
            speak(&request, &emit, rx, start)
        )?;
        Ok(answer)
    };
    tokio::select! {
        _ = emit.closed() => Err("Session closed".into()),
        result = tokio::time::timeout(Duration::from_secs(90),turn) => result.map_err(|_| "Reply timed out")?,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> Request {
        Request {
            view: None,
            text: "Tell me more".into(),
            image: None,
            voice: "af_heart".into(),
            sample: false,
            history: vec![
                json!({"role":"user","content":[{"type":"image_url","image_url":{"url":"old-image"}}]}),
                json!({"role":"assistant","content":"old-answer"}),
                json!({"role":"user","content":"last question"}),
                json!({"role":"assistant","content":"last reply"}),
            ],
            token: "fake-test-token".into(),
            tuning: ReplyTuning::default(),
        }
    }

    #[test]
    fn reply_schema_bounds_and_partial_settings() {
        let schema = ReplyTuning::schema();
        assert_eq!(schema.as_array().unwrap().len(), 9);
        let defaults = serde_json::to_value(ReplyTuning::default()).unwrap();
        for entry in schema.as_array().unwrap() {
            let key = entry["key"].as_str().unwrap();
            assert!(defaults[key].is_number(), "{key}");
            for end in ["min", "max"] {
                let mut value = json!({});
                value[key] = entry[end].clone();
                let settings: ReplyTuning = serde_json::from_value(value).unwrap();
                assert!(settings.valid(), "{key} {end}");
            }
            let invalid: ReplyTuning = serde_json::from_value(json!({(key):3000})).unwrap();
            assert!(!invalid.valid(), "{key}");
        }
    }

    #[test]
    fn ordinary_history_and_isolated_vision_never_share_images() {
        let mut req = request();
        assert!(!body(&req).to_string().contains("old-image"));
        req.tuning.history_turns = 1;
        req.tuning.max_completion_tokens = 512;
        req.tuning.top_k = 17;
        let chat = body(&req);
        assert_eq!(chat["messages"].as_array().unwrap().len(), 4);
        assert_eq!(chat["messages"][1]["content"], "last question");
        assert_eq!(chat["top_k"], 17);
        assert_eq!(chat["max_completion_tokens"], 512);
        assert!(chat.get("rt_private_vision").is_none());
        req.tuning.history_turns = 0;
        assert_eq!(body(&req)["messages"].as_array().unwrap().len(), 2);
        req.tuning.history_turns = 12;
        req.image = Some("AA==".into());
        let mut image = body(&req);
        assert_eq!(image["tools"], chat["tools"]);
        assert_eq!(image["tools"].as_array().unwrap().len(), 2);
        assert!(!image.to_string().contains("base64"));
        lab_tools::inspect(&mut image, &req.text, req.image.as_ref().unwrap());
        assert_eq!(image["rt_private_vision"], true);
        assert_eq!(image["messages"].as_array().unwrap().len(), 2);
        assert_eq!(
            image["messages"][1]["content"],
            json!([
                {"type":"text","text":"Tell me more"},
                {"type":"image_url","image_url":{"url":"data:image/jpeg;base64,AA=="}}
            ])
        );
        for forbidden in [
            "old-image",
            "old-answer",
            "last question",
            "fake-test-token",
        ] {
            assert!(!image.to_string().contains(forbidden));
        }
    }

    #[test]
    fn speech_speed_and_pcm_wire_format() {
        let mut req = request();
        assert!(speech_command(&req, "Hello").get("speed").is_none());
        req.tuning.speed = 0.65;
        assert_eq!(speech_command(&req, "Hello")["speed"], 0.65);
        let raw = [0x00, 0x80, 0, 0, 0x00, 0x40, 0xff, 0x7f];
        let expected: Vec<u8> = [-1.0_f32, 0., 0.5, 32767.0 / 32768.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect();
        assert_eq!(floats(&raw), expected);
    }

    #[tokio::test]
    async fn phrase_cutoffs_are_distinct_and_keep_decimals_intact() {
        let (tx, mut rx) = mpsc::channel(8);
        let t = ReplyTuning {
            first_phrase_chars: 12,
            phrase_chars: 24,
            ..Default::default()
        };
        let mut buf = "One two three four five six ".to_owned();
        let mut first = true;
        flush(&mut buf, &tx, false, &mut first, &t).await.unwrap();
        assert_eq!(rx.try_recv().unwrap(), "One two three");
        assert!(rx.try_recv().is_err());
        buf.push_str("3.");
        flush(&mut buf, &tx, false, &mut first, &t).await.unwrap();
        assert!(rx.try_recv().is_err());
        buf.push_str("14. Done!");
        flush(&mut buf, &tx, false, &mut first, &t).await.unwrap();
        assert_eq!(rx.try_recv().unwrap(), "four five six 3.14.");
        assert_eq!(rx.try_recv().unwrap(), "Done!");
    }

    #[tokio::test]
    async fn mixed_planner_prose_and_fragmented_tool_yield_one_spoken_marker() {
        use axum::{routing::post, Json, Router};
        let (questions, mut captured) = mpsc::channel(2);
        let app = Router::new().route("/", post(move |Json(payload):Json<Value>| {
            let questions = questions.clone();
            async move {
                let deltas = if payload["rt_private_vision"] == true {
                    vec![json!({"content":json!({"tool":"show_click","x":171,"y":640,
                        "label":"Activity Monitor","say":"Here is the exposed title bar."}).to_string()})]
                } else {
                    vec![
                        json!({"content":"I cannot click on windows or bring them to the front, but I can point to it."}),
                        json!({"tool_calls":[{"index":0,"type":"function","function":{"name":"view_window","arguments":"{\"target\":\"Activity"}}]}),
                        json!({"tool_calls":[{"index":0,"function":{"arguments":" Monitor\"}"}}]}),
                    ]
                };
                questions.send(payload).await.unwrap();
                let mut stream = String::new();
                for delta in deltas {
                    stream.push_str(&format!("data: {}\n\n",json!({"choices":[{"delta":delta}]})));
                }
                stream.push_str("data: [DONE]\n\n");
                stream
            }
        }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}/", listener.local_addr().unwrap());
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut req = request();
        req.text = "You just need to click it so it comes to the front.".to_owned();
        let (send, frame) = tokio::sync::oneshot::channel();
        send.send("testJPEG".to_owned()).unwrap();
        let (out, mut events) = mpsc::channel(24);
        let (tx, mut words) = mpsc::channel(4);
        let result = generate_at(
            &endpoint,
            Some(View { id: 9, frame }),
            &req,
            &out,
            tx,
            Instant::now(),
        )
        .await
        .unwrap();
        task.abort();
        let mut actions = vec![];
        let mut text = String::new();
        while let Ok(Message::Text(raw)) = events.try_recv() {
            let m: Value = serde_json::from_str(&raw).unwrap();
            match m["type"].as_str().unwrap() {
                "view_window" | "show_click" => actions.push(m["type"].clone()),
                "delta" => text.push_str(m["text"].as_str().unwrap()),
                "state" | "metrics" | "tool_result" => {}
                _ => panic!("unexpected event"),
            }
        }
        assert_eq!(actions, [json!("view_window"), json!("show_click")]);
        assert_eq!(result, "Here is the exposed title bar.");
        assert_eq!(text, result);
        assert_eq!(words.recv().await.unwrap(), result);
        assert!(words.recv().await.is_none());
        assert_eq!(
            captured.recv().await.unwrap()["tools"][0]["function"]["name"],
            "view_window"
        );
        let visual = captured.recv().await.unwrap();
        assert!(visual["messages"][1]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("Activity Monitor"));
        assert!(visual.get("tools").is_none());
        assert_eq!(visual["messages"].as_array().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn voice_sample_skips_chat_and_stops_after_last_phrase() {
        let mut req = request();
        req.sample = true;
        req.text = "Hello. Second phrase".into();
        let (out, mut events) = mpsc::channel(2);
        let (tx, mut rx) = mpsc::channel(3);
        let reply = generate(None, &req, &out, tx, Instant::now())
            .await
            .unwrap();
        assert_eq!(reply, req.text);
        assert_eq!(rx.recv().await.unwrap(), "Hello.");
        assert_eq!(rx.recv().await.unwrap(), "Second phrase");
        assert_eq!(rx.recv().await, None);
        assert!(events.try_recv().is_err());
    }
}
