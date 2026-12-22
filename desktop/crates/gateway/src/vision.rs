//! Only an isolated foreground question can carry image data. Never fetch
//! media, infer a destination from a message, or log rejected payloads.
use crate::{ManagedProfile, Provider};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::Value;

const MAX_JPEG: usize = 360 * 1024;
const DATA: &str = "data:image/jpeg;base64,";

/// Only explicitly configured private stacks have a local image server. A model alias
/// or an ambient API key alone cannot enable it, even on loopback.
pub(super) fn configured(
    profile: Option<ManagedProfile>,
    planner: &Provider,
    worker: Option<&Provider>,
    token: &str,
) -> Result<Option<Provider>, String> {
    let names = ["RT_VISION_BASE_URL", "RT_VISION_MODEL", "RT_VISION_API_KEY"];
    let settings = names.map(std::env::var_os);
    #[cfg(feature = "voice-lab")]
    if let Some(flag) = std::env::var_os("RT_LAB_VISION") {
        let settings = settings
            .each_ref()
            .map(|v| v.as_ref().and_then(|v| v.to_str()));
        if flag != "1" || profile.is_some() || worker.is_some() {
            return Err("Unexpected voice lab configuration.".into());
        }
        return lab_provider(settings, planner, token).map(Some);
    }
    let required = matches!(
        profile,
        Some(ManagedProfile::VisionSmall | ManagedProfile::VisionBase)
    );
    if !required && settings.iter().all(Option::is_none) {
        return Ok(None);
    }
    let settings = settings
        .each_ref()
        .map(|v| v.as_ref().and_then(|s| s.to_str()));
    let invalid = "Invalid private vision configuration.";
    if !required {
        return Err(invalid.into());
    }
    private_provider(settings, planner, worker.ok_or(invalid)?, token).map(Some)
}

// The bench can only use the local test models. In particular it must not
// treat a custom chat upstream as a destination for a reviewed screenshot.
#[cfg(feature = "voice-lab")]
fn lab_provider(
    settings: [Option<&str>; 3],
    planner: &Provider,
    token: &str,
) -> Result<Provider, String> {
    const INVALID: &str = "Invalid lab vision configuration.";
    let [Some(base @ "http://127.0.0.1:8089/v1"), Some(model @ "qwen-vision"), Some(key)] =
        settings
    else {
        return Err(INVALID.into());
    };
    if planner.base != "http://127.0.0.1:8001/v1"
        || planner.model != "Qwen3.5-35B-A3B"
        || planner.key.is_some()
        || key == token
        || key.len() != 64
        || !key.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(INVALID.into());
    }
    Provider::new(base, Some(key.into()), model.into(), None)
}

fn private_provider(
    settings: [Option<&str>; 3],
    planner: &Provider,
    worker: &Provider,
    token: &str,
) -> Result<Provider, String> {
    const INVALID: &str = "Invalid private vision configuration.";
    let [Some(base @ "http://127.0.0.1:8089/v1"), Some(model @ "qwen-vision"), Some(key)] =
        settings
    else {
        return Err(INVALID.into());
    };
    if !(16..=4096).contains(&key.len())
        || !key.bytes().all(|b| b.is_ascii_graphic())
        || key == token
        || planner.key.as_deref() == Some(key)
        || worker.key.as_deref() == Some(key)
        || planner.base != "http://127.0.0.1:8087/v1"
        || worker.base != "http://127.0.0.1:8088/v1"
        || planner.model != "qwen"
        || worker.model != "qwen"
    {
        return Err(INVALID.into());
    }
    Provider::new(base, Some(key.into()), model.into(), None)
}

pub(super) fn text_message(message: &Value) -> bool {
    // In an ordinary tool exchange the assistant may omit content entirely.
    let Some(fields) = message.as_object() else {
        return false;
    };
    fields.iter().all(|(name, value)| match name.as_str() {
        "role" | "name" | "tool_call_id" => value.is_string(),
        "content" => value.is_string() || value.is_null(),
        "tool_calls" => value.as_array().is_some_and(|calls| {
            calls.iter().all(|call| {
                fields_count(call, 3)
                    && call["id"].is_string()
                    && call["type"] == "function"
                    && fields_count(&call["function"], 2)
                    && call["function"]["name"].is_string()
                    && call["function"]["arguments"].is_string()
            })
        }),
        _ => false,
    }) && (message["content"].is_string()
        || (message["role"] == "assistant"
            && message["content"].is_null()
            && message["tool_calls"].is_array()))
}

fn fields_count(value: &Value, count: usize) -> bool {
    value.as_object().is_some_and(|m| m.len() == count)
}

pub(super) fn visual_question(messages: &[Value]) -> bool {
    let [system, user] = messages else {
        return false;
    };
    let Some([text, image]) = user["content"].as_array().map(Vec::as_slice) else {
        return false;
    };
    let url = &image["image_url"];
    fields_count(system, 2)
        && system["role"] == "system"
        && system["content"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty() && s.len() <= 2048)
        && fields_count(user, 2)
        && user["role"] == "user"
        && fields_count(text, 2)
        && text["type"] == "text"
        && text["text"]
            .as_str()
            .is_some_and(|s| !s.trim().is_empty() && s.len() <= 1024)
        && fields_count(image, 2)
        && image["type"] == "image_url"
        && fields_count(url, 1)
        && url["url"].as_str().is_some_and(inline_jpeg)
}

fn inline_jpeg(url: &str) -> bool {
    let Some(encoded) = url.strip_prefix(DATA) else {
        return false;
    };
    encoded.len() <= MAX_JPEG.div_ceil(3) * 4
        && STANDARD
            .decode(encoded)
            .is_ok_and(|bytes| bytes.len() <= MAX_JPEG && jpeg_framing(&bytes))
}

// Check a single sequential or progressive JPEG container. Skip bounded
// marker payloads and entropy bytes without decoding or allocating pixels.
fn jpeg_framing(bytes: &[u8]) -> bool {
    let Some(mut rest) = bytes.strip_prefix(&[0xff, 0xd8]) else {
        return false;
    };
    let (mut frame, mut scan, mut data) = (false, false, false);
    while !rest.is_empty() {
        if scan {
            let Some(n) = rest.iter().position(|&b| b == 0xff) else {
                return false;
            };
            data |= n > 0;
            rest = &rest[n..];
        }
        if rest.first() != Some(&0xff) {
            return false;
        }
        while rest.first() == Some(&0xff) {
            rest = &rest[1..];
        }
        let Some((&marker, tail)) = rest.split_first() else {
            return false;
        };
        rest = tail;
        match marker {
            0x00 | 0xd0..=0xd7 if scan => continue, // byte stuffing or restart
            0xd9 => return frame && data && rest.is_empty(),
            0xc0..=0xc2 | 0xc4 | 0xda | 0xdb | 0xdd | 0xe0..=0xef | 0xfe => {}
            _ => return false,
        }
        let [hi, lo, ..] = rest else { return false };
        let len = usize::from(u16::from_be_bytes([*hi, *lo]));
        if len < 2 || len > rest.len() {
            return false;
        }
        let header = &rest[2..len];
        rest = &rest[len..];
        scan = marker == 0xda;
        if matches!(marker, 0xc0..=0xc2) {
            if frame
                || header.len() < 9
                || header.len() != 6 + 3 * usize::from(header[5])
                // The Mac reduces the longest side to at most 1536 pixels.
                // Bound decoded dimensions as well as the compressed body.
                || !(1..=1536).contains(&u16::from_be_bytes([header[1], header[2]]))
                || !(1..=1536).contains(&u16::from_be_bytes([header[3], header[4]]))
            {
                return false;
            }
            frame = true;
        } else if scan
            && (!frame || header.len() < 6 || header.len() != 4 + 2 * usize::from(header[0]))
        {
            return false;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{validate, Route};
    use serde_json::json;

    const HOSTED: &str = "https://example.invalid/v1";
    const KEY: Option<&str> = Some("test-credential");

    fn planner(base: &str, key: Option<&str>) -> Provider {
        Provider::new(base, key.map(str::to_owned), "chat".into(), None).unwrap()
    }

    // 1 by 1 grayscale JPEG, constant pixel, no personal screen data.
    fn jpeg() -> Vec<u8> {
        let mut bytes = vec![0xff, 0xd8, 0xff, 0xdb, 0, 67, 0];
        bytes.extend([1; 64]);
        bytes.extend([0xff, 0xc0, 0, 11, 8, 0, 1, 0, 1, 1, 1, 0x11, 0]);
        for table in [0, 0x10] {
            bytes.extend([0xff, 0xc4, 0, 20, table, 1]);
            bytes.extend([0; 16]);
        }
        bytes.extend([0xff, 0xda, 0, 8, 1, 1, 0, 0, 63, 0, 0x3f, 0xff, 0xd9]);
        bytes
    }

    fn uri(bytes: &[u8]) -> String {
        format!("{DATA}{}", STANDARD.encode(bytes))
    }

    fn request() -> Value {
        json!({
            "model":"chat", "stream":true, "max_completion_tokens":768,
            "messages":[
                {"role":"system","content":"Answer the question."},
                {"role":"user","content":[
                    {"type":"text","text":"Which icon?"},
                    {"type":"image_url","image_url":{"url":uri(&jpeg())}}
                ]}
            ]
        })
    }

    #[test]
    fn private_dst_and_key_are_not_client_options() {
        let chat = Provider::new(
            "http://127.0.0.1:8087/v1",
            Some("foreground-only-key".into()),
            "qwen".into(),
            None,
        )
        .unwrap();
        let worker = Provider::new(
            "http://127.0.0.1:8088/v1",
            Some("background-only-key".into()),
            "qwen".into(),
            None,
        )
        .unwrap();
        let gateway = "gateway-access-token";
        let settings = [
            Some("http://127.0.0.1:8089/v1"),
            Some("qwen-vision"),
            Some("synthetic-vision-key"),
        ];
        let provider = private_provider(settings, &chat, &worker, gateway).unwrap();
        assert!(provider.team.is_none());
        assert_eq!(provider.model, "qwen-vision");
        for (i, value) in [
            (0, None),
            (0, Some("https://example.invalid/v1")),
            (0, Some("http://127.0.0.1:8087/v1")),
            (1, None),
            (1, Some("qwen")),
            (2, None),
            (2, Some("short")),
            (2, Some("with space in this")),
            (2, Some(gateway)),
            (2, chat.key.as_deref()),
            (2, worker.key.as_deref()),
        ] {
            let mut invalid = settings;
            invalid[i] = value;
            assert!(private_provider(invalid, &chat, &worker, gateway).is_err());
        }
        let hosted = planner(HOSTED, KEY);
        assert!(private_provider(settings, &hosted, &worker, gateway).is_err());
    }

    fn reviewed() -> Value {
        let mut body = request();
        body["rt_private_vision"] = json!(true);
        body
    }

    #[test]
    fn reviewed_destination_cannot_switch_to_a_hosted_provider() {
        let local = planner("http://127.0.0.1:8087/v1", KEY);
        let hosted = planner(HOSTED, KEY);
        assert_eq!(validate(&reviewed(), &hosted, false), None);
        assert_eq!(validate(&request(), &local, true), None);
        let mut body = reviewed();
        body["rt_private_vision"] = json!(false);
        assert_eq!(validate(&body, &local, true), None);
        let mut body = reviewed();
        body["messages"] = json!([{"role":"user","content":"hello"}]);
        assert_eq!(validate(&body, &local, true), None);
    }

    #[test]
    fn private_vision_requires_exactly_one_reviewed_frame() {
        let local = planner("http://127.0.0.1:8087/v1", KEY);
        assert_eq!(validate(&reviewed(), &local, true), Some(Route::Vision));
        for (key, value) in [
            ("stream", json!(false)),
            ("tools", json!([])),
            ("model", json!("qwen-vision")),
            ("messages", json!([])),
            ("api_key", json!("override")),
        ] {
            let mut body = reviewed();
            body[key] = value;
            assert_eq!(validate(&body, &local, true), None);
        }
        let mut body = reviewed();
        body["messages"][1]["content"][0]["text"] = json!("x".repeat(1025));
        assert_eq!(validate(&body, &local, true), None);
        for offset in [5, 7] {
            let mut bytes = jpeg();
            let sof = bytes.windows(2).position(|p| p == [0xff, 0xc0]).unwrap();
            bytes[sof + offset..sof + offset + 2].copy_from_slice(&1537u16.to_be_bytes());
            assert!(!inline_jpeg(&uri(&bytes)));
        }
    }

    #[tokio::test]
    async fn isolated_image_socket_neither_starves_chat_nor_retries_on_busy() {
        use crate::{dispatch_chat, Capacity};
        use axum::{
            body::to_bytes,
            http::{HeaderMap, StatusCode},
            routing::post,
            Json, Router,
        };
        use std::time::Duration;
        use tokio::{net::TcpListener, sync::mpsc};
        let (tx, mut rx) = mpsc::channel(4);
        let server = Router::new().route(
            "/{role}/chat/completions",
            post(
                move |axum::extract::Path(role): axum::extract::Path<String>,
                      headers: HeaderMap,
                      Json(body): Json<Value>| {
                    let tx = tx.clone();
                    async move {
                        let credential = headers["authorization"].to_str().unwrap().to_owned();
                        tx.send((role, credential, body)).await.unwrap();
                        "ok"
                    }
                },
            ),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(async move { axum::serve(listener, server).await.unwrap() });
        let provider = |role: &str| {
            Provider::new(
                &format!("http://{addr}/{role}"),
                Some(format!("{role}-key")),
                role.into(),
                None,
            )
            .unwrap()
        };
        let chat = provider("chat");
        let worker = provider("worker");
        let visual = provider("qwen-vision");
        let pool = Capacity::new(Duration::from_secs(1));
        let send = |body| dispatch_chat(&chat, Some(&worker), Some(&visual), &pool, body);
        let held = send(reviewed()).await.unwrap();
        let (role, key, body) = rx.recv().await.unwrap();
        assert_eq!(role, "qwen-vision");
        assert_eq!(key, "Bearer qwen-vision-key");
        assert_eq!(body["model"], "qwen-vision");
        assert!(body.get("rt_private_vision").is_none());
        assert_eq!(body["messages"], request()["messages"]);
        assert_eq!(pool.foreground.available_permits(), 4);
        assert_eq!(pool.visual.available_permits(), 0);
        assert_eq!(
            send(reviewed()).await.unwrap_err(),
            StatusCode::TOO_MANY_REQUESTS
        );
        for (stream, role) in [(true, "chat"), (false, "worker")] {
            let mut body = request();
            body["stream"] = json!(stream);
            body["messages"] = json!([{"role":"user","content":"hello"}]);
            let reply = send(body).await.unwrap();
            assert_eq!(to_bytes(reply.into_body(), 10).await.unwrap(), "ok");
            let (actual, key, text) = rx.recv().await.unwrap();
            assert_eq!(actual, role);
            assert_eq!(key, format!("Bearer {role}-key"));
            assert_eq!(text["messages"][0]["content"], "hello");
        }
        drop(held);
        assert_eq!(pool.visual.available_permits(), 1);
        let reply = send(reviewed()).await.unwrap();
        assert_eq!(to_bytes(reply.into_body(), 10).await.unwrap(), "ok");
        assert_eq!(rx.recv().await.unwrap().0, "qwen-vision");
        assert!(rx.try_recv().is_err());
        task.abort();
    }

    #[test]
    fn image_requires_the_keyed_https_foreground_without_tools() {
        let hosted = planner(HOSTED, KEY);
        assert_eq!(validate(&request(), &hosted, false), Some(Route::Chat));
        for provider in [
            planner("http://127.0.0.1:8087/v1", KEY),
            planner(HOSTED, None),
            planner(HOSTED, Some("")),
            planner(HOSTED, Some(" ")),
        ] {
            assert_eq!(validate(&request(), &provider, false), None);
        }
        for (name, bad) in [
            ("stream", json!(false)),
            ("tools", json!([])),
            ("model", json!("worker")),
            ("base_url", json!("https://example.invalid")),
        ] {
            let mut body = request();
            body[name] = bad;
            assert_eq!(validate(&body, &hosted, false), None);
        }
    }

    #[test]
    fn isolated_question_rejects_other_media_roles_and_history() {
        let hosted = planner(HOSTED, KEY);
        let image = &request()["messages"][1]["content"][1];
        let text = json!({"type":"text","text":"Which icon?"});
        for messages in [
            json!([{"role":"user","content":[text,image]}]),
            json!([{"role":"system","content":"s"},{"role":"assistant","content":[text,image]}]),
            json!([{"role":"system","content":"s"},{"role":"user","content":[image,text]}]),
            json!([{"role":"system","content":"s"},{"role":"user","content":[text,image,image]}]),
            json!([{"role":"system","content":"s"},{"role":"user","content":[text,image]},
                   {"role":"user","content":"history"}]),
            json!([{"role":"user","content":"text","image_url":image}]),
            json!([{"role":"assistant","tool_calls":[image]}]),
        ] {
            let mut body = request();
            body["messages"] = messages;
            assert_eq!(validate(&body, &hosted, false), None);
        }
        for extra in [
            "/messages/0",
            "/messages/1",
            "/messages/1/content/0",
            "/messages/1/content/1",
            "/messages/1/content/1/image_url",
        ] {
            let mut body = request();
            body.pointer_mut(extra).unwrap()["extra"] = json!(true);
            assert_eq!(validate(&body, &hosted, false), None);
        }
    }

    #[test]
    fn single_bounded_jpeg_only() {
        for invalid in [
            "file:///tmp/image.jpg",
            "https://example.invalid/image.jpg",
            "data:image/jpeg;base64,not-base64!",
            "data:image/png;base64,YWJj",
            &uri(&[0xff, 0xd8, 0xff, 0xd9]),
            &uri(&[jpeg(), jpeg()].concat()),
        ] {
            assert!(!inline_jpeg(invalid));
        }
        let image = jpeg();
        for end in 0..image.len() {
            assert!(!inline_jpeg(&uri(&image[..end])));
        }
        for size in [MAX_JPEG, MAX_JPEG + 1] {
            // Pad with legal JPEG comment segments before the quantization table.
            let mut bytes = vec![0xff, 0xd8];
            while bytes.len() + image.len() - 2 < size {
                let len = (size - bytes.len() - image.len()).min(u16::MAX as usize);
                bytes.extend([0xff, 0xfe]);
                bytes.extend((len as u16).to_be_bytes());
                bytes.resize(bytes.len() + len - 2, 0);
            }
            bytes.extend(&image[2..]);
            assert_eq!(bytes.len(), size);
            assert_eq!(inline_jpeg(&uri(&bytes)), size == MAX_JPEG);
        }
    }

    #[test]
    fn normal_text_history_tools_and_background_still_work() {
        let local = planner("http://127.0.0.1:8087/v1", None);
        let mut body = request();
        body["messages"] = json!([{"role":"user","content":"See https://example.invalid"}]);
        body["stream"] = json!(false);
        assert_eq!(validate(&body, &local, false), Some(Route::Worker));
        body["stream"] = json!(true);
        body["tools"] = json!([]);
        let messages = body["messages"].as_array_mut().unwrap();
        messages.push(
            json!({"role":"assistant","tool_calls":[{"id":"id","type":"function",
            "function":{"name":"open_app","arguments":"{}"}}]}),
        );
        messages.push(json!({"role":"tool","tool_call_id":"id","content":"done"}));
        assert_eq!(validate(&body, &local, false), Some(Route::Chat));
    }
}
