//! Only an isolated foreground question can carry image data. Never fetch
//! media, infer a destination from a message, or log rejected payloads.
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::Value;

const MAX_JPEG: usize = 360 * 1024;
const DATA: &str = "data:image/jpeg;base64,";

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
            .is_some_and(|s| !s.trim().is_empty())
        && fields_count(user, 2)
        && user["role"] == "user"
        && fields_count(text, 2)
        && text["type"] == "text"
        && text["text"].as_str().is_some_and(|s| !s.trim().is_empty())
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
                || header[1..3] == [0, 0]
                || header[3..5] == [0, 0]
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
    use crate::{validate, Provider};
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
    fn image_requires_the_keyed_https_foreground_without_tools() {
        let hosted = planner(HOSTED, KEY);
        assert_eq!(validate(&request(), &hosted), Some(true));
        for provider in [
            planner("http://127.0.0.1:8087/v1", KEY),
            planner(HOSTED, None),
            planner(HOSTED, Some("")),
            planner(HOSTED, Some(" ")),
        ] {
            assert_eq!(validate(&request(), &provider), None);
        }
        for (name, bad) in [
            ("stream", json!(false)),
            ("tools", json!([])),
            ("model", json!("worker")),
            ("base_url", json!("https://example.invalid")),
        ] {
            let mut body = request();
            body[name] = bad;
            assert_eq!(validate(&body, &hosted), None);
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
            assert_eq!(validate(&body, &hosted), None);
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
            assert_eq!(validate(&body, &hosted), None);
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
        assert_eq!(validate(&body, &local), Some(false));
        body["stream"] = json!(true);
        body["tools"] = json!([]);
        let messages = body["messages"].as_array_mut().unwrap();
        messages.push(
            json!({"role":"assistant","tool_calls":[{"id":"id","type":"function",
            "function":{"name":"open_app","arguments":"{}"}}]}),
        );
        messages.push(json!({"role":"tool","tool_call_id":"id","content":"done"}));
        assert_eq!(validate(&body, &local), Some(true));
    }
}
