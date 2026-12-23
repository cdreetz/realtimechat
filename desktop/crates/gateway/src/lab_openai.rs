//! Stateless OpenAI Responses API adapter. No browser-supplied URLs or keys.
use super::{lab_tools, system_prompt, Request, Turn};
use serde_json::{json, Value};

pub const ENDPOINT: &str = "https://api.openai.com/v1/responses";
pub const MODELS: [&str; 5] = [
    "gpt-6.2-sol",
    "gpt-6.3-astra",
    "gpt-5.4-nano",
    "gpt-6-luna",
    "gpt-6.1-terra",
];

pub fn matches_model(requested: &str, returned: &Value) -> bool {
    returned == requested || (requested == "gpt-5.4-nano" && returned == "gpt-5.4-nano-2026-03-17")
}

#[cfg(test)]
#[test]
fn accept_only_the_requested_model_or_its_known_snapshot() {
    for model in MODELS {
        assert!(matches_model(model, &json!(model)));
        assert!(!matches_model(model, &Value::Null));
    }
    let snapshot = json!("gpt-5.4-nano-2026-03-17");
    assert!(matches_model("gpt-5.4-nano", &snapshot));
    assert!(!matches_model("gpt-6-luna", &snapshot));
    assert!(!matches_model("gpt-6-luna", &json!("gpt-6.1-terra")));
    assert!(!matches_model("gpt-5.4-nano", &json!("gpt-5.4-nano-other")));
}

#[derive(Default)]
pub struct Rejection {
    pub code: Option<String>,
    pub param: Option<String>,
    pub request_id: Option<String>,
}

impl Rejection {
    fn parse(&mut self, raw: &[u8]) {
        // Error messages can quote rejected content, including images or keys.
        // Only expose bounded machine-readable fields, never the response body.
        let Ok(body) = serde_json::from_slice::<Value>(raw) else {
            return;
        };
        let error = &body["error"];
        self.code = error["code"]
            .as_str()
            .or_else(|| error["type"].as_str())
            .filter(|s| {
                !s.is_empty()
                    && s.len() <= 64
                    && s.bytes()
                        .all(|b| b.is_ascii_lowercase() || b == b'_' || b.is_ascii_digit())
            })
            .map(str::to_owned);
        self.param = error["param"]
            .as_str()
            .filter(|s| {
                !s.is_empty()
                    && s.len() <= 128
                    && s.bytes()
                        .all(|b| b.is_ascii_alphanumeric() || b"._[]".contains(&b))
            })
            .map(str::to_owned);
    }

    pub fn display(&self, status: reqwest::StatusCode) -> String {
        let mut reason = format!("OpenAI rejected the chat request ({status})");
        if let Some(code) = &self.code {
            reason.push_str(&format!(" · {code}"));
        }
        if let Some(param) = &self.param {
            reason.push_str(&format!(" · {param}"));
        }
        reason
    }
}

pub async fn rejection(res: &mut reqwest::Response) -> Rejection {
    let mut detail = Rejection {
        request_id: res
            .headers()
            .get("x-request-id")
            .and_then(|v| v.to_str().ok())
            .filter(|s| {
                s.starts_with("req_")
                    && s.len() <= 96
                    && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            })
            .map(str::to_owned),
        ..Default::default()
    };
    let _ = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        let mut raw = Vec::new();
        while let Ok(Some(chunk)) = res.chunk().await {
            if raw.len() + chunk.len() > 16_384 {
                return;
            }
            raw.extend_from_slice(&chunk);
        }
        detail.parse(&raw);
    })
    .await;
    detail
}

#[cfg(test)]
#[test]
fn rejection_preserves_field_path_but_never_the_rejected_content() {
    let mut detail = Rejection::default();
    detail.parse(br#"{"error":{"message":"private transcript","code":"unknown_parameter","param":"input[2].content"}}"#);
    let reason = detail.display(reqwest::StatusCode::BAD_REQUEST);
    assert!(reason.contains("unknown_parameter") && reason.contains("input[2].content"));
    assert!(!reason.contains("private"));
    detail.parse(br#"{"error":{"message":"private","code":"sk-secret","param":"data:image/jpeg;base64,private"}}"#);
    assert!(detail.code.is_none() && detail.param.is_none());
}

fn content(value: &Value) -> Value {
    let Some(parts) = value.as_array() else {
        return value.clone();
    };
    Value::Array(
        parts
            .iter()
            .map(|part| {
                if part["type"] == "image_url" {
                    json!({"type":"input_image","image_url":part["image_url"]["url"]})
                } else {
                    json!({"type":"input_text","text":part["text"]})
                }
            })
            .collect(),
    )
}

pub fn body(req: &Request, turn: &Turn) -> Value {
    let mut input = vec![json!({"role":"system","content":system_prompt(turn)})];
    for msg in req.history.iter().chain([turn]).flat_map(|t| &t.messages) {
        let item = match msg["role"].as_str() {
            Some("user") => json!({"role":"user","content":content(&msg["content"])}),
            Some("tool") => {
                json!({"type":"function_call_output","call_id":msg["tool_call_id"],"output":content(&msg["content"])})
            }
            _ => msg.clone(),
        };
        input.push(item);
    }
    let mut tools = lab_tools::definitions();
    for tool in tools.as_array_mut().unwrap() {
        *tool = tool["function"].take();
        tool["type"] = json!("function");
        tool["strict"] = json!(false);
    }
    json!({"model":req.model,"input":input,"tools":tools,"tool_choice":"auto",
        "stream":true,"store":false,"reasoning":{"effort":"low"},
        "max_output_tokens":req.tuning.max_completion_tokens})
}

// Responses streams text incrementally, then returns the original output array.
// Replay only public assistant messages and function calls in their original order.
// Reasoning is not requested or persisted. No synthetic user messages are added.
pub fn append(response: &Value, turn: &mut Turn) -> Result<Vec<Value>, String> {
    let mut calls = vec![];
    for item in response["output"]
        .as_array()
        .ok_or("Missing OpenAI output")?
    {
        match item["type"].as_str() {
            Some("message") if item["role"] == "assistant" => {
                let mut message = item.clone();
                message.as_object_mut().unwrap().remove("id");
                turn.messages.push(message);
            }
            Some("function_call") => {
                let id = item["call_id"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .ok_or("Missing OpenAI call ID")?;
                let name = item["name"]
                    .as_str()
                    .ok_or("Missing OpenAI function name")?;
                let args = item["arguments"]
                    .as_str()
                    .ok_or("Missing OpenAI function arguments")?;
                if args.len() > 8192 || calls.iter().any(|c: &Value| c["id"] == id) {
                    return Err("Invalid OpenAI function call".into());
                }
                calls.push(
                    json!({"id":id,"type":"function","function":{"name":name,"arguments":args}}),
                );
                turn.messages.push(
                    json!({"type":"function_call","call_id":id,"name":name,"arguments":args}),
                );
            }
            Some("reasoning") => {}
            _ => return Err("Unexpected OpenAI output type".into()),
        }
    }
    Ok(calls)
}
