//! Stateless OpenAI Responses API adapter. No browser-supplied URLs or keys.
use super::{lab_tools, Request, Turn, SYSTEM};
use serde_json::{json, Value};

pub const ENDPOINT: &str = "https://api.openai.com/v1/responses";
pub const MODELS: [&str; 2] = ["gpt-6.2-sol", "gpt-6.3-astra"];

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
    let mut input = vec![json!({"role":"system","content":SYSTEM})];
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
