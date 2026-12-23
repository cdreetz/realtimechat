// Voice Lab's streaming Chat Completions handler for the image's Rust engine.
// Only the model's native control tokens can switch from text into a tool call.
use super::*;
use anyhow::{bail, ensure, Context};
use std::sync::atomic::{AtomicU64, Ordering};

#[path = "prompt.rs"]
mod prompt;
#[path = "tools.rs"]
mod tools;

static NEXT: AtomicU64 = AtomicU64::new(1);

struct Output<'a> {
    tx: &'a mpsc::UnboundedSender<String>,
    model: &'a str,
    id: String,
}

impl Output<'_> {
    fn send(
        &self,
        delta: Value,
        finish: Option<&str>,
        stats: Option<&crate::model::GenerateStats>,
    ) {
        let mut event = json!({"id":self.id,"model":self.model,"object":"chat.completion.chunk",
            "choices":[{"index":0,"delta":delta,"finish_reason":finish}]});
        if let Some(s) = stats {
            event["usage"] = json!({"prompt_tokens":s.prompt_tokens,"completion_tokens":s.generated_tokens,
                "total_tokens":s.prompt_tokens+s.generated_tokens});
            event["timings"] =
                json!({"ttft_ms":s.ttft_ms,"decode_tps":s.decode_tps,"e2e_ms":s.e2e_ms});
        }
        let _ = self.tx.send(event.to_string());
    }
}

fn run(st: Arc<AppState>, req: Value, tx: &mpsc::UnboundedSender<String>) -> Result<()> {
    let limit = req["max_completion_tokens"]
        .as_u64()
        .or_else(|| req["max_tokens"].as_u64())
        .unwrap_or(512);
    ensure!((1..=1024).contains(&limit), "token_limit");
    let low = match req["reasoning_effort"].as_str().unwrap_or("none") {
        "low" => true,
        "none" | "off" => false,
        _ => bail!("reasoning_effort"),
    };
    let allowed = match req["tool_choice"].as_str().unwrap_or("auto") {
        "auto" => true,
        "none" => false,
        _ => bail!("tool_choice"),
    };
    let tok = &st.tokenizer;
    let open = tok.special_id("<tool_call>").context("tool_token")?;
    let close = tok.special_id("</tool_call>").context("tool_token")?;
    let thought_end = tok.special_id("</think>").context("think_token")?;
    let end = tok.special_id("<|im_end|>").context("eos_token")?;
    let prompt = prompt::build(tok, &req, low, allowed).context("prompt")?;
    let out = Output {
        tx,
        model: req["model"].as_str().context("model")?,
        id: format!("q4-{}", NEXT.fetch_add(1, Ordering::Relaxed)),
    };
    let mut engine = st
        .engine
        .lock()
        .map_err(|_| anyhow::anyhow!("unavailable"))?;
    ensure!(
        prompt.tokens.len() <= engine.prefill_limit(),
        "context_limit"
    );
    if tx.is_closed() {
        return Ok(());
    }
    let prefix = &prompt.tokens[..prompt.prefix];
    if engine
        .prefix_cache
        .as_ref()
        .is_none_or(|p| p.token_ids != prefix)
    {
        engine.cache_prefix(prefix).context("prefix")?;
    }
    let mut thinking = low;
    let mut pending = Vec::new();
    let mut calls = Vec::new();
    let mut invalid = false;
    let eos = engine.cfg.text_config.eos_token_id;
    let stats = engine
        .generate_streaming(
            &prompt.tokens,
            prompt.vision.as_ref(),
            limit as usize,
            st.spec_k,
            true,
            true,
            |ids| {
                if tx.is_closed() {
                    return;
                }
                for &id in ids {
                    if id == eos || id == end {
                        break;
                    }
                    if thinking {
                        if id == thought_end {
                            thinking = false;
                        } else {
                            out.send(json!({"reasoning_tokens":1}), None, None);
                        }
                    } else if !calls.is_empty() || id == open {
                        if calls.is_empty() {
                            out.send(json!({"tool_start":true}), None, None);
                        }
                        calls.push(id);
                    } else if id == close || id == thought_end {
                        invalid = true;
                    } else {
                        pending.push(id);
                        let decoded = tok.decode(&pending);
                        // The BPE can split a UTF-8 code point between two callbacks.
                        if !decoded.ends_with('\u{fffd}') {
                            out.send(json!({"content":decoded}), None, None);
                            pending.clear();
                        }
                    }
                }
            },
        )
        .context("inference")?;
    ensure!(!invalid, "bad_control");
    if !pending.is_empty() {
        out.send(json!({"content":tok.decode(&pending)}), None, None);
    }
    let stopped = stats
        .output_tokens
        .last()
        .is_some_and(|&i| i == eos || i == end);
    let finish = if !stopped {
        "length"
    } else if calls.is_empty() {
        "stop"
    } else {
        ensure!(allowed, "tools_disabled");
        let parsed = tools::parse_calls(&tok.decode(&calls), &req["tools"], &out.id)
            .context("tool_format")?;
        // Special IDs, not text that looks like a delimiter, must bound every call.
        ensure!(
            calls.iter().filter(|&&i| i == open).count() == parsed.len()
                && calls.iter().filter(|&&i| i == close).count() == parsed.len(),
            "tool_boundary"
        );
        out.send(json!({"tool_calls":parsed}), None, None);
        "tool_calls"
    };
    out.send(json!({}), Some(finish), Some(&stats));
    Ok(())
}

pub(super) async fn chat(
    State(st): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(req): Json<Value>,
) -> Response {
    let Ok(key) = std::env::var("RT_QWEN_KEY") else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    if key.is_empty()
        || headers
            .get("authorization")
            .and_then(|h| h.to_str().ok())
            .and_then(|s| s.strip_prefix("Bearer "))
            != Some(key.as_str())
    {
        return StatusCode::UNAUTHORIZED.into_response();
    }
    if req["stream"] != true {
        return (StatusCode::BAD_REQUEST, "Voice Lab requires streaming").into_response();
    }
    let (tx, rx) = mpsc::unbounded_channel::<String>();
    tokio::task::spawn_blocking(move || {
        if let Err(err) = run(st, req, &tx) {
            // Never echo a prompt, image or generated tool arguments in diagnostics.
            let code = err.to_string();
            eprintln!("Voice request failed: {code}");
            let _ = tx.send(json!({"error":{"code":code}}).to_string());
        }
        let _ = tx.send("[DONE]".into());
    });
    let stream = futures_util::stream::unfold(rx, |mut r| async move {
        r.recv()
            .await
            .map(|s| (Ok::<Event, Infallible>(Event::default().data(s)), r))
    });
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}
