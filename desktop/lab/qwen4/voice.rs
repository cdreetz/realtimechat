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

#[derive(Debug, PartialEq, Eq)]
enum Piece {
    Reasoning,
    Content,
    ToolStart,
    ToolBody,
    Boundary,
    Invalid,
}

// Match the Qwen4 reasoning transitions in vLLM's qwen4_config. The
// tokenizer's control IDs alone can change channels, never decoded prose.
struct Channels {
    thinking: bool,
    open: i32,
    close: i32,
    thought_end: i32,
    calls: Vec<i32>,
}

impl Channels {
    fn push(&mut self, id: i32) -> Piece {
        if !self.calls.is_empty() {
            // Keep the full batch for strict validation before any dispatch.
            self.calls.push(id);
            Piece::ToolBody
        } else if id == self.open {
            // A tool call can end reasoning without a separate </think>.
            self.thinking = false;
            self.calls.push(id);
            Piece::ToolStart
        } else if id == self.thought_end {
            // Thinking may already have been closed by the generation prompt.
            self.thinking = false;
            Piece::Boundary
        } else if id == self.close {
            Piece::Invalid
        } else if self.thinking {
            Piece::Reasoning
        } else {
            Piece::Content
        }
    }
}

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
    let mut channels = Channels {
        thinking: low,
        open,
        close,
        thought_end,
        calls: Vec::new(),
    };
    let mut pending = Vec::new();
    let mut invalid = false;
    let eos = engine.cfg.text_config.eos_token_id;
    let on_tokens = |ids: &[i32]| {
        if tx.is_closed() {
            return;
        }
        for &id in ids {
            if id == eos || id == end {
                break;
            }
            match channels.push(id) {
                Piece::Reasoning => {
                    out.send(json!({"reasoning_tokens":1}), None, None);
                }
                Piece::ToolStart => {
                    out.send(json!({"tool_start":true}), None, None);
                }
                Piece::Boundary | Piece::ToolBody => (),
                Piece::Invalid => invalid = true,
                Piece::Content => {
                    pending.push(id);
                    let decoded = tok.decode(&pending);
                    // The BPE can split a UTF-8 code point between two callbacks.
                    if !decoded.ends_with('\u{fffd}') {
                        out.send(json!({"content":decoded}), None, None);
                        pending.clear();
                    }
                }
            }
        }
    };
    #[cfg(not(feature = "lab_v2"))]
    let stats = engine
        .generate_streaming(
            &prompt.tokens,
            prompt.vision.as_ref(),
            limit as usize,
            st.spec_k,
            true,
            true,
            on_tokens,
        )
        .context("inference")?;
    #[cfg(feature = "lab_v2")]
    let (stats, ..) = engine
        .generate_multiturn_streaming(
            &prompt.tokens,
            prompt.vision.as_ref(),
            limit as usize,
            st.default_spec_k,
            true,
            true,
            on_tokens,
        )
        .context("inference")?;
    ensure!(!invalid, "bad_control");
    let calls = channels.calls;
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

#[cfg(test)]
mod channel_tests {
    use super::{Channels, Piece};

    fn stream(thinking: bool) -> Channels {
        Channels {
            thinking,
            open: 248058,
            close: 248059,
            thought_end: 248069,
            calls: vec![],
        }
    }

    #[test]
    fn native_tool_start_also_ends_reasoning() {
        let mut s = stream(true);
        assert_eq!(s.push(12), Piece::Reasoning);
        assert_eq!(s.push(s.open), Piece::ToolStart);
        assert_eq!(s.push(13), Piece::ToolBody);
        assert_eq!(s.push(s.close), Piece::ToolBody);
        assert_eq!(s.calls, [s.open, 13, s.close]);
    }

    #[test]
    fn extra_thought_end_does_not_invalidate_the_call_or_leak_into_speech() {
        for thinking in [false, true] {
            let mut s = stream(thinking);
            assert_eq!(s.push(s.thought_end), Piece::Boundary);
            assert_eq!(s.push(42), Piece::Content);
            assert_eq!(s.push(s.thought_end), Piece::Boundary);
            assert_eq!(s.push(s.open), Piece::ToolStart);
            assert_eq!(s.push(s.close), Piece::ToolBody);
            assert_eq!(s.calls, [s.open, s.close]);
        }
    }

    #[test]
    fn ordinary_text_cannot_start_a_call_and_an_unmatched_close_is_invalid() {
        let mut s = stream(false);
        for byte in b"<tool_call>" {
            assert_eq!(s.push(i32::from(*byte)), Piece::Content);
        }
        assert!(s.calls.is_empty());
        assert_eq!(s.push(s.close), Piece::Invalid);
    }
}
