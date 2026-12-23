//! Stable browser selection, explicit backend contracts. Only the original
//! adapter and vLLM use a bearer credential. The native v3 API is loopback only.
use super::{ReplyTuning, MODEL};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Qwen {
    Vllm,
    Adapter,
    Native,
}

impl Qwen {
    pub fn configured() -> Result<Self, &'static str> {
        match std::env::var("RT_QWEN_ENGINE").as_deref() {
            Ok("qwen4-h200-v3") => Ok(Self::Native),
            Ok("qwen4-h200") => Ok(Self::Adapter),
            Ok("vllm" | "") | Err(std::env::VarError::NotPresent) => Ok(Self::Vllm),
            _ => Err("Expected RT_QWEN_ENGINE=vllm, qwen4-h200 or qwen4-h200-v3"),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Vllm => "vllm",
            Self::Adapter => "qwen4-h200",
            Self::Native => "qwen4-h200-v3",
        }
    }

    pub(super) fn endpoint(self) -> &'static str {
        match self {
            Self::Native => "http://127.0.0.1:8080/v1/chat/completions",
            _ => "http://127.0.0.1:8001/v1/chat/completions",
        }
    }

    pub(super) fn model(self) -> &'static str {
        match self {
            Self::Native => "Qwen/Qwen4-35B-A3B-FP8",
            _ => MODEL,
        }
    }

    pub fn defaults(self) -> ReplyTuning {
        let mut settings = ReplyTuning {
            qwen_low_reasoning: self == Self::Vllm,
            ..ReplyTuning::default()
        };
        if self == Self::Native {
            settings.temperature = 0.0;
            settings.top_p = 1.0;
            settings.top_k = 0;
        }
        settings
    }

    pub(super) fn options(self, payload: &mut Value, t: &ReplyTuning) {
        payload["model"] = json!(self.model());
        payload["reasoning_effort"] = json!(match (t.qwen_low_reasoning, self) {
            (true, _) => "low",
            (false, Self::Native) => "off",
            _ => "none",
        });
        if self == Self::Adapter {
            payload["temperature"] = json!(0);
        } else {
            payload["temperature"] = json!(t.temperature);
            payload["top_p"] = json!(t.top_p);
            payload["top_k"] = json!(t.top_k);
            payload["repetition_penalty"] = json!(t.repeat_penalty);
        }
    }
}

#[derive(Default)]
pub(super) struct NativeStream {
    usage: Value,
    timings: Value,
    finished: bool,
    reasoning: String,
}

impl NativeStream {
    pub fn chunk(&mut self, event: &Value) -> Result<(), String> {
        if event["model"] != Qwen::Native.model() {
            return Err("Unexpected model served by Qwen4 v3.".into());
        }
        let choices = event["choices"].as_array().ok_or("Missing Qwen4 choices")?;
        if choices.len() != 1 || choices[0]["index"] != 0 || self.finished {
            return Err("Unexpected Qwen4 stream sequence.".into());
        }
        let choice = &choices[0];
        if let Some(part) = choice["delta"]["reasoning_content"].as_str() {
            if self.reasoning.len() + part.len() > 65536 {
                return Err("Qwen4 reasoning exceeded the response limit.".into());
            }
            self.reasoning.push_str(part);
        }
        if !choice["finish_reason"].is_null() {
            self.finished = true;
            self.usage = event["usage"].clone();
            self.timings = event["timings"].clone();
        }
        Ok(())
    }

    pub fn validate(&self, finish: &Value, calls: &[Value], budget: u32) -> Result<(), String> {
        if !self.finished {
            return Err("Qwen4 ended without a completion receipt.".into());
        }
        if calls.is_empty() {
            return match finish.as_str() {
                Some("stop" | "length") => Ok(()),
                _ => Err("Qwen4 returned an incomplete reply.".into()),
            };
        }
        // v3 flushes its open tool buffer at the generation cap, even if the
        // closing delimiter was never generated. Never execute that prefix.
        if finish != "tool_calls"
            || !self.usage["completion_tokens"]
                .as_u64()
                .is_some_and(|n| n > 0 && n < u64::from(budget))
        {
            return Err(
                "Qwen4 tool output was incomplete or reached the token limit. No action was sent."
                    .into(),
            );
        }
        // Validate every argument object before dispatching any member.
        for call in calls {
            let args = call["function"]["arguments"].as_str().unwrap_or("");
            if !matches!(serde_json::from_str::<Value>(args), Ok(Value::Object(_))) {
                return Err("Qwen4 returned invalid tool arguments. No action was sent.".into());
            }
        }
        Ok(())
    }

    pub fn record(
        &self,
        response: &mut Value,
        assistant: &mut Value,
        calls: &mut [Value],
        turn: u64,
        round: usize,
    ) {
        if !self.reasoning.is_empty() {
            // Keep the assistant field separate from spoken text and user input.
            assistant["reasoning_content"] = json!(self.reasoning);
            response["reasoning_content"] = json!(self.reasoning);
        }
        response["usage"] = self.usage.clone();
        response["timings"] = self.timings.clone();
        if !calls.is_empty() {
            // Native IDs restart at call_0 on every completion. Retain the raw
            // response and show the mapping to the history and UI receipts.
            for call in calls.iter_mut() {
                call["id"] = json!(format!("t{turn}_r{round}_{}", call["id"].as_str().unwrap()));
            }
            assistant["tool_calls"] = json!(calls);
            response["client_tool_call_ids"] =
                Value::Array(calls.iter().map(|c| c["id"].clone()).collect());
        }
    }

    pub fn metrics(&self) -> Value {
        let mut metrics = json!({});
        for key in [
            "ttft_ms",
            "decode_ms",
            "decode_tps",
            "e2e_ms",
            "vision_ms",
            "prep_ms",
            "new_images_encoded",
            "avg_accepted_per_step",
        ] {
            if self.timings[key].as_f64().is_some_and(|v| v >= 0.0) {
                metrics[key] = self.timings[key].clone();
            }
        }
        for key in ["prompt_tokens", "completion_tokens"] {
            if let Some(n) = self.usage[key].as_u64() {
                metrics[key] = json!(n);
            }
        }
        if let Some(n) = self.usage["prompt_tokens_details"]["cached_tokens"].as_u64() {
            metrics["cached_tokens"] = json!(n);
        }
        metrics
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn terminal() -> Value {
        json!({"model":Qwen::Native.model(),
            "choices":[{"index":0, "delta":{}, "finish_reason":"tool_calls"}],
            "usage":{"completion_tokens":21, "prompt_tokens":112, "prompt_tokens_details":{"cached_tokens":93}},
            "timings":{"ttft_ms":102, "decode_tps":503.2, "other":"private"}
        })
    }

    #[test]
    fn native_sampling_is_separate_from_the_fixed_adapter() {
        let mut payload = json!({});
        let mut defaults = Qwen::Native.defaults();
        Qwen::Native.options(&mut payload, &defaults);
        assert_eq!(payload["model"], "Qwen/Qwen4-35B-A3B-FP8");
        assert_eq!(payload["reasoning_effort"], "off");
        assert_eq!(payload["temperature"], 0.0);
        assert_eq!(payload["top_k"], 0);
        assert_eq!(payload["top_p"], 1.0);
        assert_eq!(payload["repetition_penalty"], 1.0);
        defaults.temperature = 0.5;
        defaults.qwen_low_reasoning = true;
        Qwen::Native.options(&mut payload, &defaults);
        assert_eq!(payload["temperature"], 0.5);
        assert_eq!(payload["reasoning_effort"], "low");
        let mut old = json!({});
        Qwen::Adapter.options(&mut old, &defaults);
        assert_eq!(old["temperature"], 0);
        assert_eq!(old["model"], MODEL);
        assert!(old.get("top_k").is_none());
    }

    #[test]
    fn native_reused_ids_keep_raw_trace_and_match_history_receipts() {
        let mut stream = NativeStream::default();
        stream
            .chunk(&json!({"model":Qwen::Native.model(), "choices":[{"index":0,
            "delta":{"reasoning_content":"analysis only"}}]}))
            .unwrap();
        stream.chunk(&terminal()).unwrap();
        assert_eq!(
            stream.metrics(),
            json!({"ttft_ms":102,"decode_tps":503.2,
            "completion_tokens":21,"prompt_tokens":112,"cached_tokens":93})
        );
        let raw = json!({"function":{"name":"view_window","arguments":"{}"},"id":"call_0"});
        for (turn, round) in [(1, 1), (1, 2), (2, 1)] {
            let mut calls = vec![raw.clone()];
            let mut response = json!({"tool_calls":calls});
            let mut assistant = json!({"content":null});
            stream.record(&mut response, &mut assistant, &mut calls, turn, round);
            assert!(stream.validate(&json!("tool_calls"), &calls, 64).is_ok());
            assert_eq!(response["tool_calls"][0], raw);
            assert_eq!(assistant["content"], Value::Null);
            assert_eq!(assistant["reasoning_content"], "analysis only");
            assert_eq!(calls[0]["id"], format!("t{turn}_r{round}_call_0"));
            assert_eq!(response["client_tool_call_ids"][0], calls[0]["id"]);
            assert_eq!(assistant["tool_calls"][0], calls[0]);
        }
        assert!(stream.chunk(&terminal()).is_err());
    }

    #[test]
    fn native_missing_receipts_and_partial_batches_are_never_actionable() {
        let mut stream = NativeStream::default();
        let call = json!({"function":{"arguments":"{}"}});
        let calls = std::slice::from_ref(&call);
        let finish = json!("tool_calls");
        assert!(stream.validate(&finish, calls, 64).is_err());
        let mut event = terminal();
        event["usage"] = Value::Null;
        stream.chunk(&event).unwrap();
        assert!(stream.validate(&finish, calls, 64).is_err());
        let mut stream = NativeStream::default();
        event["model"] = json!("wrong-model");
        assert!(stream.chunk(&event).is_err());
        stream.chunk(&terminal()).unwrap();
        assert!(stream.validate(&json!("stop"), calls, 64).is_err());
        assert!(stream.validate(&finish, calls, 21).is_err());
        assert!(stream
            .validate(&finish, &[call, json!({"function":{"arguments":"{"}})], 64)
            .is_err());
    }
}
