//! Display-only model configuration. Never send provider paths, endpoints,
//! headers, model files, raw profile strings, or credentials to the panel.
use crate::{model::PRIVATE_VISION_MODEL, Config};
use serde_json::{json, Value};

pub(super) fn identifier(name: &str) -> &str {
    if (1..=128).contains(&name.len())
        && name.as_bytes()[0].is_ascii_alphanumeric()
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"._/:-".contains(&b))
        && !name.contains("://")
        && !name.starts_with("sk-")
    {
        name
    } else {
        "Custom model"
    }
}

fn gateway(alias: &str, profile: Option<&str>) -> Value {
    // An arbitrary gateway can call any model "qwen". Never infer its
    // transcription, synthesis or worker models from that name alone.
    let vision = crate::model::private_vision_asr(profile);
    let (speech, hosted) = match (profile, vision) {
        (_, Some(speech)) if alias == "qwen" => (speech, false),
        (Some("prime-small-en-v1"), _) if alias == "qwen" => ("small.en", false),
        (Some("prime-base-en-v1"), _) if alias == "qwen" => ("base.en", false),
        (Some("prime-hosted-small-en-v1"), _) => ("small.en", true),
        (Some("prime-hosted-base-en-v1"), _) => ("base.en", true),
        _ => {
            return json!({
                "transcription": "Gateway · model unknown",
                "planner": format!("Gateway alias · {}", identifier(alias)),
                "voice": "Gateway · model unknown",
                "background": "Gateway · model unknown",
            })
        }
    };
    let worker = "Prime GPU · Qwen3-1.7B Q8_0";
    let planner = if hosted {
        format!("Prime Inference · {}", identifier(alias))
    } else {
        worker.to_owned()
    };
    let mut stages = json!({
        "transcription": format!("Prime GPU · Whisper {speech}"),
        "planner": planner,
        "voice": "Prime GPU · Piper LJSpeech medium",
        "background": worker,
    });
    if vision.is_some() {
        stages["vision"] = json!(format!("Private Prime GPU · {PRIVATE_VISION_MODEL}"));
    }
    stages
}

impl Config {
    pub(super) fn pipeline(&self) -> Value {
        if self.remote {
            if let Some(chat) = &self.chat {
                return gateway(
                    &chat.model,
                    std::env::var("RT_REMOTE_PROFILE").ok().as_deref(),
                );
            }
        }
        let api = |model: &str| {
            self.key
                .as_ref()
                .map(|_| format!("OpenAI · {}", identifier(model)))
        };
        let transcription = if self.local_asr() {
            Some("Local Whisper".to_owned())
        } else {
            api(&self.asr_model)
        };
        let voice = if self.piper.is_some() {
            Some("Local Piper".to_owned())
        } else {
            api(&self.voice_model)
        };
        json!({
            "transcription": transcription,
            "planner": self.chat.as_ref().map(crate::model::Planner::display_label),
            "voice": voice,
            "background": self.worker_label,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_alias_cannot_identify_a_model_stack() {
        let unknown = gateway("qwen", None);
        assert_eq!(unknown["transcription"], "Gateway · model unknown");
        assert_eq!(gateway("qwen", Some("unknown-token")), unknown);
        assert_eq!(
            gateway("other", Some("prime-small-en-v1")),
            gateway("other", None)
        );
        for size in ["small", "base"] {
            let stock = gateway("qwen", Some(&format!("prime-{size}-en-v1")));
            assert!(stock["planner"].as_str().unwrap().contains("Qwen3-1.7B"));
            assert_eq!(stock["background"], stock["planner"]);
            assert!(stock.get("vision").is_none());
            let profile = format!("prime-vision-{size}-en-v1");
            let mut vision = gateway("qwen", Some(&profile));
            assert_eq!(
                vision["vision"],
                "Private Prime GPU · Qwen3-VL-4B-Instruct Q4_K_M"
            );
            vision.as_object_mut().unwrap().remove("vision");
            assert_eq!(vision, stock);
            assert_eq!(gateway("other", Some(&profile)), gateway("other", None));
            let hosted = gateway("org/chat", Some(&format!("prime-hosted-{size}-en-v1")));
            assert!(hosted.get("vision").is_none());
            assert_eq!(hosted["background"], stock["background"]);
            assert_eq!(hosted["planner"], "Prime Inference · org/chat");
            assert_eq!(
                hosted["transcription"],
                format!("Prime GPU · Whisper {size}.en")
            );
            assert_eq!(hosted["voice"], stock["voice"]);
        }
    }

    #[test]
    fn display_identifiers_never_include_urls_paths_or_query_parameters() {
        for value in [
            "",
            "https://example.com",
            "/private/path",
            "sk-key",
            "id?token",
            "<script>",
            "a\nb",
        ] {
            assert_eq!(identifier(value), "Custom model");
        }
        assert_eq!(identifier("org/test_1:v2.1"), "org/test_1:v2.1");
    }
}
