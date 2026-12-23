// Subset of the checkpoint's encoding_qwen4.py used by the lab. Encode
// separators and data independently. No role flattening or guessed targets.
use super::*;
#[cfg(feature = "lab_v2")]
use crate::vision_preproc::{
    build_multi_vision_pos_3d, hash_image_bytes, probe_image_grid,
    MultiImageEntry as PreprocessedImage, MultiVisionInput as VisionInput,
};
#[cfg(not(feature = "lab_v2"))]
use crate::{
    model::VisionInput,
    vision_preproc::{build_multi_vision_input, PreprocessedImage},
};

pub struct Prompt {
    pub tokens: Vec<i32>,
    pub prefix: usize,
    pub vision: Option<VisionInput>,
}

struct Writer<'a> {
    tok: &'a Qwen4Tokenizer,
    ids: Vec<i32>,
    images: Vec<PreprocessedImage>,
    image_id: i32,
}
impl Writer<'_> {
    fn special(&mut self, s: &str) {
        self.ids.extend(self.tok.encode(s));
    }
    fn data(&mut self, s: &str) -> Result<()> {
        self.tok.encode_data(s, &mut self.ids)
    }
    fn content(&mut self, value: &Value) -> Result<()> {
        match value {
            Value::String(s) => self.data(s)?,
            Value::Null => (),
            Value::Array(parts) => {
                for item in parts {
                    match item["type"].as_str() {
                        Some("text") => self.data(item["text"].as_str().context("text")?)?,
                        Some("image_url") => {
                            ensure!(self.images.len() < 12, "image limit");
                            let url = item["image_url"]["url"].as_str().context("image")?;
                            ensure!(
                                url.starts_with("data:image/jpeg;base64,")
                                    || url.starts_with("data:image/png;base64,"),
                                "inline image required"
                            );
                            self.special("<|vision_start|>");
                            #[cfg(not(feature = "lab_v2"))]
                            let (img, count) = {
                                let img = preprocess_image_bytes(&decode_image_b64(url)?)?;
                                let count = img.num_vision_tokens;
                                (img, count)
                            };
                            #[cfg(feature = "lab_v2")]
                            let (img, count) = {
                                use base64::Engine as _;
                                let raw_bytes = base64::engine::general_purpose::STANDARD
                                    .decode(url.split_once(',').context("image")?.1)?;
                                let (merged_h, merged_w, num_toks) =
                                    probe_image_grid(&raw_bytes, None)?;
                                (
                                    PreprocessedImage {
                                        start_tok: self.ids.len(),
                                        num_toks,
                                        merged_h,
                                        merged_w,
                                        content_hash: hash_image_bytes(&raw_bytes),
                                        raw_bytes,
                                        max_pixels: None,
                                    },
                                    num_toks,
                                )
                            };
                            self.ids.resize(self.ids.len() + count, self.image_id);
                            self.special("<|vision_end|>");
                            self.images.push(img);
                        }
                        _ => bail!("unsupported part"),
                    }
                }
            }
            _ => bail!("unsupported content"),
        }
        Ok(())
    }
    fn tools(&mut self, tools: &[Value]) -> Result<()> {
        self.special("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for tool in tools {
            self.data(&tool.to_string())?;
            self.special("\n");
        }
        self.special(
            "</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n",
        );
        self.data("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n")?;
        self.special("</tool_call>");
        Ok(())
    }
    fn call(&mut self, f: &Value) -> Result<()> {
        let name = f["name"].as_str().context("tool name")?;
        let args: Value = serde_json::from_str(f["arguments"].as_str().context("arguments")?)?;
        let mut body = format!("<function={name}>\n");
        for (k, v) in args.as_object().context("arguments object")? {
            let value = v
                .as_str()
                .map(str::to_owned)
                .unwrap_or_else(|| v.to_string());
            body.push_str(&format!("<parameter={k}>\n{value}\n</parameter>\n"));
        }
        body.push_str("</function>\n");
        self.special("<tool_call>\n");
        self.data(&body)?;
        self.special("</tool_call>");
        Ok(())
    }
}

pub fn build(tok: &Qwen4Tokenizer, req: &Value, low: bool, allowed: bool) -> Result<Prompt> {
    let image_id = tok.special_id("<|image_pad|>").context("image token")?;
    let mut w = Writer {
        tok,
        ids: vec![],
        images: vec![],
        image_id,
    };
    let effort = if low { "low" } else { "off" };
    w.special("<|im_start|>system\n");
    w.data(&format!("Reasoning effort is set to {effort}."))?;
    if let Some(tools) = req["tools"].as_array().filter(|t| allowed && !t.is_empty()) {
        w.tools(tools)?;
    }
    w.special("<|im_end|>\n");
    let mut prefix = w.ids.len();
    let mut history = false;
    for message in req["messages"].as_array().context("messages")? {
        let role = message["role"].as_str().context("role")?;
        ensure!(
            matches!(role, "system" | "user" | "assistant" | "tool"),
            "unsupported role"
        );
        history |= role != "system";
        w.special(&format!("<|im_start|>{role}\n"));
        if role == "assistant" {
            w.special("<think></think>");
        }
        w.content(&message["content"])?;
        if role == "assistant" {
            if let Some(calls) = message["tool_calls"].as_array() {
                for call in calls {
                    w.call(&call["function"])?;
                }
            }
        }
        if role == "tool" {
            w.special("\n");
        }
        w.special("<|im_end|>\n");
        if !history && w.images.is_empty() {
            prefix = w.ids.len();
        }
    }
    ensure!(history, "no chat input");
    w.special("<|im_start|>assistant\n<think>");
    if !low {
        w.special("</think>");
    }
    let vision = if w.images.is_empty() {
        None
    } else {
        #[cfg(not(feature = "lab_v2"))]
        let input = build_multi_vision_input(&w.ids, image_id, w.images)?;
        #[cfg(feature = "lab_v2")]
        let input = {
            let (pos_3d, next_text_pos) = build_multi_vision_pos_3d(w.ids.len(), &w.images);
            VisionInput {
                images: w.images,
                pos_3d,
                next_text_pos,
            }
        };
        Some(input)
    };
    Ok(Prompt {
        tokens: w.ids,
        prefix,
        vision,
    })
}
