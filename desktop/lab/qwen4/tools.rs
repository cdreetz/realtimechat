//! Decode only complete Qwen4 tool blocks delimited by the model's control
//! tokens. The lab remains responsible for permissions and action validation.
use anyhow::{ensure, Context, Result};
use serde::de::{Deserialize, Deserializer, Error, MapAccess, Visitor};
use serde_json::{json, Map, Value};

// Lab commands are flat JSON objects. A duplicate "op" or coordinate must
// never silently replace an earlier value during conversion to serde_json.
struct Command(Value);

impl<'de> Deserialize<'de> for Command {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Fields;
        impl<'de> Visitor<'de> for Fields {
            type Value = Command;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("an action command object")
            }

            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Command, M::Error> {
                let mut fields = Map::new();
                while let Some((key, value)) = map.next_entry::<String, Value>()? {
                    if value.is_array() || value.is_object() || fields.insert(key, value).is_some()
                    {
                        return Err(M::Error::custom("nested or duplicate command field"));
                    }
                }
                Ok(Command(Value::Object(fields)))
            }
        }
        de.deserialize_map(Fields)
    }
}

fn parameter(raw: &str, schema: &Value) -> Result<Value> {
    // Qwen renders strings verbatim. Never turn a keystroke like "1" into
    // an integer or a typed "null" into an absent argument.
    Ok(match schema["type"].as_str() {
        Some("string") => Value::String(raw.to_owned()),
        Some("integer") => json!(serde_json::from_str::<i64>(raw)?),
        Some("boolean") => json!(serde_json::from_str::<bool>(raw)?),
        Some("number") => json!(serde_json::from_str::<serde_json::Number>(raw)?),
        Some("array") => {
            let commands: Vec<Command> = serde_json::from_str(raw)?;
            ensure!((1..=16).contains(&commands.len()), "invalid command count");
            Value::Array(commands.into_iter().map(|c| c.0).collect())
        }
        _ => anyhow::bail!("unknown tool parameter type"),
    })
}

fn tag(rest: &mut &str, expected: &str) -> Result<()> {
    *rest = rest
        .trim_start()
        .strip_prefix(expected)
        .context("invalid tool markup")?;
    Ok(())
}

fn name<'a>(rest: &mut &'a str, prefix: &str) -> Result<&'a str> {
    tag(rest, prefix)?;
    let (key, tail) = rest.split_once('>').context("incomplete tool tag")?;
    ensure!(
        !key.is_empty()
            && key
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-'),
        "invalid tool identifier"
    );
    *rest = tail;
    Ok(key)
}

pub fn parse_calls(raw: &str, tools: &Value, id: &str) -> Result<Vec<Value>> {
    let offered = tools.as_array().context("missing tools")?;
    let mut rest = raw;
    let mut calls: Vec<Value> = Vec::new();
    while !rest.trim_start().is_empty() {
        tag(&mut rest, "<tool_call>")?;
        let function = name(&mut rest, "<function=")?;
        let mut matches = offered
            .iter()
            .filter(|t| t["type"] == "function" && t["function"]["name"] == function);
        let schema = &matches.next().context("tool was not offered")?["function"]["parameters"];
        ensure!(matches.next().is_none(), "ambiguous tool definition");
        let mut args = Map::new();
        while rest.trim_start().starts_with("<parameter=") {
            let key = name(&mut rest, "<parameter=")?;
            ensure!(!args.contains_key(key), "duplicate tool parameter");
            let field = schema["properties"]
                .get(key)
                .context("unknown tool parameter")?;
            let (body, tail) = rest
                .split_once("</parameter>")
                .context("incomplete tool parameter")?;
            ensure!(
                ![
                    "<parameter=",
                    "<function=",
                    "</function>",
                    "<tool_call>",
                    "</tool_call>"
                ]
                .iter()
                .any(|tag| body.contains(tag)),
                "nested tool markup"
            );
            // Remove precisely the framing newline on either side. Leading
            // spaces, line breaks and trailing whitespace in typed text matter.
            let body = body
                .strip_prefix("\r\n")
                .or_else(|| body.strip_prefix('\n'))
                .unwrap_or(body);
            let body = body
                .strip_suffix("\r\n")
                .or_else(|| body.strip_suffix('\n'))
                .unwrap_or(body);
            args.insert(key.to_owned(), parameter(body, field)?);
            rest = tail;
        }
        tag(&mut rest, "</function>")?;
        tag(&mut rest, "</tool_call>")?;
        if let Some(required) = schema["required"].as_array() {
            for key in required {
                ensure!(
                    args.contains_key(key.as_str().context("invalid tool schema")?),
                    "missing tool parameter"
                );
            }
        }
        let arguments = serde_json::to_string(&args)?;
        let index = calls.len();
        ensure!(
            index < 16 && arguments.len() <= 8192,
            "tool call limit exceeded"
        );
        let payload = json!({"name":function,"arguments":arguments});
        ensure!(
            !calls.iter().any(|c| c["function"] == payload),
            "duplicate tool call"
        );
        calls.push(json!({"index":index,"id":format!("call_{id}_{index}"),"type":"function","function":payload}));
    }
    ensure!(!calls.is_empty(), "empty tool response");
    Ok(calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tools() -> Value {
        json!([
            {"type":"function","function":{"name":"view_window","parameters":{"properties":{}}}},
            {"type":"function","function":{"name":"click","parameters":{"properties":{"x":{"type":"integer"},"y":{"type":"integer"}}}}},
            {"type":"function","function":{"name":"action","parameters":{"properties":{"commands":{"type":"array"}},"required":["commands"]}}},
            {"type":"function","function":{"name":"text","parameters":{"properties":{"text":{"type":"string"}},"required":["text"]}}}
        ])
    }

    fn call(name: &str, body: &str) -> String {
        format!("<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>")
    }

    fn param(key: &str, value: &str) -> String {
        format!("<parameter={key}>\n{value}\n</parameter>\n")
    }

    #[test]
    fn function_name_wins_over_a_verb_in_the_argument() {
        // Replayed model output. A malformed annotation must never turn
        // into real mouse input just because its argument starts with "drag".
        let schema = json!([
            {"type":"function","function":{"name":"draw","parameters":{"properties":{"commands":{"type":"string"}}}}},
            {"type":"function","function":{"name":"drag","parameters":{"properties":{"x":{"type":"integer"}}}}}
        ]);
        let raw = call("draw", &param("commands", "drag 274,362 274,312"));
        let result = parse_calls(&raw, &schema, "replay").unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0]["function"]["name"], "draw");
        assert_eq!(
            result[0]["function"]["arguments"],
            r#"{"commands":"drag 274,362 274,312"}"#
        );
    }

    #[test]
    fn deltas_preserve_order_types_and_text() {
        let input = [
            call("view_window", ""),
            call("click", &(param("x", "273") + &param("y", "690"))),
            call("text", &param("text", "123")),
            call("text", &param("text", "  東京\n\n")),
            call(
                "action",
                &param("commands", r#"[{"op":"press","key":"1"}]"#),
            ),
        ]
        .join("\n ");
        let result = parse_calls(&input, &tools(), "test").unwrap();
        assert_eq!(result.len(), 5);
        for (index, call) in result.iter().enumerate() {
            assert_eq!(call["index"], index);
            assert_eq!(call["id"], format!("call_test_{index}"));
            assert_eq!(call["type"], "function");
        }
        let args = |n: usize| {
            serde_json::from_str::<Value>(result[n]["function"]["arguments"].as_str().unwrap())
                .unwrap()
        };
        assert_eq!(args(0), json!({}));
        assert_eq!(args(1), json!({"x":273,"y":690}));
        assert_eq!(args(2), json!({"text":"123"}));
        assert_eq!(args(3), json!({"text":"  東京\n\n"}));
        assert_eq!(args(4), json!({"commands":[{"op":"press","key":"1"}]}));
    }

    #[test]
    fn malformed_suffix_rejects_the_entire_batch() {
        let first = call("view_window", "");
        for bad in [
            first.clone(),
            "extra".into(),
            "<tool_call>".into(),
            call("unoffered", ""),
            call("text", ""),
            call("click", "surprise"),
            call("click", &param("x", "2.1")),
            call("click", &param("z", "4")),
            call("click", &param("x", "1").repeat(2)),
            call("text", "<parameter=text>\nmissing end\n"),
            call(
                "action",
                &param("commands", r#"[{"op":"text","op":"click"}]"#),
            ),
            call("action", &param("commands", "{}")),
        ] {
            assert!(parse_calls(&format!("{first}{bad}"), &tools(), "id").is_err());
        }
        assert!(parse_calls("", &tools(), "id").is_err());
        assert!(parse_calls(r#"{"tool":"click","args":{}}"#, &tools(), "id").is_err());
    }
}
