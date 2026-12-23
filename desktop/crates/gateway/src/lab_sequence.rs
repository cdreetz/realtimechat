//! One model call and one browser round trip for a sequence of local commands.
use super::*;

const LIMIT: usize = 16;
const UNKNOWN: &str = "action_unconfirmed_do_not_retry";

pub(super) fn definition(primitives: &[Value]) -> Value {
    // Reuse the individual tools' bounds and enums. A single flat item schema
    // also works with providers that cannot constrain a nested union.
    let mut props = json!({});
    let mut names = Vec::new();
    for tool in primitives {
        let function = &tool["function"];
        names.push(function["name"].clone());
        for (key, schema) in function["parameters"]["properties"].as_object().unwrap() {
            if key != "label" {
                props[key] = schema.clone();
            }
        }
    }
    names.push(json!("get_screen"));
    props["op"] = json!({"type":"string","enum":names});
    let items =
        json!({"type":"object","properties":props,"required":["op"],"additionalProperties":false});
    tool("action",
         "Run known Mac steps in order. Each item is op plus that tool's normal arguments. A drag takes x, y, to_x, to_y. Release holds in the sequence. End with {\"op\":\"get_screen\"} to return a fresh image for the next decision, e.g. [{\"op\":\"click\",\"x\":500,\"y\":250},{\"op\":\"get_screen\"}]. Only the final step may capture. get_screen already waits for the screen to update. Maximum 10 seconds of waits. Stops at first failure. Completed steps have already run.",
         json!({"commands":{"type":"array","minItems":1,"maxItems":LIMIT,"items":items}}), &["commands"])
}

fn rejected(error: &str, step: usize) -> ResultData {
    let mut result = failure(error);
    result.data["completed"] = json!(0);
    result.data["steps"] = json!([]);
    result.data["failed_step"] = json!(step);
    result
}

pub(in super::super) async fn execute(
    browser: &mut Browser,
    out: &mpsc::Sender<Message>,
    settings: &ToolSettings,
    args: &Value,
    id: u64,
    frame: Option<u64>,
) -> ResultData {
    let Some(commands) = args["commands"].as_array().filter(|v| {
        (1..=LIMIT).contains(&v.len()) && args.as_object().is_some_and(|o| o.len() == 1)
    }) else {
        return failure("invalid_arguments");
    };
    // Only the browser owns screen capture. Validate the terminal observation
    // before sending any part of the input sequence to the Mac.
    let commands = if requested_screen("action", args) {
        if commands
            .last()
            .unwrap()
            .as_object()
            .is_none_or(|o| o.len() != 1)
        {
            return rejected("invalid_arguments", commands.len());
        }
        if !settings.view_window_enabled {
            return rejected("tool_disabled", commands.len());
        }
        if !browser.sharing {
            return rejected("sharing_not_enabled", commands.len());
        }
        if commands.len() == 1 {
            return ResultData {
                data: json!({"ok":true,"completed":0,"steps":[]}),
                frame: None,
                local_ms: None,
            };
        }
        &commands[..commands.len() - 1]
    } else {
        commands.as_slice()
    };
    let now = unix_ms();
    let mut delay = 0;
    let mut clean = Vec::with_capacity(commands.len());
    let mut held_buttons = std::collections::HashMap::new();
    for (index, command) in commands.iter().enumerate() {
        let mut body = command.clone();
        let Some(op) = command["op"].as_str() else {
            return rejected("invalid_arguments", index + 1);
        };
        let fields = body.as_object_mut().unwrap();
        fields.remove("op");
        if matches!(op, "sleep" | "wait") {
            let Some(ms) = delay_ms(op, &body, now + delay) else {
                return rejected("invalid_arguments", index + 1);
            };
            delay += ms;
            if delay > 10_000 {
                return rejected("invalid_arguments", index + 1);
            }
        } else if !valid(op, &body) {
            // No nested actions, captures, authorizations or helper internals.
            return rejected("invalid_arguments", index + 1);
        }
        if settings.enabled(op) != Some(true) || (needs_move(op, &body) && !settings.move_enabled) {
            return rejected("tool_disabled", index + 1);
        }
        if op == "drag" && command.get("to_x").is_none() {
            let button = command["button"].as_str().unwrap_or("left");
            if held_buttons.insert(button, index + 1).is_some() {
                return rejected("invalid_arguments", index + 1);
            }
        } else if op == "release" && command.get("key").is_none() {
            if let Some(button) = command["button"].as_str() {
                held_buttons.remove(button);
            } else {
                held_buttons.clear();
            }
        }
        if !matches!(op, "release" | "sleep" | "wait") {
            if !browser.sharing {
                return rejected("sharing_not_enabled", index + 1);
            }
            if frame.is_none() {
                return rejected("fresh_screenshot_required", index + 1);
            }
        }
        let mut command = command.clone();
        command.as_object_mut().unwrap().remove("label");
        clean.push(command);
    }

    if let Some(&step) = held_buttons.values().min() {
        return rejected("invalid_arguments", step);
    }
    let message = json!({"type":"action","tool":"action","id":id,"frame_id":frame,
                         "args":{"commands":clean}});
    // Each local call has its own 900ms deadline. Network latency is paid once.
    let timeout = settings.frame_timeout_ms.max(2500) + delay + commands.len() as u64 * 900;
    let Some(reply) = browser
        .request(out, message, "action_result", timeout)
        .await
    else {
        return failure(UNKNOWN);
    };
    let mut result = receipt(commands, &reply).unwrap_or_else(|| failure(UNKNOWN));
    if result.data["input_posted"] == true {
        result.data["frame_id"] = json!(frame);
    }
    result.local_ms = local_ms(&reply);
    result
}

// Return only the fields that were checked against the original command list.
// Missing, reordered or extra acknowledgements cannot confirm input.
fn receipt(commands: &[Value], reply: &Value) -> Option<ResultData> {
    let ok = reply["ok"].as_bool()?;
    let steps = reply["steps"].as_array()?;
    if steps.len() > commands.len()
        || (ok && (steps.len() != commands.len() || reply["status"] != "completed"))
    {
        return None;
    }
    let mut data = json!({"ok":ok});
    if !ok {
        let error = input_error(&reply["error"]);
        if error == UNKNOWN {
            return None;
        }
        data["error"] = json!(error);
        if !steps.is_empty() {
            data["failed_step"] = json!(steps.len());
        } else if let Some(i) = reply["failed_step"].as_u64() {
            if i == 0 || i > commands.len() as u64 {
                return None;
            }
            data["failed_step"] = json!(i);
        }
    }
    let mut receipts = Vec::with_capacity(steps.len());
    let mut completed = 0;
    for (index, step) in steps.iter().enumerate() {
        let op = commands[index]["op"].as_str()?;
        if step["op"] != op {
            return None;
        }
        let status = step["status"].as_str()?;
        let ms = step["ms"].as_f64().filter(|v| (0.0..=60000.).contains(v))?;
        let mut item = json!({"op":op,"status":status,"ms":ms});
        if !ok && index + 1 == steps.len() {
            if status != "failed" || step["error"] != data["error"] {
                return None;
            }
            item["error"] = data["error"].clone();
        } else {
            let expected = match op {
                "draw" => "drawn",
                "release" => "released",
                "wait" | "sleep" => "waited",
                _ => "posted",
            };
            if status != expected {
                return None;
            }
            if status == "posted" {
                data["input_posted"] = json!(true);
            }
            completed += 1;
        }
        receipts.push(item);
    }
    data["completed"] = json!(completed);
    data["steps"] = Value::Array(receipts);
    Some(ResultData {
        data,
        frame: None,
        local_ms: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn validate_entire_sequence_before_dispatch() {
        let (out, mut wire) = mpsc::channel(2);
        let (_tx, replies) = mpsc::channel(1);
        let mut browser = Browser {
            sharing: true,
            replies,
        };
        let cfg = ToolSettings {
            press_enabled: false,
            ..ToolSettings::default()
        };
        for (args, error) in [
            (json!({"commands":[]}), "invalid_arguments"),
            (
                json!({"commands":[{"op":"drag","x":2,"y":3}]}),
                "invalid_arguments",
            ),
            (
                json!({"commands":[{"op":"drag","x":2,"y":3},{"op":"release","button":"right"}]}),
                "invalid_arguments",
            ),
            (
                json!({"commands":[{"op":"click"},{"op":"draw","commands":"drag 11,12 11,10"}]}),
                "invalid_arguments",
            ),
            (
                json!({"commands":[{"op":"click"},{"op":"get_screen"},{"op":"click"}]}),
                "invalid_arguments",
            ),
            (
                json!({"commands":[{"op":"click"},{"op":"get_screen","x":100}]}),
                "invalid_arguments",
            ),
            (
                json!({"commands":[{"op":"get_screen"},{"op":"get_screen"}]}),
                "invalid_arguments",
            ),
            (
                json!({"commands":vec![json!({"op":"release"});17]}),
                "invalid_arguments",
            ),
            (
                json!({"commands":[{"op":"click","x":10,"y":70},{"op":"press","key":"a"}]}),
                "tool_disabled",
            ),
            (
                json!({"commands":[{"op":"move","x":1,"y":30},{"op":"action","commands":[]}]}),
                "invalid_arguments",
            ),
            (
                json!({"commands":[{"op":"sleep","ms":7000},{"op":"sleep","ms":3001}]}),
                "invalid_arguments",
            ),
            (
                json!({"commands":[{"op":"wait","timestamp":unix_ms()+20000}]}),
                "invalid_arguments",
            ),
            (
                json!({"commands":[{"op":"text","text":"test"},{"op":"reset"}]}),
                "invalid_arguments",
            ),
            (
                json!({"commands":[{"op":"scroll","dy":300,"button":"left"}]}),
                "invalid_arguments",
            ),
            (
                json!({"commands":[{"op":"hold","key":"cmd"},{"op":"draw","commands":"clear","width":1280}]}),
                "invalid_arguments",
            ),
        ] {
            let r = execute(&mut browser, &out, &cfg, &args, 1, Some(9)).await;
            assert_eq!(r.data["error"], error, "{args}");
        }
        let mut disabled = cfg.clone();
        disabled.view_window_enabled = false;
        let with_capture = json!({"commands":[{"op":"click","x":125,"y":300},{"op":"get_screen"}]});
        assert_eq!(
            execute(&mut browser, &out, &disabled, &with_capture, 1, Some(9))
                .await
                .data["error"],
            "tool_disabled"
        );
        let args = json!({"commands":[{"op":"move","x":1,"y":1}]});
        assert_eq!(
            execute(&mut browser, &out, &cfg, &args, 1, None).await.data["error"],
            "fresh_screenshot_required"
        );
        browser.sharing = false;
        assert_eq!(
            execute(&mut browser, &out, &cfg, &args, 1, Some(9))
                .await
                .data["error"],
            "sharing_not_enabled"
        );
        assert!(wire.try_recv().is_err());
    }

    #[tokio::test]
    async fn terminal_capture_follows_confirmed_input_and_preserves_failures() {
        for image in ["/9j/fresh", ""] {
            let (out, mut wire) = mpsc::channel(2);
            let (tx, replies) = mpsc::channel(3);
            let mut browser = Browser {
                sharing: true,
                replies,
            };
            let cfg = ToolSettings {
                observe_actions: false,
                ..ToolSettings::default()
            };
            let args = json!({"commands":[{"op":"click","x":90,"y":40},{"op":"get_screen"}]});
            tx.send(
                json!({"type":"action_result","id":8,"ok":true,"status":"completed",
                     "steps":[{"op":"click","status":"posted","ms":3}]}),
            )
            .await
            .unwrap();
            tx.send(json!({"type":"frame","id":7,"image":"/9j/stale"}))
                .await
                .unwrap();
            tx.send(json!({"type":"frame","id":8,"image":image}))
                .await
                .unwrap();
            let mut result = execute(&mut browser, &out, &cfg, &args, 8, Some(7)).await;
            assert_eq!(result.data["completed"], 1);
            observe(&mut browser, &out, &cfg, 8, true, &mut result).await;
            let Message::Text(raw) = wire.try_recv().unwrap() else {
                panic!()
            };
            assert_eq!(
                serde_json::from_str::<Value>(&raw).unwrap()["args"]["commands"],
                json!([args["commands"][0]])
            );
            let Message::Text(raw) = wire.try_recv().unwrap() else {
                panic!()
            };
            let capture: Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(capture["type"], "action_frame");
            assert_eq!(capture["explicit"], true);
            assert!(wire.try_recv().is_err());
            assert_eq!(result.data["input_posted"], true);
            if image.is_empty() {
                assert_eq!(result.data["ok"], false);
                assert_eq!(result.data["completed"], 1);
                assert_eq!(result.data["failed_step"], 2);
                assert!(result.frame.is_none());
            } else {
                assert_eq!(result.frame, Some((8, image.to_string())));
                assert_eq!(result.data["steps"][1]["status"], "captured");
                assert_eq!(result.data["completed"], 2);
            }
        }
    }

    #[tokio::test]
    async fn three_commands_make_one_round_trip() {
        let (out, mut wire) = mpsc::channel(2);
        let (tx, replies) = mpsc::channel(2);
        let mut browser = Browser {
            sharing: true,
            replies,
        };
        let cfg = ToolSettings::default();
        let args = json!({"commands":[{"op":"hold","key":"cmd"},{"op":"press","key":"a"},{"op":"release"}]});
        let response = json!({"type":"action_result","id":42,"ok":true,"status":"completed","local_ms":12,
            "steps":[{"op":"hold","status":"posted","ms":3},{"op":"press","status":"posted","ms":4},
                     {"op":"release","status":"released","ms":3}]});
        tx.send(response).await.unwrap();
        let r =
            super::super::super::execute(&mut browser, &out, &cfg, "action", &args, 42, Some(7))
                .await;
        assert_eq!(r.data["completed"], 3);
        assert_eq!(r.data["input_posted"], true);
        assert!(r.data.get("verified").is_none());
        assert_eq!(r.local_ms, Some(12.));
        let Message::Text(raw) = wire.try_recv().unwrap() else {
            panic!()
        };
        assert_eq!(
            serde_json::from_str::<Value>(&raw).unwrap(),
            json!({"type":"action","tool":"action","args":args,"frame_id":7,"id":42})
        );
        assert!(wire.try_recv().is_err());
    }

    #[test]
    fn failed_steps_preserve_the_prefix_and_reject_inconsistent_receipts() {
        let commands = [
            json!({"op":"move"}),
            json!({"op":"click"}),
            json!({"op":"text"}),
        ];
        let mut response = json!({"ok":false,"error":"display_changed","steps":[
            {"op":"move","status":"posted","ms":1,"untrusted":"omit"},
            {"op":"click","status":"failed","ms":2,"error":"display_changed"}]});
        let r = receipt(&commands, &response).unwrap();
        assert_eq!(r.data["completed"], 1);
        assert_eq!(r.data["failed_step"], 2);
        assert!(r.data["steps"][0].get("untrusted").is_none());
        response["ok"] = json!(true);
        response["status"] = json!("completed");
        assert!(receipt(&commands, &response).is_none());
        response["ok"] = json!(false);
        response["steps"][0]["op"] = json!("text");
        assert!(receipt(&commands, &response).is_none());
        response["steps"] = json!([]);
        response["failed_step"] = json!(2);
        let r = receipt(&commands, &response).unwrap();
        assert_eq!(r.data["completed"], 0);
        assert_eq!(r.data["failed_step"], 2);
    }
}
