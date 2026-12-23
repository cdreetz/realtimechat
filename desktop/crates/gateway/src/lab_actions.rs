//! Function schemas and receipts for extended Voice Lab controls.
//! There is no command interpreter for model prose. Only named calls reach the bridge.
#[path = "lab_sequence.rs"]
pub(super) mod sequence;

use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

fn tool(name: &str, description: &str, fields: Value, required: &[&str]) -> Value {
    json!({"type":"function","function":{"name":name,"description":description,
        "parameters":{"type":"object","properties":fields,"required":required,"additionalProperties":false}}})
}

pub(super) fn definitions(point: &Value) -> Vec<Value> {
    let button = json!({"type":"string","enum":["left","right","middle"]});
    let key = json!({"type":"string","maxLength":64,"description":"One character or backspace, cmd, ctrl, delete, down, up, end, enter, escape, fn, home, left, right, option, page down, page up, shift, space, tab, f1 through f12."});
    let modifiers = json!({"type":"string","minLength":2,"maxLength":24,
        "description":"One or more distinct modifiers cmd, ctrl, option, shift, fn. Join with +, e.g. cmd or cmd+shift."});
    let xy = json!({"x":point["properties"]["x"], "y":point["properties"]["y"]});
    let mut mouse = xy.clone();
    mouse["button"] = button.clone();
    let mut click = mouse.clone();
    click["label"] = point["properties"]["label"].clone();
    let mut drag = mouse;
    drag["to_x"] = xy["x"].clone();
    drag["to_y"] = xy["y"].clone();
    let delta = json!({"type":"integer","minimum":-10000,"maximum":10000});
    let mut tools=vec![
        tool("click", "Send a real mouse click at x,y (both or neither; omit for current cursor). Default left. Requires current full screen share and input permission. Only for requested clicks.", click, &[]),
        tool("move", "Move the real pointer to x,y. Continues a held drag.", xy.clone(), &["x","y"]),
        tool("drag", "Move a window or item in one mouse gesture. Grab the title bar at x,y, move to to_x,to_y and release. Coordinates are absolute 0–1000. Smaller y moves up.", drag, &["x","y","to_x","to_y"]),
        tool("scroll", "Scroll a menu or pane. Move to x,y inside it and scroll by dy pixels (negative down, positive up) and optional dx (positive right). Omit x and y for current cursor.", json!({"dy":delta,"dx":delta,"x":xy["x"],"y":xy["y"]}), &["dy"]),
        tool("press", "Press and release one named key or character on the Mac.", json!({"key":key}), &["key"]),
        tool("hotkey", "Send a complete Mac shortcut in one operation. Supply modifiers and one non-modifier named key or printable ASCII key. Use modifiers='cmd', key='tab' to switch apps. Use modifiers='ctrl', key='up' for Mission Control by default. No modifier stays held.", json!({"modifiers":modifiers,"key":key}), &["modifiers","key"]),
        tool("release", "Release a held key or mouse button. Omit both to release all.", json!({"key":key,"button":button}), &[]),
        tool("text", "Type Unicode text into the focused app. Maximum 2048 UTF-8 bytes.", json!({"text":{"type":"string","minLength":1,"maxLength":2048}}), &["text"]),
        tool("sleep", "Pause this sequence in milliseconds (default 250). Returns Unix time in ms.", json!({"ms":{"type":"integer","minimum":0,"maximum":10000}}), &[]),
        tool("wait", "Wait for ms or until timestamp (Unix milliseconds). Supply exactly one. Maximum 10 seconds.", json!({"timestamp":{"type":"integer","minimum":0},"ms":{"type":"integer","minimum":0,"maximum":10000}}), &[]),
        tool("draw", "Annotate the screen or clear existing ink. Overlay only. No mouse input or window actions. Separate commands with ; or newline. X,Y in screenshot pixels from top left, signed values relative to that tool's last point. Named or hex colors, @speed in pixels/s. Overlay-only clipboard. Commands: text1 [color] [size] X,Y: TEXT; bg on [color]; bg off; bg move [@speed] X,Y ...; bg down [color] [width] [@speed]; bg up; pen [color] [width] [@speed] X,Y ...; eraser [width] [@speed] X,Y ...; selection X,Y ...; selection copy; selection cut; selection paste [X,Y]; angle DEG; clear.", json!({"commands":{"type":"string","minLength":1,"maxLength":4096}}), &["commands"]),
    ];
    tools.push(sequence::definition(&tools));
    tools
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn delay_ms(name: &str, args: &Value, now: u64) -> Option<u64> {
    let duration = match name {
        "sleep" if args == &json!({}) => Some(250),
        "sleep" => args["ms"].as_u64(),
        "wait" if args.get("ms").is_some() => args["ms"].as_u64(),
        _ => args["timestamp"].as_u64().map(|t| t.saturating_sub(now)),
    };
    duration.filter(|&n| n <= 10_000 && args.as_object().is_some_and(|o| o.len() <= 1))
}

async fn delay(name: &str, args: &Value) -> ResultData {
    let Some(ms) = delay_ms(name, args, unix_ms()) else {
        return failure("invalid_arguments");
    };
    // The reply task owns this future. Stop cancels it without blocking capture.
    if ms > 0 {
        tokio::time::sleep(Duration::from_millis(ms)).await;
    }
    ResultData {
        data: json!({"ok":true,"delay_ms":ms,"now_ms":unix_ms()}),
        frame: None,
        local_ms: None,
    }
}

// Match the annotation verbs supported by Drawing.swift. Check the entire
// script before forwarding any input, including earlier actions in a batch.
fn annotation_commands(script: &str) -> bool {
    if script.len() > 4096 || script.contains('\0') {
        return false;
    }
    let mut count = 0;
    for part in script.split([';', '\n', '\r']) {
        let Some(verb) = part.split_whitespace().next() else {
            continue;
        };
        count += 1;
        if count > 64
            || !matches!(
                verb.to_ascii_lowercase().as_str(),
                "pen" | "clear" | "angle" | "eraser" | "bg" | "selection" | "text1"
            )
        {
            return false;
        }
    }
    count > 0
}

fn modifier(key: &str) -> bool {
    matches!(key, "cmd" | "ctrl" | "option" | "shift" | "fn")
}

// The H200 adapter accepts only flat action items and reserves array
// parameters for lists of commands. Keep a single public shortcut format.
// The Mac wire protocol carries the validated modifiers as discrete names.
fn native_args(name: &str, args: &mut Value) {
    args.as_object_mut().unwrap().remove("label");
    if name == "hotkey" {
        let mods: Vec<_> = args["modifiers"].as_str().unwrap().split('+').collect();
        args["modifiers"] = json!(mods);
    }
}

fn valid(name: &str, args: &Value) -> bool {
    let Some(obj) = args.as_object() else {
        return false;
    };
    let only = |keys: &[&str]| obj.keys().all(|k| keys.contains(&k.as_str()));
    let xy = || {
        ["x", "y"]
            .iter()
            .all(|&k| args[k].as_u64().is_some_and(|v| v <= 1000))
    };
    let button = || matches!(args["button"].as_str(), Some("left" | "right" | "middle"));
    let key = || {
        args["key"].as_str().is_some_and(|k| {
            k.len() <= 64
                && !k.chars().any(char::is_control)
                && (k.chars().count() == 1
                    || matches!(
                        k.to_ascii_lowercase().as_str(),
                        "backspace"
                            | "cmd"
                            | "ctrl"
                            | "delete"
                            | "down"
                            | "up"
                            | "end"
                            | "enter"
                            | "escape"
                            | "fn"
                            | "f1"
                            | "f2"
                            | "f3"
                            | "f4"
                            | "f5"
                            | "f6"
                            | "f7"
                            | "f8"
                            | "f9"
                            | "f10"
                            | "f11"
                            | "f12"
                            | "home"
                            | "left"
                            | "right"
                            | "option"
                            | "page down"
                            | "pagedown"
                            | "page up"
                            | "pageup"
                            | "shift"
                            | "space"
                            | "tab"
                    ))
        })
    };
    // Only a plain press can use the native Unicode text fallback. A
    // held key or shortcut must resolve to a physical key on the Mac.
    let physical_key = || key() && args["key"].as_str().is_some_and(str::is_ascii);
    let delta = |k: &str| {
        args[k]
            .as_i64()
            .is_some_and(|v| (-10000..=10000).contains(&v))
    };
    match name {
        "move" => only(&["x", "y"]) && xy(),
        "drag" if obj.contains_key("to_x") || obj.contains_key("to_y") => {
            only(&["x", "y", "to_x", "to_y", "button"])
                && xy()
                && (!obj.contains_key("button") || button())
                && ["to_x", "to_y"]
                    .iter()
                    .all(|&k| args[k].as_u64().is_some_and(|v| v <= 1000))
                && (args["x"] != args["to_x"] || args["y"] != args["to_y"])
        }
        "drag" | "click" => {
            only(&["x", "y", "button", "label"])
                && (!obj.contains_key("label")
                    || (name == "click"
                        && args["label"]
                            .as_str()
                            .is_some_and(|s| s.len() <= 160 && !s.chars().any(char::is_control))))
                && (!obj.contains_key("button") || button())
                && ((!obj.contains_key("x") && !obj.contains_key("y")) || xy())
        }
        "scroll" => {
            only(&["dy", "dx", "x", "y"])
                && ((!obj.contains_key("x") && !obj.contains_key("y")) || xy())
                && delta("dy")
                && (!obj.contains_key("dx") || delta("dx"))
                && (args["dy"] != 0 || args["dx"].as_i64().unwrap_or_default() != 0)
        }
        "press" => only(&["key"]) && key(),
        "hold" => only(&["key"]) && physical_key(),
        "hotkey" => {
            only(&["key", "modifiers"])
                && physical_key()
                && !modifier(&args["key"].as_str().unwrap().to_ascii_lowercase())
                && args["modifiers"]
                    .as_str()
                    .filter(|s| s.len() <= 24)
                    .is_some_and(|s| {
                        let mods: Vec<_> = s.split('+').collect();
                        (1..=5).contains(&mods.len())
                            && mods
                                .iter()
                                .enumerate()
                                .all(|(i, m)| modifier(m) && !mods[..i].contains(m))
                    })
        }
        "release" => {
            obj.is_empty() || (only(&["key"]) && physical_key()) || (only(&["button"]) && button())
        }
        "text" => {
            only(&["text"])
                && args["text"].as_str().is_some_and(|s| {
                    (1..=2048).contains(&s.len())
                        && s.chars()
                            .all(|c| !c.is_control() || matches!(c, '\n' | '\t'))
                })
        }
        "draw" => only(&["commands"]) && args["commands"].as_str().is_some_and(annotation_commands),
        _ => false,
    }
}

pub(super) async fn execute(
    browser: &mut Browser,
    out: &mpsc::Sender<Message>,
    name: &str,
    args: &Value,
    id: u64,
    frame: Option<u64>,
    timeout: u64,
) -> ResultData {
    if matches!(name, "sleep" | "wait") {
        return delay(name, args).await;
    }
    // Only a batch can use the low-level mouse-down form with a later release.
    if !valid(name, args) || (name == "drag" && args.get("to_x").is_none()) {
        return failure("invalid_arguments");
    }
    if name != "release" {
        if !browser.sharing {
            return failure("sharing_not_enabled");
        }
        if frame.is_none() {
            return failure("fresh_screenshot_required");
        }
    }
    let mut args = args.clone();
    native_args(name, &mut args);
    let data = json!({"type":"action","tool":name,"id":id,"args":args,"frame_id":frame});
    let uncertain = "action_unconfirmed_do_not_retry";
    let Some(msg) = browser
        .request(out, data, "action_result", timeout.max(2500))
        .await
    else {
        return failure(uncertain);
    };
    let expected = match name {
        "draw" => "drawn",
        "release" => "released",
        _ => "posted",
    };
    let mut result = if msg["ok"] == true && msg["status"] == expected {
        let data = match name {
            "draw" => json!({"ok":true,"drawn":true,"frame_id":frame}),
            "release" => json!({"ok":true,"released":true}),
            _ => json!({"ok":true,"input_posted":true,"frame_id":frame}),
        };
        ResultData {
            data,
            frame: None,
            local_ms: None,
        }
    } else {
        failure(input_error(&msg["error"]))
    };
    result.local_ms = local_ms(&msg);
    result
}

fn input_error(error: &Value) -> &str {
    match error.as_str() {
        Some(
            e @ ("clicks_not_enabled"
            | "click_failed"
            | "controls_not_enabled"
            | "tool_disabled"
            | "invalid_arguments"
            | "sharing_not_enabled"
            | "monitor_required"
            | "multiple_displays"
            | "display_changed"
            | "fresh_screenshot_required"
            | "click_cancelled"
            | "hold_expired"
            | sequence::UNBALANCED_HOLD
            | "click_expired"
            | "accessibility_denied"
            | "old_launcher"
            | "controls_update_required"
            | "helper_unavailable"
            | "input_busy"
            | "input_failed"
            | "draw_failed"),
        ) => e,
        _ => "action_unconfirmed_do_not_retry",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_input_before_dispatch() {
        for (name, args) in [
            ("move", json!({"x":1001,"y":0})),
            ("drag", json!({"button":"fourth"})),
            ("drag", json!({"x":2,"y":3,"to_x":4})),
            ("drag", json!({"to_x":4,"to_y":5})),
            ("drag", json!({"x":2,"y":3,"to_x":4,"to_y":1001})),
            ("drag", json!({"x":2,"y":3,"to_x":2,"to_y":3})),
            ("click", json!({"x":1})),
            ("scroll", json!({"dy":0})),
            ("scroll", json!({"dy":10001})),
            ("scroll", json!({"dy":-100,"x":20})),
            ("scroll", json!({"dy":-100,"x":20,"y":-3})),
            ("press", json!({"key":"cmd+w"})),
            ("press", json!({"key":"f0"})),
            ("press", json!({"key":"f13"})),
            ("press", json!({"key":"f03"})),
            ("hotkey", json!({"key":"tab"})),
            ("hotkey", json!({"modifiers":[],"key":"tab"})),
            ("hotkey", json!({"modifiers":"","key":"tab"})),
            ("hotkey", json!({"modifiers":"cmd+cmd","key":"tab"})),
            ("hotkey", json!({"modifiers":"cmd+a","key":"tab"})),
            ("hotkey", json!({"modifiers":"cmd","key":"CTRL"})),
            ("hotkey", json!({"modifiers":"cmd","key":"😃"})),
            (
                "hotkey",
                json!({"modifiers":"cmd","key":"t","extra":"oops"}),
            ),
            ("hotkey", json!({"modifiers":"cmd","key":"tab+space"})),
            ("hold", json!({"key":"abc"})),
            ("hold", json!({"key":"🐈"})),
            ("release", json!({"button":"left","key":"cmd"})),
            ("text", json!({"text":"x".repeat(2049)})),
            ("draw", json!({"commands":"clear","op":"click"})),
            ("draw", json!({"commands":"clear","width":123})),
            ("draw", json!({"commands":"drag 274,362 274,312"})),
            ("draw", json!({"commands":"clear; click 274,362"})),
            ("reset", json!({})),
        ] {
            assert!(!valid(name, &args), "{name}");
        }
        for key in [
            "backspace",
            "cmd",
            "ctrl",
            "delete",
            "down",
            "up",
            "end",
            "enter",
            "escape",
            "fn",
            "home",
            "left",
            "right",
            "option",
            "page down",
            "pageup",
            "shift",
            "space",
            "tab",
            "a",
            "Z",
        ] {
            assert!(valid("hold", &json!({"key":key})), "{key}");
        }
        for n in 1..=12 {
            assert!(valid("press", &json!({"key":format!("f{n}")})));
            assert!(valid(
                "hotkey",
                &json!({"modifiers":"fn","key":format!("F{n}")})
            ));
        }
        assert!(valid("press", &json!({"key":"🐈"})));
        assert!(valid("hotkey", &json!({"modifiers":"cmd+shift","key":"T"})));
    }

    #[tokio::test]
    async fn receipts_are_tied_to_the_command_and_id() {
        let (out, mut wire) = mpsc::channel(2);
        let (ack, replies) = mpsc::channel(4);
        let mut browser = Browser {
            sharing: true,
            replies,
        };
        let settings = ToolSettings::default();
        let invalid = execute(
            &mut browser,
            &out,
            "drag",
            &json!({"x":20,"y":30}),
            1,
            Some(99),
            100,
        )
        .await;
        assert_eq!(invalid.data["error"], "invalid_arguments");
        assert!(wire.try_recv().is_err());
        for (i, (tool, args, status)) in [
            (
                "drag",
                json!({"button":"middle","x":20,"y":30,"to_x":50,"to_y":80}),
                "posted",
            ),
            ("move", json!({"x":500,"y":501}), "posted"),
            ("release", json!({}), "released"),
            ("click", json!({"button":"right","x":4,"y":3}), "posted"),
            (
                "drag",
                json!({"x":280,"y":315,"to_x":280,"to_y":290}),
                "posted",
            ),
            ("scroll", json!({"dy":0,"dx":-500}), "posted"),
            ("scroll", json!({"dy":-300,"x":625,"y":510}), "posted"),
            ("press", json!({"key":"enter"}), "posted"),
            ("hotkey", json!({"modifiers":"cmd","key":"tab"}), "posted"),
            ("text", json!({"text":"Olá 👋"}), "posted"),
            ("draw", json!({"commands":"pen 1,2 3,4"}), "drawn"),
        ]
        .into_iter()
        .enumerate()
        {
            let id = i as u64 + 1;
            ack.send(json!({"type":"action_result","id":0,"ok":false}))
                .await
                .unwrap();
            ack.send(json!({"type":"click_result","id":id,"ok":false}))
                .await
                .unwrap();
            ack.send(
                json!({"type":"action_result","id":id,"ok":true,"status":status,"local_ms":4}),
            )
            .await
            .unwrap();
            let r = super::super::execute(&mut browser, &out, &settings, tool, &args, id, Some(99))
                .await;
            assert_eq!(r.data["ok"], true, "{tool}");
            assert_eq!(r.local_ms, Some(4.));
            let Message::Text(raw) = wire.try_recv().unwrap() else {
                panic!()
            };
            let action: Value = serde_json::from_str(&raw).unwrap();
            let args = if tool == "hotkey" {
                json!({"modifiers":["cmd"],"key":"tab"})
            } else {
                args
            };
            assert_eq!(
                action,
                json!({"type":"action","tool":tool,"args":args,"id":id,"frame_id":99})
            );
        }
        ack.send(json!({"type":"action_result","id":22,"ok":true,"status":"drawn"}))
            .await
            .unwrap();
        let r = execute(
            &mut browser,
            &out,
            "hotkey",
            &json!({"modifiers":"cmd","key":"tab"}),
            22,
            Some(1),
            500,
        )
        .await;
        assert_eq!(r.data["error"], "action_unconfirmed_do_not_retry");
    }

    #[tokio::test]
    async fn timers_cancel_and_actions_require_live_frames() {
        assert_eq!(delay_ms("wait", &json!({"ms":1000}), 0), Some(1000));
        assert_eq!(delay_ms("wait", &json!({"ms":0,"timestamp":10}), 0), None);
        assert_eq!(delay_ms("wait", &json!({"ms":10001}), 0), None);
        assert_eq!(delay("sleep", &json!({"ms":10001})).await.data["ok"], false);
        assert_eq!(
            delay("wait", &json!({"timestamp":0})).await.data["delay_ms"],
            0
        );
        assert_eq!(
            delay("wait", &json!({"timestamp":unix_ms()+20000}))
                .await
                .data["ok"],
            false
        );
        assert!(tokio::time::timeout(
            Duration::from_millis(10),
            delay("sleep", &json!({"ms":5000}))
        )
        .await
        .is_err());
        let (out, mut wire) = mpsc::channel(2);
        let (_tx, replies) = mpsc::channel(2);
        let mut browser = Browser {
            sharing: true,
            replies,
        };
        let args = json!({"text":"Hello"});
        assert_eq!(
            execute(&mut browser, &out, "text", &args, 1, None, 500)
                .await
                .data["error"],
            "fresh_screenshot_required"
        );
        browser.sharing = false;
        assert_eq!(
            execute(&mut browser, &out, "text", &args, 1, Some(1), 500)
                .await
                .data["error"],
            "sharing_not_enabled"
        );
        assert!(wire.try_recv().is_err());
    }
}
