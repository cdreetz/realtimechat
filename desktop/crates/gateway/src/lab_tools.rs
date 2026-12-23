//! Native Chat Completions tools. Only a function call can reach the browser.
#[path = "lab_actions.rs"]
mod actions;
#[path = "lab_windows.rs"]
mod windows;
use axum::extract::ws::Message;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;
use tokio::sync::mpsc;

#[derive(Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolSettings {
    pub view_window_enabled: bool,
    show_click_enabled: bool,
    list_windows_enabled: bool,
    set_window_frame_enabled: bool,
    click_enabled: bool,
    action_enabled: bool,
    move_enabled: bool,
    drag_enabled: bool,
    scroll_enabled: bool,
    press_enabled: bool,
    hotkey_enabled: bool,
    hold_enabled: bool,
    text_enabled: bool,
    draw_enabled: bool,
    sleep_enabled: bool,
    wait_enabled: bool,
    pub screenshot_history: usize,
    pub observe_actions: bool,
    pub screen_settle_ms: u64,
    pub frame_timeout_ms: u64,
    pub max_tool_rounds: usize,
}
impl Default for ToolSettings {
    fn default() -> Self {
        Self {
            view_window_enabled: true,
            show_click_enabled: true,
            list_windows_enabled: true,
            set_window_frame_enabled: true,
            click_enabled: true,
            action_enabled: true,
            move_enabled: true,
            drag_enabled: true,
            scroll_enabled: true,
            press_enabled: true,
            hotkey_enabled: true,
            hold_enabled: true,
            text_enabled: true,
            draw_enabled: true,
            sleep_enabled: true,
            wait_enabled: true,
            screenshot_history: 2,
            frame_timeout_ms: 5000,
            max_tool_rounds: 8,
            observe_actions: true,
            screen_settle_ms: 600,
        }
    }
}
impl ToolSettings {
    fn enabled(&self, name: &str) -> Option<bool> {
        Some(match name {
            "action" => self.action_enabled,
            "view_window" => self.view_window_enabled,
            "show_click" => self.show_click_enabled,
            "list_windows" => self.list_windows_enabled,
            "set_window_frame" => self.list_windows_enabled && self.set_window_frame_enabled,
            "click" => self.click_enabled,
            "move" => self.move_enabled,
            "drag" => self.drag_enabled,
            "scroll" => self.scroll_enabled,
            "press" => self.press_enabled,
            "hotkey" => self.hotkey_enabled && self.press_enabled && self.hold_enabled,
            "hold" => self.hold_enabled,
            "text" => self.text_enabled,
            "draw" => self.draw_enabled,
            "sleep" => self.sleep_enabled,
            "wait" => self.wait_enabled,
            "release" => true,
            _ => return None,
        })
    }
    pub fn valid(&self) -> bool {
        self.screenshot_history <= 5
            && (250..=10000).contains(&self.frame_timeout_ms)
            && self.screen_settle_ms <= 2000
            && (1..=16).contains(&self.max_tool_rounds)
    }
    pub fn schema() -> Value {
        json!([
            {"key":"view_window_enabled","label":"View Window","group":"Tools","type":"boolean"},
            {"key":"show_click_enabled","label":"Show Click","group":"Tools","type":"boolean"},
            {"key":"action_enabled","label":"Action sequence","group":"Tools","type":"boolean"},
            {"key":"list_windows_enabled","label":"List windows","group":"Tools","type":"boolean"},
            {"key":"set_window_frame_enabled","label":"Position windows (requires List windows)","group":"Tools","type":"boolean"},
            {"key":"click_enabled","label":"Click (real mouse input)","group":"Tools","type":"boolean"},
            {"key":"move_enabled","label":"Move pointer","group":"Tools","type":"boolean"},
            {"key":"drag_enabled","label":"Drag","group":"Tools","type":"boolean"},
            {"key":"scroll_enabled","label":"Scroll","group":"Tools","type":"boolean"},
            {"key":"press_enabled","label":"Press key","group":"Tools","type":"boolean"},
            {"key":"hold_enabled","label":"Hold key within a sequence","group":"Tools","type":"boolean"},
            {"key":"hotkey_enabled","label":"Keyboard shortcuts (requires Press and Hold)","group":"Tools","type":"boolean"},
            {"key":"text_enabled","label":"Type text","group":"Tools","type":"boolean"},
            {"key":"draw_enabled","label":"Draw on screen","group":"Tools","type":"boolean"},
            {"key":"sleep_enabled","label":"Sleep","group":"Tools","type":"boolean"},
            {"key":"wait_enabled","label":"Wait until","group":"Tools","type":"boolean"},
            {"key":"max_tool_rounds","label":"Tool rounds per turn","group":"Tools","min":1,"max":16,"step":1},
            {"key":"observe_actions","label":"Attach screen after actions","group":"Screenshots","type":"boolean"},
            {"key":"screen_settle_ms","label":"Max screen wait (ms)","group":"Screenshots","min":0,"max":2000,"step":25},
            {"key":"screenshot_history","label":"Previous turns with images","group":"Screenshots","min":0,"max":5,"step":1},
            {"key":"frame_timeout_ms","label":"Capture timeout (ms)","group":"Screenshots","min":250,"max":10000,"step":250}
        ])
    }
}

pub fn definitions() -> Value {
    let point = json!({"type":"object","properties":{
        "x":{"type":"integer","minimum":0,"maximum":1000,"description":"Horizontal position, 0 left to 1000 right."},
        "y":{"type":"integer","minimum":0,"maximum":1000,"description":"Vertical position, 0 top to 1000 bottom."},
        "label":{"type":"string","description":"Name of the target.","maxLength":160}},
        "required":["x","y"],"additionalProperties":false});
    let mut tools = vec![
        json!({"type":"function","function":{"name":"view_window","description":"Capture a fresh screenshot of the currently shared screen, window or tab. Sharing can change between turns. A new call checks current availability and returns an image or a sharing error. Attached images are already available to read.","parameters":{"type":"object","properties":{},"additionalProperties":false}}}),
        json!({"type":"function","function":{"name":"show_click","description":"Show a temporary pointer on the live shared Mac display without clicking. Use the most recent screenshot coordinates. Requires a whole display share.","parameters":point}}),
    ];
    tools.extend(actions::definitions(&point));
    tools.extend(windows::definitions());
    Value::Array(tools)
}

#[derive(Default)]
pub struct Calls(Vec<Value>);
impl Calls {
    // vLLM streams several calls by index, with the argument strings split
    // across deltas. Preserve their IDs, names, order and original JSON bytes.
    pub fn push(&mut self, delta: &Value) -> Result<(), String> {
        for part in delta.as_array().ok_or("Invalid tool calls")? {
            let i = part["index"]
                .as_u64()
                .filter(|&n| n < 16)
                .ok_or("Invalid function index")? as usize;
            if i > self.0.len() {
                return Err("Missing tool index".into());
            }
            if i == self.0.len() {
                self.0
                    .push(json!({"id":"","type":"function","function":{"name":"","arguments":""}}));
            }
            let call = &mut self.0[i];
            if part["type"].as_str().is_some_and(|t| t != "function") {
                return Err("Invalid tool type".into());
            }
            if let Some(id) = part["id"].as_str().filter(|v| !v.is_empty()) {
                if id.len() > 256 || call["id"] != "" && call["id"] != id {
                    return Err("Invalid call ID".into());
                }
                call["id"] = json!(id);
            }
            for field in ["name", "arguments"] {
                if let Some(s) = part["function"][field].as_str() {
                    let dst = &mut call["function"][field];
                    let before = dst.as_str().unwrap();
                    if before.len() + s.len() > 8192 {
                        return Err("Tool call too long".into());
                    }
                    *dst = json!(format!("{before}{s}"));
                }
            }
        }
        Ok(())
    }
    pub fn finish(self) -> Result<Vec<Value>, String> {
        for (idx, c) in self.0.iter().enumerate() {
            if c["id"] == ""
                || c["function"]["name"] == ""
                || self.0[..idx].iter().any(|v| v["id"] == c["id"])
            {
                return Err("Missing or duplicate function call ID or name".into());
            }
        }
        Ok(self.0)
    }
}

pub struct Browser {
    pub sharing: bool,
    pub replies: mpsc::Receiver<Value>,
}
impl Browser {
    async fn request(
        &mut self,
        out: &mpsc::Sender<Message>,
        data: Value,
        kind: &str,
        ms: u64,
    ) -> Option<Value> {
        out.send(Message::Text(data.to_string().into()))
            .await
            .ok()?;
        tokio::time::timeout(Duration::from_millis(ms), async {
            while let Some(msg) = self.replies.recv().await {
                if msg["type"] == kind && msg["id"] == data["id"] {
                    return Some(msg);
                }
            }
            None
        })
        .await
        .ok()
        .flatten()
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Point {
    x: u16,
    y: u16,
    #[serde(default)]
    label: String,
}

pub struct ResultData {
    pub data: Value,
    pub frame: Option<(u64, String)>,
    // Separate browser-side duration, never combined with server timestamps
    // or included in the model's tool result.
    pub local_ms: Option<f64>,
}
fn local_ms(msg: &Value) -> Option<f64> {
    msg["local_ms"]
        .as_f64()
        .filter(|v| (0.0..=60_000.0).contains(v))
}
pub(super) fn failure(status: &str) -> ResultData {
    ResultData {
        data: json!({"ok":false,"error":status}),
        frame: None,
        local_ms: None,
    }
}

pub fn requested_screen(name: &str, args: &Value) -> bool {
    name == "action"
        && args["commands"]
            .as_array()
            .and_then(|c| c.last())
            .is_some_and(|c| c["op"] == "get_screen")
}

fn needs_move(name: &str, args: &Value) -> bool {
    (name == "scroll" && args.get("x").is_some()) || (name == "drag" && args.get("to_x").is_some())
}

pub fn changes_view(name: &str, args: &Value) -> bool {
    let changes = |op: &str| matches!(op, "click" | "scroll" | "press" | "hotkey" | "text");
    if name == "set_window_frame" {
        return true;
    }
    if name == "drag" {
        return args.get("to_x").is_some();
    }
    changes(name)
        || (name == "action"
            && args["commands"].as_array().is_some_and(|list| {
                list.iter().any(|c| {
                    c["op"].as_str().is_some_and(changes)
                        || (c["op"] == "drag" && c.get("to_x").is_some())
                }) || (list.iter().any(|c| c["op"] == "move")
                    && list
                        .iter()
                        .any(|c| c["op"] == "release" && c.get("key").is_none()))
            }))
}

/// A screenshot belongs to the input's tool output. Keep the input receipt
/// even if the display disappears so the model knows what already ran.
pub async fn observe(
    browser: &mut Browser,
    out: &mpsc::Sender<Message>,
    settings: &ToolSettings,
    id: u64,
    explicit: bool,
    result: &mut ResultData,
) -> Value {
    let start = std::time::Instant::now();
    let reply = browser
        .request(
            out,
            json!({"type":"action_frame","id":id,"explicit":explicit,
                "window_verified":result.data["ok"] == true && result.data["verified"] == true
                    && result.data["window_id"].is_u64(),
                "stale":result.data["error"] == "fresh_screenshot_required",
                "delay_ms":settings.screen_settle_ms}),
            "frame",
            settings.frame_timeout_ms + settings.screen_settle_ms,
        )
        .await;
    let jpeg = reply
        .as_ref()
        .and_then(|v| v["image"].as_str())
        .filter(|s| s.starts_with("/9j/") && s.len() <= 491520);
    if let Some(image) = jpeg {
        if let Some(previous) = result.data.get("frame_id").cloned() {
            result.data["input_frame_id"] = previous;
        }
        result.data["frame_id"] = json!(id);
        result.frame = Some((id, image.to_owned()));
    } else {
        result.data["screen_error"] = json!(if reply.is_none() {
            "capture_timeout"
        } else {
            "frame_unavailable"
        });
    }
    // Preserve the original failure index and zero completed inputs. A
    // recovery image is evidence for the next decision, not a successful step.
    if explicit && result.data["ok"] == true {
        let mut step = json!({"op":"get_screen","ms":start.elapsed().as_millis() as u64});
        let completed = result.data["completed"].as_u64().unwrap_or(0);
        if result.frame.is_some() {
            step["status"] = json!("captured");
            result.data["completed"] = json!(completed + 1);
        } else {
            result.data["ok"] = json!(false);
            result.data["failed_step"] = json!(completed + 1);
            result.data["error"] = result.data["screen_error"].clone();
            step["status"] = json!("failed");
            step["error"] = result.data["error"].clone();
        }
        result.data["steps"].as_array_mut().unwrap().push(step);
    }
    // Diagnostics travel only in timing events, never in model history.
    let mut timing = json!({});
    if let Some(frame) = reply {
        for key in ["settle_ms", "capture_ms"] {
            if let Some(ms) = frame[key]
                .as_f64()
                .filter(|ms| (0.0..=60_000.0).contains(ms))
            {
                timing[key] = json!(ms.round() as u64);
            }
        }
        if let Some(reason @ ("window_frame" | "stable_change" | "budget" | "immediate")) =
            frame["settle_reason"].as_str()
        {
            timing["settle_reason"] = json!(reason);
        }
    }
    timing
}

pub async fn execute(
    browser: &mut Browser,
    out: &mpsc::Sender<Message>,
    settings: &ToolSettings,
    name: &str,
    args: &Value,
    id: u64,
    latest: Option<u64>,
) -> ResultData {
    if name == "hold" {
        return failure(actions::sequence::UNBALANCED_HOLD);
    }
    let Some(enabled) = settings.enabled(name) else {
        return failure("unknown_tool");
    };
    if !enabled || (needs_move(name, args) && !settings.move_enabled) {
        return failure("tool_disabled");
    }
    if matches!(name, "list_windows" | "set_window_frame") {
        return windows::execute(browser, out, name, args, id, latest).await;
    }
    if name == "action" {
        return actions::sequence::execute(browser, out, settings, args, id, latest).await;
    }
    if name == "view_window" {
        if !args.as_object().is_some_and(|v| v.is_empty()) {
            return failure("invalid_arguments");
        }
        if !browser.sharing {
            return failure("sharing_not_enabled");
        }
        let Some(msg) = browser
            .request(
                out,
                json!({"type":"view_window","id":id,"tool":name}),
                "frame",
                settings.frame_timeout_ms,
            )
            .await
        else {
            return failure("capture_timeout");
        };
        let Some(jpeg) = msg["image"]
            .as_str()
            .filter(|s| s.starts_with("/9j/") && s.len() <= 491520)
        else {
            return failure("frame_unavailable");
        };
        return ResultData {
            data: json!({"ok":true,"frame_id":id}),
            frame: Some((id, jpeg.to_owned())),
            local_ms: local_ms(&msg),
        };
    }
    // Keep the original signed left-click helper and its existing permission.
    let mut point_args = args.clone();
    if name == "click"
        && (args.get("x").is_some() || args.get("y").is_some())
        && (args.get("button").is_none() || args["button"] == "left")
    {
        point_args.as_object_mut().unwrap().remove("button");
    } else if name != "show_click" {
        return actions::execute(
            browser,
            out,
            name,
            args,
            id,
            latest,
            settings.frame_timeout_ms,
        )
        .await;
    }
    let Ok(p) = serde_json::from_value::<Point>(point_args) else {
        return failure("invalid_arguments");
    };
    if p.x > 1000 || p.y > 1000 || p.label.len() > 160 || p.label.chars().any(char::is_control) {
        return failure("invalid_arguments");
    }
    if name == "click" && !browser.sharing {
        return failure("sharing_not_enabled");
    }
    let Some(frame_id) = latest else {
        if name == "click" {
            return failure("fresh_screenshot_required");
        }
        return failure(if browser.sharing {
            "no_screenshot"
        } else {
            "sharing_not_enabled"
        });
    };
    if name == "click" {
        let reply = browser.request(out,
            json!({"type":"click","tool":name,"id":id,"frame_id":frame_id,"x":p.x,"y":p.y,"label":p.label}),
            "click_result", settings.frame_timeout_ms.max(2500)).await;
        let Some(reply) = reply else {
            return failure("click_unconfirmed_do_not_retry");
        };
        if reply["ok"] != true {
            let mut result = failure(match reply["error"].as_str() {
                Some(
                    e @ ("clicks_not_enabled"
                    | "controls_not_enabled"
                    | "input_busy"
                    | "input_failed"
                    | "sharing_not_enabled"
                    | "monitor_required"
                    | "multiple_displays"
                    | "display_changed"
                    | "fresh_screenshot_required"
                    | "invalid_arguments"
                    | "click_cancelled"
                    | "accessibility_denied"
                    | "old_launcher"
                    | "controls_update_required"
                    | "helper_unavailable"
                    | "hold_expired"
                    | "click_expired"
                    | "click_failed"
                    | "tool_disabled"),
                ) => e,
                _ => "click_unconfirmed_do_not_retry",
            });
            result.local_ms = local_ms(&reply);
            return result;
        }
        return ResultData {
            data: json!({"ok":true,"clicked":true,"input_posted":true,"frame_id":frame_id,"x":p.x,"y":p.y}),
            frame: None,
            local_ms: local_ms(&reply),
        };
    }
    let msg=browser.request(out,json!({"type":"show_click","tool":name,"id":id,"frame_id":frame_id,"x":p.x,"y":p.y,"label":p.label}),
        "marker_result",settings.frame_timeout_ms.max(1200)).await;
    let Some(msg) = msg else {
        return failure("helper_timeout");
    };
    // A page preview or an unknown receipt cannot confirm a desktop request.
    if msg["ok"] != true || msg["surface"] != "desktop" {
        let reason = msg["reason"]
            .as_str()
            .filter(|s| {
                matches!(
                    *s,
                    "image_only"
                        | "share_ended"
                        | "monitor_required"
                        | "multiple_displays"
                        | "display_changed"
                        | "target_changed"
                        | "comparison_failed"
                        | "helper_unavailable"
                        | "helper_timeout"
                        | "helper_unconfirmed"
                )
            })
            .unwrap_or("helper_unconfirmed");
        let mut result = failure(reason);
        result.local_ms = local_ms(&msg);
        return result;
    }
    let data = json!({"ok":true, "clicked":false, "surface":"desktop",
        "frame_id":frame_id,"x":p.x,"y":p.y});
    ResultData {
        data,
        frame: None,
        local_ms: local_ms(&msg),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[tokio::test]
    async fn click_requires_a_new_frame_and_a_distinct_native_receipt() {
        let (out, mut wire) = mpsc::channel(8);
        let (ack, replies) = mpsc::channel(8);
        let mut browser = Browser {
            sharing: true,
            replies,
        };
        let cfg = ToolSettings::default();
        let args = json!({"x":800,"y":750});
        let blocked = execute(&mut browser, &out, &cfg, "click", &args, 3, None).await;
        assert_eq!(blocked.data["error"], "fresh_screenshot_required");
        assert!(wire.try_recv().is_err());

        for (index, ok) in [false, true].into_iter().enumerate() {
            let id = 4 + index as u64;
            ack.send(json!({"id":id,"type":"marker_result","ok":true}))
                .await
                .unwrap();
            ack.send(json!({"id":id,"type":"click_result","ok":ok,"error":"accessibility_denied"}))
                .await
                .unwrap();
            let result = execute(&mut browser, &out, &cfg, "click", &args, id, Some(2)).await;
            let Message::Text(raw) = wire.recv().await.unwrap() else {
                panic!()
            };
            let cmd: Value = serde_json::from_str(&raw).unwrap();
            assert_eq!(cmd["type"], "click");
            assert_eq!(cmd["frame_id"], 2);
            assert_eq!(result.data["ok"], ok);
            if ok {
                assert_eq!(result.data["input_posted"], true);
                assert!(result.data.get("verified").is_none());
            } else {
                assert_eq!(result.data["error"], "accessibility_denied");
                assert!(result.data.get("clicked").is_none());
            }
        }
        assert!(wire.try_recv().is_err());
    }

    #[tokio::test]
    async fn browser_preview_never_implies_a_desktop_marker() {
        let (out, mut wire) = mpsc::channel(4);
        let (ack, replies) = mpsc::channel(4);
        let mut browser = Browser {
            sharing: true,
            replies,
        };
        for (index, mut msg) in [
            json!({"surface":"desktop","local_ms":17.25}),
            json!({"surface":"preview","reason":"target_changed"}),
            json!({}),
            json!({"surface":"unknown","reason":"arbitrary browser text","local_ms":-2}),
        ]
        .into_iter()
        .enumerate()
        {
            let id = index as u64 + 1;
            msg["id"] = json!(id);
            msg["type"] = json!("marker_result");
            msg["ok"] = json!(true);
            ack.send(msg).await.unwrap();
            let result = execute(
                &mut browser,
                &out,
                &ToolSettings::default(),
                "show_click",
                &json!({"x":99,"y":101}),
                id,
                Some(100),
            )
            .await;
            assert!(result.data.get("preview").is_none());
            assert_eq!(result.data["ok"], index == 0);
            assert!(result.data.get("local_ms").is_none());
            if index == 0 {
                assert_eq!(result.data["clicked"], false);
                assert_eq!(result.data["surface"], "desktop");
                assert!(result.data.get("verified").is_none());
                assert_eq!(result.local_ms, Some(17.25));
            } else {
                assert!(result.data.get("surface").is_none());
                assert_eq!(
                    result.data["error"],
                    if index == 1 {
                        "target_changed"
                    } else {
                        "helper_unconfirmed"
                    }
                );
                assert!(result.local_ms.is_none());
            }
            assert!(wire.try_recv().is_ok());
        }
    }
    #[test]
    fn drag_observation_follows_the_gesture() {
        assert!(changes_view(
            "drag",
            &json!({"x":10,"y":50,"to_x":10,"to_y":30})
        ));
        assert!(changes_view(
            "action",
            &json!({"commands":[{"op":"drag","x":10,"y":50},{"op":"move","x":10,"y":30},{"op":"release"}]})
        ));
        assert!(!changes_view("drag", &json!({"x":10,"y":50})));
        assert!(!changes_view("draw", &json!({"commands":"clear"})));
    }

    #[test]
    fn standard_call_fragments_keep_verbatim_arguments() {
        let mut calls = Calls::default();
        calls
            .push(
                &json!([{"index":0,"id":"a","function":{"name":"click","arguments":"{ "}},
            {"index":1,"id":"b","function":{"name":"view_window","arguments":"{}"}}]),
            )
            .unwrap();
        calls
            .push(&json!([{"index":0,"function":{"arguments":"}"}}]))
            .unwrap();
        let calls = calls.finish().unwrap();
        assert_eq!(calls[0]["function"]["arguments"], "{ }");
        assert_eq!(calls[1]["id"], "b");
    }
    #[tokio::test]
    async fn validation_precedes_browser_access() {
        let (out, mut responses) = mpsc::channel(4);
        let (_sender, replies) = mpsc::channel(4);
        let mut browser = Browser {
            sharing: false,
            replies,
        };
        let mut cfg = ToolSettings::default();
        for (tool, args, err) in [
            (
                "hold",
                json!({"key":"cmd"}),
                "hold_requires_release_in_same_action",
            ),
            (
                "hotkey",
                json!({"key":"tab","modifiers":"cmd"}),
                "sharing_not_enabled",
            ),
            ("view_window", json!({}), "sharing_not_enabled"),
            ("click", json!({"x":1,"y":1001}), "invalid_arguments"),
            (
                "show_click",
                json!({"x":1,"y":2,"execute":true}),
                "invalid_arguments",
            ),
            ("type", json!({}), "unknown_tool"),
        ] {
            assert_eq!(
                execute(&mut browser, &out, &cfg, tool, &args, 1, None)
                    .await
                    .data["error"],
                err
            );
        }
        cfg.click_enabled = false;
        assert_eq!(
            execute(
                &mut browser,
                &out,
                &cfg,
                "click",
                &json!({"x":1,"y":2}),
                1,
                Some(2)
            )
            .await
            .data["error"],
            "tool_disabled"
        );
        assert!(responses.try_recv().is_err());
    }

    #[test]
    fn all_schemas_fit_the_flat_h200_parameter_decoder() {
        // lab/qwen4/tools.rs::parameter accepts scalars and Vec<Command>.
        // A nested array silently breaks both hotkey and action on that path.
        let scalar = |s: &Value| {
            matches!(
                s["type"].as_str(),
                Some("string" | "integer" | "boolean" | "number")
            )
        };
        for tool in definitions().as_array().unwrap() {
            let f = &tool["function"];
            for (key, schema) in f["parameters"]["properties"].as_object().unwrap() {
                if f["name"] == "action" && key == "commands" {
                    assert_eq!(schema["type"], "array");
                    assert_eq!(schema["items"]["type"], "object");
                    for (arg, item) in schema["items"]["properties"].as_object().unwrap() {
                        assert!(scalar(item), "action.{arg}");
                    }
                } else {
                    assert!(scalar(schema), "{}.{key}", f["name"]);
                }
            }
        }
    }

    #[test]
    fn shortcuts_are_atomic_and_hold_is_sequence_only() {
        let defs = definitions();
        let tools = defs.as_array().unwrap();
        assert_eq!(tools.len(), 16);
        let schema = |name: &str| {
            tools
                .iter()
                .find(|t| t["function"]["name"] == name)
                .map(|t| &t["function"]["parameters"])
        };
        let hotkey = schema("hotkey").unwrap();
        assert_eq!(hotkey["required"], json!(["modifiers", "key"]));
        assert!(schema("hold").is_none());
        let items = &schema("action").unwrap()["properties"]["commands"]["items"]["properties"];
        assert_eq!(items["modifiers"], hotkey["properties"]["modifiers"]);
        for name in ["hold", "hotkey", "release"] {
            assert!(items["op"]["enum"]
                .as_array()
                .unwrap()
                .contains(&json!(name)));
        }
        assert!(changes_view("hotkey", &json!({})));
        assert!(changes_view(
            "action",
            &json!({"commands":[{"op":"hotkey"}]})
        ));
    }
}
