//! Keep a replayable history boundary while the model, tools and voice run.
//! No desktop pixels are copied into this journal. A replacing turn requests a
//! new view. Only completed provider messages (never partial deltas) are saved.
use super::Turn;
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};

#[derive(Clone, Default)]
pub(crate) struct Progress(Arc<Mutex<Journal>>);

#[derive(Default)]
struct Journal {
    history: Turn,
    // For each call in the current provider response, reserve a matching result.
    // Calls later in the response cannot have executed while an earlier one runs.
    pending: Vec<(String, Option<Value>)>,
    started: Option<usize>,
    active: bool,
}

impl Progress {
    pub(super) fn reset(&self) {
        *self.0.lock().unwrap() = Journal::default();
    }
    // Store the new part of the transcript only. The previous round's results
    // are now present in the provider conversation, including observation data.
    pub(super) fn round(&self, turn: &Turn, calls: &[Value]) {
        let mut j = self.0.lock().unwrap();
        for message in &turn.messages[j.history.messages.len()..] {
            let text = &message["content"];
            let plain =
                if text.is_array() && text[0]["type"] == "text" && text[1]["type"] == "image_url" {
                    let mut copy = json!({"role":message["role"],"content":text[0]["text"]});
                    if let Some(id) = message.get("tool_call_id") {
                        copy["tool_call_id"] = id.clone();
                    }
                    copy
                } else {
                    message.clone()
                };
            j.history.messages.push(plain);
        }
        j.pending = calls
            .iter()
            .map(|c| (c["id"].as_str().unwrap().to_owned(), None))
            .collect();
        j.started = None;
        j.active = !calls.is_empty();
    }

    pub(super) fn start(&self, index: usize) {
        self.0.lock().unwrap().started = Some(index);
    }

    pub(super) fn result(&self, index: usize, result: &Value) {
        self.0.lock().unwrap().pending[index].1 = Some(result.clone());
    }

    pub(crate) fn active(&self) -> bool {
        self.0.lock().unwrap().active
    }

    // Preserve call/result pairs even if cancellation arrives during dispatch,
    // during a screen refresh, or between calls from one model response.
    pub(crate) fn interrupted(&self) -> (Turn, Vec<Value>) {
        let j = self.0.lock().unwrap();
        let mut turn = j.history.clone();
        let mut receipts = Vec::new();
        for (i, (id, result)) in j.pending.iter().enumerate() {
            let result = result.clone().unwrap_or_else(|| {
                if j.started == Some(i) {
                    json!({"ok":false,"error":"interrupted_delivery_unknown_do_not_retry"})
                } else {
                    json!({"ok":false,"error":"interrupted_before_dispatch","input_posted":false})
                }
            });
            turn.messages
                .push(json!({"role":"tool","tool_call_id":id,"content":result.to_string()}));
            receipts.push(json!({"id":id,"result":result}));
        }
        (turn, receipts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn barge_preserves_actual_user_and_receipts_without_orphan_calls_or_pixels() {
        let progress = Progress::default();
        let mut turn = Turn::default();
        turn.push(
            json!({"role":"user","content":"split the windows"}),
            Some((1, "pixel data".into())),
        );
        let calls = [json!({"id":"a"}), json!({"id":"b"}), json!({"id":"c"})];
        turn.messages
            .push(json!({"role":"assistant","tool_calls":calls}));
        progress.round(&turn, &calls);
        progress.start(0);
        progress.result(0, &json!({"ok":true,"input_posted":true}));
        progress.start(1);
        let (saved, receipts) = progress.interrupted();
        assert_eq!(saved.messages.len(), 5);
        assert_eq!(
            saved.messages[0],
            json!({"role":"user","content":"split the windows"})
        );
        assert_eq!(receipts[0]["result"]["input_posted"], true);
        assert_eq!(
            receipts[1]["result"]["error"],
            "interrupted_delivery_unknown_do_not_retry"
        );
        assert_eq!(receipts[2]["result"]["input_posted"], false);
        for (index, call) in calls.iter().enumerate() {
            assert_eq!(saved.messages[index + 2]["tool_call_id"], call["id"]);
        }
        assert!(saved.frames.is_empty());
    }

    #[test]
    fn multiple_responses_retain_call_ids_and_stop_on_final_text() {
        let p = Progress::default();
        let mut turn = Turn::default();
        turn.push(json!({"role":"user","content":"find it"}), None);
        for id in ["first", "second"] {
            turn.messages.push(
                json!({"type":"function_call","call_id":id,"arguments":"{}","name":"view_window"}),
            );
            p.round(&turn, &[json!({"id":id})]);
            p.start(0);
            p.result(0, &json!({"ok":true}));
            turn.push(
                json!({"role":"tool","tool_call_id":id,"content":"ok"}),
                Some((1, "pixel data".into())),
            );
        }
        let (saved, _) = p.interrupted();
        assert_eq!(saved.messages.len(), 5);
        assert_eq!(
            saved.messages[2],
            json!({"role":"tool","tool_call_id":"first","content":"ok"})
        );
        assert_eq!(saved.messages[3]["call_id"], "second");
        assert!(p.active());
        p.round(&turn, &[]);
        assert!(!p.active());
    }
}
