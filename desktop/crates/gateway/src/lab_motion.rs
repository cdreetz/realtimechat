//! Local evidence for a completed drag. Match visible edges at the requested
//! displacement in two *actual* frames. Never infer success from the input ack.
use base64::{engine::general_purpose::STANDARD, Engine as _};
use jpeg_decoder::{Decoder, PixelFormat};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug)]
pub(super) struct Drag {
    x: i32,
    y: i32,
    to_x: i32,
    to_y: i32,
}

impl Drag {
    // Only an isolated gesture has an unambiguous before/after pair.
    pub(super) fn from_call(name: &str, args: &Value) -> Option<Self> {
        let (start, end, tx, ty) = match name {
            "drag" => (args, args, "to_x", "to_y"),
            "action" => {
                let commands = args["commands"].as_array()?;
                let mut effects = commands
                    .iter()
                    .filter(|c| !matches!(c["op"].as_str(), Some("wait" | "sleep" | "get_screen")));
                let first = effects.next()?;
                if first["op"] != "drag" {
                    return None;
                }
                if first.get("to_x").is_some() {
                    if effects.next().is_some() {
                        return None;
                    }
                    (first, first, "to_x", "to_y")
                } else {
                    // A batch can spell out press, one or more moves, release.
                    // Only compare the last position of the same held button.
                    let mut last = None;
                    let release = loop {
                        let step = effects.next()?;
                        match step["op"].as_str()? {
                            "move" => last = Some(step),
                            "release" => break step,
                            _ => return None,
                        }
                    };
                    if release.get("key").is_some()
                        || release["button"].as_str().is_some_and(|button| {
                            button != first["button"].as_str().unwrap_or("left")
                        })
                        || effects.next().is_some()
                    {
                        return None;
                    }
                    (first, last?, "x", "y")
                }
            }
            _ => return None,
        };
        let coord =
            |args: &Value, k: &str| args[k].as_u64().filter(|&n| n <= 1000).map(|n| n as i32);
        Some(Self {
            x: coord(start, "x")?,
            y: coord(start, "y")?,
            to_x: coord(end, tx)?,
            to_y: coord(end, ty)?,
        })
    }

    fn displacement(&self, a: &Frame, b: &Frame) -> Option<(i32, i32)> {
        let (w, h) = (a.width, a.height);
        if (w, h) != (b.width, b.height) {
            return None;
        }
        let cx = self.x * w / 1000;
        let cy = self.y * h / 1000;
        let dx = self.to_x * w / 1000 - cx;
        let dy = self.to_y * h / 1000 - cy;
        if dx.abs().max(dy.abs()) < 6 {
            return None;
        }

        // Require multiple separated features, not a moving cursor, flat
        // background, or a general change elsewhere in the screenshot.
        let mut features = Vec::new();
        for y in ((cy - 64).max(2)..(cy + 64).min(h - 2)).step_by(2) {
            for x in ((cx - 160).max(2)..(cx + 160).min(w - 2)).step_by(2) {
                if (x - cx).abs() < 32 && (y - cy).abs() < 32 {
                    continue;
                }
                let (u, v) = (x + dx, y + dy);
                if !(4..w - 4).contains(&u) || !(4..h - 4).contains(&v) {
                    continue;
                }
                if (a.at(x - 2, y) - a.at(x + 2, y))
                    .abs()
                    .max((a.at(x, y - 2) - a.at(x, y + 2)).abs())
                    < 32
                {
                    continue;
                }
                features.push((x, y));
            }
        }
        if features.len() < 40 {
            return None;
        }
        // A one-pixel discrepancy can come from independent rounding in
        // the input bridge and the browser's scaled screenshot.
        let mut best = None;
        for sy in dy - 1..=dy + 1 {
            for sx in dx - 1..=dx + 1 {
                let mut matched = 0;
                let mut changed = 0;
                let mut span = (w, h, 0, 0);
                for &(x, y) in &features {
                    let (u, v) = (x + sx, y + sy);
                    let mut error = 0;
                    let mut stationary = 0;
                    for (i, j) in [(-2, 0), (2, 0), (0, -2), (0, 2)] {
                        let pixel = a.at(x + i, y + j);
                        error += (pixel - b.at(u + i, v + j)).abs();
                        stationary += (pixel - a.at(u + i, v + j)).abs();
                    }
                    if error <= 60 {
                        matched += 1;
                        if stationary > 100 {
                            changed += 1;
                            span = (span.0.min(x), span.1.min(y), span.2.max(x), span.3.max(y));
                        }
                    }
                }
                if matched * 4 >= features.len() * 3
                    && changed * 3 >= features.len()
                    && (span.2 - span.0).max(span.3 - span.1) >= 48
                    && best.is_none_or(|(score, _, _)| matched > score)
                {
                    best = Some((matched, sx, sy));
                }
            }
        }
        best.map(|(_, x, y)| (x, y))
    }
}

struct Frame {
    width: i32,
    height: i32,
    rgb: Vec<u8>,
}
impl Frame {
    fn load(b64: &str) -> Option<Self> {
        if b64.len() > 491520 {
            return None;
        }
        let bytes = STANDARD.decode(b64).ok()?;
        let mut decoder = Decoder::new(bytes.as_slice());
        decoder.set_max_decoding_buffer_size(1536 * 1536 * 3);
        decoder.read_info().ok()?;
        let info = decoder.info()?;
        if info.pixel_format != PixelFormat::RGB24 || info.width > 1536 || info.height > 1536 {
            return None;
        }
        let rgb = decoder.decode().ok()?;
        Some(Self {
            width: info.width.into(),
            height: info.height.into(),
            rgb,
        })
    }

    fn at(&self, x: i32, y: i32) -> i32 {
        let i = ((y * self.width + x) * 3) as usize;
        (i32::from(self.rgb[i]) + 2 * i32::from(self.rgb[i + 1]) + i32::from(self.rgb[i + 2])) / 4
    }
}

pub(super) async fn record(drag: Drag, before: &str, after: &str, receipt: &mut Value) {
    if receipt["ok"] != true || receipt["input_posted"] != true {
        return;
    }
    let (before, after) = (before.to_owned(), after.to_owned());
    let observed = tokio::task::spawn_blocking(move || {
        let initial = Frame::load(&before)?;
        if before == after {
            return Some((0, 0));
        }
        drag.displacement(&initial, &Frame::load(&after)?)
    })
    .await;
    if let Ok(Some((dx, dy))) = observed {
        if dx == 0 && dy == 0 {
            receipt["screen_unchanged"] = json!(true);
        } else {
            receipt["verified"] = json!(true);
            receipt["observed_drag"] = json!({"dx_px":dx,"dy_px":dy});
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const START: &[u8] = include_bytes!("../../../lab/qwen4/replay/start.jpg");
    const AFTER: &[u8] = include_bytes!("../../../lab/qwen4/replay/after.jpg");
    const ANNOTATED: &[u8] = include_bytes!("../../../lab/qwen4/replay/before.jpg");
    #[tokio::test]
    async fn require_evidence_of_the_requested_displacement() {
        let initial = STANDARD.encode(START);
        let final_frame = STANDARD.encode(AFTER);
        let args = json!({"x":274,"y":361,"to_x":274,"to_y":311});
        let drag = Drag::from_call("drag", &args).unwrap();
        let mut receipt = json!({"ok":true,"input_posted":true});
        record(drag, &initial, &final_frame, &mut receipt).await;
        assert_eq!(receipt["verified"], true);
        assert_eq!(receipt["observed_drag"]["dy_px"], -36);
        for (before, after) in [
            (&initial, &initial),
            (&final_frame, &initial),
            (&initial, &STANDARD.encode(ANNOTATED)),
            (&initial, &String::from("invalid")),
        ] {
            let mut data = json!({"ok":true,"input_posted":true});
            record(drag, before, after, &mut data).await;
            assert!(data.get("verified").is_none());
            assert_eq!(data["screen_unchanged"] == true, before == after);
        }
        let mut failure = json!({"ok":false,"input_posted":true});
        record(drag, &initial, &final_frame, &mut failure).await;
        assert!(failure.get("verified").is_none());
    }
    #[test]
    fn only_isolated_destination_drags_can_be_compared() {
        let d = json!({"op":"drag","x":2,"y":15,"to_x":2,"to_y":5});
        let batch = |ops: Value| Drag::from_call("action", &json!({"commands":ops}));
        assert!(batch(json!([d,{"op":"get_screen"}])).is_some());
        assert!(batch(json!([d,{"op":"click"}])).is_none());
        assert!(batch(json!([d, d])).is_none());
        let down = json!({"op":"drag","x":2,"y":15});
        let movement = json!({"op":"move","x":2,"y":5});
        assert!(batch(json!([down, movement])).is_none());
        assert!(batch(json!([down, movement, {"op":"release","button":"right"}])).is_none());
        let gesture =
            batch(json!([down, movement, {"op":"release"}, {"op":"get_screen"}])).unwrap();
        assert_eq!(
            (gesture.x, gesture.y, gesture.to_x, gesture.to_y),
            (2, 15, 2, 5)
        );
    }
}
