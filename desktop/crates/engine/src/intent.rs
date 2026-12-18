//! A small English command grammar for the latency-critical path. Start at
//! the beginning of the utterance and stop at the first unknown clause. Never
//! search arbitrary text for embedded commands.
use rt_protocol::{Action, App, Layout};

#[derive(Default, Debug)]
pub(crate) struct Intent {
    pub actions: Vec<Action>,
    /// Prefix ending at an explicit clause boundary. The last hypothesis
    /// must independently agree on the actions before they can be dispatched.
    pub settled: usize,
    pub complete: bool,
}

pub(crate) fn is_stop(text: &str) -> bool {
    let text = text.trim_end_matches(['.', '!', '?', ',']).trim();
    [
        "stop",
        "cancel",
        "stop now",
        "stop everything",
        "never mind",
        "nevermind",
    ]
    .iter()
    .any(|phrase| text.eq_ignore_ascii_case(phrase))
}

pub(super) fn app(word: &str) -> Option<App> {
    Some(match word {
        "editor" | "textedit" | "xedit" => App::Editor,
        "browser" | "safari" | "chromium" => App::Browser,
        "notes" | "note" | "notepad" => App::Notes,
        "calculator" => App::Calculator,
        "finder" | "files" => App::Files,
        "terminal" => App::Terminal,
        _ => return None,
    })
}

// Match a fixed command prefix in the original text. Never reparse dictated
// payload as commands, and preserve its exact case, punctuation and spacing.
fn dictation(text: &str, voice: bool) -> Option<(App, &str)> {
    let (verb, rest) = text.split_once(char::is_whitespace)?;
    // Acoustically confusable "tight in Notes" remains final-only and
    // always goes to the same explicit review as "type in Notes".
    if !(verb.eq_ignore_ascii_case("type")
        || verb.eq_ignore_ascii_case("write")
        || (voice && verb.eq_ignore_ascii_case("tight")))
    {
        return None;
    }
    let (preposition, rest) = rest.trim_start().split_once(char::is_whitespace)?;
    if !preposition.eq_ignore_ascii_case("in") && !preposition.eq_ignore_ascii_case("into") {
        return None;
    }
    let (target, payload) = rest.trim_start().split_once(char::is_whitespace)?;
    let app = app(&target
        .trim_end_matches([':', ',', '.'])
        .to_ascii_lowercase())?;
    if !matches!(app, App::Editor | App::Notes) {
        return None;
    }
    let payload = payload.trim_start();
    (!payload.is_empty()).then_some((app, payload))
}

/// Veto desktop commands on reported speech, negation or ambiguity.
/// Check every lowercase token after stripping polite request prefixes.
/// Explicitly reviewed dictation payloads are literal and bypass this test.
pub fn blocks_command(token: &str) -> bool {
    token
        .split(|c: char| !c.is_alphanumeric() && !matches!(c, '\'' | '’'))
        .any(|word| {
            word.starts_with(['\'', '’'])
                || word.ends_with("n't")
                || word.ends_with("n’t")
                || matches!(
                    word,
                    "no" | "not"
                        | "dont"
                        | "cannot"
                        | "cant"
                        | "never"
                        | "stop"
                        | "cancel"
                        | "avoid"
                        | "wait"
                        | "until"
                        | "hold"
                        | "unless"
                        | "if"
                        | "maybe"
                        | "perhaps"
                        | "would"
                        | "might"
                        | "example"
                        | "quote"
                        | "quoted"
                        | "say"
                        | "said"
                        | "says"
                        | "hypothetically"
                        | "pretend"
                        | "imagine"
                        | "how"
                        | "tutorial"
                        | "explain"
                        | "instead"
                        | "except"
                        | "or"
                        | "but"
                        | "later"
                        | "before"
                        | "after"
                        | "when"
                        | "without"
                        | "only"
                )
        })
}

pub(crate) fn parse(text: &str, is_final: bool, voice: bool) -> Intent {
    let mut intent = grammar(text, is_final, voice);
    // Statistical inference has no authority during speech. Keep the
    // current command's exact grammar and any existing clause queue intact.
    if is_final && !intent.complete && intent.actions.is_empty() {
        if let Some(action) = super::classifier::predict(text) {
            intent.actions.push(action);
            intent.complete = true;
        }
    }
    intent
}

fn grammar(text: &str, is_final: bool, voice: bool) -> Intent {
    let mut result = Intent::default();
    if let Some((app, payload)) = dictation(text, voice) {
        // Keep dictation out of speculative planner requests and previews.
        result.complete = true;
        if is_final {
            result.actions.push(Action::TypeText {
                app,
                text: payload.to_owned(),
            });
        }
        return result;
    }
    // Most hypotheses are ordinary conversation. Reject those before
    // normalizing or allocating a word list for the full transcript.
    let first = text
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_end_matches(['.', '!', '?', ',']);
    if ![
        "please", "can", "could", "would", "describe", "show", "what", "what's", "what’s", "list",
        "switch", "open", "launch", "focus", "snap", "move", "put", "maximize",
    ]
    .iter()
    .any(|word| first.eq_ignore_ascii_case(word))
    {
        return result;
    }
    if text.contains(['"', '“', '”', '‘', '«', '»', '`', '|']) {
        return result;
    }

    let normalized = text
        .to_ascii_lowercase()
        .replace([',', '.', ';', '!', '?'], " | ");
    let tokens: Vec<_> = normalized.split_whitespace().collect();
    let mut words = tokens.as_slice();
    if let ["please", rest @ ..] | ["can" | "could" | "would", "you", rest @ ..] = words {
        words = rest;
    }
    if let ["please", rest @ ..] = words {
        words = rest;
    }
    if let Some(rest) = words.strip_suffix(&["|"]) {
        words = rest;
    }
    if matches!(
        words,
        ["describe" | "show", "desktop"]
            | ["describe" | "show", "the" | "my", "desktop"]
            | ["what's" | "what’s", "open"]
            | ["what", "is", "open"]
            | ["list", "windows"]
    ) {
        result.complete = true;
        result.actions.push(Action::DescribeDesktop);
        return result;
    }
    if words.iter().copied().any(blocks_command) {
        return result;
    }

    let mut previous_app = None;
    let mut confirm_previous = false;
    // Bound work even when many layout revisions collapse to one action.
    for _ in 0..super::MAX_ACTIONS {
        if words.is_empty() || result.actions.len() >= super::MAX_ACTIONS {
            break;
        }
        let (verb, tail) = match words {
            ["switch", "to", rest @ ..] => ("focus", rest),
            [verb @ ("open" | "launch" | "focus" | "snap" | "move" | "put" | "maximize"), rest @ ..] => {
                (*verb, rest)
            }
            _ => break,
        };
        words = tail;
        let mut opening = matches!(verb, "open" | "launch");
        if let [article @ ("a" | "an" | "the" | "my"), rest @ ..] = words {
            // In speech, "the" and "a" are easy to confuse. Never use an
            // inferred article as permission to launch another application.
            opening |= !voice && verb == "put" && matches!(*article, "a" | "an");
            words = rest;
        }
        if let ["text", "editor", ..] | ["web", "browser", ..] = words {
            words = &words[1..];
        }
        let Some((name, rest)) = words.split_first() else {
            break;
        };
        let Some(target) = (if *name == "it" && !opening {
            previous_app
        } else {
            app(name)
        }) else {
            break;
        };
        let mut rest = rest;
        if let ["window", tail @ ..] = rest {
            rest = tail;
        }
        let (layout, tail) = match rest {
            ["on" | "to", "the", side, tail @ ..]
            | ["on" | "to", side, tail @ ..]
            | [side, tail @ ..]
                if matches!(*side, "left" | "right") =>
            {
                (
                    Some(if *side == "left" {
                        Layout::Left
                    } else {
                        Layout::Right
                    }),
                    tail,
                )
            }
            ["maximized", tail @ ..] => (Some(Layout::Maximize), tail),
            _ if verb == "maximize" => (Some(Layout::Maximize), rest),
            _ => (None, rest),
        };
        let tail = if layout.is_some() {
            tail.strip_prefix(&["half"]).unwrap_or(tail)
        } else {
            tail
        };
        // A known app can be previewed while its layout is still arriving.
        // It cannot run until the clause has a recognized end.
        let prefix_len = result.actions.len();
        if opening {
            result.actions.push(Action::OpenApp { app: target });
        } else if verb == "focus" {
            result.actions.push(Action::FocusApp { app: target });
        } else if layout.is_none() {
            break;
        }
        if confirm_previous {
            result.settled = prefix_len;
        }
        if let Some(layout) = layout {
            // The newest instruction wins. An earlier dispatch, if any, can
            // still be corrected by snapping the same app in the other direction.
            if let Some(index) = result.actions.iter().position(
                |action| matches!(action, Action::SnapWindow { app, .. } if *app == target),
            ) {
                result.actions.remove(index);
                if index < result.settled {
                    result.settled -= 1;
                }
            }
            result.actions.push(Action::SnapWindow {
                app: target,
                layout,
            });
        }
        previous_app = Some(target);
        if tail.is_empty() {
            result.complete = true;
            break;
        }
        if !matches!(tail[0], "|" | "and" | "then" | "while" | "actually") {
            // No boundary. "Open notes about ..." is not "open Notes".
            if !matches!(tail, ["on" | "to"] | ["on" | "to", "the"]) {
                result.actions.truncate(result.settled);
            }
            break;
        }
        // ASR inserts punctuation before unfinished words, including the
        // start of a correction. Without a spoken connector, wait for the
        // next clause to resolve to an action before settling this one.
        words = tail;
        let mut connector = false;
        while let [word @ ("|" | "and" | "then" | "actually"), rest @ ..] = words {
            connector |= matches!(*word, "and" | "then");
            words = rest;
        }
        let while_clause = words.first() == Some(&"while");
        confirm_previous = false;
        if !tail.contains(&"actually") {
            if voice && !connector && !while_clause {
                confirm_previous = true;
            } else if voice
                && !is_final
                && layout.is_some()
                && (tail.contains(&"|") || tokens.last() == Some(&"|"))
                && tail
                    .iter()
                    .all(|w| matches!(*w, "|" | "and" | "then" | "while"))
            {
                // A detached "and..." can turn into a correction. Keep
                // the last snap provisional without delaying a launch.
                result.settled = result.actions.len() - 1;
            } else {
                result.settled = result.actions.len();
            }
        }
        if while_clause {
            break;
        }
    }
    result
}
