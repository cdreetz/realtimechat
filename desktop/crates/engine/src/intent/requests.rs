//! Final-only capabilities. Detection can withhold an incomplete or invalid
//! request. Only an entire command may authorize an action.
use super::{native_window, veto, Intent, Question};
use rt_protocol::{Action, ChromeMode, Corner};

fn polite<'a, 'b>(words: &'a [&'b str]) -> &'a [&'b str] {
    let words = match words {
        ["can" | "could" | "would" | "will", "you", rest @ ..] => rest,
        _ => words,
    };
    let words = match words {
        ["please", ",", rest @ ..] | ["please", rest @ ..] => rest,
        _ => words,
    };
    match words {
        [rest @ .., ",", "please"] | [rest @ .., "please"] => rest,
        _ => words,
    }
}

// Keep voice greetings out of the window-control, file and screen grammars.
fn chrome_words<'a, 'b>(words: &'a [&'b str]) -> &'a [&'b str] {
    let words = match words {
        ["hey" | "okay" | "ok", ",", rest @ ..] | ["hey" | "okay" | "ok", rest @ ..] => rest,
        _ => words,
    };
    let words = match words {
        ["please", ",", rest @ ..] | ["please", rest @ ..] => rest,
        _ => words,
    };
    polite(words)
}

fn chrome_name<'a, 'b>(words: &'a [&'b str]) -> Option<&'a [&'b str]> {
    let words = words.strip_prefix(&["google"]).unwrap_or(words);
    let rest = words.strip_prefix(&["chrome"])?;
    Some(rest.strip_prefix(&["browser"]).unwrap_or(rest))
}

fn chrome_windows<'a, 'b>(words: &'a [&'b str], noun: &'static str) -> Option<&'a [&'b str]> {
    match words {
        [window, "in" | "of", name @ ..] if *window == noun => chrome_name(name),
        _ => chrome_name(words)?.strip_prefix(&[noun]),
    }
}

fn chrome(words: &[&str]) -> Option<ChromeMode> {
    // This exact trailing reassurance never conditions the operation on
    // browser state. All other "if" clauses and corrections remain vetoed.
    let words = match words {
        [cmd @ .., "even", "if", "it" | "chrome", "is", "already", "open" | "running"]
        | [cmd @ .., "even", "if", "it's" | "chrome's", "already", "open" | "running"]
        | [cmd @ .., "even", "if", "google", "chrome", "is", "already", "open" | "running"] => {
            cmd.strip_suffix(&[","]).unwrap_or(cmd)
        }
        _ => words,
    };
    if veto(words) {
        return None;
    }
    let words = match words {
        ["open" | "launch" | "start", "up", rest @ ..]
        | ["open" | "launch" | "start", rest @ ..] => rest,
        _ => return None,
    };
    let words = words.strip_prefix(&["the"]).unwrap_or(words);
    if let Some(rest) = chrome_name(words) {
        return match rest {
            [] => Some(ChromeMode::Open),
            ["in", "a", "new" | "fresh", "window"] | ["in", "new" | "another", "window"] => {
                Some(ChromeMode::NewWindow)
            }
            _ => None,
        };
    }
    if let ["a", "new" | "fresh" | "brand-new", rest @ ..]
    | ["a", "brand", "new", rest @ ..]
    | ["new" | "another" | "fresh", rest @ ..] = words
    {
        return chrome_windows(rest, "window")?
            .is_empty()
            .then_some(ChromeMode::NewWindow);
    }
    let rest = match words {
        ["two" | "2", rest @ ..] | ["a", "pair", "of", rest @ ..] => rest,
        _ => return None,
    };
    let rest = rest.strip_prefix(&["new"]).unwrap_or(rest);
    if let ["side-by-side", pair @ ..] | ["side", "by", "side", pair @ ..] = rest {
        return chrome_windows(pair, "windows")?
            .is_empty()
            .then_some(ChromeMode::Pair);
    }
    let rest = chrome_windows(rest, "windows")?;
    let rest = rest.strip_prefix(&[","]).unwrap_or(rest);
    let layout = match rest {
        ["and", "then", "put" | "place" | "arrange" | "tile", rest @ ..]
        | ["and" | "then", "put" | "place" | "arrange" | "tile", rest @ ..] => rest,
        _ => rest,
    };
    let layout = layout.strip_prefix(&["them"]).unwrap_or(layout);
    let tiled = match layout {
        ["side", "by", "side", tail @ ..]
        | ["side-by-side", tail @ ..]
        | ["next", "to", "each", "other", tail @ ..] => {
            matches!(
                tail,
                [] | ["on", "the" | "my", "screen" | "display" | "monitor"]
            )
        }
        ["one", "on", "each" | "either", "side", tail @ ..] => screen_tail(tail),
        ["one", rest @ ..] => {
            let and = rest.iter().position(|word| *word == "and")?;
            let first = rest[..and].strip_suffix(&[","]).unwrap_or(&rest[..and]);
            let second = match &rest[and + 1..] {
                ["one", tail @ ..] | ["the", "other", tail @ ..] => tail,
                _ => return None,
            };
            side(first, "left") && side(second, "right")
                || side(first, "right") && side(second, "left")
        }
        _ => false,
    };
    tiled.then_some(ChromeMode::Pair)
}

fn side(words: &[&str], direction: &str) -> bool {
    let words = words.strip_prefix(&["on"]).unwrap_or(words);
    let words = words.strip_prefix(&["the"]).unwrap_or(words);
    let Some(tail) = words.strip_prefix(&[direction]) else {
        return false;
    };
    screen_tail(tail.strip_prefix(&["side"]).unwrap_or(tail))
}

fn screen_tail(tail: &[&str]) -> bool {
    matches!(
        tail,
        [] | [
            "of",
            "the" | "my",
            "view" | "screen" | "display" | "monitor"
        ]
    )
}

fn corner(words: &[&str]) -> Option<Corner> {
    let words = match words {
        ["on" | "at" | "in", rest @ ..] => rest,
        _ => words,
    };
    let words = words.strip_prefix(&["the"]).unwrap_or(words);
    let words = words.strip_suffix(&["corner"]).unwrap_or(words);
    Some(match words {
        ["top" | "upper", "left"] | ["top-left" | "upper-left"] => Corner::TopLeft,
        ["top" | "upper", "right"] | ["top-right" | "upper-right"] => Corner::TopRight,
        ["bottom" | "lower", "left"] | ["bottom-left" | "lower-left"] => Corner::BottomLeft,
        ["bottom" | "lower", "right"] | ["bottom-right" | "lower-right"] => Corner::BottomRight,
        _ => return None,
    })
}

fn desktop_file(words: &[&str]) -> Option<Corner> {
    let ["open", rest @ ..] = words else {
        return None;
    };
    let words = rest.strip_prefix(&["the"]).unwrap_or(rest);
    match words {
        ["desktop", "file", location @ ..]
        | [location @ .., "desktop", "file"]
        | [location @ .., "file", "on", "my" | "the", "desktop"]
        | ["file", "on", "my" | "the", "desktop", location @ ..]
        | ["file", location @ .., "of" | "on", "my" | "the", "desktop"]
        | ["file", location @ .., "of" | "on", "desktop"] => corner(location),
        _ => None,
    }
}

fn visual(words: &[&str]) -> bool {
    let words = words
        .strip_suffix(&["right", "now"])
        .or_else(|| words.strip_suffix(&["now"]))
        .unwrap_or(words);
    let words = words.strip_prefix(&["tell", "me"]).unwrap_or(words);
    matches!(
        words,
        ["what", "am", "i", "looking", "at"]
            | ["what", "does", "this", "say"]
            | ["describe" | "read", "my" | "the", "screen"]
            | ["look", "at", "my" | "the", "screen"]
            | ["what's", "on", "my" | "the", "screen"]
            | ["what", "is", "on", "my" | "the", "screen"]
            | [
                "what",
                "can" | "do",
                "you",
                "see",
                "on",
                "my" | "the",
                "screen"
            ]
            | ["describe" | "read", "what's", "on", "my" | "the", "screen"]
            | [
                "describe" | "read",
                "what",
                "is",
                "on",
                "my" | "the",
                "screen"
            ]
            | [
                "what",
                "does",
                "the",
                "text" | "message" | "error",
                "on",
                "my" | "the",
                "screen",
                "say"
            ]
    )
}

fn prefix(words: &[&str]) -> bool {
    if let ["open" | "launch" | "start", tail @ ..] = words {
        return tail.iter().all(|w| {
            matches!(
                *w,
                "up" | "the"
                    | "a"
                    | "new"
                    | "google"
                    | "two"
                    | "2"
                    | "window"
                    | "windows"
                    | "in"
                    | "desktop"
                    | "top"
                    | "bottom"
                    | "upper"
                    | "lower"
                    | "right"
                    | "left"
                    | "top-right"
                    | "top-left"
                    | "bottom-left"
                    | "bottom-right"
            )
        });
    }
    matches!(
        words,
        [] | ["describe" | "read" | "look" | "what" | "what's" | "go" | "switch"]
            | ["go" | "switch", "to", "mac"]
            | ["what", "am" | "does"]
            | ["what", "am", "i"]
            | ["what", "am", "i", "looking"]
            | ["what", "does", "this" | "the"]
            | ["what", "does", "the", "text" | "message" | "error", ..]
            | ["what's", "on"]
            | ["what's", "on", "my" | "the"]
            | ["what", "is", "on"]
            | ["what", "is", "on", "my" | "the"]
            | ["what", "can" | "do", "you"]
            | ["what", "can" | "do", "you", "see", ..]
            | ["describe" | "read", "my" | "the"]
            | ["describe" | "read", "what's" | "what", ..]
            | ["look", "at"]
            | ["look", "at", "my" | "the"]
            | ["tell", "me", "what" | "what's"]
            | [
                "tell",
                "me",
                "what" | "what's",
                "am" | "is" | "does" | "on",
                ..
            ]
    )
}

fn held(question: Question, action: Option<Action>, is_final: bool) -> Intent {
    let mut intent = Intent {
        complete: true,
        ..Intent::default()
    };
    if is_final {
        if let Some(action) = action {
            intent.actions.push(action);
        } else {
            intent.question = Some(question);
        }
    }
    intent
}

pub(super) fn parse(text: &str, is_final: bool) -> Option<Intent> {
    let mut normalized = text.to_ascii_lowercase();
    if normalized.contains('’') {
        normalized = normalized.replace('’', "'");
    }
    if normalized.contains(',') {
        normalized = normalized.replace(',', " , ");
    }
    let normalized = normalized
        .strip_suffix(['.', '!', '?'])
        .unwrap_or(&normalized);
    let tokens: Vec<_> = normalized.split_whitespace().collect();
    let words = polite(&tokens);
    let spoken = chrome_words(&tokens);
    // This loose scan can only block execution. Do not strip quotes,
    // arbitrary punctuation or clause boundaries from a real command.
    let mut has_chrome = false;
    let mut has_open = false;
    let mut has_file = false;
    let mut minimize = false;
    let mut workspace = false;
    let mut chrome_command = false;
    for word in normalized.split(|c: char| !c.is_alphanumeric()) {
        match word {
            "chrome" => has_chrome = true,
            "open" => has_open = true,
            "file" => has_file = true,
            "minimize" | "minimise" | "min" => minimize = true,
            "desktop" | "desktops" | "space" | "spaces" | "workspace" | "workspaces" => {
                workspace = true
            }
            "new" | "launch" | "start" | "create" | "put" | "move" | "arrange" | "switch"
            | "focus" | "bring" | "maximize" | "snap" | "press" | "click" => chrome_command = true,
            _ => {}
        }
    }
    if (minimize
        && (has_chrome
            || words.iter().any(|w| {
                matches!(
                    *w,
                    "windows" | "window" | "apps" | "app" | "applications" | "everything"
                )
            })))
        || (has_chrome && workspace && (has_open || chrome_command))
        || (!is_final
            && matches!(
                spoken,
                ["minimize" | "minimise" | "min", ..]
                    | ["go" | "switch"]
                    | ["go" | "switch", "to", "mac" | "the" | "my"]
                    | ["go" | "switch", "to"]
            ))
        || matches!(
            spoken,
            ["go" | "switch", "to", "desktop" | "space" | "workspace", ..]
                | [
                    "go" | "switch",
                    "to",
                    "mac" | "the" | "my",
                    "desktop" | "space" | "workspace",
                    ..
                ]
                | ["switch", "spaces", ..]
        )
    {
        return Some(held(Question::Workspaces, None, is_final));
    }
    if has_chrome && (has_open || chrome_command) {
        let action = if is_final && !text.chars().any(char::is_control) {
            chrome(spoken)
                .map(|mode| Action::Chrome { mode })
                .or_else(|| {
                    if veto(words) {
                        return None;
                    }
                    native_window(words).filter(|action| {
                        matches!(
                            action, Action::FocusWindow { target } | Action::PlaceWindow { target, .. }
                                if matches!(target.as_str(), "chrome" | "google chrome")
                        )
                    })
                })
        } else {
            None
        };
        return Some(held(Question::Chrome, action, is_final));
    }
    if has_file && has_open && !matches!(words, ["click" | "press", ..]) {
        let action = desktop_file(words).map(|corner| Action::DesktopFile { corner });
        return Some(held(Question::DesktopFile, action, is_final));
    }
    if visual(words) {
        return Some(held(
            Question::Screen,
            is_final.then(|| Action::Look {
                question: text.to_owned(),
            }),
            is_final,
        ));
    }
    if (!is_final && (prefix(words) || matches!(spoken, [] | ["can" | "could" | "would" | "will"])))
        || matches!(
            words,
            ["what", "am", "i", "looking", "at", ..]
                | ["what", "does", "this", "say", ..]
                | ["describe" | "read", "my" | "the", "screen", ..]
                | ["what's", "on", "my" | "the", "screen", ..]
                | ["what", "is", "on", "my" | "the", "screen", ..]
        )
    {
        return Some(held(Question::Screen, None, is_final));
    }
    None
}
