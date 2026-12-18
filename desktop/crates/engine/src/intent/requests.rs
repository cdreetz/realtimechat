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

fn chrome(words: &[&str]) -> Option<ChromeMode> {
    let words = match words {
        ["open" | "launch" | "start", "up", rest @ ..]
        | ["open" | "launch" | "start", rest @ ..] => rest,
        _ => return None,
    };
    let words = words.strip_prefix(&["the"]).unwrap_or(words);
    if matches!(
        words,
        ["chrome"] | ["google", "chrome"] | ["chrome", "browser"] | ["google", "chrome", "browser"]
    ) {
        return Some(ChromeMode::Open);
    }
    let words = words.strip_prefix(&["a"]).unwrap_or(words);
    if matches!(
        words,
        ["new", "chrome", "window"]
            | ["new", "google", "chrome", "window"]
            | ["new", "window", "in", "chrome"]
            | ["new", "window", "in", "google", "chrome"]
    ) {
        return Some(ChromeMode::NewWindow);
    }
    let ["two" | "2", rest @ ..] = words else {
        return None;
    };
    let rest = rest.strip_prefix(&["new"]).unwrap_or(rest);
    let rest = match rest {
        ["chrome", "windows", rest @ ..]
        | ["google", "chrome", "windows", rest @ ..]
        | ["windows", "in", "chrome", rest @ ..]
        | ["windows", "in", "google", "chrome", rest @ ..] => rest,
        _ => return None,
    };
    let rest = rest.strip_prefix(&[","]).unwrap_or(rest);
    let layout = match rest {
        ["and" | "then", "put" | "place" | "arrange", rest @ ..] => rest,
        _ => rest,
    };
    matches!(
        layout,
        ["side", "by", "side"]
            | ["side-by-side"]
            | ["them", "side", "by", "side"]
            | ["them", "side-by-side"]
            | ["one", "on", "each", "side"]
            | [
                "one",
                "on",
                "each",
                "side",
                "of",
                "the" | "my",
                "view" | "screen" | "display"
            ]
            | ["one", "on", "the", "left", "and", "one", "on", "the", "right"]
    )
    .then_some(ChromeMode::Pair)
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
    // This loose scan can only block execution. Do not strip quotes,
    // arbitrary punctuation or clause boundaries from a real command.
    let mut has_chrome = false;
    let mut has_open = false;
    let mut has_file = false;
    let mut minimize = false;
    let mut chrome_command = false;
    for word in normalized.split(|c: char| !c.is_alphanumeric()) {
        match word {
            "chrome" => has_chrome = true,
            "open" => has_open = true,
            "file" => has_file = true,
            "minimize" | "minimise" | "min" => minimize = true,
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
        || matches!(
            words,
            ["go" | "switch", "to", "desktop" | "space", ..]
                | ["go" | "switch", "to", "mac", "desktop" | "space", ..]
                | ["switch", "spaces", ..]
        )
    {
        return Some(held(Question::Workspaces, None, is_final));
    }
    if has_chrome && (has_open || chrome_command) {
        let action = if is_final && !veto(words) {
            chrome(words)
                .map(|mode| Action::Chrome { mode })
                .or_else(|| {
                    native_window(words).filter(|action| matches!(
                    action, Action::FocusWindow { target } | Action::PlaceWindow { target, .. }
                        if matches!(target.as_str(), "chrome" | "google chrome")
                ))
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
    if (!is_final && prefix(words))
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
