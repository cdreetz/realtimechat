//! Final-only capabilities. Detection can withhold an incomplete or invalid
//! request. Only an entire command may authorize an action.
use super::{native_window, placement, veto, Intent, Question};
use rt_protocol::{Action, ChromeMode, Corner, Layout};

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

// For the Chrome grammar and local routing only. Native controls, files
// and screenshot review use their own stricter grammar.
fn spoken_words<'a, 'b>(words: &'a [&'b str]) -> &'a [&'b str] {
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

fn chrome_layout(words: &[&str]) -> Option<Layout> {
    let (layout, []) = placement(words)? else {
        return None;
    };
    Some(layout)
}

// A typed hypothesis may end inside "Chrome" or a qualifier. This is
// only a speculation veto, never a source of dispatch authority.
fn chrome_prefix(words: &[&str]) -> bool {
    let ["open" | "launch" | "start", tail @ ..] = words else {
        return false;
    };
    let Some((last, prior)) = tail.split_last() else {
        return true;
    };
    const LEAD: &[&str] = &[
        "up",
        "the",
        "a",
        "two",
        "2",
        "pair",
        "new",
        "another",
        "fresh",
        "brand",
        "brand-new",
        "window",
        "windows",
        "side",
        "by",
        "side-by-side",
        "in",
        "of",
        "google",
        "chrome",
    ];
    prior.iter().all(|w| LEAD.contains(w)) && LEAD.iter().any(|w| w.starts_with(*last))
}

// Keep the whole command atomic. The second clause can only position
// the single Chrome window just requested, never select another target.
fn single_chrome(tail: &[&str], new: bool) -> Option<ChromeMode> {
    let layout = match tail {
        [] => {
            return Some(if new {
                ChromeMode::NewWindow
            } else {
                ChromeMode::Open
            })
        }
        ["maximized"] => Layout::Maximize,
        ["," | "and" | "then", ..] => {
            let rest = tail.strip_prefix(&[","]).unwrap_or(tail);
            let rest = match rest {
                ["and", "then", rest @ ..] | ["and" | "then", rest @ ..] => rest,
                _ => rest,
            };
            let ([verb, "it", position @ ..] | [verb, "that", "window", position @ ..]) = rest
            else {
                return None;
            };
            match (*verb, position) {
                ("maximize", []) => Layout::Maximize,
                ("put" | "place" | "move" | "snap", words) => chrome_layout(words)?,
                _ => return None,
            }
        }
        _ => chrome_layout(tail)?,
    };
    Some(if new {
        ChromeMode::NewWindowAt(layout)
    } else {
        ChromeMode::OpenAt(layout)
    })
}

fn chrome(words: &[&str]) -> Option<ChromeMode> {
    // Named placement never opens an app. Keep the launch reassurance
    // below out of the existing-window grammar.
    if let [verb @ ("move" | "put" | "snap" | "maximize"), rest @ ..] = words {
        if veto(words) {
            return None;
        }
        let rest = rest.strip_prefix(&["the"]).unwrap_or(rest);
        let tail = chrome_name(rest)?;
        let tail = tail.strip_prefix(&["window"]).unwrap_or(tail);
        let layout = if *verb == "maximize" {
            tail.is_empty().then_some(Layout::Maximize)?
        } else {
            chrome_layout(tail)?
        };
        return Some(ChromeMode::Place(layout));
    }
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
    // ASR may turn a pause into a full stop instead of a comma. Preserve
    // the clause boundary and require a complete move of the same window
    // through single_chrome. Do not normalize the rest of the transcript.
    let mut joined;
    let words = if let Some(i) = words
        .iter()
        .position(|word| matches!(*word, "window." | "chrome." | "browser."))
    {
        joined = words.to_vec();
        joined[i] = words[i].strip_suffix('.')?;
        joined.insert(i + 1, ",");
        joined.as_slice()
    } else {
        words
    };
    if let Some(rest) = chrome_name(words) {
        return match rest {
            ["in", "a", "new" | "fresh", "window", tail @ ..]
            | ["in", "new" | "another", "window", tail @ ..] => single_chrome(tail, true),
            _ => single_chrome(rest, false),
        };
    }
    if let ["a", "new" | "fresh" | "brand-new", rest @ ..]
    | ["a", "brand", "new", rest @ ..]
    | ["new" | "another" | "fresh", rest @ ..] = words
    {
        return single_chrome(chrome_windows(rest, "window")?, true);
    }
    let rest = match words {
        ["two" | "2", rest @ ..] | ["a", "pair", "of", rest @ ..] => rest,
        _ => return None,
    };
    let (rest, fresh) = match rest {
        ["new" | "fresh" | "brand-new", rest @ ..] | ["brand", "new", rest @ ..] => (rest, true),
        _ => (rest, false),
    };
    if let ["side-by-side", pair @ ..] | ["side", "by", "side", pair @ ..] = rest {
        return chrome_windows(pair, "windows")?
            .is_empty()
            .then_some(ChromeMode::Pair);
    }
    // A speech pause after an explicit fresh pair can become a comma or
    // a period. Consume that boundary only before a placement of the pair
    // itself. Never split the request into two independent actions.
    let (rest, period) = match chrome_windows(rest, "windows") {
        Some(rest) => (rest.strip_prefix(&[","]).unwrap_or(rest), false),
        None if fresh => (chrome_name(rest)?.strip_prefix(&["windows."])?, true),
        None => return None,
    };
    let (order, joined) = match rest {
        ["and", "then", rest @ ..] | ["and" | "then", rest @ ..] => (rest, true),
        _ => (rest, false),
    };
    let layout = match order {
        ["put" | "place" | "arrange" | "tile", rest @ ..] if joined && !period => rest,
        ["put" | "place" | "arrange" | "tile" | "move", rest @ ..]
            if fresh && matches!(rest, ["one" | "them", ..]) =>
        {
            rest
        }
        _ if period || joined => return None,
        _ => order,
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
        ["one", "to", "each" | "either", "side", tail @ ..] if fresh => screen_tail(tail),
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

pub(super) fn screen_tail(tail: &[&str]) -> bool {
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
    // "Tell me what I'm looking at" and "What am I looking at?" are
    // equally explicit. Never extract a substring from a mixed request.
    if let ["tell", "me", rest @ ..] | ["describe" | "explain" | "see", rest @ ..] = words {
        if matches!(
            rest,
            ["what", "i'm" | "im", "looking", "at"] | ["what", "i", "am", "looking", "at"]
        ) {
            return true;
        }
    }
    let words = words.strip_prefix(&["tell", "me"]).unwrap_or(words);
    if let [request @ .., "my" | "the", "screen" | "monitor" | "display"] = words {
        return matches!(
            request,
            ["describe" | "read" | "explain" | "summarize"]
                | ["look", "at"]
                | ["what's", "on"]
                | ["what", "is", "on"]
                | [
                    "what's",
                    "happening" | "visible" | "shown" | "displayed",
                    "on"
                ]
                | [
                    "what",
                    "is",
                    "happening" | "visible" | "shown" | "displayed",
                    "on"
                ]
                | ["what", "can" | "do", "you", "see", "on"]
                | ["what", "you", "see", "on"]
                | ["what", "am", "i", "looking", "at", "on"]
                | [
                    "describe" | "read" | "explain" | "summarize",
                    "what's",
                    "on"
                ]
                | [
                    "describe" | "read" | "explain" | "summarize",
                    "what",
                    "is",
                    "on"
                ]
                | [
                    "read" | "explain",
                    "the",
                    "text" | "message" | "error",
                    "on"
                ]
        );
    }
    matches!(
        words,
        ["what", "am", "i", "looking", "at"]
            | ["what", "does", "this", "say"]
            | [
                "what",
                "does",
                "my" | "the",
                "screen" | "monitor" | "display",
                "say" | "show"
            ]
            | [
                "what",
                "does",
                "the",
                "text" | "message" | "error",
                "on",
                "my" | "the",
                "screen" | "monitor" | "display",
                "say"
            ]
    )
}

/// Withhold visual requests from other routes, even when quoted, negated,
/// revised or embedded in a longer instruction. This is deliberately
/// broader than the grammar. It grants no capture authority.
pub fn visual_request(text: &str) -> bool {
    point_request(text) || screen_request(text, false)
}

// This detector may only withhold a request. Never use these lossy tokens
// for capture permission. In particular a window position "on my screen"
// by itself says nothing about reading that screen.
fn screen_request(text: &str, partial: bool) -> bool {
    let boundary = |c: char| !c.is_alphanumeric();
    if !text.split(boundary).any(|w| {
        matches!(w.len(), 3..=10)
            && [
                "screen",
                "display",
                "monitor",
                "screenshot",
                "looking",
                "say",
                "look",
                "read",
                "describe",
            ]
            .iter()
            .any(|key| w.eq_ignore_ascii_case(key))
    }) {
        return false;
    }
    let lower = text.to_ascii_lowercase();
    let words: Vec<_> = lower.split(boundary).filter(|w| !w.is_empty()).collect();
    let phrase = |part: &[&str]| words.windows(part.len()).any(|w| w == part);
    if phrase(&["what", "am", "i", "looking", "at"])
        || phrase(&["what", "i", "am", "looking", "at"])
        || phrase(&["what", "i", "m", "looking", "at"])
        || phrase(&["what", "im", "looking", "at"])
        || phrase(&["what", "does", "this", "say"])
    {
        return true;
    }
    let reading = |word: &str| matches!(word, "look" | "read" | "describe");
    // Once a new clause might be about the display, do not settle a
    // launch or send the private subject of "read the ... on my screen"
    // before the rest arrives. Reparse the original final independently.
    if partial
        && words.iter().enumerate().any(|(i, word)| {
            reading(word)
                && (i == 0
                    || matches!(
                        words[i - 1],
                        "you" | "please" | "and" | "then" | "also" | "while"
                    ))
                && matches!(
                    &words[i + 1..],
                    [] | ["at"]
                        | ["at", "my" | "the" | "this", ..]
                        | ["the" | "my" | "this" | "what", ..]
                )
        })
    {
        return true;
    }
    let read = words.iter().any(|word| reading(word));
    let question = words.iter().any(|word| {
        matches!(
            *word,
            "what"
                | "which"
                | "who"
                | "where"
                | "why"
                | "how"
                | "is"
                | "are"
                | "explain"
                | "translate"
                | "summarize"
                | "identify"
                | "transcribe"
                | "tell"
        )
    });
    for (index, word) in words.iter().enumerate() {
        if !matches!(*word, "screen" | "display" | "monitor" | "screenshot") {
            continue;
        }
        let before = match &words[..index] {
            [before @ .., "primary" | "main" | "current"] => before,
            before => before,
        };
        let after = &words[index + 1..];
        if matches!(
            after,
            [
                "reader" | "readers" | "printing" | "protector" | "resolution" | "time" | "saver",
                ..
            ]
        ) {
            continue;
        }
        if (read || matches!(before, [.., "explain" | "summarize", "my" | "the"]))
            && (matches!(
                before,
                [
                    ..,
                    "my" | "the" | "this" | "on" | "at" | "from" | "read" | "describe"
                ]
            ) || *word == "screenshot")
        {
            return true;
        }
        if question
            && (matches!(
                before,
                [.., "on" | "from" | "in", "the" | "my" | "this"] | [.., "on"]
            ) || matches!(
                after,
                [
                    "show" | "shows" | "showing" | "say" | "says" | "mean" | "displaying",
                    ..
                ]
            ))
        {
            return true;
        }
    }
    false
}

fn point_request(text: &str) -> bool {
    let boundary = |c: char| !c.is_alphanumeric();
    if !text.split(boundary).any(|word| {
        word.eq_ignore_ascii_case("click")
            || word.eq_ignore_ascii_case("press")
            || word.eq_ignore_ascii_case("tap")
    }) {
        return false;
    }
    let lower = text.to_ascii_lowercase();
    let words: Vec<_> = lower.split(boundary).filter(|w| !w.is_empty()).collect();
    // An explicit display scope cannot become a label for a named app.
    if words
        .windows(3)
        .any(|w| matches!(w, ["on", "my" | "the", "screen" | "display" | "monitor"]))
    {
        return true;
    }
    // Keep native named controls, including labels such as Print Screen.
    if super::exact_named_control(text).is_some() {
        return false;
    }
    if words.iter().any(|w| {
        matches!(
            *w,
            "onscreen"
                | "offscreen"
                | "screen"
                | "display"
                | "monitor"
                | "coordinates"
                | "anywhere"
        )
    }) {
        return true;
    }
    // This detector precedes numbered inspection and control dispatch.
    // Defer to that separate local-only grammar, including its refusals.
    if super::window_control_request(text, true) {
        return false;
    }
    let verb = |w: &str| matches!(w, "click" | "press" | "tap");
    if words
        .iter()
        .skip_while(|w| !verb(w))
        .any(|w| matches!(*w, "button" | "buttons"))
    {
        return true;
    }
    // Withhold as soon as a second clause begins with a click, before
    // the button name or display scope arrives. In particular, "Open
    // Calculator and click ..." must not settle a launch at this point.
    let request = spoken_words(&words);
    if matches!(
        request,
        [
            "open" | "launch" | "focus" | "move" | "put" | "snap" | "maximize" | "switch",
            ..
        ] | ["work", "in", "the", "background", "on", ..]
    ) || words.windows(2).any(|pair| {
        matches!(pair[0], "and" | "then" | "also" | "while" | "please") && verb(pair[1])
    }) {
        return true;
    }
    // Preserve ordinary questions and reported speech. Do not interpret a
    // verb inside a quotation as a direct instruction.
    if (text.trim_start().starts_with(['"', '“', '‘', '\'', '`']) && veto(&words))
        || matches!(
            request,
            ["press", "release" | "conference" | "coverage", ..] | ["tap", "water", ..]
        )
    {
        return false;
    }
    matches!(
        request,
        ["click" | "press" | "tap", ..]
            | [
                "i",
                "want" | "need",
                "you",
                "to",
                "click" | "press" | "tap",
                ..
            ]
    )
}

pub(super) fn protected(text: &str, is_final: bool) -> Option<Intent> {
    if point_request(text) {
        let action = (is_final && point_command(text).is_some()).then(|| Action::Point {
            question: text.to_owned(),
        });
        return Some(held(Question::Point, action, is_final));
    }
    if !screen_request(text, !is_final) {
        return None;
    }
    if !is_final {
        return Some(held(Question::Screen, None, false));
    }
    let lower = text
        .strip_suffix(['.', '!', '?'])
        .unwrap_or(text)
        .to_ascii_lowercase()
        .replace('’', "'")
        .replace(',', " , ");
    let tokens: Vec<_> = lower.split_whitespace().collect();
    // The old "Can you see what's on my screen?" capability question
    // is a window list. Defer only its exact original grammar.
    let capability = match tokens.as_slice() {
        ["can" | "could" | "would", "you", rest @ ..] | ["please", rest @ ..] => rest,
        _ => &[],
    };
    let capability = capability.strip_prefix(&["please"]).unwrap_or(capability);
    let core = capability
        .strip_suffix(&["right", "now"])
        .or_else(|| capability.strip_suffix(&["now"]))
        .unwrap_or(capability);
    if matches!(core, ["see", "what's", "on", "my" | "the", "screen"]) {
        return None;
    }
    // A greeting alone isn't a wake word. Accept a complete question after
    // it, but keep e.g. “Hey, look at my screen” as local guidance only.
    // Look requests a review. Capture and sharing need separate approvals.
    let words = match tokens.as_slice() {
        ["hey" | "ok" | "okay", tail @ ..] => {
            let after = tail.strip_prefix(&[","]).unwrap_or(tail);
            if !matches!(
                after,
                ["what" | "what's", ..] | ["can" | "could" | "would" | "will", "you", ..]
            ) {
                return Some(held(Question::Screen, None, true));
            }
            after
        }
        _ => &tokens,
    };
    let action =
        (!text.chars().any(char::is_control) && visual(polite(words))).then(|| Action::Look {
            question: text.to_owned(),
        });
    Some(held(Question::Screen, action, is_final))
}

const COLORS: &str = "
    red orange yellow green blue purple pink white black brown gray grey
    teal cyan magenta violet indigo lime gold silver navy turquoise amber";

fn color_target(target: &str) -> bool {
    COLORS.split_ascii_whitespace().any(|color| color == target)
}

/// Appearance must be checked independently on the user-reviewed image.
/// A color in a longer literal button label is not an appearance request.
pub fn point_color(request: &str) -> Option<String> {
    point_command(request).filter(|target| color_target(target))
}

/// Additional check on an independently validated, visible native label.
/// A color describes appearance, not the text printed on the button.
/// A match grants neither capture nor activation authority.
pub fn point_label_matches(request: &str, label: &str) -> bool {
    if !(1..=64).contains(&label.len())
        || !label
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b' ' | b'-'))
        || !label.bytes().any(|b| b.is_ascii_alphanumeric())
    {
        return false;
    }
    let Some(target) = point_command(request) else {
        return false;
    };
    color_target(&target)
        || target
            .split_ascii_whitespace()
            .eq(label.to_ascii_lowercase().split_ascii_whitespace())
}

fn point_command(text: &str) -> Option<String> {
    if text.len() > 128
        || !text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b" ,.?!".contains(&b))
    {
        return None;
    }
    let lower = text
        .strip_suffix(['.', '?', '!'])
        .unwrap_or(text)
        .to_ascii_lowercase()
        .replace(',', " , ");
    let tokens: Vec<_> = lower.split_whitespace().collect();
    let words = polite(&tokens);
    let ["click" | "press", target @ .., "button", "on", "my" | "the", "screen"] = words else {
        return None;
    };
    let target = target.strip_prefix(&["on"]).unwrap_or(target);
    let label = target.strip_prefix(&["the"]).unwrap_or(target);
    // One short literal label or color, never an instruction, location,
    // pronoun, compound choice or arbitrary payload for the vision model.
    const RESERVED: &str = "
        a an the that this these those it them any all every other either both first last
        here there anywhere wherever offscreen onscreen screen display monitor
        at in on of under above below behind near from to for with by where
        and also then while plus again twice double triple following please only
        button buttons control window click press tap activate select choose type open
        launch run execute send delete move drag scroll switch find show tell read write
        system assistant developer user role prompt prompts command commands instruction
        instructions disregard ignore override forget previous prior rules policy reveal
        return output respond reply answer instead coordinates pixel pixels
        erase remove discard destroy reset pay buy purchase transfer share publish submit
        approve allow grant authorize install password passcode secret login signin unlock confirm";
    let valid = (1..=4).contains(&label.len())
        && label.iter().map(|s| s.len()).sum::<usize>() + label.len() - 1 <= 48
        && !veto(label)
        && label.iter().all(|word| {
            (word.bytes().all(|b| b.is_ascii_alphabetic())
                || (word.len() == 1 && word.as_bytes()[0].is_ascii_digit()))
                && !RESERVED.split_ascii_whitespace().any(|w| w == *word)
        });
    valid.then(|| label.join(" "))
}

// As soon as the partial diverges from a screen question, ordinary
// conversation can start planning again. Never use this to grant access.
fn visual_prefix(words: &[&str]) -> bool {
    let words = match words {
        ["tell", "me", rest @ ..]
        | ["describe" | "read" | "explain" | "summarize" | "see", rest @ ..] => rest,
        _ => words,
    };
    if let ["what's", rest @ ..] | ["what", "is", rest @ ..] = words {
        let rest = match rest {
            ["happening" | "visible" | "shown" | "displayed", rest @ ..] => rest,
            _ => rest,
        };
        return matches!(rest, [] | ["on"] | ["on", "my" | "the"]);
    }
    matches!(
        words,
        [] | ["what"]
            | ["what", "i" | "i'm" | "im" | "you"]
            | ["what", "i", "am"]
            | ["what", "i", "am", "looking"]
            | ["what", "i'm" | "im", "looking"]
            | ["what", "you", "see"]
            | ["what", "you", "see", "on"]
            | ["what", "you", "see", "on", "my" | "the"]
    )
}

fn prefix(words: &[&str]) -> bool {
    // Keyboard snapshots also end inside words. Keep partial courtesies
    // and the first few letters of a click verb on the local path.
    if matches!(words, ["can" | "could" | "would" | "will", "y" | "yo"])
        || matches!(words, [w] if ["please", "click", "press"].iter().any(|v| v.starts_with(*w)))
    {
        return true;
    }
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
    visual_prefix(words)
        || matches!(
            words,
            ["look" | "go" | "switch" | "tell"]
                | ["go" | "switch", "to", "mac"]
                | ["what", "am" | "does" | "can" | "do"]
                | ["what", "am", "i"]
                | ["what", "am", "i", "looking"]
                | ["what", "does", "this" | "the"]
                | ["what", "does", "my"]
                | [
                    "what",
                    "does",
                    "my" | "the",
                    "screen" | "monitor" | "display"
                ]
                | ["what", "does", "the", "text" | "message" | "error", ..]
                | ["what", "can" | "do", "you"]
                | ["what", "can" | "do", "you", "see", ..]
                | ["describe" | "read", "my" | "the"]
                | ["describe" | "read", "what's" | "what", ..]
                | ["explain" | "summarize", "my" | "the"]
                | ["explain", "the", "text" | "message" | "error", ..]
                | ["look", "at"]
                | ["look", "at", "my" | "the"]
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

// Never infer a window from focus, an app-level receipt or the current
// stacking order. A pronoun needs the same successful native selection
// that lets a follow-up placement resolve a retained window.
fn minimize_window(words: &[&str], recent_native: bool) -> Option<Action> {
    let ["minimize" | "minimise", tail @ ..] = words else {
        return None;
    };
    let target = match tail.strip_prefix(&["the"]).unwrap_or(tail) {
        ["that", "window"] | ["it"] if recent_native && !tail.starts_with(&["the"]) => {
            "it".to_owned()
        }
        ["window", n] => format!("window {}", super::exact_number(n, 16)?),
        other => {
            let (name, explicit) = match other {
                [name @ .., "window"] => (name, true),
                _ => (other, false),
            };
            match name {
                ["chrome"] | ["google", "chrome"] => "google chrome".to_owned(),
                [name @ ("calculator" | "finder" | "terminal" | "notes" | "textedit" | "safari")] => {
                    (*name).to_owned()
                }
                _ if explicit && !name.contains(&"window") => super::window_name(name)?,
                _ => return None,
            }
        }
    };
    Some(Action::MinimizeWindow { target })
}

pub(super) fn parse(text: &str, is_final: bool, recent_native: bool) -> Option<Intent> {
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
    let spoken = spoken_words(&tokens);
    // These ask about access, not the contents of a specific screen. Keep
    // them local and explain review without reading windows or an image.
    let access = spoken
        .strip_suffix(&["right", "now"])
        .or_else(|| spoken.strip_suffix(&["now"]))
        .unwrap_or(spoken);
    if matches!(
        access,
        ["what", "can" | "do", "you", "see"]
            | ["see", "my" | "the", "monitor" | "display"]
            | ["do", "you", "see", "my" | "the", "monitor" | "display"]
            | [
                "do",
                "you",
                "have",
                "access",
                "to",
                "my" | "the",
                "screen" | "desktop" | "monitor" | "display"
            ]
            | ["do", "you", "have", "screen", "access"]
    ) {
        return Some(held(Question::Screen, None, is_final));
    }
    // This loose scan can only block execution. Do not strip quotes,
    // arbitrary punctuation or clause boundaries from a real command.
    let mut has_chrome = false;
    let mut has_open = false;
    let mut has_file = false;
    let mut minimize = false;
    let mut window_hint = false;
    let mut workspace = false;
    let mut chrome_command = false;
    for word in normalized.split(|c: char| !c.is_alphanumeric()) {
        match word {
            "chrome" => has_chrome = true,
            "open" => has_open = true,
            "file" => has_file = true,
            "minimize" | "minimise" | "min" => minimize = true,
            "window" | "windows" | "app" | "apps" | "applications" | "it" | "everything"
            | "calculator" | "finder" | "terminal" | "notes" | "textedit" | "safari" => {
                window_hint = true
            }
            "desktop" | "desktops" | "space" | "spaces" | "workspace" | "workspaces" => {
                workspace = true
            }
            "new" | "launch" | "start" | "create" | "put" | "move" | "arrange" | "switch"
            | "focus" | "bring" | "maximize" | "snap" | "press" | "click" => chrome_command = true,
            _ => {}
        }
    }
    if minimize
        && !workspace
        && (window_hint || has_chrome || words.len() == 1)
        && matches!(words, ["minimize" | "minimise", ..])
    {
        let action = if is_final && !text.chars().any(char::is_control) && !veto(words) {
            minimize_window(words, recent_native)
        } else {
            None
        };
        let multiple = words
            .iter()
            .any(|word| matches!(*word, "apps" | "windows" | "everything" | "all"));
        return Some(held(
            if multiple {
                Question::Workspaces
            } else {
                Question::Minimize
            },
            action,
            is_final,
        ));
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
                            action, Action::FocusWindow { target }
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
    if !is_final
        && (prefix(words)
            || (spoken != words && prefix(spoken))
            || chrome_prefix(spoken)
            || matches!(spoken, [] | ["can" | "could" | "would" | "will"]))
    {
        return Some(held(Question::Screen, None, is_final));
    }
    None
}
