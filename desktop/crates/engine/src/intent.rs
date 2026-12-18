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
    pub question: Option<Question>,
}

#[derive(Debug, Copy, Clone)]
pub(crate) enum Question {
    Help,
    Visibility,
    WhichApp,
}

/// Return only a canonical command, never arbitrary transcript text.
pub fn stop_phrase(text: &str) -> Option<&'static str> {
    let text = text.trim().trim_end_matches(['.', '!', '?', ',']).trim();
    [
        "stop",
        "cancel",
        "stop now",
        "stop everything",
        "never mind",
        "nevermind",
    ]
    .into_iter()
    .find(|phrase| text.eq_ignore_ascii_case(phrase))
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

pub(crate) fn parse(text: &str, is_final: bool, voice: bool, recent: Option<App>) -> Intent {
    let mut intent = grammar(text, is_final, voice, recent);
    // Quotes and ASR fillers can make a direct request fail the strict
    // grammar. Withhold that partial from the planner without ever using
    // the relaxed prefix to authorize a command or change a final.
    if !is_final && !intent.complete && intent.actions.is_empty() && control_prefix(text) {
        intent.complete = true;
    }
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

fn control_prefix(text: &str) -> bool {
    let one_of = |word: &str, choices: &[&str]| {
        choices
            .iter()
            .any(|choice| word.eq_ignore_ascii_case(choice))
    };
    // Scan from the start only. Ordinary questions containing a later
    // reference to a click should still be eligible for speculation.
    let mut words = text.split(|c: char| !c.is_alphanumeric()).filter(|word| {
        !word.is_empty()
            && !one_of(
                word,
                &[
                    "please", "hey", "ok", "okay", "uh", "um", "er", "ah", "hmm", "well",
                ],
            )
    });
    let mut next = || words.next().unwrap_or_default();
    let first = next();
    let prefixed = (one_of(first, &["can", "could", "would", "will"])
        && next().eq_ignore_ascii_case("you"))
        || (first.eq_ignore_ascii_case("i")
            && one_of(next(), &["want", "need"])
            && next().eq_ignore_ascii_case("you")
            && next().eq_ignore_ascii_case("to"));
    let verb = if prefixed { next() } else { first };
    one_of(verb, &["click", "press"])
}

fn grammar(text: &str, is_final: bool, voice: bool, recent: Option<App>) -> Intent {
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
        "switch", "open", "launch", "focus", "snap", "move", "put", "maximize", "press", "click",
        "do", "are", "which", "help", "look", "check",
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
        ["help"]
            | ["what", "can", "you", "do"]
            | ["what", "can", "you", "do", "for", "me"]
            | [
                "what",
                "can",
                "you",
                "do",
                "on",
                "my",
                "mac" | "computer" | "desktop"
            ]
            | ["what", "can", "you", "help", "me", "with"]
            | ["what", "are", "your", "capabilities"]
            | ["how", "can", "you", "help", "me"]
    ) {
        result.complete = true;
        result.question = Some(Question::Help);
        return result;
    }
    // Only an entire, affirmative request may check the desktop. Never
    // act on a prefix, a question about somebody else, or quoted text.
    let request = words
        .strip_suffix(&["right", "now"])
        .or_else(|| words.strip_suffix(&["now"]))
        .unwrap_or(words);
    if matches!(
        request,
        ["see" | "check", "my" | "the", "desktop" | "screen"]
            | ["do", "you", "see", "my" | "the", "desktop" | "screen"]
            | [
                "are",
                "you",
                "able",
                "to",
                "see",
                "my" | "the",
                "desktop" | "screen"
            ]
            | ["look", "at", "my" | "the", "desktop" | "screen"]
            | [
                "see",
                "what's" | "what’s",
                "on",
                "my" | "the",
                "desktop" | "screen"
            ]
            | [
                "what",
                "can" | "do",
                "you",
                "see",
                "on",
                "my" | "the",
                "desktop" | "screen"
            ]
            | [
                "what's" | "what’s",
                "on",
                "my" | "the",
                "desktop" | "screen"
            ]
            | ["what", "is", "on", "my" | "the", "desktop" | "screen"]
            | [
                "what" | "which",
                "windows" | "apps" | "applications",
                "are",
                "open"
            ]
    ) {
        result.complete = true;
        result.question = Some(Question::Visibility);
        if is_final {
            result.actions.push(Action::DescribeDesktop);
        }
        return result;
    }
    if let ["click" | "press", request @ ..] = words {
        // Never speculate on a possible control label. A partial can change
        // the requested button or application right up to the final word.
        if !is_final {
            result.complete = true;
        } else if !veto(words) {
            if let Some(action) = named_control(request) {
                result.complete = true;
                result.actions.push(action);
            }
        }
        return result;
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
    if let Some((left, right)) = correction(words) {
        return replace(left, right, voice).unwrap_or_default();
    }
    if veto(words) {
        return result;
    }
    // Only an entire placement command can borrow a previous turn's app.
    // Never expose the previous app to the general clause or correction parser.
    if let [verb @ ("move" | "put" | "snap" | "maximize"), "it", tail @ ..]
    | [verb @ ("move" | "put" | "snap" | "maximize"), "that", "window", tail @ ..] = words
    {
        if !is_final {
            result.complete = true;
            return result;
        }
        let tail = tail.strip_suffix(&["please"]).unwrap_or(tail);
        let layout = if *verb == "maximize" {
            tail.is_empty().then_some(Layout::Maximize)
        } else {
            placement(tail).and_then(|(layout, rest)| rest.is_empty().then_some(layout))
        };
        if let Some(layout) = layout {
            result.complete = true;
            if let Some(app) = recent {
                result.actions.push(Action::SnapWindow { app, layout });
            } else {
                result.question = Some(Question::WhichApp);
            }
        }
        return result;
    }
    clauses(words, None, voice, is_final, tokens.last() == Some(&"|"))
}

// A single name, an optional role and a mandatory destination. No substring
// search, coordinates, inferred destination, compound actions or pronouns.
fn named_control(words: &[&str]) -> Option<Action> {
    let (prefix, app_name) = match words {
        [prefix @ .., "in", "the", name] | [prefix @ .., "in", name] => (prefix, *name),
        _ => return None,
    };
    let app = app(app_name)?;
    let prefix = prefix.strip_prefix(&["the"]).unwrap_or(prefix);
    let (label, role) = match prefix {
        [name @ .., "menu", "button"] => (name, Some("menu button")),
        [name @ .., "pop-up", "button"] => (name, Some("pop-up button")),
        [name @ .., "radio", "button"] => (name, Some("radio")),
        [name @ .., role @ ("button" | "menu" | "checkbox" | "switch" | "toggle")] => {
            (name, Some(*role))
        }
        [name @ .., "control"] => (name, None),
        _ => (prefix, None),
    };
    if !(1..=6).contains(&label.len())
        || label.iter().any(|word| {
            !word.bytes().all(|b| b.is_ascii_alphanumeric())
                || matches!(
                    *word,
                    "and" | "then" | "in" | "it" | "this" | "that" | "while" | "click" | "press"
                )
        })
    {
        return None;
    }
    let label = label.join(" ");
    (label.len() <= 96).then(|| Action::PressNamedControl {
        app,
        label,
        role: role.map(str::to_owned),
    })
}

fn veto(words: &[&str]) -> bool {
    if words.iter().copied().any(blocks_command) {
        return true;
    }
    // Match the planner's word boundaries even for "scratch, that" and
    // "didn-t". Keep punctuation available to the clause parser itself.
    let plain: Vec<_> = words
        .iter()
        .flat_map(|word| {
            word.split(|c: char| !c.is_alphanumeric() && !matches!(c, '\'' | '’'))
                .filter(|s| !s.is_empty())
        })
        .collect();
    super::retracts_or_reports(&plain)
}

fn correction<'a>(words: &'a [&'a str]) -> Option<(&'a [&'a str], &'a [&'a str])> {
    for i in 0..words.len() {
        let right = match &words[i..] {
            ["actually" | "correction", rest @ ..] | ["i", "mean" | "meant", rest @ ..] => rest,
            _ => continue,
        };
        let left = &words[..i];
        let left = left.strip_suffix(&["|"]).unwrap_or(left);
        let left = left.strip_suffix(&["sorry"]).unwrap_or(left);
        let left = left.strip_suffix(&["|"]).unwrap_or(left);
        let right = right.strip_prefix(&["|"]).unwrap_or(right);
        let right = right.strip_suffix(&["instead"]).unwrap_or(right);
        return Some((left, right));
    }
    None
}

pub(super) fn target(action: &Action) -> Option<App> {
    match action {
        Action::OpenApp { app } | Action::FocusApp { app } | Action::SnapWindow { app, .. } => {
            Some(*app)
        }
        _ => None,
    }
}

fn placement<'a, 'b>(words: &'a [&'b str]) -> Option<(Layout, &'a [&'b str])> {
    let words = match words {
        ["on" | "to", "the", rest @ ..] | ["on" | "to", rest @ ..] => rest,
        _ => words,
    };
    let (layout, tail) = match words {
        ["left", rest @ ..] => (Layout::Left, rest),
        ["right", rest @ ..] => (Layout::Right, rest),
        ["top", "left", rest @ ..] | ["top-left", rest @ ..] => (Layout::TopLeft, rest),
        ["top", "right", rest @ ..] | ["top-right", rest @ ..] => (Layout::TopRight, rest),
        ["bottom", "left", rest @ ..] | ["bottom-left", rest @ ..] => (Layout::BottomLeft, rest),
        ["bottom", "right", rest @ ..] | ["bottom-right", rest @ ..] => (Layout::BottomRight, rest),
        _ => return None,
    };
    let tail = if matches!(layout, Layout::Left | Layout::Right) {
        match tail {
            ["half" | "side", rest @ ..] => rest,
            _ => tail,
        }
    } else {
        tail.strip_prefix(&["corner"]).unwrap_or(tail)
    };
    Some((layout, tail))
}

// Bind a single explicit replacement to a complete, single-app request.
// No searching for verbs after an unrecognized prefix. An unresolved
// correction grants neither a settled prefix nor a speculative action.
fn replace(left: &[&str], right: &[&str], voice: bool) -> Option<Intent> {
    if veto(left) || veto(right) {
        return None;
    }
    let prior = clauses(left, None, voice, true, false);
    let app = target(prior.actions.last()?)?;
    if !prior.complete || prior.actions.iter().any(|a| target(a) != Some(app)) {
        return None;
    }
    // A recognizer can inflect "put it" as "puts it". Limit this
    // acoustic variant to a spoken correction of an existing layout.
    // Neither a new target nor a second clause may follow this variant.
    let normalized;
    let right = if let ["puts", "it", rest @ ..] = right {
        if !voice
            || !matches!(prior.actions.last(), Some(Action::SnapWindow { .. }))
            || rest
                .iter()
                .any(|w| matches!(*w, "|" | "and" | "then" | "while"))
        {
            return None;
        }
        normalized = [&["put", "it"][..], rest].concat();
        &normalized
    } else {
        right
    };
    let mut revised = clauses(right, Some(app), voice, true, false);
    if !revised.complete {
        return None;
    }
    match revised.actions.as_slice() {
        [Action::SnapWindow { app: same, .. }] if *same == app => {
            if let Some(first @ (Action::OpenApp { .. } | Action::FocusApp { .. })) =
                prior.actions.first()
            {
                revised.actions.insert(0, first.clone());
            }
        }
        [_] => {}
        [Action::OpenApp { app: a } | Action::FocusApp { app: a }, Action::SnapWindow { app: b, .. }]
            if a == b => {}
        _ => return None,
    }
    revised.settled = 0;
    Some(revised)
}

fn clauses(
    mut words: &[&str],
    mut previous_app: Option<App>,
    voice: bool,
    is_final: bool,
    punctuated: bool,
) -> Intent {
    let mut result = Intent::default();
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
        let (target, rest) = match words {
            ["that", "window", tail @ ..] | ["it", tail @ ..] if !opening => {
                if result.actions.iter().any(|a| target(a) != previous_app) {
                    result.complete = true;
                    result.question = Some(Question::WhichApp);
                    return result;
                }
                (previous_app, tail)
            }
            [name, tail @ ..] => (app(name), tail),
            [] => break,
        };
        let Some(target) = target else {
            break;
        };
        let mut rest = rest;
        if let ["window", tail @ ..] = rest {
            rest = tail;
        }
        let (layout, tail) = if let Some((layout, rest)) = placement(rest) {
            (Some(layout), rest)
        } else {
            match rest {
                ["maximized", tail @ ..] => (Some(Layout::Maximize), tail),
                _ if verb == "maximize" => (Some(Layout::Maximize), rest),
                _ => (None, rest),
            }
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
        if !matches!(tail[0], "|" | "and" | "then" | "while") {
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
        while let [word @ ("|" | "and" | "then"), rest @ ..] = words {
            connector |= matches!(*word, "and" | "then");
            words = rest;
        }
        let while_clause = words.first() == Some(&"while");
        confirm_previous = false;
        if voice && !connector && !while_clause {
            confirm_previous = true;
        } else if voice
            && !is_final
            && layout.is_some()
            && (tail.contains(&"|") || punctuated)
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
        if while_clause {
            break;
        }
    }
    result
}
