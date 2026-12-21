//! A small English command grammar for the latency-critical path. Start at
//! the beginning of the utterance and stop at the first unknown clause. Never
//! search arbitrary text for embedded commands.
use rt_protocol::{Action, App, ChromeMode, Layout};
mod requests;
pub use requests::{point_color, point_label_matches, visual_request};

#[derive(Default, Debug)]
pub(crate) struct Intent {
    pub actions: Vec<Action>,
    /// Prefix ending at an explicit clause boundary. The last hypothesis
    /// must independently agree on the actions before they can be dispatched.
    pub settled: usize,
    pub complete: bool,
    pub question: Option<Question>,
    /// Only the final, standalone pronoun grammar can borrow a previous
    /// app. A named placement is independent even for the same app.
    pub(super) previous_app: bool,
}

#[derive(Debug, Copy, Clone)]
pub(crate) enum Question {
    Help,
    Visibility,
    WhichApp(Option<Layout>),
    Placement,
    WindowControls,
    Chrome,
    Workspaces,
    Minimize,
    DesktopFile,
    Screen,
    Point,
}

/// The host keeps native identity. No window name or list index survives
/// to resolve a pronoun against a different window after the desktop changes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum WindowRef {
    App(App),
    Chrome,
    Native,
}

pub(super) fn window_ref(action: &Action) -> Option<WindowRef> {
    match action {
        Action::Chrome {
            mode:
                ChromeMode::Open
                | ChromeMode::NewWindow
                | ChromeMode::OpenAt(_)
                | ChromeMode::NewWindowAt(_)
                | ChromeMode::Place(_)
                | ChromeMode::Follow(_),
        } => Some(WindowRef::Chrome),
        Action::FocusWindow { .. } | Action::PlaceWindow { .. } => Some(WindowRef::Native),
        _ => target(action).map(WindowRef::App),
    }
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
pub(super) fn dictation(text: &str, voice: bool) -> Option<(App, &str)> {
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

pub(crate) fn parse(text: &str, is_final: bool, voice: bool, recent: Option<WindowRef>) -> Intent {
    let mut intent = grammar(text, is_final, voice, recent);
    // Quotes and ASR fillers can make a direct request fail the strict
    // grammar. Withhold that partial from the planner without ever using
    // the relaxed prefix to authorize a command or change a final.
    if !is_final && !intent.complete && intent.actions.is_empty() && control_prefix(text, voice) {
        intent.complete = true;
    }
    // Statistical inference has no authority during speech. Keep the
    // current command's exact grammar and any existing clause queue intact.
    if is_final && !intent.complete && intent.actions.is_empty() {
        if let Some(action) = super::classifier::predict(text) {
            intent.actions.push(action);
            intent.complete = true;
        } else if let Some(question) = placement_question(text) {
            // A relaxed match can only request clarification. It must never
            // resolve a window, inherit authority or start another action.
            intent.complete = true;
            intent.question = Some(question);
        }
    }
    intent
}

fn control_prefix(text: &str, voice: bool) -> bool {
    control_tokens(text.split(|c: char| !c.is_alphanumeric()), voice)
}

const MOVE_VERBS: &[&str] = &[
    "move", "put", "snap", "maximize", "maximise", "position", "place", "tile", "resize",
];

fn continuation(word: &str) -> bool {
    ["now", "and", "then"]
        .iter()
        .any(|w| word.eq_ignore_ascii_case(w))
}

fn control_tokens<'a>(tokens: impl Iterator<Item = &'a str>, voice: bool) -> bool {
    let one_of = |word: &str, choices: &[&str]| {
        choices
            .iter()
            .any(|choice| word.eq_ignore_ascii_case(choice))
    };
    // Scan from the start only. Ordinary questions containing a later
    // reference to a click should still be eligible for speculation.
    let mut words = tokens.filter(|word| {
        !word.is_empty()
            && *word != "|"
            && !one_of(
                word,
                &[
                    "please", "hey", "ok", "okay", "uh", "um", "er", "ah", "hmm", "well",
                ],
            )
    });
    let mut next = || words.next().unwrap_or_default();
    // "And now move it …" must not start chat while the direction is
    // arriving. This relaxed prefix can only hold or clarify a movement.
    let mut first = next();
    let continued = continuation(first);
    while continuation(first) {
        first = next();
    }
    let prefixed = (one_of(first, &["can", "could", "would", "will"])
        && next().eq_ignore_ascii_case("you"))
        || (first.eq_ignore_ascii_case("i")
            && one_of(next(), &["want", "need"])
            && next().eq_ignore_ascii_case("you")
            && next().eq_ignore_ascii_case("to"));
    let verb = if prefixed { next() } else { first };
    if continued {
        return one_of(verb, MOVE_VERBS);
    }
    // Short microphone snapshots may sound like finished questions before
    // an app or a private search target is audible. Hold speculation only.
    // An already recognized launch still follows the early action grammar.
    if voice && one_of(verb, &["open", "launch", "find", "search", "locate"]) {
        return true;
    }
    // "Bring up …" belongs to the launch classifier. Let it suppress an
    // exact launch at dispatch time and release conversational revisions.
    if verb.eq_ignore_ascii_case("bring") {
        return !next().eq_ignore_ascii_case("up");
    }
    one_of(verb, MOVE_VERBS)
        || one_of(verb, &["click", "press", "focus", "switch"])
        || (one_of(verb, &["what", "which", "list", "show"])
            && one_of(
                next(),
                &["apps", "applications", "windows", "my", "all", "visible"],
            ))
}

// Run only after the exact grammar and classifier abstained. Keep noisy
// placements local, without treating a meeting or "put it another way"
// as a desktop request. The stripped text can inform a hint only.
fn placement_question(text: &str) -> Option<Question> {
    if text.len() > 512
        || !control_prefix(text, false)
        || text.contains(['"', '“', '”', '‘', '«', '»', '\u{60}', '|'])
    {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    let words: Vec<_> = lower
        .split(|c: char| !c.is_alphanumeric() && !matches!(c, '-' | '\'' | '’'))
        .filter(|w| !w.is_empty())
        .skip_while(|w| {
            continuation(w) || matches!(*w, "hey" | "ok" | "okay" | "well" | "uh" | "um" | "please")
        })
        .collect();
    let request = match words.as_slice() {
        ["can" | "could" | "would" | "will", "you", tail @ ..]
        | ["i", "want" | "need", "you", "to", tail @ ..] => tail,
        words => words,
    };
    let request = request.strip_prefix(&["please"]).unwrap_or(request);
    let [verb, target @ ..] = request else {
        return None;
    };
    if !MOVE_VERBS.contains(verb) {
        return None;
    }
    let target = target.strip_prefix(&["the"]).unwrap_or(target);
    let window = matches!(
        target,
        ["window" | "windows", ..]
            | [
                "this" | "that" | "my" | "current" | "active",
                "window" | "app",
                ..
            ]
    );
    let directional = target.iter().any(|word| {
        matches!(
            *word,
            "left"
                | "right"
                | "top"
                | "bottom"
                | "corner"
                | "top-right"
                | "top-left"
                | "bottom-left"
                | "bottom-right"
                | "upper-left"
                | "upper-right"
                | "lower-left"
                | "lower-right"
                | "center"
                | "centre"
                | "fullscreen"
                | "screen"
        )
    });
    let maximize = matches!(*verb, "maximize" | "maximise");
    if veto(request) {
        // Do not delegate an unresolved pronoun correction to a planner,
        // or offer the first direction as though the user kept it.
        return (directional && target.first() == Some(&"it")).then_some(Question::WhichApp(None));
    }
    if let ["it", tail @ ..] = target {
        if directional || maximize || *verb == "move" && tail.is_empty() {
            let layout =
                placement(tail).and_then(|(layout, rest)| rest.is_empty().then_some(layout));
            return Some(Question::WhichApp(layout));
        }
    }
    let known = target.first().is_some_and(|word| app(word).is_some());
    let ambiguous = matches!(target, ["this" | "that" | "them", ..]);
    if window
        || (directional || maximize) && (known || ambiguous)
        || known && target.len() == 1 && *verb == "move"
    {
        return Some(Question::Placement);
    }
    None
}

// Only these entire questions can use a spoken greeting or a trailing
// courtesy. Never pass the stripped text to the command or image grammar.
fn spoken_question(text: &str) -> Option<Question> {
    let text = text.strip_suffix(['?', '.', '!']).unwrap_or(text);
    let text = text
        .strip_prefix("hey, ")
        .or_else(|| text.strip_prefix("hey "))
        .unwrap_or(text);
    let text = text
        .strip_suffix(", please")
        .or_else(|| text.strip_suffix(" please"))
        .unwrap_or(text);
    let text = text
        .strip_suffix(" right now")
        .or_else(|| text.strip_suffix(" now"))
        .unwrap_or(text);
    match text {
        "how can you help me" | "what can you do" | "what can you help me with" => {
            Some(Question::Help)
        }
        "can you see my desktop" | "can you see my screen" => Some(Question::Visibility),
        _ => None,
    }
}

fn placed_followup(recent: Option<WindowRef>, layout: Layout) -> Intent {
    let mut result = Intent {
        complete: true,
        ..Intent::default()
    };
    match recent {
        Some(WindowRef::App(app)) => {
            result.previous_app = true;
            result.actions.push(Action::SnapWindow { app, layout });
        }
        Some(WindowRef::Chrome) => {
            result.previous_app = true;
            result.actions.push(Action::Chrome {
                mode: ChromeMode::Follow(layout),
            });
        }
        Some(WindowRef::Native) => result.actions.push(Action::PlaceWindow {
            target: "it".into(),
            layout,
        }),
        None => result.question = Some(Question::WhichApp(Some(layout))),
    }
    result
}

fn grammar(text: &str, is_final: bool, voice: bool, recent: Option<WindowRef>) -> Intent {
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
    if let Some(request) = requests::protected(text, is_final) {
        return request;
    }
    // A malformed or revised control request may already contain a private
    // goal. Neither it nor the target may fall through to the general planner.
    // Check literal dictation first so a payload cannot become an instruction.
    if window_control_request(text, is_final) {
        result.complete = true;
        if is_final {
            if let Some(action) = window_control(text) {
                result.actions.push(action);
            } else {
                result.question = Some(Question::WindowControls);
            }
        }
        return result;
    }
    if let Some(request) = requests::parse(text, is_final, recent == Some(WindowRef::Native)) {
        return request;
    }
    // Most hypotheses are ordinary conversation. Reject those before
    // normalizing or allocating a word list for the full transcript.
    let first = text
        .split_whitespace()
        .next()
        .unwrap_or("")
        .trim_end_matches(['.', '!', '?', ',']);
    // Keep these introductions out of the general command grammar. Require
    // the literal pronoun and an entire position, with no second clause,
    // correction or filler. Only the comma after "Now" is interchangeable.
    if first.eq_ignore_ascii_case("now") || first.eq_ignore_ascii_case("and") {
        if is_final && recent.is_some() && text.len() <= 96 {
            let lower = text
                .strip_suffix(['.', '!'])
                .unwrap_or(text)
                .to_ascii_lowercase();
            if let Some(direction) = lower
                .strip_prefix("now move it ")
                .or_else(|| lower.strip_prefix("now, move it "))
                .or_else(|| lower.strip_prefix("and then move it "))
            {
                let words: Vec<_> = direction.split(' ').collect();
                if let Some((layout, [])) = placement(&words) {
                    return placed_followup(recent, layout);
                }
            }
        }
        return result;
    }
    if text.len() <= 96
        && ["hey", "how", "what", "can"]
            .iter()
            .any(|word| first.eq_ignore_ascii_case(word))
    {
        if let Some(question) = spoken_question(&text.to_ascii_lowercase()) {
            result.complete = true;
            result.question = Some(question);
            if is_final && matches!(question, Question::Visibility) {
                result.actions.push(Action::ListWindows);
            }
            return result;
        }
    }
    // A greeting alone is not a wake word. Only an explicit request
    // ("Hey, can you ...") may launch one named app. Parse the complete
    // final separately so no label, second app or partial can inherit it.
    if is_final
        && ["hey", "ok", "okay"]
            .iter()
            .any(|word| first.eq_ignore_ascii_case(word))
    {
        let body = text.strip_suffix(['.', '!', '?']).unwrap_or(text);
        if let Some((app, layout)) = launch_command(body) {
            result.complete = true;
            result.actions.push(Action::OpenApp { app });
            if let Some(layout) = layout {
                result.actions.push(Action::SnapWindow { app, layout });
            }
            return result;
        }
    }
    if ![
        "please", "can", "could", "would", "describe", "show", "what", "what's", "what’s", "list",
        "switch", "open", "launch", "focus", "snap", "move", "put", "maximize", "press", "click",
        "do", "are", "which", "help", "look", "check", "bring",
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
        [
            "what" | "which",
            "windows" | "apps" | "applications",
            "are",
            "visible"
        ] | ["list" | "show", "windows" | "apps" | "applications"]
            | [
                "list" | "show",
                "my" | "all" | "visible",
                "windows" | "apps" | "applications"
            ]
            | [
                "list" | "show",
                "all" | "my",
                "visible",
                "windows" | "apps" | "applications"
            ]
    ) {
        result.complete = true;
        if is_final {
            result.actions.push(Action::ListWindows);
        }
        return result;
    }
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
            result.actions.push(Action::ListWindows);
        }
        return result;
    }
    if let ["click" | "press", ..] = words {
        // Never speculate on a possible control label. A partial can change
        // the requested button or application right up to the final word.
        if !is_final {
            result.complete = true;
        } else if let Some(action) = exact_named_control(text) {
            result.complete = true;
            result.actions.push(action);
        }
        return result;
    }
    if matches!(
        words,
        ["describe" | "show", "desktop"]
            | ["describe" | "show", "the" | "my", "desktop"]
            | ["what's" | "what’s", "open"]
            | ["what", "is", "open"]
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
    let followup = match words {
        ["|", rest @ ..] if tokens.starts_with(&["please", "|"]) => rest,
        _ => words,
    };
    if let [verb @ ("move" | "put" | "snap" | "maximize"), "it", tail @ ..]
    | [verb @ ("move" | "put" | "snap" | "maximize"), "that", "window", tail @ ..] = followup
    {
        if !is_final {
            result.complete = true;
            return result;
        }
        // ASR may punctuate a polite ending. Only strip that exact suffix,
        // never punctuation between directions or an additional clause.
        // "Move it right now" need not mean moving a window to the right.
        let tail = match tail {
            ["right", "now"] => tail,
            [rest @ .., "|", "please" | "now"] | [rest @ .., "please" | "now"] => rest,
            _ => tail,
        };
        let layout = if *verb == "maximize" {
            tail.is_empty().then_some(Layout::Maximize)
        } else {
            placement(tail).and_then(|(layout, rest)| rest.is_empty().then_some(layout))
        };
        if let Some(layout) = layout {
            return placed_followup(recent, layout);
        } else if followup.get(1) == Some(&"that")
            || tail.iter().any(|word| {
                matches!(
                    *word,
                    "left"
                        | "right"
                        | "top-left"
                        | "top-right"
                        | "bottom-left"
                        | "bottom-right"
                        | "upper-left"
                        | "upper-right"
                        | "lower-left"
                        | "lower-right"
                        | "maximized"
                        | "screen"
                )
            })
        {
            // A direction without an exact placement is not permission to
            // guess a layout or ask a planner to infer the app from history.
            result.complete = true;
            result.question = Some(Question::WhichApp(None));
        }
        return result;
    }
    result = clauses(words, None, voice, is_final, tokens.last() == Some(&"|"));
    // Only complete, single-clause requests may resolve a visible window.
    // Never feed a name into the early-action or correction grammars.
    if is_final && !result.complete && result.actions.is_empty() {
        if let Some(action) = native_window(words) {
            result.complete = true;
            result.actions.push(action);
        }
    }
    result
}

fn native_window(words: &[&str]) -> Option<Action> {
    let words = words.strip_suffix(&["please"]).unwrap_or(words);
    let (name, layout) = match words {
        ["focus", name @ ..] | ["switch", "to", name @ ..] => (name, None),
        ["bring", name @ .., "to", "the", "front"] | ["bring", name @ .., "to", "front"] => {
            (name, None)
        }
        ["maximize", name @ ..] => (name, Some(Layout::Maximize)),
        ["move" | "put" | "snap", tail @ ..] => {
            let (i, layout) = (1..tail.len().min(7)).find_map(|i| {
                let (layout, rest) = placement(&tail[i..])?;
                rest.is_empty().then_some((i, layout))
            })?;
            (&tail[..i], Some(layout))
        }
        _ => return None,
    };
    let name = name.strip_prefix(&["the"]).unwrap_or(name);
    let target = window_name(name)?;
    Some(match layout {
        Some(layout) => Action::PlaceWindow { target, layout },
        None => Action::FocusWindow { target },
    })
}

fn exact_number(number: &str, max: u8) -> Option<u8> {
    const NUMBERS: &[&str] = &[
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
        "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    ];
    let id = if let Some(index) = NUMBERS.iter().position(|&word| word == number) {
        (index + 1) as u8
    } else {
        if number.starts_with('0') || !number.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        number.parse::<u8>().ok()?
    };
    (1..=max).contains(&id).then_some(id)
}

fn control_words<'a, 'b>(words: &'a [&'b str]) -> &'a [&'b str] {
    let words = match words {
        ["can" | "could" | "would", "you", rest @ ..] => rest,
        _ => words,
    };
    words.strip_prefix(&["please"]).unwrap_or(words)
}

// "Inspect Slack" is local. Explanations about inspection, code review
// and the existing planner's "Inspect the editor controls" are separate.
// Explicit numbered references are protected independently below.
fn direct_inspection(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let tokens: Vec<_> = lower
        .trim_matches(['"', '\'', '“', '”', '‘', '’', '«', '»', '.', '?', '!'])
        .split_whitespace()
        .collect();
    let ["inspect", target @ ..] = control_words(&tokens) else {
        return false;
    };
    let target = target.strip_prefix(&["the"]).unwrap_or(target);
    !matches!(
        target,
        [
            "this" | "these" | "my" | "our" | "your" | "code" | "source" | "a" | "an",
            ..
        ]
    ) && !target.contains(&"controls")
        && !text.contains(['<', '>', '{', '}', '='])
}

// A permissive detector can only *withhold* requests, including negated,
// quoted or reported instructions. Authorization requires the entire strict
// command below. Scan without allocating on the normal speech path.
fn window_control_request(text: &str, is_final: bool) -> bool {
    let mut words = text
        .split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty());
    let mut has_inspect = false;
    while let Some(word) = words.next() {
        let starts = |expected: &[&str]| {
            let mut rest = words.clone();
            expected
                .iter()
                .all(|s| rest.next().is_some_and(|w| w.eq_ignore_ascii_case(s)))
        };
        let inspect = word.eq_ignore_ascii_case("inspect");
        has_inspect |= inspect;
        // ASR can insert an article or hesitation before "window" and
        // remove it on revision. Never normalize the actual command this
        // way. Only withhold the possible numbered goal from the planner.
        if word.eq_ignore_ascii_case("in") {
            let mut rest = words.clone().skip_while(|w| {
                ["the", "uh", "um", "er", "ah", "hmm"]
                    .iter()
                    .any(|filler| w.eq_ignore_ascii_case(filler))
            });
            if rest
                .next()
                .is_some_and(|w| w.eq_ignore_ascii_case("window"))
                && (starts(&["window"])
                    || !is_final
                    || rest.next().is_some_and(|number| {
                        exact_number(&number.to_ascii_lowercase(), 99).is_some()
                    }))
            {
                return true;
            }
        }
        if (inspect && (starts(&["window"]) || starts(&["the", "window"])))
            || ((word.eq_ignore_ascii_case("show") || word.eq_ignore_ascii_case("list"))
                && (starts(&["controls"]) || starts(&["the", "controls"])))
            || ((word.eq_ignore_ascii_case("click") || word.eq_ignore_ascii_case("press"))
                && (starts(&["control"]) || starts(&["the", "control"])))
            || (word.eq_ignore_ascii_case("what")
                && (starts(&["can", "i", "click"])
                    || (!is_final && starts(&["can", "i"]) && words.clone().nth(2).is_none())))
        {
            return true;
        }
    }
    has_inspect && direct_inspection(text)
}

fn window_control(text: &str) -> Option<Action> {
    if text.contains(['"', '\'', '“', '”', '‘', '’', '«', '»', '|', '\u{60}'])
        || text.chars().any(char::is_control)
    {
        return None;
    }
    let (command, goal) = match text.split_once(',') {
        Some((prefix, goal)) => (prefix, Some(goal.trim())),
        None => (text, None),
    };
    let lower = command.to_ascii_lowercase();
    let command = if goal.is_some() {
        lower.as_str()
    } else {
        lower.strip_suffix(['.', '?', '!']).unwrap_or(&lower)
    };
    let tokens: Vec<_> = command.split_whitespace().collect();
    let words = control_words(&tokens);
    if veto(words) {
        return None;
    }
    if let Some(goal) = goal {
        let ["in", "window", number] = words else {
            return None;
        };
        if goal.len() > 512 || !goal.chars().any(char::is_alphanumeric) {
            return None;
        }
        let body = goal.strip_suffix(['.', '?', '!']).unwrap_or(goal);
        let normalized = body.to_ascii_lowercase();
        let terms: Vec<_> = normalized.split_whitespace().collect();
        if body.contains([',', ';', '.', '?', '!'])
            || veto(&terms)
            || terms
                .iter()
                .any(|w| matches!(*w, "and" | "then" | "while" | "also"))
        {
            return None;
        }
        return Some(Action::InspectWindow {
            target: format!("window {}", exact_number(number, 99)?),
            goal: Some(goal.to_owned()),
        });
    }
    let words = words.strip_suffix(&["please"]).unwrap_or(words);
    let target = match words {
        ["press" | "click", "control", number] | ["press" | "click", "the", "control", number] => {
            return Some(Action::PressControl {
                number: exact_number(number, 16)?,
            });
        }
        ["inspect", target @ ..]
        | ["what", "can", "i", "click", "in", target @ ..]
        | ["show" | "list", "controls", "in", target @ ..]
        | ["show" | "list", "the", "controls", "in", target @ ..] => target,
        _ => return None,
    };
    let target = target.strip_prefix(&["the"]).unwrap_or(target);
    let target = match target {
        [name] if app(name).is_some() => (*name).to_owned(),
        _ => window_name(target)?,
    };
    Some(Action::InspectWindow { target, goal: None })
}

fn window_name(words: &[&str]) -> Option<String> {
    if let ["window", number] = words {
        return Some(format!("window {}", exact_number(number, 99)?));
    }
    if matches!(words, [number] if exact_number(number, 99).is_some()) {
        return None;
    }
    // No implicit "it", inferred article, clause boundary, embedded verb,
    // alternative, direction or conversational trailing qualifier in a name.
    // The host additionally requires a unique exact name on this desktop.
    const RESERVED: &[&str] = &[
        "a",
        "an",
        "the",
        "my",
        "your",
        "our",
        "this",
        "that",
        "these",
        "those",
        "it",
        "them",
        "app",
        "application",
        "apps",
        "window",
        "windows",
        "screen",
        "desktop",
        "one",
        "other",
        "all",
        "any",
        "current",
        "selected",
        "active",
        "first",
        "last",
        "next",
        "previous",
        "and",
        "then",
        "while",
        "also",
        "either",
        "nor",
        "please",
        "on",
        "to",
        "in",
        "at",
        "from",
        "with",
        "by",
        "for",
        "about",
        "of",
        "up",
        "down",
        "left",
        "right",
        "top",
        "bottom",
        "side",
        "half",
        "corner",
        "back",
        "front",
        "focus",
        "move",
        "put",
        "bring",
        "open",
        "launch",
        "close",
        "switch",
        "snap",
        "maximize",
        "minimize",
        "minimise",
        "press",
        "click",
        "type",
        "now",
        "tomorrow",
        "today",
        "deadline",
        "meeting",
        "appointment",
        "time",
        "again",
    ];
    if words.is_empty()
        || words.len() > 5
        || words.iter().any(|word| {
            app(word).is_some()
                || RESERVED.contains(word)
                || !word.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                || word.starts_with('-')
                || word.ends_with('-')
        })
        || !words[0].starts_with(|c: char| c.is_ascii_alphabetic())
    {
        return None;
    }
    let name = words.join(" ");
    (name.len() <= 80).then_some(name)
}

// Both the visual-request exemption and native dispatch must use the same
// original words. A lossy tokenizer could mistake a quoted label, punctuation
// or an unsupported courtesy for a valid local command and leak it to chat.
fn exact_named_control(text: &str) -> Option<Action> {
    let lower = text.trim().to_ascii_lowercase();
    let request = lower
        .strip_suffix([',', '.', ';', '!', '?'])
        .unwrap_or(&lower);
    let tokens: Vec<_> = request.split_whitespace().collect();
    let words = match tokens.as_slice() {
        ["please", rest @ ..] | ["can" | "could" | "would", "you", rest @ ..] => rest,
        words => words,
    };
    let words = words.strip_prefix(&["please"]).unwrap_or(words);
    let ["click" | "press", words @ ..] = words else {
        return None;
    };
    if veto(words) {
        return None;
    }
    // One name, optional role and mandatory destination. Never infer the
    // destination or use a substring, coordinate, compound action or pronoun.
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

/// A standalone clause which can run beside a conversation. Bind exactly
/// one launch and one placement of that same app, without the classifier,
/// correction folding or any window reference from a previous turn.
pub fn launch_placement(text: &str) -> Option<(App, Layout)> {
    let (app, layout) = launch_command(text)?;
    Some((app, layout?))
}

fn launch_command(text: &str) -> Option<(App, Option<Layout>)> {
    if text.len() > 192
        || !text
            .bytes()
            .all(|b| b.is_ascii_alphabetic() || b" ,-".contains(&b))
    {
        return None;
    }
    let lower = text.to_ascii_lowercase().replace(',', " , ");
    let words: Vec<_> = lower.split_whitespace().collect();
    let request = match words.as_slice() {
        ["hey" | "ok" | "okay", tail @ ..] => {
            let ["can" | "could" | "would" | "will", "you", rest @ ..] =
                tail.strip_prefix(&[","]).unwrap_or(tail)
            else {
                return None;
            };
            rest
        }
        ["can" | "could" | "would", "you", rest @ ..] => rest,
        rest => rest,
    };
    let request = request.strip_prefix(&["please"]).unwrap_or(request);
    if veto(request) {
        return None;
    }
    let ["open" | "launch", rest @ ..] = request else {
        return None;
    };
    fn named<'a, 'b>(words: &'a [&'b str]) -> Option<(App, &'a [&'b str])> {
        let words = words.strip_prefix(&["the"]).unwrap_or(words);
        let words = match words {
            ["text", "editor", ..] | ["web", "browser", ..] => &words[1..],
            _ => words,
        };
        let (name, tail) = words.split_first()?;
        Some((app(name)?, tail))
    }
    let (target, tail) = named(rest.strip_prefix(&["up"]).unwrap_or(rest))?;
    if tail.is_empty() {
        return Some((target, None));
    }
    let layout = if let Some((layout, [])) = placement(tail) {
        layout
    } else if tail == ["maximized"] {
        Layout::Maximize
    } else {
        let joined = match tail {
            [",", "and", "then", rest @ ..]
            | ["and", "then", rest @ ..]
            | [",", "then" | "and", rest @ ..]
            | ["then" | "and" | ",", rest @ ..] => rest,
            _ => return None,
        };
        let [verb @ ("put" | "snap" | "move" | "maximize"), object @ ..] = joined else {
            return None;
        };
        let position = match object {
            ["it", rest @ ..] | ["that", "window", rest @ ..] => rest,
            words => {
                let (other, rest) = named(words)?;
                if other != target {
                    return None;
                }
                rest
            }
        };
        match (*verb, position) {
            ("maximize", []) => Layout::Maximize,
            ("maximize", _) => return None,
            _ => {
                let (layout, []) = placement(position)? else {
                    return None;
                };
                layout
            }
        }
    };
    Some((target, Some(layout)))
}

fn placement<'a, 'b>(words: &'a [&'b str]) -> Option<(Layout, &'a [&'b str])> {
    let words = match words {
        ["on" | "to" | "in", "the", rest @ ..] | ["on" | "to" | "in", rest @ ..] => rest,
        _ => words,
    };
    let (layout, tail) = match words {
        ["left", rest @ ..] => (Layout::Left, rest),
        ["right", rest @ ..] => (Layout::Right, rest),
        ["top" | "upper", "left", rest @ ..] | ["top-left" | "upper-left", rest @ ..] => {
            (Layout::TopLeft, rest)
        }
        ["top" | "upper", "right", rest @ ..] | ["top-right" | "upper-right", rest @ ..] => {
            (Layout::TopRight, rest)
        }
        ["bottom" | "lower", "left", rest @ ..] | ["bottom-left" | "lower-left", rest @ ..] => {
            (Layout::BottomLeft, rest)
        }
        ["bottom" | "lower", "right", rest @ ..] | ["bottom-right" | "lower-right", rest @ ..] => {
            (Layout::BottomRight, rest)
        }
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
    // Only an exact trailing display qualifier. A numbered or different
    // monitor, another direction or an extra command is not this suffix.
    Some((
        layout,
        if requests::screen_tail(tail) {
            &[]
        } else {
            tail
        },
    ))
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
                    result.question = Some(Question::WhichApp(None));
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
        if voice && !is_final {
            // A settled launch can coexist with an unfinished local clause
            // ("and move it"). Hold only planner speculation. Recompute at
            // every boundary so a later question can still start in parallel.
            let suffix = words.strip_prefix(&["while"]).unwrap_or(words);
            result.complete = suffix.is_empty()
                || control_tokens(suffix.iter().copied(), true)
                || (result.settled > 0
                    && super::speculation::dangling_suffix(suffix, result.settled));
        }
        if while_clause {
            break;
        }
    }
    result
}
