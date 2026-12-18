//! Split a complete local desktop plan and an independent question. A plain
//! Chrome activation and literal Chrome window creation have separate
//! evidence checks before the final voice transcript.
//! Only the independently validated question is a conversation prompt. The caller must enforce
//! Access::Conversation even if the provider returns a tool call.
use crate::model::{self, Access};
use rt_protocol::Action;

const MAX_QUESTION_WORDS: usize = 24;

pub(crate) fn committed(action: &Action) -> bool {
    matches!(action, Action::Chrome { .. } | Action::OpenApp { .. })
}

pub(super) fn launch(text: &str) -> Option<Action> {
    if text.ends_with(['?', '!', '.', ',']) {
        return None;
    }
    if let Some(mode) = rt_engine::chrome_request(text) {
        return Some(Action::Chrome { mode });
    }
    // Access::Launch also recognizes explicit delegation to a named tool.
    // Here admit only a direct launch with a simple app name.
    if !text.bytes().all(|b| b.is_ascii_alphabetic() || b == b' ') {
        return None;
    }
    let lower = text.to_ascii_lowercase();
    let words: Vec<_> = lower.split_whitespace().collect();
    let words = polite(&words);
    if !matches!(words, ["open" | "launch" | "start", _, ..])
        || words
            .iter()
            .any(|w| matches!(*w, "new" | "window" | "my" | "your"))
    {
        return None;
    }
    let Access::Launch(app) = model::access(text) else {
        return None;
    };
    Some(Action::OpenApp { app })
}

fn polite<'a, 'b>(words: &'a [&'b str]) -> &'a [&'b str] {
    let words = words.strip_prefix(&["please"]).unwrap_or(words);
    let words = match words {
        ["can" | "could" | "would" | "will", "you", rest @ ..] => rest,
        _ => words,
    };
    words.strip_prefix(&["please"]).unwrap_or(words)
}

// The question must stand alone. Decline references to the task, a local
// object, private content, another instruction, or another clause.
fn independent(text: &str) -> bool {
    question_complete(text) == Some(true)
}

// Final, desktop-first plans only. Keep the original wording for one
// tool-free request. Neither half can borrow a subject or a verb from the
// other. The ordinary single-question check rejects any further conjunction.
fn paired_questions(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let Some((first, second)) = lower.split_once(" and ") else {
        return false;
    };
    let first = first.trim_end();
    let second = second.trim_start();
    let words: Vec<_> = lower.split_whitespace().collect();
    words.len() <= MAX_QUESTION_WORDS
        && !rt_engine::retracts_or_reports(&words)
        && independent(first.strip_suffix(',').unwrap_or(first))
        && independent(second.strip_prefix("also ").unwrap_or(second))
        && model::access(text) == Access::Conversation
}

// None is ineligible even as early evidence. A question consisting only
// of its introduction can establish continuity, never launch anything.
fn question_complete(text: &str) -> Option<bool> {
    let lower = text.to_ascii_lowercase().replace('’', "'");
    let body = lower.strip_suffix(['?', '!', '.']).unwrap_or(&lower);
    let words: Vec<_> = body.split_whitespace().collect();
    if words.len() > MAX_QUESTION_WORDS || rt_engine::retracts_or_reports(&words) {
        return None;
    }
    let words = polite(&words);
    let topic = match words {
        ["explain", "how" | "why" | "what", rest @ ..]
        | ["explain", rest @ ..]
        | ["tell", "me", "about", rest @ ..] => rest,
        ["tell", "me", "a", "joke" | "riddle" | "story"] => &words[2..],
        _ => match words.strip_prefix(&["tell", "me"]).unwrap_or(words) {
            ["what" | "what's" | "why" | "how" | "who" | "where" | "which", rest @ ..] => rest,
            _ => return None,
        },
    };
    if !topic.iter().all(|w| {
        (w.bytes().all(|b| b.is_ascii_alphabetic())
            || (w.len() <= 4 && w.bytes().all(|b| b.is_ascii_digit())))
            && !rt_engine::blocks_command(w)
            && !dependent(w)
    }) || model::access(text) != Access::Conversation
    {
        return None;
    }
    let intro = "a an the is are am was were be being been does do did will would can could should have has had of on to at for in by from with as about what how where when which why who";
    Some(
        topic
            .iter()
            .any(|word| !intro.split_ascii_whitespace().any(|w| w == *word)),
    )
}

fn dependent(word: &str) -> bool {
    const PRIVATE: &str = "
        i me my mine our us your you he she his her their this that these those
        it them here there previous earlier above secret private personal email password passcode pin
        account key token code address phone number document documents content text data message messages
        chat history clipboard selection selected photo image page url website tab tabs folder file files
        screen screenshot display desktop view looking see visible computer mac app apps application
        applications window windows workspace workspaces spaces foreground active focused running button
        menu mouse keyboard control controls chrome browser safari chromium terminal editor textedit
        calculator notes note notepad finder calc xedit monitor keypad dock toolbar icon
        inbox gmail mailbox label labels credential credentials path directory
        session macos username notification notifications";
    const INSTRUCTION: &str = "
        and also then first next meanwhile again now instead please open opened
        launch launched start started create close quit exit go bring show use tool tools call get find
        switch focus minimize minimise maximize maximise tile arrange place put move snap resize
        click press activate select choose type write insert enter paste copy delete clear save send run
        execute install check inspect describe read look search tell ask explain change correct wrong
        undo retract scratch skip ignore forget disregard repeat command instruction result worked succeed
        succeeded success failed happened while simultaneously position positioned moved
        maximized split reveal fetch access navigate browse";
    PRIVATE
        .split_ascii_whitespace()
        .chain(INSTRUCTION.split_ascii_whitespace())
        .any(|w| w == word)
}

/// Return possible boundaries without deleting words from either clause.
/// A bare "and" inside a question ("how to ... and open Chrome") does
/// not authorize an action. A second explicit directive needs a stronger
/// boundary. The caller must still parse both clauses in their entirety.
pub(super) struct Clauses<'a> {
    pub first: &'a str,
    pub second: &'a str,
    pub explicit: bool,
}

pub(super) fn clauses(input: &str) -> impl Iterator<Item = Clauses<'_>> {
    let text = input.trim();
    text.match_indices(' ').filter_map(move |(at, _)| {
        let tail = &text[at + 1..];
        let (word, rest) = tail.split_once(' ')?;
        let and = word.eq_ignore_ascii_case("and");
        let rest = rest.trim_start();
        let after = if and { rest } else { tail };
        let marker = [
            "also",
            "meanwhile",
            "at the same time",
            "while you do that",
            "while you're doing that",
            "while you’re doing that",
            "while you're at it",
            "while you’re at it",
        ]
        .iter()
        .find_map(|marker| {
            if !after.get(..marker.len())?.eq_ignore_ascii_case(marker) {
                return None;
            }
            let end = &after[marker.len()..];
            end.strip_prefix(',')
                .unwrap_or(end)
                .strip_prefix(' ')
                .map(str::trim_start)
        });
        let second = marker.or_else(|| and.then_some(rest))?;
        let first = text[..at]
            .trim_end()
            .trim_end_matches([',', '.'])
            .trim_end();
        if first.is_empty() || second.is_empty() {
            return None;
        }
        Some(Clauses {
            first,
            second,
            explicit: marker.is_some(),
        })
    })
}

pub(crate) fn feedback(input: &str) -> bool {
    // A bare request for feedback about the launch belongs to the
    // ordinary action conversation. It has no independent topic.
    input
        .trim()
        .trim_end_matches(['.', '!'])
        .to_ascii_lowercase()
        .strip_suffix(" and answer me")
        .is_some_and(|prefix| launch(prefix).is_some())
}

const ASK: &[&str] = &[
    "what",
    "why",
    "where",
    "when",
    "who",
    "which",
    "how",
    "explain",
    "tell",
    "describe",
    "define",
    "compare",
    "summarize",
    "answer",
];

/// A private decoder can replace a short launch prefix with a fragment
/// missing the verb, then repeat it before the real app name arrives.
/// Delay speculative chat only. A question or longer rewrite clears the
/// hold, and a final is always routed normally.
pub(super) fn launch_fragment(input: &str, previous: bool) -> bool {
    let mut words = input.split_whitespace();
    let Some(first) = words.next() else {
        return previous;
    };
    let head = first.trim_matches(['.', ',', '?', '!', ';', ':']);
    if head.eq_ignore_ascii_case("open") || head.eq_ignore_ascii_case("launch") {
        return words.nth(2).is_none(); // verb plus at most two uncertain words
    }
    previous
        && words.nth(1).is_none()
        && !input.trim_end().ends_with('?')
        && !ASK.iter().any(|word| head.eq_ignore_ascii_case(word))
}

/// Withholding only. Never infer an action or split a prompt using these
/// tokens. A malformed or partial request with a recognizable app and
/// question must not reach either the ordinary planner or prefix dispatch.
pub(crate) fn mixed(input: &str) -> bool {
    let lower = input.to_ascii_lowercase();
    // A sentence boundary can separate two requests even in the absence
    // of an explicit connector. Treat it as a reason to withhold only.
    let words: Vec<_> = lower
        .trim_end_matches([' ', '.', ',', '?', '!', ';', ':'])
        .split(['.', ',', '?', '!', ';', ':', '\n'])
        .enumerate()
        .flat_map(|(index, clause)| {
            let terms = clause
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty());
            (index > 0).then_some("|").into_iter().chain(terms)
        })
        .collect();
    const TARGETS: &[&str] = &[
        "chrome",
        "calculator",
        "calc",
        "editor",
        "textedit",
        "xedit",
        "edit",
        "notes",
        "note",
        "notepad",
        "browser",
        "safari",
        "chromium",
        "files",
        "finder",
        "manager",
        "terminal",
        "app",
        "application",
        "window",
        "windows",
    ];
    let mut desktop = false;
    let mut question = false;
    let mut join = false;
    for (i, &word) in words.iter().enumerate() {
        let tail = &words[i + 1..];
        join |= matches!(word, "|" | "and" | "also" | "then" | "while" | "meanwhile")
            || (word == "at" && tail.starts_with(&["the", "same", "time"]));
        if matches!(
            word,
            "open"
                | "launch"
                | "start"
                | "move"
                | "snap"
                | "put"
                | "focus"
                | "maximize"
                | "maximise"
                | "arrange"
                | "tile"
                | "switch"
        ) && (!question || join)
        {
            // Require a desktop object. “Explain gravity and start with a
            // simple example” and “How do I open Calculator?” are ordinary
            // questions, as are uses of "open" unrelated to an application.
            desktop |= tail.iter().take(12).any(|name| TARGETS.contains(name))
                || (question
                    && join
                    && matches!(word, "open" | "launch" | "start")
                    && tail.len() <= 3
                    && tail.last().is_none_or(|last| {
                        matches!(
                            *last,
                            "the" | "a" | "an" | "new" | "two" | "2" | "google" | "text" | "web"
                        ) || TARGETS.iter().any(|name| name.starts_with(*last))
                    }));
        }
        let clipped = tail.is_empty()
            && (matches!(word, "also" | "meanwhile" | "while")
                || ASK.iter().any(|ask| ask.starts_with(word)));
        let concurrent = word == "while" && tail.starts_with(&["you"]);
        question |= ASK.contains(&word)
            || (desktop
                && join
                && (clipped || concurrent || matches!(word, "can" | "could" | "would" | "will")));
        if desktop && question {
            return true;
        }
    }
    false
}

// One exact launch (including the native Chrome pair operation), or one
// launch followed by a placement of that same app. Never parse a prefix
// of the desktop clause or let the question bind the placement target.
pub(super) fn desktop(prefix: &str) -> Option<Vec<Action>> {
    if prefix.len() > 384 || prefix.contains(char::is_control) {
        return None;
    }
    if let Some(action) = launch(prefix) {
        return Some(vec![action]);
    }
    if prefix.ends_with(['?', '!', '.', ',']) {
        return None;
    }
    let (app, layout) = rt_engine::launch_placement(prefix)?;
    Some(vec![
        Action::OpenApp { app },
        Action::SnapWindow { app, layout },
    ])
}

/// Final only. The caller must admit the whole plan in the current mode
/// before starting it, and wait for launch success before any placement.
/// Only the returned question is eligible for a tool-free model request.
pub(crate) fn plan(input: &str) -> Option<(Vec<Action>, String)> {
    if input.len() > 384
        || input.contains(char::is_control)
        || crate::mail_intent::sensitive(input)
        || crate::weather_intent::sensitive(input)
    {
        return None;
    }
    for Clauses {
        first,
        second,
        explicit,
    } in clauses(input)
    {
        if independent(second) || paired_questions(second) {
            if let Some(actions) = desktop(first) {
                return Some((actions, second.to_owned()));
            }
        }
        // "Explain how to X and also open Chrome" can ask for instructions
        // about both operations. Do not turn an infinitive into a launch.
        if explicit
            && independent(first)
            && !first
                .split_whitespace()
                .any(|word| word.eq_ignore_ascii_case("to"))
        {
            let command = second.strip_suffix(['.', '!']).unwrap_or(second);
            if let Some(actions) = desktop(command) {
                return Some((actions, first.to_owned()));
            }
        }
    }
    None
}

/// Evidence for an early activation, never permission to send a question.
/// Require the complete launch first, followed by a separately recognizable
/// question. A second revision must extend that question by at least one word.
pub(super) struct ChromeLead {
    command: String,
    question: String,
    pub(super) complete: bool,
    sustain_only: bool,
}

impl ChromeLead {
    fn new(command: String, question: &str, complete: bool) -> Self {
        Self {
            complete,
            sustain_only: false,
            command,
            question: question
                .trim_end_matches(['?', '.', '!', ','])
                .split_ascii_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase(),
        }
    }

    pub(super) fn extends(&self, previous: &Self) -> bool {
        self.complete
            && !self.sustain_only
            && !previous.sustain_only
            && self.command == previous.command
            && self
                .question
                .strip_prefix(&previous.question)
                .is_some_and(|s| s.starts_with(' '))
    }
}

pub(super) fn chrome_lead(input: &str, chat: bool) -> Option<ChromeLead> {
    use crate::{
        mail_intent,
        weather_intent::{self, Request},
    };
    if input.len() > 384 || input.contains(char::is_control) || mail_intent::sensitive(input) {
        return None;
    }
    let weather = weather_intent::sensitive(input);
    clauses(input).find_map(|pair| {
        let command = rt_engine::plain_chrome_open(pair.first)?;
        let complete = if weather {
            match weather_intent::parse(pair.second)? {
                Request::Forecast { .. } => true,
                // It can be the earlier observation, never authority for
                // dispatch. The final mixed route also requires a location.
                Request::MissingPlace(_) => false,
                Request::Clarify => return None,
            }
        } else if chat {
            question_complete(pair.second)?
        } else {
            return None;
        };
        Some(ChromeLead::new(command, pair.second, complete))
    })
}

/// Only the already separated, complete mail clause. The caller must
/// validate any forecast independently and still require sender consent.
pub(crate) fn mail_chrome_request(input: &str) -> bool {
    crate::mail_intent::chrome_prefix(input, true).is_some()
}

/// The private voice gate must see two adjacent, growing observations.
/// Only literal launch and search grammar enter the evidence key. No
/// sender or forecast content is retained or forwarded to a planner.
pub(crate) fn mail_chrome_lead(input: &str) -> Option<ChromeLead> {
    use crate::mail_intent::chrome_prefix;
    if input.len() > 768 || input.contains(char::is_control) || !input.is_ascii() {
        return None;
    }
    if let Some((command, key, complete)) = chrome_prefix(input, false) {
        return Some(ChromeLead::new(command, &key, complete));
    }
    // A partial may end exactly at the connector before the forecast.
    let text = input.trim_end();
    let (command, key, complete) = match text.rsplit_once(' ') {
        Some((prefix, marker)) if marker.eq_ignore_ascii_case("also") => {
            chrome_prefix(prefix.trim_end_matches([',', '.']), true)?
        }
        _ => clauses(text).find_map(|pair| {
            if !forecast_progress(pair.second) {
                return None;
            }
            chrome_prefix(pair.first, true)
        })?,
    };
    // Even if a decode jumps straight from the mailbox to a forecast,
    // no new authority can come from a later independent clause.
    let mut lead = ChromeLead::new(command, &key, complete);
    lead.sustain_only = true;
    Some(lead)
}

// A closed introduction can sustain evidence during a mixed weather
// request. It does not authorize a forecast, even with a valid location.
fn forecast_progress(input: &str) -> bool {
    use crate::weather_intent::{parse, Request};
    if matches!(
        parse(input),
        Some(Request::Forecast { .. } | Request::MissingPlace(_))
    ) {
        return true;
    }
    let lower = input.to_ascii_lowercase();
    let body = lower.strip_suffix(['.', '?', '!']).unwrap_or(&lower);
    if let Some(prefix) = body.strip_suffix(" this") {
        return matches!(parse(prefix), Some(Request::Forecast { .. }));
    }
    let words: Vec<_> = body.split_ascii_whitespace().collect();
    let words = match words.as_slice() {
        ["can" | "could" | "will" | "would"] => return true,
        ["can" | "could" | "will" | "would", "you", tail @ ..] => tail,
        words => words,
    };
    matches!(
        words,
        [] | ["check"] | ["check", "on" | "the"] | ["check", "on", "the"]
    )
}

/// A new window is a separate side effect. Require a literal first clause
/// and one independent question. The caller still needs two fresh decodes
/// with both additional voiced audio and a growing question.
pub(super) fn new_chrome_lead(
    input: &str,
    chat: bool,
) -> Option<(rt_protocol::ChromeMode, ChromeLead)> {
    use rt_protocol::{ChromeMode, Layout};

    let text = input.trim_start_matches(' ');
    if !chat
        || input.len() > 384
        || !text.get(..5)?.eq_ignore_ascii_case("open ")
        || input.contains(char::is_control)
    {
        return None;
    }
    let pair = clauses(text).next()?;
    // The general splitter tolerates runs of punctuation. For early
    // creation only allow a single comma or period at the join.
    let join = text.strip_prefix(pair.first)?;
    if !join
        .trim_start_matches(' ')
        .strip_prefix([',', '.'])
        .unwrap_or(join)
        .starts_with(' ')
    {
        return None;
    }
    let command = pair
        .first
        .split_ascii_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    let mode = match command.as_str() {
        "open a new chrome window on the left" | "open a new google chrome window on the left" => {
            ChromeMode::NewWindowAt(Layout::Left)
        }
        "open a new chrome window on the right"
        | "open a new google chrome window on the right" => ChromeMode::NewWindowAt(Layout::Right),
        // During speech require an explicit count, "new", Chrome and a
        // complete layout. Never expand an abbreviated or singular request.
        "open two new chrome windows side by side"
        | "open 2 new chrome windows side by side"
        | "open two new google chrome windows side by side"
        | "open 2 new google chrome windows side by side" => ChromeMode::Pair,
        _ => return None,
    };
    if crate::mail_intent::sensitive(input)
        || crate::weather_intent::sensitive(input)
        || crate::weather_intent::clipped_voice(input)
        || rt_engine::visual_request(input)
    {
        return None;
    }
    let complete = question_complete(pair.second)?;
    let lead = ChromeLead::new(command, pair.second, complete);
    if lead.question.contains(" as long as")
        || lead.question.contains(" in case")
        || lead.question.split_ascii_whitespace().any(|word| {
            matches!(
                word,
                "background"
                    | "provided"
                    | "assuming"
                    | "depending"
                    | "otherwise"
                    | "whether"
                    | "once"
            )
        })
    {
        return None;
    }
    if complete {
        let (steps, question) = plan(input)?;
        if steps != [Action::Chrome { mode }] || question != pair.second {
            return None;
        }
    }
    Some((mode, lead))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rt_protocol::{App, ChromeMode, Layout};

    const MAIL: &str = "Hey can you open Chrome and go to my email";
    const SEARCH: &str = "Hey can you open Chrome and go to my email and find the last email from";

    #[test]
    fn mail_chrome_lead_grows_only_on_literal_search_words() {
        let first = mail_chrome_lead(MAIL).unwrap();
        assert!(!first.complete);
        for tail in [" and", " and find", " and find the"] {
            let next = mail_chrome_lead(&format!("{MAIL}{tail}")).unwrap();
            assert!(!next.complete && !next.extends(&first));
        }
        let request = format!("{MAIL} and find the last");
        let next = mail_chrome_lead(&request).unwrap();
        assert!(next.complete && next.extends(&first));
        assert!(!next.extends(&next));
        let from = mail_chrome_lead(SEARCH).unwrap();
        assert!(from.extends(&next));
        for changed in [
            SEARCH.replace("open Chrome", "launch Chrome"),
            SEARCH.replace("Chrome", "Google Chrome"),
            SEARCH.replace("my email", "my Gmail"),
            SEARCH.replace("the last", "the latest"),
        ] {
            assert!(!mail_chrome_lead(&changed).unwrap().extends(&next));
        }
        for text in [MAIL, &request, SEARCH] {
            assert!(!mail_chrome_request(text));
            assert!(chrome_lead(text, true).is_none());
            assert!(plan(text).is_none());
        }
    }

    #[test]
    fn mail_chrome_keeps_sender_and_forecast_out_of_the_growth_key() {
        let from = mail_chrome_lead(SEARCH).unwrap();
        let mail = format!("{SEARCH} Jeff so I can write a response");
        assert!(mail_chrome_request(&mail));
        assert_eq!(crate::mail_intent::parse(&mail).as_deref(), Some("Jeff"));
        let mixed = format!("{mail}.. also can you check on the weather in Texas this weekend?");
        let early = mail_chrome_lead(MAIL).unwrap();
        assert!(!mail_chrome_lead(&mixed).unwrap().extends(&early));
        for input in [
            format!("{SEARCH} Jeff"),
            format!("{SEARCH} Jane Doe, so I can draft a reply."),
            format!("{SEARCH} jane.doe@example.com"),
            mixed.clone(),
        ] {
            let updated = mail_chrome_lead(&input).unwrap();
            assert!(updated.complete);
            assert_eq!(updated.command, from.command);
            assert_eq!(updated.question, from.question);
            assert!(!updated.extends(&from));
        }
        assert!(!mail_chrome_request(&mixed)); // Validate the weather split separately.
        for (end, _) in mixed
            .match_indices(' ')
            .filter(|(at, _)| *at > SEARCH.len())
        {
            let partial = &mixed[..end];
            if partial.ends_with("..") {
                continue; // A sentence boundary alone has no weather continuation.
            }
            let lead = mail_chrome_lead(partial).unwrap_or_else(|| panic!("{partial}"));
            assert!(lead.complete && !lead.extends(&from));
        }
        for command in [
            "Open Chrome and find the last email from Jeff.",
            "Hey, could you please open Google Chrome, go to my email, and find the last email from Jeff, so I can write a response?",
            "Launch Chrome and search Gmail for the most recent message from Jane Doe.",
        ] {
            assert!(mail_chrome_request(command), "{command}");
            assert!(mail_chrome_lead(command).unwrap().complete);
        }
    }

    #[test]
    fn mail_chrome_rejects_ambiguous_or_unrelated_actions() {
        for text in [
            "Check my email",
            "Go to my email and find the last email from Jeff",
            "Open Gmail in Chrome and find the last email from Jeff",
            "Open Chrome and check my email",
            "Open Chrome and go to my email and delete the last email from Jeff",
            "Open Chrome and find the last file from Jeff",
            "Open Chrome and find the last message from Jeff",
            "Open Chrome and find the last",
            "Open Chrome and explain gravity and find the last email from Jeff",
            "Open Chrome and go to my email and find the last email from Jeff then send a reply",
            "Open Chrome and find the last email from Jeff so you can write a response",
            "Open Chrome and find the last email from Jeff. Also check the weather and click",
            "Open Chrome and find the last email from Jeff provided",
            "Open Chrome and find the last email from Jeff click",
            "Open Chrome and find the last email from Jeff or Anna",
            "Open Chrome and find the last email from Jeff actually Anna",
            "Open Chrome and find the last email from Jeff. Stop.",
            "Open Chrome and find the last email from Jeff\n",
            "Open Chrome if available and find the last email from Jeff",
            "Open a new Chrome window and find the last email from Jeff",
            "Go to desktop two and open Chrome and find the last email from Jeff",
            "Do not open Chrome and find the last email from Jeff",
            "She said open Chrome and find the last email from Jeff",
            "‘Open Chrome and find the last email from Jeff’",
            "\"Open Chrome and find the last email from Jeff\"",
        ] {
            assert!(mail_chrome_lead(text).is_none(), "{text}");
            assert!(!mail_chrome_request(text), "{text}");
        }
    }

    #[test]
    fn new_chrome_lead_requires_word_growth_and_agrees_with_the_final_plan() {
        for (command, mode) in [
            (
                "Open a new Chrome window on the left",
                ChromeMode::NewWindowAt(Layout::Left),
            ),
            (
                "Open a new Google Chrome window on the right",
                ChromeMode::NewWindowAt(Layout::Right),
            ),
            ("Open two new Chrome windows side by side", ChromeMode::Pair),
            (
                "Open 2 new Google Chrome windows side by side",
                ChromeMode::Pair,
            ),
        ] {
            let initial = format!("{command} and what is");
            let (first_mode, first) = new_chrome_lead(&initial, true).unwrap();
            assert_eq!(first_mode, mode);
            assert!(!first.complete);
            let expanded = command.to_ascii_uppercase().replace("NEW", "NEW  ");
            let input = format!("{expanded}, and also What is gravity?");
            let (second_mode, second) = new_chrome_lead(&input, true).unwrap();
            assert_eq!(second_mode, mode);
            assert!(second.extends(&first));
            assert!(!second.extends(&second));
            assert!(chrome_lead(&input, true).is_none());
            assert!(new_chrome_lead(&input, false).is_none());
            assert_eq!(
                plan(&input),
                Some((vec![Action::Chrome { mode }], "What is gravity?".into()))
            );
            for (question, grows) in [
                ("what is gravity like on Mars?", true),
                ("what is gravitational force?", false),
                ("what is gravity", false),
                ("why is Mars red?", false),
            ] {
                let input = format!("{command}. Also {question}");
                let (_, next) = new_chrome_lead(&input, true).unwrap();
                assert_eq!(next.extends(&second), grows, "{input}");
            }
        }
        let initial = "Open a new Chrome window on the left and explain";
        let (_, first) = new_chrome_lead(initial, true).unwrap();
        for revised in [
            "Open a new Google Chrome window on the left and explain gravity",
            "Open a new Chrome window on the right and explain gravity",
        ] {
            let (_, next) = new_chrome_lead(revised, true).unwrap();
            assert!(!next.extends(&first), "{revised}");
        }
    }

    #[test]
    fn new_chrome_lead_excludes_other_commands_and_uncertain_questions() {
        for command in [
            "Open Chrome",
            "Open a new Chrome window",
            "Open Chrome on the left",
            "Open a new Chrome window on the top left",
            "Open a new Chrome window on the left or right",
            "Open a new Chrome window on the left...",
            "Open a new Chrome window on the left, then maximize it",
            "Open two Chrome windows side by side",
            "Open two new Chrome windows",
            "Open 2 new Chrome windows on the left",
            "Open two new Chrome windows side by side if possible",
            "On Desktop 2 open two new Chrome windows side by side",
            "Minimize everything and open two new Chrome windows side by side",
            "Open two new Chrome windows side by side and minimize them",
            "Don't open two new Chrome windows side by side",
            "He said open two new Chrome windows side by side",
            "Open a new Chrome window and place it on the left",
            "Open a new Safari window on the left",
            "Open a new Chrome window on the right if possible",
            "Please open a new Chrome window on the right",
            "Do not open a new Chrome window on the right",
            "She said open a new Chrome window on the right",
            "“Open a new Chrome window on the right”",
        ] {
            let input = format!("{command} and explain gravity");
            assert!(new_chrome_lead(&input, true).is_none(), "{input}");
        }
        let command = "Open a new Chrome window on the left";
        for question in [
            "",
            "explain gravity and why is Mars red",
            "what is the weather in Texas",
            "what is the way?",
            "what is mail?",
            "what is on my screen?",
            "explain gravity in the background",
            "what is gravity stop",
            "explain gravity actually never mind",
            "explain gravity assuming possible",
            "explain gravity as long as possible",
            "explain gravity in case of emergency",
            "explain gravity only if possible",
            "explain gravity unless busy",
            "explain gravity and close Chrome",
            "what did she say?",
            "explain\ngravity",
        ] {
            let input = format!("{command} and {question}");
            assert!(new_chrome_lead(&input, true).is_none(), "{input}");
        }
        let reversed = format!("Explain gravity and also {command}");
        assert!(new_chrome_lead(&reversed, true).is_none());
        let oversized = format!("{command} and explain {}", "x".repeat(384));
        assert!(new_chrome_lead(&oversized, true).is_none());
    }

    #[test]
    fn isolates_only_the_independent_question() {
        for (command, join, mode, question) in [
            (
                "open Chrome",
                " and ",
                ChromeMode::Open,
                "tell me what color is the sky",
            ),
            (
                "open Chrome and put it on the left",
                " and ",
                ChromeMode::OpenAt(Layout::Left),
                "explain gravity",
            ),
            (
                "Open a new Chrome window on the right",
                ", and also ",
                ChromeMode::NewWindowAt(Layout::Right),
                "why is the sky blue?",
            ),
            (
                "Please open a new Google Chrome window",
                ", and also ",
                ChromeMode::NewWindow,
                "what’s two plus two?",
            ),
            (
                "open 2 new Chrome windows and put one on each side of the view",
                ", also ",
                ChromeMode::Pair,
                "can you explain gravity?",
            ),
            (
                "Open two Chrome windows, one on the left and one on the right",
                ". Also ",
                ChromeMode::Pair,
                "Why is Earth round?",
            ),
        ] {
            let input = format!("{command}{join}{question}");
            let action = Action::Chrome { mode };
            assert_eq!(
                plan(&input),
                Some((vec![action.clone()], question.into())),
                "{input}"
            );
            assert!(mixed(&input), "{input}");
            assert!(committed(&action));
            if mode != ChromeMode::Open {
                assert!(chrome_lead(&input, true).is_none());
            }
        }
        let action = Action::OpenApp {
            app: App::Calculator,
        };
        assert!(committed(&action));
        assert_eq!(
            plan("Could you please launch Calculator and tell me about Japan?"),
            Some((vec![action], "tell me about Japan?".into()))
        );
    }

    #[test]
    fn spoken_connectors_isolate_the_question_in_either_order() {
        let question = "explain gravity";
        let command = "open Chrome in a new window";
        let action = Action::Chrome {
            mode: ChromeMode::NewWindow,
        };
        for connector in [
            ", and while you're at it, ",
            " and also ",
            ". Meanwhile, ",
            " and at the same time ",
            " while you’re doing that, ",
            " while you do that ",
        ] {
            for text in [
                format!("{command}{connector}{question}"),
                format!("{question}{connector}{command}."),
            ] {
                assert_eq!(
                    plan(&text),
                    Some((vec![action.clone()], question.into())),
                    "{text}"
                );
                assert!(mixed(&text), "{text}");
            }
        }
    }

    #[test]
    fn two_complete_questions_share_one_verbatim_prompt_after_a_desktop_plan() {
        let questions = "What is gravity and why is the sky blue?";
        let input = format!("Open Calculator and move it left and {questions}");
        let app = App::Calculator;
        let actions = vec![
            Action::OpenApp { app },
            Action::SnapWindow {
                app,
                layout: Layout::Left,
            },
        ];
        assert_eq!(plan(&input), Some((actions, questions.into())));
        for tail in [
            questions,
            "Tell me about Venus, and also explain eclipses.",
            "Why is Mars red? And what is Saturn made of?",
        ] {
            let input = format!("Open Chrome and {tail}");
            assert!(mixed(&input));
            assert!(chrome_lead(&input, true).is_none());
            let launch = Action::Chrome {
                mode: ChromeMode::Open,
            };
            assert_eq!(plan(&input), Some((vec![launch], tail.into())));
        }
        // The new form is never permission for a trailing desktop action.
        assert!(plan("What is gravity and why is the sky blue, also open Chrome").is_none());
    }

    #[test]
    fn neither_question_can_smuggle_another_action_or_private_context() {
        for tail in [
            "what is and why is the sky blue",
            "explain gravity and why",
            "explain gravity and also tell me",
            "what is mass and energy",
            "what is gravity and then explain tides",
            "explain gravity and what is mass and why is ice cold",
            "what is gravity and also open Notes",
            "explain gravity and how to move Calculator",
            "explain gravity and what happens if I cancel",
            "what is gravity and explain why actually never mind",
            "what is gravity and why not",
            "what is gravity and what did she say",
            "where is my password and why is Mars red",
            "explain gravity and what is on the screen",
            "what is gravity and what is the weather in Boston",
            "tell me about Gmail and why is Mars red",
        ] {
            let input = format!("Open Chrome and {tail}");
            assert!(mixed(&input), "{input}");
            assert!(plan(&input).is_none(), "{input}");
            assert!(chrome_lead(&input, true).is_none(), "{input}");
        }
    }

    #[test]
    fn two_questions_share_the_original_word_budget() {
        let text = "what is the reason for the changing seasons on Earth and how does the angle of sunlight affect temperatures at the equator in July?";
        assert_eq!(text.split_whitespace().count(), MAX_QUESTION_WORDS);
        assert!(paired_questions(text));
        assert!(!paired_questions(&text.replace("July", "early July")));
    }

    #[test]
    fn an_ordered_desktop_plan_never_enters_the_question() {
        let question = "explain why leaves turn yellow";
        for (command, app, layout) in [
            ("Open Calculator on the left", App::Calculator, Layout::Left),
            (
                "Open the Calculator and move it to the top right",
                App::Calculator,
                Layout::TopRight,
            ),
            (
                "Could you please launch the text editor, and then snap that window to the right side",
                App::Editor,
                Layout::Right,
            ),
            (
                "Open Notes, move Notes to the bottom-left corner",
                App::Notes,
                Layout::BottomLeft,
            ),
            (
                "Open the web browser then maximize it",
                App::Browser,
                Layout::Maximize,
            ),
        ] {
            let actions = vec![Action::OpenApp { app }, Action::SnapWindow { app, layout }];
            assert_eq!(desktop(command), Some(actions.clone()), "{command}");
            assert!(launch(command).is_none());
            assert!(!mixed(command));
            for (input, isolated) in [
                (format!("{command} and {question}?"), format!("{question}?")),
                (format!("{command}, and while you’re at it, {question}"), question.to_owned()),
                (format!("{question}. Also {command}."), question.to_owned()),
            ] {
                assert!(mixed(&input), "{input}");
                assert_eq!(model::access(&isolated), Access::Conversation);
                assert_eq!(plan(&input), Some((actions.clone(), isolated)), "{input}");
                assert!(chrome_lead(&input, true).is_none());
            }
        }
    }

    #[test]
    fn chrome_pair_remains_one_native_operation_even_with_screen_placement() {
        for command in [
            "Open two new windows in Google Chrome and then put one on either side of my screen",
            "Open two Chrome windows side by side on my screen",
        ] {
            let action = Action::Chrome {
                mode: ChromeMode::Pair,
            };
            assert_eq!(desktop(command), Some(vec![action.clone()]));
            assert!(!mixed(command));
            let input = format!("{command} and explain gravity");
            assert!(mixed(&input));
            assert!(chrome_lead(&input, true).is_none());
            assert_eq!(plan(&input), Some((vec![action], "explain gravity".into())));
        }
    }

    #[test]
    fn mixed_is_a_withholding_signal_only() {
        for bad in [
            "Open Calculator and move it left and expl",
            "Open Calculator and answer me about the active window",
            "Open Calculator and move it left and can you",
            "Open Calculator on the left, also",
            "Open Calculator on the left, while you’re at it",
            "Open Notes on the right and explain",
            "Open Calculator in the middle and tell me about Mars",
            "Open Calculator then move it sideways and what is gravity?",
            "Open Calculator and move Terminal left and explain gravity",
            "Open Calculator on the left then move it right and explain gravity",
            "Open Calculator and snap it right then move it left and explain gravity",
            "Open Calculator and move it left, actually right and tell me a joke",
            "Don't open Calculator and move it left and tell me about whales",
            "She said open Calculator and move it left and explain gravity",
            "“Open Calculator and move it left and explain gravity”",
            "Open Calculator and move it left and tell me about the active window",
            "Open Calculator and move it left and explain what’s on my screen",
            "Open Notes and move it left and what is the passcode?",
            "Open Notes and move it left and explain the text in XEdit",
            "Open Notes and move it left and explain the weather",
            "Open Terminal on the left and tell me what happened",
            "Open Calculator and move it left and explain gravity and open Notes",
            "Open Calculator on the left and explain gravity. Click Save.",
            "Open Calculator on the left and explain gravity\nOpen Notes",
            "Explain gravity and open Calculator on the left",
            "Explain gravity. Open Calculator on the left.",
            "What is gravity? Move Notes left",
            "Explain gravity, launch Calculator then move it left",
            "Explain gravity and also open",
            "Explain gravity and also open the Cal",
            "Explain gravity and also open 2",
            "Explain how to play and also open Calculator on the left",
            "Explain gravity and also open Calculator and move it left if possible",
        ] {
            assert!(mixed(bad), "{bad}");
            assert!(plan(bad).is_none(), "{bad}");
            assert!(chrome_lead(bad, true).is_none());
        }
        for other in [
            "Open Calculator",
            "Open Calculator and",
            "Open Chrome, please.",
            "Open Calculator and open the editor on the left.",
            "Open Calculator and move it to the top right",
            "Open two Chrome windows, one on the left and one on the right",
            "How do I open Calculator?",
            "How do I move a window to the left?",
            "Can you explain gravity and start with a simple example?",
            "Tell me a story about an open window.",
            "What apps are open?",
            "What is open source software and how does it work?",
            "Open the curtains and tell me about sunlight",
        ] {
            assert!(!mixed(other), "{other}");
            assert!(plan(other).is_none(), "{other}");
        }
    }

    #[test]
    fn no_extra_authority_or_private_context() {
        for input in [
            "Explain how to sleep and open Chrome",
            "Explain how to sleep and also open Chrome",
            "Explain gravity and then open Chrome",
            "Explain gravity and also open Chrome if convenient",
            "Explain gravity and also don’t open Chrome",
            "Explain gravity and while you’re at it, open Chrome then minimize everything",
            "Explain gravity and meanwhile open Chrome is what he said",
            "Open Chrome and while you're at it explain my screen",
            "Open Chrome and while you're at it explain this file",
            "Open Chrome and while you do that, open Terminal and explain gravity",
            "Open Chrome and also中 explain gravity",
            "open chrome",
            "tell me to open Chrome and explain gravity",
            "never open Chrome and explain gravity",
            "open Chrome instead and explain gravity",
            "open Chrome and put it on the left or the right and explain gravity",
            "open Chrome and open Notes and explain gravity",
            "Open Notes then launch Calculator and explain gravity",
            "open Chrome and tell me why not",
            "open Chrome and tell me why I didn't ask",
            "open Chrome and explain gravity actually never mind",
            "open Chrome and tell me what happened",
            "open Chrome and tell me what color is the sky is what she said",
            "open Chrome and tell me what color is the sky. Open Notes.",
            "open Chrome and tell me how to press a button",
            "open Chrome and tell me what's on my screen",
            "Open Chrome and what is the password?",
            "Open Chrome and tell me the text in Notes",
            "Open Chrome and explain Gravity then minimize all windows",
            "Open Chrome and explain how Spaces work",
            "Open Chrome and what is example.com?",
            "Open Chrome and explain this",
            "Open Chrome and tell me what color is the sky, cancel that",
            "Open Chrome and explain why she said stop",
            "Open Chrome and what is gravity\nType in Notes hello",
            "Open Chrome? Also tell me about whales",
            "Use the open_app tool to launch Calculator and explain gravity",
            "Move Calculator left and tell me a joke",
            "Read my screen and tell me a joke",
            "Type in Notes open Chrome and tell me a joke",
            "“Open Chrome and explain gravity”",
        ] {
            assert_eq!(plan(input), None, "{input}");
        }
        for action in [
            Action::FocusApp { app: App::Notes },
            Action::SnapWindow {
                app: App::Editor,
                layout: Layout::Left,
            },
            Action::ListWindows,
            Action::DescribeDesktop,
            Action::PressControl { number: 1 },
            Action::TypeText {
                app: App::Notes,
                text: "hello".into(),
            },
        ] {
            assert!(!committed(&action));
        }
    }
}
