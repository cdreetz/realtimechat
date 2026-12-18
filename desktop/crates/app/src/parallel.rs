//! Split an explicit launch and an independent question. Only a plain
//! Chrome activation can qualify here before the final voice transcript.
//! Only the independently validated question is a conversation prompt. The caller must enforce
//! Access::Conversation even if the provider returns a tool call.
use crate::model::{self, Access};
use rt_protocol::Action;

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

// None is ineligible even as early evidence. A question consisting only
// of its introduction can establish continuity, never launch anything.
fn question_complete(text: &str) -> Option<bool> {
    let lower = text.to_ascii_lowercase().replace('’', "'");
    let body = lower.strip_suffix(['?', '!', '.']).unwrap_or(&lower);
    let words: Vec<_> = body.split_whitespace().collect();
    if words.len() > 24 || rt_engine::retracts_or_reports(&words) {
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
        calculator notes note notepad finder";
    const INSTRUCTION: &str = "
        and also then first next meanwhile again now instead please open opened
        launch launched start started create close quit exit go bring show use tool tools call get find
        switch focus minimize minimise maximize maximise tile arrange place put move snap resize
        click press activate select choose type write insert enter paste copy delete clear save send run
        execute install check inspect describe read look search tell ask explain change correct wrong
        undo retract scratch skip ignore forget disregard repeat command instruction result worked succeed
        succeeded success failed happened";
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

pub(crate) fn split(input: &str) -> Option<(Action, String)> {
    if input.len() > 384 || input.contains(char::is_control) {
        return None;
    }
    for Clauses {
        first,
        second,
        explicit,
    } in clauses(input)
    {
        if independent(second) {
            if let Some(action) = launch(first) {
                return Some((action, second.to_owned()));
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
            if let Some(action) = launch(command) {
                return Some((action, first.to_owned()));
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
}

impl ChromeLead {
    pub(super) fn extends(&self, previous: &Self) -> bool {
        self.complete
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
        Some(ChromeLead {
            complete,
            command,
            question: pair
                .second
                .trim_end_matches(['?', '.', '!', ','])
                .split_ascii_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
                .to_ascii_lowercase(),
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use rt_protocol::{App, ChromeMode, Layout};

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
                split(&input),
                Some((action.clone(), question.into())),
                "{input}"
            );
            assert!(committed(&action));
        }
        let action = Action::OpenApp {
            app: App::Calculator,
        };
        assert!(committed(&action));
        assert_eq!(
            split("Could you please launch Calculator and tell me about Japan?"),
            Some((action, "tell me about Japan?".into()))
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
                    split(&text),
                    Some((action.clone(), question.into())),
                    "{text}"
                );
            }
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
            "open Chrome and put it on the left and explain gravity",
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
            assert_eq!(split(input), None, "{input}");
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
