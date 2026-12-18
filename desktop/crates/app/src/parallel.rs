//! Final-only split for an explicit launch and an independent question.
//! Only the suffix is a conversation prompt. The caller must enforce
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
    let lower = text.to_ascii_lowercase().replace('’', "'");
    let body = lower.strip_suffix(['?', '!', '.']).unwrap_or(&lower);
    let words: Vec<_> = body.split_whitespace().collect();
    if words.len() > 24 || rt_engine::retracts_or_reports(&words) {
        return false;
    }
    let words = polite(&words);
    let topic = match words {
        ["explain", "how" | "why" | "what", rest @ ..]
        | ["explain", rest @ ..]
        | ["tell", "me", "about", rest @ ..] => rest,
        ["tell", "me", "a", "joke" | "riddle" | "story"] => &words[2..],
        _ => match words.strip_prefix(&["tell", "me"]).unwrap_or(words) {
            ["what" | "what's" | "why" | "how" | "who" | "where" | "which", rest @ ..] => rest,
            _ => return false,
        },
    };
    !topic.is_empty()
        && topic.iter().all(|w| {
            (w.bytes().all(|b| b.is_ascii_alphabetic())
                || (w.len() <= 4 && w.bytes().all(|b| b.is_ascii_digit())))
                && !rt_engine::blocks_command(w)
                && !dependent(w)
        })
        && model::access(text) == Access::Conversation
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

pub(crate) fn split(input: &str) -> Option<(Action, String)> {
    if input.len() > 384 || input.contains(char::is_control) {
        return None;
    }
    let text = input.trim();
    let mut remaining = text;
    while let Some((token, rest)) = remaining.split_once(' ') {
        let prefix = &text[..text.len() - remaining.len()];
        remaining = rest.trim_start();
        if !token.eq_ignore_ascii_case("and") && !token.eq_ignore_ascii_case("also") {
            continue;
        }
        let prefix = prefix.trim_end();
        let prefix = prefix.strip_suffix([',', '.']).unwrap_or(prefix).trim_end();
        let mut question = remaining;
        if token.eq_ignore_ascii_case("and") {
            if let Some((word, suffix)) = question.split_once(' ') {
                if word.eq_ignore_ascii_case("also") {
                    question = suffix.trim_start();
                }
            }
        }
        // A Chrome pair can itself contain "and". Only an entire launch
        // command followed by an entire question constitutes a boundary.
        if independent(question) {
            return launch(prefix).map(|action| (action, question.to_owned()));
        }
    }
    None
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
    fn no_extra_authority_or_private_context() {
        for input in [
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
