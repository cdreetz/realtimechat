//! Evidence for a literal Chrome activation only. A private sender, a
//! purpose, or a forecast can sustain a prefix but cannot add progress.
use super::{after_navigation, parse, request_start, sender};

/// Interim recognizers sometimes supply a pronoun or repeat the mailbox
/// noun while decoding the search. This is never evidence for a launch.
/// Only a complete, literal mailbox and unfinished search can recover.
pub(crate) fn interrupted_search(text: &str) -> bool {
    if text.len() > 512 || !text.is_ascii() || text.contains(char::is_control) {
        return false;
    }
    let text = text.trim();
    let body = text.strip_suffix(['.', '?', '!']).unwrap_or(text);
    let Some((prefix, noun)) = body.rsplit_once(' ') else {
        return false;
    };
    let Some((_, key, ready)) = chrome_prefix(prefix, false) else {
        return false;
    };
    let last = key.split_ascii_whitespace().next_back();
    match noun.to_ascii_lowercase().as_str() {
        "one" => ready && matches!(last, Some("last" | "latest" | "newest" | "recent")),
        "mail" | "email" | "e-mail" => !ready && matches!(last, Some("my" | "the")),
        _ => false,
    }
}

/// The key ends at "from" at the latest. Every returned word must match
/// the closed grammar below, independent of the eventual sender consent.
pub(crate) fn chrome_prefix(text: &str, final_only: bool) -> Option<(String, String, bool)> {
    if text.len() > 512 || !text.is_ascii() || text.contains(char::is_control) {
        return None;
    }
    let text = text.trim();
    let body = text.strip_suffix(['.', '?', '!']).unwrap_or(text);
    let lower = body.to_ascii_lowercase();
    let end = lower.find("chrome")? + "chrome".len();
    let command = rt_engine::plain_chrome_open(&body[..end])?;
    let lower = lower.replace(',', " , ");
    let words: Vec<_> = lower.split_ascii_whitespace().collect();
    let words = request_start(&words);
    if rt_engine::retracts_or_reports(words) {
        return None;
    }
    let rest = match words {
        ["open" | "launch", "google", "chrome", tail @ ..]
        | ["open" | "launch", "chrome", tail @ ..] => tail,
        _ => return None,
    };
    let request = after_navigation(rest)?;
    let (public, private) = match request.iter().position(|&word| word == "from") {
        Some(index) => request.split_at(index + 1),
        None => (request, &[][..]),
    };
    let ready = search_prefix(public)?;
    if (!private.is_empty() || final_only)
        && parse(text).is_none()
        && (final_only || !unfinished_purpose(private))
    {
        return None;
    }
    // A second apparent name may instead be a correction, a condition
    // or another command. Use stricter checks than the final review path.
    if private.iter().any(|w| {
        matches!(
            *w,
            "one"
                | "assuming"
                | "provided"
                | "depending"
                | "otherwise"
                | "whether"
                | "once"
                | "unless"
                | "background"
                | "task"
                | "work"
                | "move"
                | "click"
                | "type"
                | "press"
                | "launch"
                | "run"
                | "execute"
                | "upload"
                | "download"
                | "copy"
                | "paste"
                | "print"
                | "share"
                | "quit"
                | "exit"
                | "abort"
                | "minimize"
                | "maximize"
                | "desktop"
                | "window"
                | "windows"
                | "spaces"
        )
    }) {
        return None;
    }
    // Normalize optional commas after the greeting and mailbox, but
    // retain every actual word, including the exact spoken connector.
    let key = rest[..rest.len() - private.len()]
        .iter()
        .copied()
        .filter(|&word| word != ",")
        .collect::<Vec<_>>()
        .join(" ");
    Some((command, key, ready))
}

fn search_prefix(words: &[&str]) -> Option<bool> {
    let (rest, mailbox) = match words {
        ["go", "to", rest @ ..] | ["open" | "use", rest @ ..] => {
            let rest = rest.strip_prefix(&["my"]).unwrap_or(rest);
            let ["mail" | "email" | "gmail" | "inbox", rest @ ..] = rest else {
                return None;
            };
            if rest.is_empty() {
                return Some(false);
            }
            (after_navigation(rest)?, true)
        }
        _ => (words, false),
    };
    let (rest, mailbox) = match rest {
        [] if mailbox => return Some(false),
        ["find" | "get" | "show", tail @ ..] => {
            (tail.strip_prefix(&["me"]).unwrap_or(tail), mailbox)
        }
        ["search", "gmail", "for", tail @ ..] => (tail, true),
        ["look" | "search", "for", tail @ ..] => (tail, mailbox),
        _ => return None,
    };
    let rest = match rest {
        ["the" | "my", tail @ ..] => tail,
        _ => rest,
    };
    let rest = match rest {
        [] | ["most"] if mailbox => return Some(false),
        ["last" | "latest" | "newest", tail @ ..] | ["most", "recent", tail @ ..] => tail,
        _ => return None,
    };
    match rest {
        [] if mailbox => Some(true),
        ["mail" | "email" | "e-mail"] | ["mail" | "email" | "e-mail", "from"] => Some(true),
        ["message"] | ["message", "from"] if mailbox => Some(true),
        _ => None,
    }
}

fn unfinished_purpose(private: &[&str]) -> bool {
    let Some(index) = private.iter().position(|&w| w == "so") else {
        return false;
    };
    let (name, rest) = private.split_at(index);
    sender(name.strip_suffix(&[","]).unwrap_or(name)).is_some()
        && matches!(
            rest,
            ["so"]
                | ["so", "i"]
                | ["so", "i", "can"]
                | ["so", "i", "can", "write" | "draft"]
                | ["so", "i", "can", "write" | "draft", "a"]
        )
}
