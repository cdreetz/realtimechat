//! A final request may propose a sender search for local review. No URL,
//! search syntax, message selection or reply instruction comes from speech.

mod activation;
pub(crate) use activation::{chrome_prefix, interrupted_search};

/// Broader than the command grammar. A partial, correction, quotation or
/// unsupported request can already contain a private name or mailbox query.
pub(crate) fn sensitive(text: &str) -> bool {
    let mut mail = false;
    let mut message = false;
    let mut recent = false;
    let mut from = false;
    let mut navigation = false;
    let folded = text.to_ascii_lowercase();
    for word in folded.split(|c: char| !c.is_alphanumeric()) {
        match word {
            "gmail" | "mailbox" | "inbox" | "outbox" => return true,
            "email" | "emails" | "mail" | "mails" => mail = true,
            "message" | "messages" => message = true,
            "last" | "latest" | "newest" | "recent" | "previous" => recent = true,
            "from" => from = true,
            "find" | "search" | "look" | "locate" | "fetch" | "get" | "show" | "read" | "open"
            | "launch" | "go" | "check" | "access" | "visit" | "see" | "review" | "chrome"
            | "forward" | "delete" | "archive" | "send" => navigation = true,
            _ => {}
        }
    }
    (mail && (navigation || recent || from)) || (message && (navigation || recent) && from)
}

fn after_navigation<'a, 'b>(words: &'a [&'b str]) -> Option<&'a [&'b str]> {
    let rest = words.strip_prefix(&[","]).unwrap_or(words);
    match rest {
        ["and", "then", tail @ ..] | ["and" | "then" | "to", tail @ ..] => Some(tail),
        _ if words.starts_with(&[","]) => Some(rest),
        _ => None,
    }
}

fn request_start<'a, 'b>(tokens: &'a [&'b str]) -> &'a [&'b str] {
    let words = match tokens {
        ["hey" | "hi" | "okay" | "ok", rest @ ..] => rest.strip_prefix(&[","]).unwrap_or(rest),
        words => words,
    };
    let words = words.strip_prefix(&["please"]).unwrap_or(words);
    let words = match words {
        ["can" | "could" | "would" | "will", "you", rest @ ..] => rest,
        _ => words,
    };
    words.strip_prefix(&["please"]).unwrap_or(words)
}

/// Match the whole utterance only. A bare mail search also requires the
/// caller to show the fixed Gmail destination and obtain explicit consent.
pub(crate) fn parse(text: &str) -> Option<String> {
    if text.len() > 512 || !text.is_ascii() || text.contains(char::is_control) {
        return None;
    }
    let text = text.trim();
    let text = text.strip_suffix(['.', '?', '!']).unwrap_or(text);
    let text = text.to_ascii_lowercase().replace(',', " , ");
    let tokens: Vec<_> = text.split_ascii_whitespace().collect();
    let words = request_start(&tokens);
    if rt_engine::retracts_or_reports(words) {
        return None;
    }
    let words = match words {
        ["open" | "launch", "google", "chrome", rest @ ..]
        | ["open" | "launch", "chrome", rest @ ..] => after_navigation(rest)?,
        _ => words,
    };
    let mut mailbox = false;
    let words = match words {
        ["go", "to", rest @ ..] | ["open" | "use" | "in", rest @ ..] => {
            let rest = rest.strip_prefix(&["my"]).unwrap_or(rest);
            let ["email" | "mail" | "gmail" | "inbox", rest @ ..] = rest else {
                return None;
            };
            let rest = rest.strip_prefix(&["inbox"]).unwrap_or(rest);
            let rest = match rest {
                ["in", "google", "chrome", tail @ ..] | ["in", "chrome", tail @ ..] => tail,
                _ => rest,
            };
            mailbox = true;
            if words.starts_with(&["in"]) {
                rest.strip_prefix(&[","]).unwrap_or(rest)
            } else {
                after_navigation(rest)?
            }
        }
        _ => words,
    };
    let words = match words {
        ["find" | "show" | "get", rest @ ..] => rest.strip_prefix(&["me"]).unwrap_or(rest),
        ["look" | "search", "for", rest @ ..] => rest,
        ["search", "gmail", "for", rest @ ..] => {
            mailbox = true;
            rest
        }
        _ => return None,
    };
    let words = match words {
        ["the" | "my", rest @ ..] => rest,
        _ => words,
    };
    let words = match words {
        ["last" | "latest" | "newest", rest @ ..] | ["most", "recent", rest @ ..] => rest,
        _ => return None,
    };
    let [kind, "from", rest @ ..] = words else {
        return None;
    };
    let rest = match rest {
        [name @ .., "please"] => name.strip_suffix(&[","]).unwrap_or(name),
        _ => rest,
    };
    // This describes what the speaker plans to do. Never accept a request
    // for the agent to write, send, reply or perform another action.
    let rest = match rest {
        [name @ .., "so", "i", "can", "write" | "draft", "a", "response" | "reply"]
        | [name @ .., "so", "i", "can", "reply" | "respond"] => {
            name.strip_suffix(&[","]).unwrap_or(name)
        }
        _ => rest,
    };
    let rest = match rest {
        [name @ .., "in", "gmail"] => {
            mailbox = true;
            name
        }
        _ => rest,
    };
    if !(matches!(*kind, "email" | "e-mail" | "mail") || mailbox && *kind == "message") {
        return None;
    }
    sender(rest)
}

fn sender(words: &[&str]) -> Option<String> {
    if let [address] = words {
        if let Some((local, domain)) = address.split_once('@') {
            let part = |s: &str| {
                !s.is_empty()
                    && !s.starts_with('-')
                    && !s.ends_with('-')
                    && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            };
            return (local.len() <= 64
                && local.split(['.', '_']).all(part)
                && domain.len() <= 128
                && domain.split('.').all(|s| s.len() <= 63 && part(s))
                && domain.rsplit_once('.').is_some_and(|(_, tld)| {
                    tld.len() >= 2 && tld.bytes().all(|b| b.is_ascii_alphabetic())
                }))
            .then(|| (*address).to_owned());
        }
    }
    const RESERVED: &str = "a an the me us my your him her it them this that those someone anyone
        and then also now please thanks from to in on at for with about by so as is was of into
        last latest newest recent yesterday today tomorrow week month year ago subject has label
        gmail mail email inbox chrome message find look search get open show check read go send
        draft write reply respond response forward delete archive close switch ignore scratch
        forget undo retract change disregard stop cancel wrong okay cc bcc is filename replyto
        deliveredto older newer category";
    if !(1..=2).contains(&words.len())
        || words.iter().any(|w| {
            !(2..=32).contains(&w.len())
                || !w.bytes().all(|b| b.is_ascii_alphabetic())
                || rt_engine::blocks_command(w)
                || RESERVED
                    .split_ascii_whitespace()
                    .any(|reserved| reserved == *w)
        })
    {
        return None;
    }
    let mut name = words.join(" ");
    // All words are nonempty ASCII. Preserve the space between name parts.
    let mut offset = 0;
    for word in words {
        name[offset..offset + 1].make_ascii_uppercase();
        offset += word.len() + 1;
    }
    Some(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    const REQUEST: &str = "hey can you open chrome and go to my email and find the last email from jeff so i can write a response";

    #[test]
    fn a_review_proposal_contains_only_the_sender() {
        for (text, expected) in [
            (REQUEST, "Jeff"),
            (
                "Hey, could you please open Google Chrome, go to my email, and find the last email from Jeff, so I can write a response?",
                "Jeff",
            ),
            ("Please find the last email from JANE DOE.", "Jane Doe"),
            ("Show me my latest mail from Jane Doe, please.", "Jane Doe"),
            ("Open Gmail in Chrome and find my last message from Jeff.", "Jeff"),
            ("Search Gmail for the most recent message from Jane Doe.", "Jane Doe"),
            ("In Gmail find the newest email from Jeff so I can reply.", "Jeff"),
            ("Find the latest e-mail from JANE@EXAMPLE.COM.", "jane@example.com"),
            ("Find the last message from jane.doe@my-domain.example in Gmail.", "jane.doe@my-domain.example"),
        ] {
            assert!(sensitive(text), "{text}");
            assert_eq!(parse(text).as_deref(), Some(expected), "{text}");
        }
    }

    #[test]
    fn partials_and_malformed_searches_stay_local() {
        for (i, _) in REQUEST.match_indices(' ') {
            let partial = &REQUEST[..i];
            if partial.contains("email") {
                assert!(sensitive(partial), "{partial}");
            }
        }
        for text in [
            "Search my inbox",
            "Go to my e-mail",
            "Please open Chrome and check my emails",
            "Find the latest email fro",
            "Find the last message from Jeff",
            "Read my last email from Jeff",
            "Forward the last email from Jeff",
            "Find the email from Jeff",
            "Look up Jeff's emails",
            "Find the last mail from",
            "Open Gmail and forward the message",
            "Do not find the last email from Jeff",
            "Don't open Chrome and find the last email from Jeff",
            "She said find the last email from Jane",
            "“Find the last email from Jeff”",
            "Find the last email from Jeff and respond",
            "Find the last email from Jeff so you can write a response",
            "Find the last email from Jeff instead of Jane",
            "Find the last email from Jeff. Forward it to Alice.",
            "Find the last email from Jeff\nOpen Terminal",
            "Find the last email from Jeff, no Jane",
            "Find the last email from Jeff take that back",
            "Find the last email from Jeff actually Jane",
            "Find the last email from Jeff or Jane",
            "Find the last email from Jeff, Jane",
            "Find the last email from Jeff cancel",
            "Find the last email from Jeff now",
            "Find the last email from Jeff wrote",
        ] {
            assert!(sensitive(text), "{text}");
            assert_eq!(parse(text), None, "{text}");
        }
    }

    #[test]
    fn no_search_operators_urls_or_quoted_sender_tokens() {
        for sender in [
            "https://example.invalid",
            "example.com",
            "from:jeff",
            "jeff OR jane",
            "jeff -label:sent",
            "{Jane Doe}",
            "jane@example.com?x=1",
            "jane@example.com#inbox",
            "jane@example.com/other",
            "jane@-example.com",
            "jane..doe@example.com",
            "jane@example..com",
            "jane@@example.com",
            "@example.com",
            "jane@localhost",
            "Jane%20Doe",
            "\"Jeff\"",
            "(Jeff)",
            "Jeff\u{200b}",
            "Jeff; open",
            "me",
            "someone",
            &"x".repeat(513),
        ] {
            let text = format!("Find the last email from {sender}");
            assert!(sensitive(&text));
            assert_eq!(parse(&text), None, "{sender}");
        }
    }

    #[test]
    fn ordinary_writing_and_standalone_chrome_remain_available() {
        for text in [
            "Draft an email to Jeff.",
            "Write an email to my editor.",
            "Compose a thank you email to jane@example.com",
            "What makes an email concise?",
            "Open Chrome",
            "Open two Chrome windows side by side",
        ] {
            assert!(!sensitive(text), "{text}");
            assert_eq!(parse(text), None, "{text}");
        }
    }
}
