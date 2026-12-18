//! Shared checks for unresolved corrections and indirect speech. Inputs are
//! lowercased words after tokenization. Use alongside `blocks_command`.

use super::intent::app;

fn names_app(words: &[&str]) -> bool {
    let target = match words {
        ["the" | "a" | "an" | "my" | "your", rest @ ..] => rest,
        _ => words,
    };
    target.first().is_some_and(|word| app(word).is_some())
        || matches!(
            target,
            ["calc" | "chromium", ..]
                | ["apple", "notes", ..]
                | ["file", "manager", ..]
                | ["text", "editor" | "edit", ..]
                | ["web", "browser", ..]
        )
}

// Speech recognition can drop the apostrophe or split "didn't" into "didn t".
fn negative(word: &str, tail: &[&str]) -> bool {
    let stem = word
        .strip_suffix('t')
        .or_else(|| tail.starts_with(&["t"]).then_some(word));
    matches!(
        stem,
        Some(
            "don"
                | "doesn"
                | "didn"
                | "won"
                | "can"
                | "couldn"
                | "wouldn"
                | "shouldn"
                | "mustn"
                | "isn"
                | "aren"
                | "wasn"
                | "weren"
                | "haven"
                | "hasn"
                | "hadn"
        )
    )
}

/// A retracted prefix cannot grant desktop authority. A caller that can
/// resolve a correction locally must still check the replacement separately.
pub fn retracts_or_reports(request: &[&str]) -> bool {
    request.iter().enumerate().any(|(i, &word)| {
        let tail = &request[i + 1..];
        negative(word, tail)
            || match word {
                "actually" | "sorry" | "correction" | "rather" | "nevermind" | "asked" | "told"
                | "wrote" => true,
                "i" => matches!(tail, ["mean" | "meant", ..]),
                "changed" => tail.starts_with(&["my", "mind"]),
                "on" => tail.starts_with(&["second", "thought"]),
                "take" => matches!(tail, ["that" | "it", "back", ..]),
                "scratch" | "strike" | "forget" | "disregard" | "ignore" | "undo" => {
                    matches!(tail, ["that" | "it", ..])
                }
                "is" | "was" => matches!(
                    tail,
                    ["what", ..]
                        | [
                            "a" | "an" | "the",
                            "phrase" | "command" | "instruction" | "sentence",
                            ..
                        ]
                ),
                "make" => tail.strip_prefix(&["that"]).is_some_and(names_app),
                _ => false,
            }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vetoes_corrections_without_confusing_ordinary_follow_ups() {
        for text in [
            "open terminal make that the calculator",
            "open notes make that my text editor",
            "move editor right i meant left",
            "move it actually forget it",
            "open notes you shouldn t do that",
            "open notes i didnt ask for that",
            "launch notes is what she typed",
            "launch calculator was an instruction",
        ] {
            assert!(
                retracts_or_reports(&text.split_whitespace().collect::<Vec<_>>()),
                "{text}"
            );
        }
        for text in [
            "open terminal and bring it to the front",
            "move the editor left and make it full screen",
            "make that window larger",
            "i want you to move notes right",
        ] {
            assert!(
                !retracts_or_reports(&text.split_whitespace().collect::<Vec<_>>()),
                "{text}"
            );
        }
    }
}
