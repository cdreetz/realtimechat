use crate::Effect;

// Complete one word before looking at punctuation. The period can still be
// part of a decimal or URL until whitespace or the end of the model stream.
#[derive(Default)]
pub(super) struct Phrases {
    pending: String,
    scanned: usize,
    speech: Speech,
}

impl Phrases {
    pub fn append(&mut self, text: &str) {
        self.pending.push_str(text);
    }

    pub fn ready(&mut self, out: &mut Vec<Effect>) {
        let mut start = 0;
        // Visit each new character once even when a provider splits a long
        // token into single characters. Preserve incomplete words verbatim.
        for (offset, c) in self.pending[self.scanned..].char_indices() {
            if c.is_whitespace() {
                let end = self.scanned + offset;
                self.speech.word(&self.pending[start..end], out);
                start = end + c.len_utf8();
            }
        }
        if start > 0 {
            self.pending.drain(..start);
        }
        self.scanned = self.pending.len();
    }

    pub fn flush(&mut self, out: &mut Vec<Effect>) {
        self.speech.word(&self.pending, out);
        self.speech.emit(out);
        *self = Self::default();
    }
}

#[derive(Default)]
struct Speech {
    text: String,
    chars: usize,
    started: bool,
    code: bool,
}

impl Speech {
    fn word(&mut self, word: &str, out: &mut Vec<Effect>) {
        for (i, part) in word.split("```").enumerate() {
            if i > 0 {
                self.code = !self.code;
            }
            if part.is_empty() || self.code {
                continue;
            }
            if part.contains("://") || part.starts_with("www.") || part.len() > 120 {
                if part.ends_with(['.', '!', '?']) {
                    self.emit(out);
                }
                continue;
            }
            if !self.text.is_empty() {
                self.text.push(' ');
                self.chars += 1;
            }
            self.text.push_str(part);
            self.chars += part.chars().count();

            // Start synthesis at a meaningful first clause. Once playback
            // has a head start, prefer longer phrases for natural prosody.
            let end = part.trim_end_matches(['"', '”', '’', ')']);
            let sentence = end.ends_with(['.', '!', '?', '…']);
            let limit = if self.started { 180 } else { 95 };
            if sentence || self.chars >= limit || (!self.started && self.first_clause(end)) {
                self.emit(out);
            }
        }
    }

    fn first_clause(&self, end: &str) -> bool {
        const BREAK: [char; 5] = [',', ';', ':', '—', '–'];
        if self.chars < 28 || !end.ends_with(BREAK) {
            return false;
        }
        if self.chars >= 45 {
            return true;
        }
        // A short opening clause can be synthesized while the next one is
        // still being written. Only advance a single plain prose boundary.
        // Keep lists, decimals, initials and markup on the existing schedule.
        let Some(lead) = self.text.strip_suffix(BREAK) else {
            return false;
        };
        lead.split_whitespace().nth(3).is_some()
            && lead
                .chars()
                .all(|c| c.is_alphabetic() || matches!(c, ' ' | '\'' | '’'))
            && lead
                .split_whitespace()
                .next_back()
                .is_some_and(|word| word.chars().any(char::is_lowercase))
    }

    fn emit(&mut self, out: &mut Vec<Effect>) {
        if !self.text.is_empty() {
            out.push(Effect::Speak {
                text: std::mem::take(&mut self.text),
            });
            self.started = true;
            self.chars = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(p: &mut Phrases, text: &str) -> Vec<Effect> {
        let mut out = Vec::new();
        for c in text.chars() {
            p.append(&c.to_string());
            p.ready(&mut out);
        }
        out
    }

    #[test]
    fn first_clause_dispatches_without_waiting_for_the_sentence() {
        let mut p = Phrases::default();
        let phrase = "Yes, once the editor is visible on the left side,";
        assert!(stream(&mut p, phrase).is_empty());
        assert_eq!(
            stream(&mut p, " "),
            [Effect::Speak {
                text: phrase.into()
            }]
        );
        let clause = "I'll also bring the calculator to the foreground,";
        assert!(stream(&mut p, clause).is_empty());
        assert_eq!(
            stream(&mut p, " and wait. "),
            [Effect::Speak {
                text: format!("{clause} and wait.")
            }]
        );
    }

    #[test]
    fn short_prose_opener_overlaps_the_rest_of_a_streamed_answer_once() {
        let mut p = Phrases::default();
        let first = "Gravity pulls objects together,";
        let rest = "keeping planets in orbit around the Sun.";
        // The old 45-character clause threshold waited for all 72 characters.
        assert_eq!(first.len(), 31);
        assert_eq!(first.len() + 1 + rest.len(), 72);
        assert!(stream(&mut p, first).is_empty());
        assert_eq!(stream(&mut p, " "), [Effect::Speak { text: first.into() }]);
        assert!(stream(&mut p, rest).is_empty());
        let mut tail = Vec::new();
        p.flush(&mut tail);
        assert_eq!(tail, [Effect::Speak { text: rest.into() }]);
    }

    #[test]
    fn earlier_speech_requires_plain_prose_and_a_complete_word() {
        for prefix in [
            "Yes,",
            "We all agree on the answer,",
            "Intercontinental transportation,",
            "For the cities Dallas, Austin,",
            "The measured pressure was 3.14,",
            "The schedule was sent to the U.S.,",
            "Your current host is app.test,",
            "The requested format is HTML,",
            "The first title is **important**,",
        ] {
            let mut p = Phrases::default();
            assert!(stream(&mut p, &format!("{prefix} ")).is_empty(), "{prefix}");
        }
        let mut p = Phrases::default();
        let hidden = "```a complete but private clause, ``` https://private.test/ ";
        assert!(stream(&mut p, hidden).is_empty());
        assert!(stream(&mut p, "The current population is 120,").is_empty());
        assert!(stream(&mut p, "321 ").is_empty());
        assert_eq!(
            stream(&mut p, "people. "),
            [Effect::Speak {
                text: "The current population is 120,321 people.".into()
            }]
        );
    }

    #[test]
    fn fallback_uses_word_boundaries_and_returns_to_longer_phrases() {
        let mut p = Phrases::default();
        let word = "café ";
        assert!(stream(&mut p, &word.repeat(19)).is_empty());
        assert_eq!(
            stream(&mut p, word),
            [Effect::Speak {
                text: word.repeat(20).trim().into()
            }]
        );
        assert!(stream(&mut p, &word.repeat(36)).is_empty());
        assert_eq!(
            stream(&mut p, word),
            [Effect::Speak {
                text: word.repeat(37).trim().into()
            }]
        );
    }

    #[test]
    fn ignored_tokens_do_not_use_up_the_first_phrase_budget() {
        let mut p = Phrases::default();
        let code = "hidden, ".repeat(40);
        let url = format!("https://example.com/{}", "x".repeat(96));
        assert!(stream(&mut p, &format!("Look ```{code}``` {url} for 3.")).is_empty());
        assert_eq!(
            stream(&mut p, "14.\u{2003}"),
            [Effect::Speak {
                text: "Look for 3.14.".into()
            }]
        );
        assert!(stream(&mut p, "Last bit").is_empty());
        let mut out = Vec::new();
        p.flush(&mut out);
        assert_eq!(
            out,
            [Effect::Speak {
                text: "Last bit".into()
            }]
        );
    }
}
