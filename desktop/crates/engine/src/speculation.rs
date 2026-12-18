//! Timing for planner speculation only. No prediction here can release text,
//! speech or actions; those require the original exact final and action checks.

const FAST_MS: u64 = 120;
const MAX_DELAY_MS: u64 = 380;

// ASR can briefly invent a word or two after a settled command sequence.
// Do not send that fragment and the local steps to the planner. A short
// question with an actual topic can still start at the usual cadence.
pub(super) fn dangling_suffix(suffix: &[&str], settled: usize) -> bool {
    let mut words = suffix.iter().copied().filter(|&word| word != "|");
    let Some(head) = words.next() else {
        return true;
    };
    if words.next().is_none() {
        return true;
    }
    settled >= 2
        && words.next().is_none()
        && !matches!(
            head,
            "what"
                | "what's"
                | "what’s"
                | "why"
                | "when"
                | "where"
                | "who"
                | "which"
                | "how"
                | "explain"
                | "define"
                | "describe"
                | "summarize"
                | "compare"
        )
}

#[derive(Default)]
pub(super) struct Timing {
    #[cfg(test)]
    pub(super) fixed: bool,
    #[cfg(test)]
    pub(super) gate_two_words: bool,
    changed: Option<u64>,
    cadence_ms: Option<u64>,
    wait_ms: Option<u64>,
    punctuated_voice: bool,
}

impl Timing {
    /// Recompute only for a changed hypothesis. The frequent tick path is
    /// constant-time and never scans the utterance or allocates.
    pub fn observe(&mut self, text: &str, now: u64, reserved: bool, voice: bool) {
        #[cfg(test)]
        if self.fixed {
            self.changed = Some(now);
            self.wait_ms = text.split_whitespace().nth(1).map(|_| 120);
            return;
        }
        let last_gap = self.changed.replace(now).map(|prev| {
            // Bound a long thinking pause and jitter below the tick interval.
            now.saturating_sub(prev).clamp(48, 350)
        });
        if let Some(gap) = last_gap {
            self.cadence_ms = Some(self.cadence_ms.map_or(gap, |old| (2 * old + gap) / 3));
        }
        self.wait_ms = None;
        if unfinished(text) || (voice && looping_prefix(text)) {
            return;
        }

        // A speech recognizer may hallucinate a complete question at every
        // update. Wait one ordinary frame interval on a long first question
        // or repeated punctuation, while retaining the short-request path.
        let punctuated = text.ends_with(['?', '!']);
        let unreliable = voice
            && punctuated
            && (self.punctuated_voice
                || (last_gap.is_none() && text.split_whitespace().nth(3).is_some()));
        self.punctuated_voice |= voice && punctuated;
        let Some(cadence) = self.cadence_ms else {
            self.wait_ms = Some(if unreliable { 232 } else { FAST_MS });
            return;
        };
        // Offline replay only. Keep the first snapshot, repeat handling,
        // and the second speculative attempt on the shipped schedule.
        #[cfg(test)]
        if self.gate_two_words && voice && !reserved && text.split_whitespace().count() == 2 {
            self.wait_ms = Some((cadence + 32).clamp(FAST_MS, MAX_DELAY_MS));
            return;
        }
        let delay = if reserved {
            // Spend the remaining request only after missing the next likely
            // update. Adapt quickly if a longer utterance has slowed the ASR.
            cadence.max(last_gap.unwrap_or(cadence)) + 64
        } else if (punctuated && !unreliable) || text.split_whitespace().nth(2).is_none() {
            FAST_MS
        } else {
            cadence + 32
        };
        self.wait_ms = Some(delay.clamp(FAST_MS, MAX_DELAY_MS));
    }

    /// A matching ASR observation after a real interval supports reuse. This
    /// does not advance the grammar's separate early-action agreement tally.
    pub fn repeat(&mut self, now: u64) {
        if let Some(changed) = self.changed {
            let age = now.saturating_sub(changed);
            let required = self.cadence_ms.unwrap_or(FAST_MS) * 3 / 4;
            if age >= required.max(FAST_MS) && self.wait_ms.is_some() {
                self.wait_ms = Some(FAST_MS);
            }
        }
    }

    pub fn due(&mut self, now: u64, text: &str, no_clauses: bool) -> bool {
        let (Some(changed), Some(wait)) = (self.changed, self.wait_ms) else {
            return false;
        };
        if now.saturating_sub(changed) < wait {
            return false;
        }
        #[cfg(test)]
        if self.fixed {
            return true;
        }
        // One check per candidate, only at dispatch time. A local prediction
        // can suppress an unnecessary network call but cannot authorize any
        // operation. The final transcript is always classified afresh.
        if no_clauses && super::classifier::predict(text).is_some() {
            self.wait_ms = None;
            return false;
        }
        true
    }
}

// Short-window recognition sometimes loops on its own output. Don't start
// the planner on a doubled multiword prefix or a tripled first word. Only
// the speculation timer is affected, never the transcript or the final.
fn looping_prefix(text: &str) -> bool {
    let mut first = [""; 16];
    let mut count = 0;
    for (index, word) in text.split_whitespace().take(first.len()).enumerate() {
        first[index] = word.trim_end_matches(['.', ',', '!', '?']);
        count += 1;
    }
    (count >= 3
        && first[0].eq_ignore_ascii_case(first[1])
        && first[0].eq_ignore_ascii_case(first[2]))
        || (2..=count / 2).any(|span| {
            first[..span]
                .iter()
                .zip(&first[span..span * 2])
                .all(|(a, b)| a.eq_ignore_ascii_case(b))
        })
}

fn unfinished(text: &str) -> bool {
    let mut words = text.split_whitespace().rev();
    let Some(last) = words.next() else {
        return true;
    };
    let Some(previous) = words.next() else {
        return true;
    };
    if text.ends_with('?') {
        return false;
    }
    if text.ends_with([',', ':', ';', '…', '-', '–', '—']) || text.ends_with("...") {
        return true;
    }
    let last = last.trim_end_matches(['.', '!', '?']);
    if [
        "the", "a", "an", "my", "your", "and", "or", "but", "because", "if", "then", "while", "of",
        "to", "into", "with", "for", "on", "about", "that", "would", "could", "uh", "um",
    ]
    .iter()
    .any(|w| last.eq_ignore_ascii_case(w))
    {
        return true;
    }
    let pair = |before: &[&str], after: &[&str]| {
        before.iter().any(|w| previous.eq_ignore_ascii_case(w))
            && after.iter().any(|w| last.eq_ignore_ascii_case(w))
    };
    pair(&["tell", "show", "give", "find", "get"], &["me"])
        || pair(&["can", "could", "will", "would"], &["you"])
        || pair(
            &["what", "where", "why", "when", "who", "how"],
            &["is", "are", "do", "does", "can"],
        )
        || pair(&["i", "we"], &["want", "need", "would"])
}
