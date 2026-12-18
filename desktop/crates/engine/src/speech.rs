use crate::Effect;

// Keep only the current phrase. Scan each input byte once even if the
// provider streams one character at a time. Split after a sentence, or at
// whitespace in a long stretch of prose. A sentence ending may yet be a
// decimal point, so defer the break until whitespace or stream completion.
#[derive(Default)]
pub(super) struct Phrases {
    pending: String,
    scanned: usize,
    code: bool,
}

impl Phrases {
    pub fn append(&mut self, text: &str) {
        self.pending.push_str(text);
    }

    pub fn ready(&mut self, out: &mut Vec<Effect>) {
        let mut start = 0;
        let bytes = self.pending.as_bytes();
        for index in self.scanned.max(1)..bytes.len() {
            if bytes[index].is_ascii_whitespace()
                && (matches!(bytes[index - 1], b'.' | b'!' | b'?') || index - start >= 180)
            {
                Self::emit(&self.pending[start..index], &mut self.code, out);
                start = index + 1;
            }
        }
        if start > 0 {
            self.pending.drain(..start);
        }
        self.scanned = self.pending.len();
    }

    pub fn flush(&mut self, out: &mut Vec<Effect>) {
        Self::emit(&self.pending, &mut self.code, out);
        *self = Self::default();
    }

    fn emit(phrase: &str, code: &mut bool, out: &mut Vec<Effect>) {
        let mut text = String::new();
        for (index, part) in phrase.split("```").enumerate() {
            if index != 0 {
                *code = !*code;
            }
            if !*code {
                for word in part.split_whitespace() {
                    if !word.contains("://") && word.len() <= 120 {
                        if !text.is_empty() {
                            text.push(' ');
                        }
                        text.push_str(word);
                    }
                }
            }
        }
        if !text.is_empty() {
            out.push(Effect::Speak { text });
        }
    }
}
