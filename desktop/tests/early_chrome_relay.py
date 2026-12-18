"""One opt-in live test. Pass only genuine, ordered prefixes of the pinned recording."""
from hashlib import sha256
import re

import chrome_layout_relay as gate
import early_chrome_voice as paced
import placement_relay as base
from placement_relay import require

EARLY_SHA = "ecb03d541b23d602fbdbcbce3a19cb473a3b8138317ec564318f6326ca8fb9f9"
# Two separately synthesized clauses, with 100 ms of room between them.
# The unbroken version remains useful in unfiltered preview only.
PAIR_SHA = "41c6897d1fdc3e0def2891ba8f8e03a18fc608a1ee37663d522052e0273f94cb"
PAIR_COMMAND = "Open two new Chrome windows side by side and explain how gravity works on planet Earth."
COMMAND = "Open a new Chrome window on the left and explain how gravity works on planet Earth."
PREFIXES = {" ".join(COMMAND[:-1].lower().split()[:length]) for length in range(10, 17)}


class EarlyRelay(gate.Relay):
    _question = "explain how gravity works on planet Earth"
    _commands = (COMMAND,)
    _prefixes = PREFIXES

    @staticmethod
    def _check_clip(pcm):
        require(COMMAND == paced.PROMPT and sha256(pcm).hexdigest() == EARLY_SHA, "clip")

    async def _asr(self, frame, sending):
        if sending:
            return await super()._asr(frame, True)

        require(frame.opcode == base.OP_TEXT)
        item = base.message(frame.data)
        m = self.metrics
        base.validate_transcript(item, m["asr_bytes"] // 2)
        require(m["asr_bytes"] and not m["asr_finals"], "asr_order")
        text = item["text"]
        if item["final"]:
            require(m["asr_commits"] == 1 and self._armed, "asr_order")
            require(any(re.fullmatch(re.escape(command[:-1]) + r"[.!?]?", text, re.I | re.ASCII)
                        for command in self._commands),
                    "asr_mismatch")
            m["asr_finals"] += 1
            return

        count = m["withheld"] + m["asr_partials"]
        require(len(text.encode()) <= 512 and count < 64, "asr_limit")
        samples = item.get("decoded_samples")
        require(type(samples) is int and samples > self._last, "asr_order")
        self._last = samples
        key = text.removesuffix(".").lower()
        # No rewriting, fabricated partials or joining across revisions.
        # Only one adjacent pair can reach the test helper. If it cannot
        # confirm the action from these frames, report a late dispatch.
        if self._armed or not text.isascii() or key not in self._prefixes:
            require(self._armed or not self._start_key, "asr_mismatch")
            m["withheld"] += 1
            return False
        if not self._start_key:
            self._start_key = key
        else:
            require(key == self._start_key or key.startswith(self._start_key + " "), "asr_mismatch")
            if key == self._start_key or key.endswith(" explain how"):
                self._start_key = key
            else:
                await self._admit()
                self._armed = True
        m["asr_partials"] += 1
        self.evidence.append(dict(decoded_samples=samples, sent_samples=m["asr_bytes"] // 2))

    _armed = False
    _start_key = ""
    _last = 0


class PairRelay(EarlyRelay):
    # Whole tokens only. Never turn "too" or a missing count into a pair.
    _commands = (PAIR_COMMAND, PAIR_COMMAND.replace("two", "2", 1))
    _prefixes = {" ".join(command[:-1].lower().split()[:n])
                 for command in _commands for n in range(10, 17)}

    @staticmethod
    def _check_clip(pcm):
        require(PAIR_COMMAND == paced.PAIR_PROMPT and sha256(pcm).hexdigest() == PAIR_SHA, "clip")
