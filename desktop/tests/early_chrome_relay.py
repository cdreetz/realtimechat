"""One opt-in live test. Pass only genuine, ordered prefixes of the pinned recording."""
from hashlib import sha256
import re

import chrome_layout_relay as gate
import early_chrome_voice as paced
import placement_relay as base
from placement_relay import require

EARLY_SHA = "ecb03d541b23d602fbdbcbce3a19cb473a3b8138317ec564318f6326ca8fb9f9"
COMMAND = "Open a new Chrome window on the left and explain how gravity works on planet Earth."
PREFIXES = {" ".join(COMMAND[:-1].lower().split()[:length]) for length in range(10, 17)}


class EarlyRelay(gate.Relay):
    _question = "explain how gravity works on planet Earth"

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
            require(re.fullmatch(re.escape(COMMAND[:-1]) + r"[.!?]?", text, re.I | re.ASCII),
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
        if self._armed or not text.isascii() or key not in PREFIXES:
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
