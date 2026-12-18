"""Growth evidence for the fixed Chrome and sky clip."""
import unittest

from chrome_voice import EXPECTED, growing_question


class LaunchEvidence(unittest.TestCase):
    def test_short_intro_then_complete_topic(self):
        self.assertTrue(growing_question(EXPECTED[:4], EXPECTED[:7]))
        self.assertTrue(growing_question(EXPECTED[:6], EXPECTED[:8]))

    def test_command_alone_or_incomplete_topic_is_insufficient(self):
        for end in range(4):
            self.assertFalse(growing_question(EXPECTED[:end], EXPECTED))
        self.assertFalse(growing_question(EXPECTED[:4], EXPECTED[:6]))
        self.assertFalse(growing_question(EXPECTED[:6], EXPECTED[:6] + ["password"]))

    def test_repetitions_and_revisions_do_not_establish_growth(self):
        for earlier in (EXPECTED, EXPECTED + ["today"], EXPECTED[:8] + ["green"],
                        ["launch", *EXPECTED[1:6]]):
            self.assertFalse(growing_question(earlier, EXPECTED))


if __name__ == "__main__":
    unittest.main()
