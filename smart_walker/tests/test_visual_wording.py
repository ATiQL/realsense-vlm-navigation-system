"""The sentence a visual observation is shown in.

Until 19 December 2026 it read "Possible <label> is visible in the left", built from the internal
sector name. It now reads "on the left", "ahead" or "on the right". Recordings made before the change
keep the old sentence, and the contribution count must still recognise it.
"""

from __future__ import annotations

import unittest

import support  # noqa: F401
from scripts import hdsg_composed as composed  # noqa: E402
from scripts import hdsg_contribution as contribution  # noqa: E402


class WhereASightingIsSaidToBe(unittest.TestCase):

    def test_each_side_has_plain_wording(self):
        self.assertEqual({"LEFT": "on the left", "CENTRE": "ahead", "RIGHT": "on the right"},
                         composed.VISUAL_PLACES)

    def test_the_new_sentences_are_counted(self):
        for text in ("Possible doorway is visible on the left.",
                     "Possible green plastic bins are visible ahead.",
                     "Possible wardrobe is visible on the right."):
            with self.subTest(text=text):
                self.assertTrue(contribution.VISUAL_CLAUSE_RE.match(text))

    def test_recordings_made_before_the_change_are_still_counted(self):
        """CR-M-04_r01 and CR-M-07_r01 released this form."""
        self.assertTrue(contribution.VISUAL_CLAUSE_RE.match(
            "Possible green plastic bins are visible in the left."))

    def test_an_ordinary_caption_sentence_is_not_counted(self):
        self.assertIsNone(contribution.VISUAL_CLAUSE_RE.match(
            "The path ahead is clear for 2.03 metres."))


if __name__ == "__main__":
    unittest.main()
