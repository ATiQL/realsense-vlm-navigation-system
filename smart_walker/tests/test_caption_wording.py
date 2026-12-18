"""The example sentence the model is shown, and the capital letters of the released caption.

Run SD-P-01 of 18 December 2026 released "The centre sector is 2.17 metres. the right sector is
1.40 metres." The model had copied the prompt's example, "the centre sector is 2.17 metres", which
was built from the fact's internal name and did not say what the distance was a distance of. The
example now names the place as a person would and says what the distance is, by the sector's
measured state. These tests hold the new example to the gate: every example the prompt shows must
be accepted, and the counter-example must still be refused.
"""

from __future__ import annotations

import unittest

import support
from support import caption, declares, declares_object, detected_object, fact_packet, gate, \
    prompt_packet, sectors
from scripts import hdsg_composed as composed
from scripts import hdsg_runtime as hdsg


def measured(prompt, packet):
    return composed._measured_facts(prompt, packet)


def declaration(item, value):
    fact_id = str(item["fact_id"])
    if fact_id.startswith("sector:"):
        return declares(fact_id.split(":", 1)[1], hdsg.display_value(value))
    return declares_object(int(fact_id.split(":", 1)[1]), hdsg.display_value(value))


class TheExampleSentencePassesTheGate(unittest.TestCase):
    """Each example sentence, declared correctly, is accepted by the gate."""

    def check_all(self, packet):
        prompt = prompt_packet(packet)
        pairs = measured(prompt, packet)
        self.assertTrue(pairs)
        # All the sentences together, because the gate refuses a caption that leaves out the fact
        # the decision rests on, whichever sentence that is.
        sentences = [composed.example_sentence(item, value) for item, value in pairs]
        text = " ".join(sentences)
        codes, _ = gate(caption(text, [declaration(item, value) for item, value in pairs]),
                        packet, prompt)
        self.assertEqual([], codes, text)
        self.assertNotIn("sector", text.lower())
        return pairs

    def test_clear_and_constrained_sectors(self):
        """left 3.13 CLEAR, centre 1.74 CONSTRAINED, right 1.16 CONSTRAINED."""
        self.check_all(fact_packet())

    def test_a_blocked_sector(self):
        lane = sectors(left=3.13, centre=0.52, right=1.16,
                       statuses=("CLEAR", "BLOCKED", "CONSTRAINED"))
        self.check_all(fact_packet(lane=lane))

    def test_an_object(self):
        packet = fact_packet(objects=detected_object(distance_m=1.62))
        prompt = prompt_packet(packet)
        sentences = [composed.example_sentence(item, value)
                     for item, value in measured(prompt, packet)
                     if str(item["fact_id"]).startswith("object:")]
        self.assertEqual(["The chair is 1.62 metres away."], sentences)
        self.check_all(packet)

    def test_the_wording_agrees_with_the_state(self):
        """A constrained sector is never called clear, and a clear one is."""
        packet = fact_packet()
        prompt = prompt_packet(packet)
        wording = {str(item["fact_id"]): composed.example_sentence(item, value)
                   for item, value in measured(prompt, packet)}
        self.assertEqual("The left side is clear for 3.13 metres.", wording["sector:left"])
        self.assertEqual("The path ahead is open for only 1.74 metres.", wording["sector:centre"])


class TheCounterExampleIsFlagged(unittest.TestCase):
    """The attribution check is a recorded diagnostic rather than a reason to refuse (Chapter 5,
    5.6.3), so the counter-example is accepted and flagged."""

    def test_the_not_example_is_flagged_as_not_following_the_form(self):
        packet = fact_packet()
        prompt = prompt_packet(packet)
        lines = composed.worked_examples(prompt, packet).splitlines()
        flagged = [line.split(":", 1)[1].strip() for line in lines if line.strip().startswith("Not:")]
        self.assertEqual(1, len(flagged))
        item, value = measured(prompt, packet)[0]
        _, scored = gate(caption(flagged[0], [declaration(item, value)]), packet, prompt)
        self.assertIn("ATTRIBUTION_FORM_NOT_FOLLOWED", [entry.get("outcome") for entry in scored])


class ThePromptAsksForPlainWording(unittest.TestCase):

    def test_the_rules_are_in_the_prompt(self):
        packet = fact_packet()
        text = composed.build_composed_prompt(prompt_packet(packet), packet)
        self.assertIn('Do not use the word "sector"', text)
        self.assertIn("Begin every sentence with a capital letter.", text)


class EverySentenceStartsWithACapital(unittest.TestCase):

    def test_the_released_text_is_capitalised(self):
        self.assertEqual("The path ahead is clear for 2.17 metres. The right side has 1.40 metres "
                         "of room.",
                         composed._as_sentence("the path ahead is clear for 2.17 metres. the right "
                                               "side has 1.40 metres of room"))

    def test_a_decimal_point_is_not_a_sentence_end(self):
        self.assertEqual("The chair is 2.17 metres away.",
                         composed._as_sentence("the chair is 2.17 metres away."))


if __name__ == "__main__":
    unittest.main()
