"""What the generative layer added, measured against the same architecture with no model.

`hdsg_contribution` supplies C3_DETERMINISTIC_ONLY, the ablation an examiner asks for first: remove
the vision-language model and what changes. It rebuilds each archived event with no candidate, which
is exactly the text the system would have shown, and compares the two by their declared fact
identifiers rather than by their prose.

The module had no test of its own before 3 September 2026.
"""

from __future__ import annotations

import unittest

from support import caption, declares, event, gate

from scripts import hdsg_composed as composed
from scripts import hdsg_runtime as hdsg
from scripts import hdsg_contribution as contrib


LEFT, CENTRE, RIGHT = 3.13, 1.74, 1.16


def accepted(text, assertions, packet, prompt, release_id="release_1"):
    """One released event whose candidate passed the gate."""
    candidate = caption(text, assertions)
    codes, scored = gate(candidate, packet, prompt)
    assert codes == [], codes
    return composed.build_composed_release(
        packet, prompt, release_id=release_id, candidate=candidate, scored_assertions=scored)


def refused(packet, prompt, code="RG_STATED_VALUE_MISMATCH"):
    return hdsg.build_release(packet, prompt, release_id="release_1", failure_codes=[code])


class AnEventTheGateRefusedSaysNothingAboutTheModel(unittest.TestCase):
    """Both sides of the comparison are then the same fallback rendering.

    `identical_rate` was reported over every event until 3 September 2026, so a run in which the
    gate refused every candidate reported that the released text was identical to the deterministic
    condition in one hundred per cent of events. That reads as the model adding nothing. The finding
    is the opposite one, that the gate refused the model, and it is the architecture working.
    """

    def setUp(self):
        self.packet, self.prompt = event(response_mode="MORE_DETAIL")
        self.comparison = contrib.compare_event(
            self.packet, self.prompt, refused(self.packet, self.prompt))

    def test_a_refused_event_is_identical_by_construction(self):
        """Guards the premise. If this were ever false the comparison would be measuring
        something, and the exclusion below would be wrong."""
        self.assertNotEqual("ACCEPTED", self.comparison.gate_outcome)
        self.assertTrue(self.comparison.identical)

    def test_it_is_kept_out_of_the_identical_rate(self):
        summary = contrib.summarise([self.comparison])
        self.assertEqual(1, summary["events"])
        self.assertEqual(0, summary["accepted_events"])
        self.assertEqual(0, summary["identical_to_deterministic"])
        self.assertIsNone(summary["identical_rate"])

    def test_it_is_reported_beside_the_rate_rather_than_dropped(self):
        """Section 5.6.1 again: an event excluded from a measure has to be countable."""
        summary = contrib.summarise([self.comparison])
        self.assertEqual(1, summary["not_accepted_events"])
        self.assertEqual(1, summary["identical_by_construction"])

    def test_a_refused_event_is_not_counted_as_informative(self):
        self.assertFalse(self.comparison.informative)
        self.assertFalse(self.comparison.reworded_only)


class AnAcceptedCaptionIsMeasuredByWhatItNames(unittest.TestCase):
    """Not by how it is worded. Counting rephrasing as contribution would report the generative
    layer as productive in proportion to its variety."""

    def setUp(self):
        self.packet, self.prompt = event(response_mode="MORE_DETAIL")

    def test_the_fallback_renders_the_action_binding_only(self):
        """The premise the two tests below rest on, asserted rather than assumed.

        The More detail profile requires all three sectors. The fallback renders the facts bound to
        the decision, which for the default scene is the centre and the destination on the left, so
        the right sector is the one a caption can add. `profile_text` documents this difference and
        exists because of it: comparing against the fallback reports what the user would lose if
        the model were removed, and comparing against the profile reports what the model
        contributed over a renderer given the same requirements.
        """
        baseline = contrib.deterministic_release(self.packet, self.prompt)
        self.assertEqual({"m:sector:centre:clearance", "m:sector:left:clearance"},
                         contrib.facts_named(baseline))
        self.assertIn("m:sector:right:clearance", contrib.profile_facts(self.prompt))

    def test_naming_a_fact_the_fallback_withheld_is_informative(self):
        release = accepted(
            "The centre is clear for 1.74 metres. The right narrows to 1.16 metres.",
            [declares("centre", CENTRE), declares("right", RIGHT)],
            self.packet, self.prompt)
        comparison = contrib.compare_event(self.packet, self.prompt, release)
        self.assertEqual("ACCEPTED", comparison.gate_outcome)
        self.assertTrue(comparison.informative)
        self.assertIn("m:sector:right:clearance", comparison.added_facts)

    def test_naming_only_what_the_fallback_named_is_rewording(self):
        """Whatever the prose is like. This is the case the measure exists to separate."""
        release = accepted(
            "There is 1.74 metres of open floor straight ahead, and 3.13 metres to the left.",
            [declares("centre", CENTRE), declares("left", LEFT)], self.packet, self.prompt)
        comparison = contrib.compare_event(self.packet, self.prompt, release)
        self.assertFalse(comparison.informative)
        self.assertTrue(comparison.reworded_only)

    def test_the_measure_reads_identifiers_rather_than_prose(self):
        """Two captions describing the same fact in different words are the same contribution."""
        first = contrib.compare_event(self.packet, self.prompt, accepted(
            "The centre is clear for 1.74 metres.", [declares("centre", CENTRE)],
            self.packet, self.prompt))
        second = contrib.compare_event(self.packet, self.prompt, accepted(
            "There is 1.74 metres of open floor straight ahead.", [declares("centre", CENTRE)],
            self.packet, self.prompt))
        self.assertEqual(first.added_facts, second.added_facts)
        self.assertEqual(first.informative, second.informative)

    def test_the_texts_still_differ_so_a_clause_comparison_alone_would_disagree(self):
        """Guards the test above: it is only worth something if the prose really does differ."""
        first = contrib.compare_event(self.packet, self.prompt, accepted(
            "The centre is clear for 1.74 metres.", [declares("centre", CENTRE)],
            self.packet, self.prompt))
        second = contrib.compare_event(self.packet, self.prompt, accepted(
            "There is 1.74 metres of open floor straight ahead.", [declares("centre", CENTRE)],
            self.packet, self.prompt))
        self.assertNotEqual(first.released_text, second.released_text)


class TheThreeOutcomesAreExclusive(unittest.TestCase):
    """Identical, informative and reworded-only partition the accepted events, so a summary that
    reports all three is only sound if no event falls in two or in none."""

    def test_each_event_is_exactly_one_of_the_three(self):
        packet, prompt = event(response_mode="MORE_DETAIL")
        releases = [
            refused(packet, prompt),
            accepted("The centre is clear for 1.74 metres.", [declares("centre", CENTRE)],
                     packet, prompt),
            accepted("The centre is clear for 1.74 metres. The left is open to 3.13 metres.",
                     [declares("centre", CENTRE), declares("left", LEFT)], packet, prompt),
        ]
        for release in releases:
            comparison = contrib.compare_event(packet, prompt, release)
            with self.subTest(text=comparison.released_text[:40]):
                self.assertEqual(1, sum((comparison.identical, comparison.informative,
                                         comparison.reworded_only)))


class TheSentenceSplitKeepsAMeasurementWhole(unittest.TestCase):
    """A decimal is a full stop, so splitting on any full stop would cut "1.74 metres" in two and
    report two clauses where the renderer wrote one."""

    def test_a_decimal_does_not_end_a_clause(self):
        self.assertEqual(["The centre is clear for 1.74 metres."],
                         contrib.split_clauses("The centre is clear for 1.74 metres."))

    def test_two_sentences_are_two_clauses(self):
        self.assertEqual(2, len(contrib.split_clauses(
            "The centre is clear for 1.74 metres. The left is open to 3.13 metres.")))

    def test_empty_text_is_no_clauses_rather_than_one_empty_one(self):
        for text in ("", "   ", "\n"):
            with self.subTest(text=repr(text)):
                self.assertEqual([], contrib.split_clauses(text))


class TheActionSentenceIsExcludedFromTheComparison(unittest.TestCase):
    """It is produced by the rule engine in both conditions, so including it would report
    agreement the generative layer had no part in."""

    def test_the_body_carries_the_reason_and_not_the_action(self):
        packet, prompt = event(response_mode="MORE_DETAIL")
        release = refused(packet, prompt)
        action = release["content"]["action_text"]
        self.assertTrue(action)
        self.assertNotIn(action, contrib.release_body(release))

    def test_the_body_carries_the_additional_details(self):
        packet, prompt = event(response_mode="MORE_DETAIL")
        release = accepted(
            "The centre is clear for 1.74 metres.", [declares("centre", CENTRE)], packet, prompt)
        self.assertIn("1.74", contrib.release_body(release))


class WhatTheProfileAskedForIsNotAttributedToTheModel(unittest.TestCase):
    """The stricter measure. A release naming only the required facts added nothing the requirement
    construction had not already chosen, however it worded them."""

    def setUp(self):
        self.packet, self.prompt = event(response_mode="MORE_DETAIL")

    def test_the_profile_facts_are_the_measurements_the_requirements_selected(self):
        self.assertEqual(
            {"m:sector:centre:clearance", "m:sector:left:clearance",
             "m:sector:right:clearance"},
            {fact for fact in contrib.profile_facts(self.prompt)
             if fact.startswith("m:sector:")})

    def test_naming_only_required_facts_does_not_reach_beyond_the_profile(self):
        """The right sector is new against the fallback and old against the profile, which is
        exactly the distinction between the two measures."""
        release = accepted(
            "The centre is clear for 1.74 metres. The right narrows to 1.16 metres.",
            [declares("centre", CENTRE), declares("right", RIGHT)],
            self.packet, self.prompt)
        comparison = contrib.compare_event(self.packet, self.prompt, release)
        self.assertTrue(comparison.informative)
        self.assertEqual([], comparison.beyond_profile_facts)
        self.assertFalse(comparison.beyond_profile)

    def test_measurements_and_visuals_are_totalled_apart(self):
        """`added_facts_total` beside them counts measurements only, so a total mixing the two
        could not be compared with it. A visual observation is always beyond the requirement set:
        the construction permits one but never asks for a particular one."""
        summary = contrib.summarise([])
        self.assertIn("beyond_profile_measurements_total", summary)
        self.assertIn("beyond_profile_visuals_total", summary)
        self.assertNotIn("beyond_profile_facts_total", summary)


class AnEmptyRunReportsNothingRatherThanZero(unittest.TestCase):

    def test_every_rate_is_null(self):
        summary = contrib.summarise([])
        self.assertEqual(0, summary["events"])
        for key in ("identical_rate", "accepted_informative_rate",
                    "accepted_beyond_profile_rate", "added_facts_per_accepted_event"):
            with self.subTest(key=key):
                self.assertIsNone(summary[key])


if __name__ == "__main__":
    unittest.main()
