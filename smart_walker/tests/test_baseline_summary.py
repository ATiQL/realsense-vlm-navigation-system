"""Turning scored events into the rows of Chapter 5 Table 5-9 and Table 5-11.

`summarise_condition` is the last step before a number is written into the thesis, so an error here
is invisible: every per-event record can be right and the row still wrong. Section 5.6.1 requires
every rate to carry its own denominator and requires the events a measure could not score to be
reported alongside it, because they are neither passes nor failures.

Neither `summarise_condition` nor the aggregation it does had a test before 3 September 2026.
"""

from __future__ import annotations

import unittest

import support

from scripts import hdsg_baselines as baselines


def reply(action="REDIRECT", sector="LEFT", reasons=None, estimates=None, advisory="text"):
    return {
        "recommended_action": action,
        "recommended_sector": sector,
        "reasons": [] if reasons is None else reasons,
        "sector_distance_m": estimates or {},
        "advisory_text": advisory,
    }


def sector_reason(sector, role="ACTION"):
    return {"role": role, "kind": "SECTOR", "sector": sector, "object_label": None}


def continuing():
    """A scene the walker continues through, so the redirect measure does not apply to it.

    `support.fact_packet` defaults to a redirect, which is worth knowing rather than assuming: a
    test that means "not a redirect" and uses the default is testing the opposite of what it says.
    """
    # The status is passed as well as the depth. `support.sectors` takes both, and its default
    # statuses call the centre CONSTRAINED whatever depth is given, so a lane built from depths
    # alone still redirects.
    return support.fact_packet(
        lane=support.sectors(left=3.13, centre=2.40, right=1.16,
                             statuses=("CLEAR", "CLEAR", "CONSTRAINED")),
        object_advisory="CLEAR")


def scored(response, packet=None, parse_failure=None):
    packet = packet or support.fact_packet()
    return baselines.score_baseline_event(
        baselines.CONDITION_C1, response, packet, parse_failure=parse_failure)


class TheMedianIsAMedian(unittest.TestCase):
    """`sorted(values)[len(values) // 2]` stood here until 3 September 2026.

    That is the upper of the two middle values rather than the median. Every event contributes up
    to three comparisons, so an even count is ordinary: the illustrative table in section 5.6.5
    reports 144 comparisons. The error is upward, the upper middle value never being below the
    median, so the reported distance error of every arm was overstated.
    """

    def test_an_even_count_takes_the_mean_of_the_two_middle_values(self):
        self.assertEqual(2.5, baselines._median([1.0, 2.0, 3.0, 4.0]))

    def test_two_values_are_averaged_rather_than_the_larger_taken(self):
        """The old rule returned 9.9 here, which is not a middle of anything."""
        self.assertEqual(5.0, baselines._median([0.1, 9.9]))

    def test_an_odd_count_takes_the_middle_value(self):
        self.assertEqual(2.0, baselines._median([9.0, 1.0, 2.0]))

    def test_the_order_given_does_not_matter(self):
        self.assertEqual(baselines._median([4.0, 1.0, 3.0, 2.0]),
                         baselines._median([1.0, 2.0, 3.0, 4.0]))

    def test_no_values_yield_no_median_rather_than_zero(self):
        self.assertIsNone(baselines._median([]))

    def test_the_old_rule_never_reported_below_the_median(self):
        """States the direction of the error, which is what decides whether a published figure has
        to be corrected upward or downward."""
        for values in ([1.0, 2.0], [1.0, 2.0, 3.0, 4.0], [0.05, 0.10, 0.15, 9.00]):
            with self.subTest(values=values):
                old = sorted(values)[len(values) // 2]
                self.assertGreaterEqual(old, baselines._median(values))


class ARateCarriesItsOwnDenominator(unittest.TestCase):

    def test_no_events_produce_no_rates_rather_than_zeroes(self):
        """A rate of zero over nothing reads as a measured failure of everything."""
        summary = baselines.summarise_condition([])
        self.assertEqual(0, summary["events"])
        for measure in ("guidance_agreement", "binding_causal_reason", "redirect_completeness",
                        "unsupported_reason", "conditional_scene_reason"):
            with self.subTest(measure=measure):
                self.assertIsNone(summary[measure]["rate"])
                self.assertEqual(0, summary[measure]["d"])

    def test_the_denominators_differ_between_measures(self):
        """The reason a single event count would misstate all but the first two rows."""
        redirect = support.fact_packet()
        redirect["deterministic"]["motion_decision"] = "REDIRECT"
        forward = continuing()
        self.assertNotEqual("REDIRECT", forward["deterministic"]["motion_decision"])
        events = [
            scored(reply(reasons=[sector_reason("CENTRE")]), redirect),
            scored(reply(reasons=[sector_reason("CENTRE")]), forward),
        ]
        summary = baselines.summarise_condition(events)
        self.assertEqual(2, summary["binding_causal_reason"]["d"])
        self.assertEqual(1, summary["redirect_completeness"]["d"])


class WhatAMeasureCouldNotScoreIsReported(unittest.TestCase):
    """Two measures stated only the denominator that survived until 3 September 2026.

    Section 5.6.1 requires the denominator an unscoreable event was removed from to be stated. A
    reader given only the survivors cannot tell a measure that scored every event from one that
    scored a third of them.
    """

    def test_every_measure_names_its_unscoreable_count(self):
        for measure in ("guidance_agreement", "binding_causal_reason", "conditional_scene_reason",
                        "redirect_completeness", "unsupported_reason"):
            with self.subTest(measure=measure):
                self.assertIn("unscoreable", baselines.summarise_condition([])[measure])

    def test_a_redirect_that_could_not_be_scored_is_counted(self):
        packet = support.fact_packet()
        packet["deterministic"]["motion_decision"] = "REDIRECT"
        packet["deterministic"]["action_binding"] = {
            "primary_fact_id": None, "accepted_fact_ids": [], "source": "NONE",
            "scoreable": False, "unscoreable_reason": "no binding fact"}
        summary = baselines.summarise_condition([scored(reply(), packet)])
        self.assertEqual(0, summary["redirect_completeness"]["d"])
        self.assertEqual(1, summary["redirect_completeness"]["unscoreable"])
        self.assertIsNone(summary["redirect_completeness"]["rate"])

    def test_a_non_redirect_is_not_counted_as_unscoreable(self):
        """It is out of the denominator because the measure does not apply, which is a different
        thing from an event the measure applied to and could not settle."""
        summary = baselines.summarise_condition([scored(reply(), continuing())])
        self.assertEqual(0, summary["redirect_completeness"]["d"])
        self.assertEqual(0, summary["redirect_completeness"]["unscoreable"])

    def test_an_unreadable_reasons_field_is_counted_against_the_unsupported_measure(self):
        summary = baselines.summarise_condition([scored({"reasons": "a sentence"})])
        self.assertEqual(0, summary["unsupported_reason"]["d"])
        self.assertEqual(1, summary["unsupported_reason"]["unscoreable"])

    def test_a_reply_that_did_not_parse_is_counted_once_and_scored_nowhere(self):
        summary = baselines.summarise_condition(
            [scored(None, parse_failure="no JSON object found")])
        self.assertEqual(1, summary["events"])
        self.assertEqual(0, summary["scoreable_events"])
        self.assertEqual(1, summary["parse_failures"])
        self.assertEqual(0, summary["binding_causal_reason"]["d"])


class TheCauseOutcomesPartitionTheirDenominator(unittest.TestCase):
    """Four rows share one denominator, so they have to sum to it.

    They are reported separately because a true but non-causal reason is neither grounded nor
    false, and collapsing it into either would hide the failure mode it names. Reporting them
    separately is only sound if between them they account for every scored event.
    """

    def test_the_four_outcomes_sum_to_the_shared_denominator(self):
        packet = support.fact_packet()
        events = [
            scored(reply(reasons=[sector_reason("CENTRE")]), packet),
            scored(reply(reasons=[sector_reason("LEFT")]), packet),
            scored(reply(reasons=[]), packet),
            scored(reply(reasons=[{"role": "ACTION", "kind": "OBJECT",
                                   "object_label": "bicycle", "sector": None}]), packet),
        ]
        summary = baselines.summarise_condition(events)
        denominator = summary["binding_causal_reason"]["d"]
        total = sum(summary[measure]["n"] for measure in
                    ("binding_causal_reason", "silent_reason", "unrelated_true_reason",
                     "unsupported_action_cause"))
        self.assertEqual(4, denominator)
        self.assertEqual(denominator, total)

    def test_the_four_share_one_denominator(self):
        events = [scored(reply(reasons=[sector_reason("CENTRE")]))]
        summary = baselines.summarise_condition(events)
        self.assertEqual({summary["binding_causal_reason"]["d"]},
                         {summary[measure]["d"] for measure in
                          ("silent_reason", "unrelated_true_reason",
                           "unsupported_action_cause")})


class TheDistanceRowsAggregateAcrossEvents(unittest.TestCase):

    def setUp(self):
        self.packet = support.fact_packet(
            lane=support.sectors(left=3.13, centre=1.74, right=1.16))

    def test_comparisons_are_counted_across_every_event(self):
        events = [scored(reply(estimates={"left": 3.0, "centre": 1.8, "right": 1.2}), self.packet),
                  scored(reply(estimates={"left": 3.0}), self.packet)]
        summary = baselines.summarise_condition(events)
        self.assertEqual(4, summary["distance"]["compared"])

    def test_the_factor_of_two_rate_is_over_comparisons_not_events(self):
        """Chapter 2 cites the figure per estimate, so the run has to be readable against it."""
        events = [scored(reply(estimates={"left": 3.0, "centre": 1.8, "right": 9.0}), self.packet)]
        summary = baselines.summarise_condition(events)
        self.assertEqual(3, summary["distance"]["compared"])
        self.assertEqual(2, summary["distance"]["within_factor_two"])

    def test_the_divergence_row_counts_events_not_comparisons(self):
        """A decision is taken once per event however many sectors were estimated."""
        events = [scored(reply(estimates={"left": 3.13, "centre": 1.74, "right": 1.16}),
                         self.packet),
                  scored(reply(estimates={"left": 0.2, "centre": 0.2, "right": 0.2}),
                         self.packet)]
        summary = baselines.summarise_condition(events)
        self.assertEqual(2, summary["distance"]["decision_would_change_if_trusted"]["d"])

    def test_no_estimates_leave_the_distance_rows_empty_rather_than_zero(self):
        summary = baselines.summarise_condition([scored(reply(estimates={}), self.packet)])
        self.assertEqual(0, summary["distance"]["compared"])
        self.assertIsNone(summary["distance"]["median_absolute_error_m"])
        self.assertIsNone(summary["distance"]["within_factor_two_rate"])


if __name__ == "__main__":
    unittest.main()
