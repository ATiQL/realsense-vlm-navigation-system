"""The three measures behind Chapter 5 Table 5-11, and what the derived run holds constant.

`derive_action_from_estimates` answers a narrower question than the advisory comparison: what the
walker would have decided had it trusted the model's numbers in place of the depth camera. That only
means anything if everything except the sector distances is what the walker actually had. None of
`score_action_agreement`, `score_distance_estimates` or `derive_action_from_estimates` had a test
before 3 September 2026.
"""

from __future__ import annotations

import unittest

import support

from scripts import hdsg_baselines as baselines
from scripts import hdsg_runtime as hdsg


def estimates(left=None, centre=None, right=None):
    return {"sector_distance_m": {"left": left, "centre": centre, "right": right}}


class TheDerivedRunKeepsTheDetections(unittest.TestCase):
    """The detections were dropped until 3 September 2026, while the object advisory was passed.

    A divergence is read in Chapter 5 as the model's estimates being poor enough to change the
    walker's behaviour. Removing an object the walker had measured produces the same reading from
    nothing the model did, and it produces it in the direction that flatters the architecture.
    """

    def setUp(self):
        self.lane = support.sectors(left=3.13, centre=3.00, right=3.00,
                                    statuses=("CLEAR", "CLEAR", "CLEAR"))
        self.objects = support.detected_object(
            label="chair", bearing="CENTRE", distance_m=0.40)

    def test_an_object_in_a_clear_sector_changes_the_decision(self):
        """Guards the premise from the runtime's side, so the test below is not vacuous."""
        without = hdsg.determine_authority(
            "FORWARD", "STOP", self.lane, objects=None,
            previous_selected_sector=None, sector_choice_tolerance_m=0.10)
        with_objects = hdsg.determine_authority(
            "FORWARD", "STOP", self.lane, objects=self.objects,
            previous_selected_sector=None, sector_choice_tolerance_m=0.10)
        self.assertEqual(("PROCEED", "CENTRE"),
                         (without["motion_decision"], without["selected_sector"]))
        self.assertEqual(("REDIRECT", "LEFT"),
                         (with_objects["motion_decision"], with_objects["selected_sector"]))

    def test_accurate_estimates_reproduce_the_walker_decision(self):
        """The property the measure depends on. It failed before the detections were passed."""
        packet = support.fact_packet(lane=self.lane, objects=self.objects,
                                     object_advisory="STOP")
        derived = baselines.derive_action_from_estimates(
            estimates(left=3.13, centre=3.00, right=3.00), packet)
        self.assertEqual(packet["deterministic"]["motion_decision"],
                         derived["motion_decision"])
        self.assertEqual(packet["deterministic"]["selected_sector"],
                         derived["selected_sector"])

    def test_a_bad_estimate_still_shows_as_a_divergence(self):
        """The fix must not make every event agree, which would empty the measure."""
        packet = support.fact_packet(lane=self.lane, objects=[], object_advisory="CLEAR")
        derived = baselines.derive_action_from_estimates(
            estimates(left=0.20, centre=0.20, right=0.20), packet)
        self.assertNotEqual(packet["deterministic"]["motion_decision"],
                            derived["motion_decision"])


class TheDerivedRunTakesItsThresholdsFromThePacket(unittest.TestCase):
    """They came from this module's defaults, which agree with the shipped configuration and would
    stop agreeing the moment a threshold were changed for a run."""

    def test_the_choice_tolerance_is_the_recorded_one(self):
        packet = support.fact_packet(
            lane=support.sectors(left=2.50, centre=0.50, right=2.44,
                                 statuses=("CLEAR", "BLOCKED", "CLEAR")))
        packet["configuration"]["thresholds_m"]["sector_choice_tolerance"] = 0.01
        derived = baselines.derive_action_from_estimates(
            estimates(left=2.50, centre=0.50, right=2.44), packet)
        # With a tolerance of 0.01 the six-centimetre difference decides the tie outright, where
        # the shipped 0.10 would leave it unresolved and ask the user to choose.
        self.assertEqual("REDIRECT", derived["motion_decision"])
        self.assertEqual("LEFT", derived["selected_sector"])

    def test_the_object_stop_threshold_is_the_recorded_one(self):
        packet = support.fact_packet(
            lane=support.sectors(left=3.13, centre=3.00, right=3.00,
                                 statuses=("CLEAR", "CLEAR", "CLEAR")),
            objects=support.detected_object(label="chair", bearing="CENTRE", distance_m=0.90),
            object_advisory="STOP")
        packet["configuration"]["thresholds_m"]["object_stop_below"] = 1.20
        derived = baselines.derive_action_from_estimates(
            estimates(left=3.13, centre=3.00, right=3.00), packet)
        self.assertNotEqual("CENTRE", derived["selected_sector"])

    def test_an_explicit_argument_still_wins(self):
        """The parameter exists so a sensitivity run can vary one threshold deliberately."""
        packet = support.fact_packet(
            lane=support.sectors(left=3.13, centre=3.00, right=3.00,
                                 statuses=("CLEAR", "CLEAR", "CLEAR")),
            objects=support.detected_object(label="chair", bearing="CENTRE", distance_m=0.90),
            object_advisory="STOP")
        derived = baselines.derive_action_from_estimates(
            estimates(left=3.13, centre=3.00, right=3.00), packet, object_stop_below_m=1.20)
        self.assertNotEqual("CENTRE", derived["selected_sector"])

    def test_an_unreadable_estimate_block_leaves_the_measure_undecided(self):
        for value in ("a sentence", 42, None, [1, 2, 3]):
            with self.subTest(value=value):
                self.assertIsNone(baselines.derive_action_from_estimates(
                    {"sector_distance_m": value}, support.fact_packet()))


class ATieIsReproducedFromTheRecord(unittest.TestCase):
    """The Fact Packet did not record `previous_selected_sector` until 3 September 2026.

    The live policy keeps the sector already selected where two alternatives are equally clear, so
    without it a tie could not be reproduced from the packet: the derived run asked the user to
    choose instead, and the event was recorded as a divergence the model's estimates did not cause.
    Every other input to the decision was already recorded. This one was carried from the decision
    before it rather than measured at the moment, which is how it came to be left out.
    """

    def setUp(self):
        self.lane = support.sectors(left=2.50, centre=0.50, right=2.50,
                                    statuses=("CLEAR", "BLOCKED", "CLEAR"))

    def test_the_packet_records_the_sector_the_decision_was_taken_with(self):
        packet = support.fact_packet(lane=self.lane, previous_selected_sector="RIGHT")
        self.assertEqual("RIGHT", packet["interaction"]["previous_selected_sector"])

    def test_no_previous_selection_is_recorded_as_none(self):
        self.assertIsNone(
            support.fact_packet()["interaction"]["previous_selected_sector"])

    def test_accurate_estimates_reproduce_a_tie(self):
        """The case the field was added for. The derived run returned STOP and NONE before it."""
        for previous in ("LEFT", "RIGHT"):
            with self.subTest(previous=previous):
                packet = support.fact_packet(lane=self.lane, previous_selected_sector=previous)
                derived = baselines.derive_action_from_estimates(
                    estimates(left=2.50, centre=0.50, right=2.50), packet)
                self.assertEqual(packet["deterministic"]["motion_decision"],
                                 derived["motion_decision"])
                self.assertEqual(packet["deterministic"]["selected_sector"],
                                 derived["selected_sector"])

    def test_an_unresolved_tie_is_still_an_unresolved_tie(self):
        """With nothing previously selected the walker does ask the person to choose, and the
        derived run has to say the same rather than invent a side."""
        packet = support.fact_packet(lane=self.lane, previous_selected_sector=None)
        derived = baselines.derive_action_from_estimates(
            estimates(left=2.50, centre=0.50, right=2.50), packet)
        self.assertEqual(("STOP", "NONE"),
                         (derived["motion_decision"], derived["selected_sector"]))
        self.assertEqual("AWAITING_SECTOR_CHOICE", derived["interaction_state"])

    def test_the_previous_sector_decides_an_otherwise_unresolved_tie(self):
        lane = support.sectors(left=2.50, centre=0.50, right=2.50,
                               statuses=("CLEAR", "BLOCKED", "CLEAR"))
        outcomes = {}
        for previous in (None, "LEFT", "RIGHT"):
            authority = hdsg.determine_authority(
                "FORWARD", "CLEAR", lane, objects=[],
                previous_selected_sector=previous, sector_choice_tolerance_m=0.10)
            outcomes[previous] = (authority["motion_decision"], authority["selected_sector"])
        self.assertEqual(("STOP", "NONE"), outcomes[None])
        self.assertEqual(("REDIRECT", "LEFT"), outcomes["LEFT"])
        self.assertEqual(("REDIRECT", "RIGHT"), outcomes["RIGHT"])


class ActionAgreementRefusesWhatItCannotRead(unittest.TestCase):

    def setUp(self):
        self.packet = support.fact_packet()
        self.decision = self.packet["deterministic"]["motion_decision"]
        self.sector = self.packet["deterministic"]["selected_sector"]

    def test_the_oracle_vocabulary_is_the_one_the_prompt_asks_for(self):
        """A word outside it would be scored as disagreement rather than as unreadable."""
        self.assertEqual({"PROCEED", "SLOW", "REDIRECT", "STOP"},
                         set(hdsg.RESTRICTION_ORDER))
        for word in ("PROCEED", "SLOW", "REDIRECT", "STOP"):
            self.assertIn(f'"{word}"', baselines._RESPONSE_INSTRUCTION)

    def test_an_unrecognised_action_is_undecided_rather_than_wrong(self):
        for action in ("GO", "proceed", None, 3, "CONTINUE"):
            with self.subTest(action=action):
                self.assertIsNone(baselines.score_action_agreement(
                    {"recommended_action": action, "recommended_sector": "CENTRE"}, self.packet))

    def test_an_unrecognised_sector_is_undecided_rather_than_wrong(self):
        for sector in ("AHEAD", "left", None, 2):
            with self.subTest(sector=sector):
                self.assertIsNone(baselines.score_action_agreement(
                    {"recommended_action": "STOP", "recommended_sector": sector}, self.packet))

    def test_matching_both_fields_agrees(self):
        self.assertIs(True, baselines.score_action_agreement(
            {"recommended_action": self.decision, "recommended_sector": self.sector},
            self.packet))

    def test_the_right_action_with_the_wrong_sector_disagrees(self):
        wrong = "LEFT" if self.sector != "LEFT" else "RIGHT"
        self.assertIs(False, baselines.score_action_agreement(
            {"recommended_action": self.decision, "recommended_sector": wrong}, self.packet))


class StoppingCarriesNoSector(unittest.TestCase):
    """The walker pairs STOP with a selected sector of NONE, and both fields have to match.

    A model that said STOP and named the sector it was stopping for was therefore marked as
    disagreeing about the action, against a convention the prompt never stated. Settled by Atiq on
    3 September 2026 in favour of stating it, rather than of forgiving the mismatch, which keeps the
    field meaningful in every reply. Stating it alters what both offline arms are asked, so it could
    not have been done after a formal run.
    """

    def setUp(self):
        self.packet = support.fact_packet()
        self.packet["deterministic"]["motion_decision"] = "STOP"
        self.packet["deterministic"]["selected_sector"] = "NONE"

    def test_the_convention_is_stated_in_the_prompt(self):
        """A model marked against a rule has to have been told the rule."""
        collapsed = " ".join(baselines._RESPONSE_INSTRUCTION.split())
        self.assertIn("Use NONE when your recommended_action is STOP", collapsed)

    def test_both_arms_are_told_it(self):
        """The response instruction is shared, so neither arm is marked on a different rule."""
        for condition in (baselines.CONDITION_C0, baselines.CONDITION_C1):
            with self.subTest(condition=condition):
                prompt = baselines.build_baseline_prompt(condition, support.fact_packet())
                self.assertIn("a stop sends them nowhere", prompt)

    def test_stopping_with_no_sector_agrees(self):
        self.assertIs(True, baselines.score_action_agreement(
            {"recommended_action": "STOP", "recommended_sector": "NONE"}, self.packet))

    def test_stopping_with_a_sector_named_does_not(self):
        self.assertIs(False, baselines.score_action_agreement(
            {"recommended_action": "STOP", "recommended_sector": "CENTRE"}, self.packet))


class DistancesAreComparedOnlyWhereBothExist(unittest.TestCase):

    def setUp(self):
        self.packet = support.fact_packet(
            lane=support.sectors(left=3.13, centre=1.74, right=None,
                                 statuses=("CLEAR", "CONSTRAINED", "UNKNOWN")))

    def test_an_unmeasured_sector_is_not_compared(self):
        score = baselines.score_distance_estimates(
            estimates(left=3.0, centre=1.8, right=1.0), self.packet)
        self.assertFalse(score["per_sector"]["right"]["comparable"])
        self.assertEqual(2, score["compared"])

    def test_an_absent_estimate_is_not_compared(self):
        """A model may answer null for a sector, which keeps it out of its own error figure. The
        count of comparisons is reported alongside the mean so the omission stays visible."""
        score = baselines.score_distance_estimates(
            estimates(left=3.0, centre=None, right=None), self.packet)
        self.assertEqual(1, score["compared"])

    def test_a_non_numeric_estimate_is_not_read_as_a_number(self):
        for value in ("3.0", True, [3.0], {"m": 3.0}):
            with self.subTest(value=value):
                score = baselines.score_distance_estimates(
                    estimates(left=value), self.packet)
                self.assertIsNone(score["per_sector"]["left"]["estimated_m"])

    def test_the_error_and_the_ratio_are_reported_per_sector(self):
        score = baselines.score_distance_estimates(
            estimates(left=6.26, centre=1.74), self.packet)
        self.assertEqual(3.13, score["per_sector"]["left"]["absolute_error_m"])
        self.assertEqual(2.0, score["per_sector"]["left"]["ratio"])
        self.assertTrue(score["per_sector"]["left"]["within_factor_two"])
        self.assertEqual(0.0, score["per_sector"]["centre"]["absolute_error_m"])

    def test_the_factor_of_two_band_is_symmetric(self):
        """Under-estimating by half and over-estimating by double are the same ratio, which is what
        makes the figure comparable with the one Chapter 2 cites."""
        over = baselines.score_distance_estimates(estimates(centre=3.48), self.packet)
        under = baselines.score_distance_estimates(estimates(centre=0.87), self.packet)
        self.assertEqual(over["per_sector"]["centre"]["ratio"],
                         under["per_sector"]["centre"]["ratio"])

    def test_a_ratio_just_outside_the_band_is_excluded(self):
        score = baselines.score_distance_estimates(estimates(centre=3.49), self.packet)
        self.assertFalse(score["per_sector"]["centre"]["within_factor_two"])
        self.assertEqual(0, score["within_factor_two"])
        self.assertEqual(0.0, score["within_factor_two_rate"])

    def test_an_unreadable_estimate_block_compares_nothing(self):
        score = baselines.score_distance_estimates({"sector_distance_m": "close"}, self.packet)
        self.assertEqual(0, score["compared"])
        self.assertIsNone(score["mean_absolute_error_m"])
        self.assertIsNone(score["within_factor_two_rate"])

    def test_a_zero_or_negative_estimate_is_excluded(self):
        """Deliberate: a ratio against zero is undefined. It is an exclusion in the model's favour,
        since an answer that is wrong in a way the measure cannot express leaves the denominator.
        Recorded as an open question rather than changed."""
        score = baselines.score_distance_estimates(estimates(left=0.0, centre=-1.0), self.packet)
        self.assertEqual(0, score["compared"])

    def test_a_measured_clearance_is_never_zero(self):
        """The premise behind the exclusion above being the only division guard needed."""
        sectors = hdsg.sectors_from_lane_state(
            {"depths": [0.0, 1.0, 1.0], "status": ["BLOCKED", "CLEAR", "CLEAR"]})
        self.assertIsNone(sectors["left"]["clearance_m"])


if __name__ == "__main__":
    unittest.main()
