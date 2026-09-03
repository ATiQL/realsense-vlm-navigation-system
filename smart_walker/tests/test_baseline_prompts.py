"""What C0 and C1 are asked, and what only C1 is told.

The two arms exist to separate one thing. C0 to C1 measures what supplying measurements buys, so
anything else that differs between the prompts is a confound in the row that difference explains.
Neither `build_baseline_prompt` nor `_format_measured_facts` had a test before 3 September 2026;
their only caller is `hdsg_replay`.
"""

from __future__ import annotations

import re
import unittest

import support

from scripts import hdsg_baselines as baselines
from scripts import hdsg_runtime as hdsg


def scene(**kwargs):
    return support.fact_packet(**kwargs)


class TheTwoArmsDifferInTheFactsAndOneClause(unittest.TestCase):

    def setUp(self):
        self.packet = scene()
        self.c0 = baselines.build_baseline_prompt(baselines.CONDITION_C0, self.packet)
        self.c1 = baselines.build_baseline_prompt(baselines.CONDITION_C1, self.packet)

    def test_only_c1_is_given_the_measurements(self):
        self.assertNotIn("Measured facts from the depth camera", self.c0)
        self.assertIn("Measured facts from the depth camera", self.c1)

    def test_no_measured_value_reaches_c0(self):
        """The whole point of the arm. A number in C0's prompt would make it a weak C1."""
        for value in ("3.13", "1.74", "1.16"):
            self.assertNotIn(value, self.c0)

    def test_the_task_and_the_response_shape_are_identical(self):
        for arm in (self.c0, self.c1):
            self.assertIn("Reply with one JSON object and nothing else", arm)
            self.assertIn("sector_distance_m", arm)
            self.assertIn('"advisory_text"', arm)
            self.assertIn("Give one reason with role ACTION", arm)

    def test_the_intent_line_is_identical(self):
        line = "The user intends to move forward."
        self.assertIn(line, self.c0)
        self.assertIn(line, self.c1)

    def test_both_are_asked_for_an_estimate(self):
        """Whatever the preamble says, the response shape asks each arm for the same field."""
        asked = "your estimate in metres of the nearest obstruction"
        self.assertIn(asked, self.c0)
        self.assertIn(asked, self.c1)

    def test_the_preambles_differ_only_in_the_clause_about_measurements(self):
        """Guards the docstring's claim, which said the wording was identical and was wrong.

        The sentence each arm carries about what it can see is the one licensed difference. If a
        later edit adds anything else to one preamble, this fails and the claim has to be restated
        rather than quietly weakened.
        """
        shared = "You are assisting a person walking with a wheeled walking frame."
        self.assertIn(shared, baselines._C0_PREAMBLE)
        self.assertIn(shared, baselines._C1_PREAMBLE)
        rest = {
            arm: re.sub(r"\s+", " ", text.replace(shared, "")).strip()
            for arm, text in (("c0", baselines._C0_PREAMBLE), ("c1", baselines._C1_PREAMBLE))
        }
        self.assertEqual(
            "You can see only the camera image. Estimate what you can and advise them.", rest["c0"])
        self.assertEqual(
            "You can see the camera image, and you are also given measurements taken by a depth "
            "camera on the walker. Use them as you see fit.", rest["c1"])

    def test_c2_cannot_be_built_here(self):
        """C2 is the live path. Building its prompt from this module would make it a fourth baseline."""
        with self.assertRaises(ValueError):
            baselines.build_baseline_prompt(baselines.CONDITION_C2, self.packet)


class TheFactsBlockStatesOnlyWhatWasMeasured(unittest.TestCase):

    def test_an_unmeasurable_sector_carries_no_number(self):
        """114 of the 1,480 frames of the archived run leave no strip measurable."""
        lane = support.sectors(left=3.13, centre=None, right=1.16,
                               statuses=("CLEAR", "UNKNOWN", "CONSTRAINED"))
        text = baselines._format_measured_facts(scene(lane=lane))
        self.assertIn("centre third: UNKNOWN, nearest obstruction no reliable reading", text)

    def test_an_object_with_no_valid_distance_carries_no_number(self):
        """An object's distance and a sector's clearance fail independently."""
        objects = hdsg.normalise_objects([{
            "id": 0, "track_id": 9, "raw_label": "chair", "canonical_class": "chair",
            "ontology_class": "chair", "conf": 0.8, "bbox_xyxy": [10, 10, 90, 200],
            "bearing": "CENTRE", "distance_m": None,
            "distance_method": "D455F_LOWER_BBOX_MEDIAN"}])
        self.assertFalse(objects[0]["distance_valid"])
        text = baselines._format_measured_facts(scene(objects=objects))
        self.assertIn("chair in the centre third at distance unmeasured", text)
        self.assertNotIn("at None", text)

    def test_an_empty_scene_says_so_rather_than_omitting_the_heading(self):
        """A heading with nothing under it is a statement the model cannot act on."""
        self.assertIn("Detected objects: none", baselines._format_measured_facts(scene()))

    def test_motion_state_is_not_rendered(self):
        """Recorded rather than fixed, and the reason is measured rather than assumed.

        `determine_authority` returns the same decision for STATIONARY, MOVING and UNCONFIRMED at one
        distance, so withholding motion costs C1 nothing on `action_agrees`, the only action measure.
        The assertion below states the current behaviour so that a later edit adding motion is a
        deliberate change to what the arms are told, not a silent one.
        """
        objects = hdsg.normalise_objects([{
            "id": 0, "track_id": 9, "raw_label": "person", "canonical_class": "person",
            "ontology_class": "person", "conf": 0.8, "bbox_xyxy": [10, 10, 90, 200],
            "bearing": "CENTRE", "distance_m": 0.90,
            "distance_method": "D455F_LOWER_BBOX_MEDIAN"}])
        objects[0]["motion_state"] = "MOVING"
        text = baselines._format_measured_facts(scene(objects=objects))
        self.assertIn("person in the centre third at 0.90 m", text)
        self.assertNotIn("MOVING", text)

    def test_the_decision_does_not_depend_on_motion(self):
        """The premise the test above rests on. Asserted from the runtime's side, not assumed."""
        lane = support.sectors()
        decisions = set()
        for state in ("STATIONARY", "MOVING", "UNCONFIRMED"):
            objects = hdsg.normalise_objects([{
                "id": 0, "track_id": 9, "raw_label": "person", "canonical_class": "person",
                "ontology_class": "person", "conf": 0.8, "bbox_xyxy": [10, 10, 90, 200],
                "bearing": "CENTRE", "distance_m": 0.90,
                "distance_method": "D455F_LOWER_BBOX_MEDIAN"}])
            objects[0]["motion_state"] = state
            authority = hdsg.determine_authority(
                "FORWARD", "CAUTION", lane, objects=objects,
                previous_selected_sector=None, sector_choice_tolerance_m=0.10)
            decisions.add((authority["motion_decision"], authority["selected_sector"]))
        self.assertEqual(1, len(decisions))


if __name__ == "__main__":
    unittest.main()
