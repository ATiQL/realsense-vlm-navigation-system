"""The decision policy against the independent checking module of Section 3.10.4.

`scripts/hdsg_decision_check.py` implements Table 3-5 without using the runtime. The first test
gives every combination of sector states, intended directions, previous selections and a set of
left and right clearances around the tolerance to both implementations and requires the same
motion decision, selected sector and interaction state. The second test holds cases worked out by
hand from Table 3-5, which both implementations must reach; it guards against the two sharing the
same misreading of a rule.
"""

import itertools
import unittest

import support
from support import hdsg
from scripts import hdsg_decision_check as check  # noqa: E402
from scripts import realsense_shared_control as sw  # noqa: E402

STATES = ("CLEAR", "CONSTRAINED", "BLOCKED", "UNKNOWN")
INTENTS = ("NONE", "FORWARD", "LEFT", "RIGHT", "BACKWARD")
PREVIOUS = (None, "LEFT", "CENTRE", "RIGHT")
TOLERANCE = 0.10
# Left and right clearances in metres: equal, inside the tolerance, exactly on it, just beyond it,
# and well beyond it, on each side.
CLEARANCE_PAIRS = ((2.00, 2.00), (2.05, 2.00), (2.10, 2.00), (2.11, 2.00),
                   (2.00, 2.10), (2.00, 2.11), (3.00, 2.00))
CENTRE_CLEARANCE = 1.00


def policy(intent, states, left, right, previous):
    authority = hdsg.determine_authority(
        intent, "SAFE", support.sectors(left, CENTRE_CLEARANCE, right, states),
        previous_selected_sector=previous, sector_choice_tolerance_m=TOLERANCE,
    )
    return (authority["motion_decision"], authority["selected_sector"], authority["interaction_state"])


def expected(intent, states, left, right, previous):
    return check.expected_decision(
        intent, dict(zip(check.SECTORS, states)),
        {"LEFT": left, "CENTRE": CENTRE_CLEARANCE, "RIGHT": right}, previous, TOLERANCE,
    )


class ExhaustiveAgreementTests(unittest.TestCase):

    def test_every_combination_reaches_the_decision_table_3_5_requires(self):
        disagreements, total = [], 0
        for states in itertools.product(STATES, repeat=3):
            for intent, previous, (left, right) in itertools.product(INTENTS, PREVIOUS, CLEARANCE_PAIRS):
                total += 1
                got = policy(intent, states, left, right, previous)
                want = expected(intent, states, left, right, previous)
                if got != want:
                    disagreements.append((intent, states, left, right, previous, got, want))
        self.assertEqual(total, 8960)
        self.assertEqual(disagreements, [], f"{len(disagreements)} of {total} combinations disagree; "
                                            f"first: {disagreements[:5]}")


class HandWorkedCaseTests(unittest.TestCase):
    """Each expected outcome below was read from Table 3-5 by hand, not computed."""

    CASES = [
        # (intent, (LEFT, CENTRE, RIGHT), left m, right m, previous, expected, Table 3-5 rule)
        ("NONE", ("BLOCKED", "BLOCKED", "BLOCKED"), 2.0, 2.0, None, ("STOP", "NONE", "IDLE_NO_INTENT"), 1),
        ("BACKWARD", ("CLEAR", "CLEAR", "CLEAR"), 2.0, 2.0, None, ("STOP", "NONE", "REORIENTATION_REQUIRED"), 2),
        ("FORWARD", ("BLOCKED", "CLEAR", "BLOCKED"), 2.0, 2.0, None, ("PROCEED", "CENTRE", "GUIDANCE_ACTIVE"), 3),
        ("FORWARD", ("CONSTRAINED", "CONSTRAINED", "CLEAR"), 1.2, 3.0, None, ("REDIRECT", "RIGHT", "GUIDANCE_ACTIVE"), 4),
        ("LEFT", ("BLOCKED", "CLEAR", "CLEAR"), 2.0, 2.0, None, ("REDIRECT", "CENTRE", "GUIDANCE_ACTIVE"), 4),
        ("RIGHT", ("CLEAR", "BLOCKED", "BLOCKED"), 2.0, 2.0, None, ("REDIRECT", "LEFT", "GUIDANCE_ACTIVE"), 4),
        ("FORWARD", ("CLEAR", "BLOCKED", "CLEAR"), 3.0, 2.0, None, ("REDIRECT", "LEFT", "GUIDANCE_ACTIVE"), 5),
        ("FORWARD", ("CLEAR", "BLOCKED", "CLEAR"), 2.0, 2.05, "RIGHT", ("REDIRECT", "RIGHT", "GUIDANCE_ACTIVE"), 6),
        ("FORWARD", ("CLEAR", "CONSTRAINED", "CLEAR"), 2.0, 2.05, None, ("SLOW", "CENTRE", "GUIDANCE_ACTIVE"), 7),
        ("FORWARD", ("CLEAR", "UNKNOWN", "CLEAR"), 2.0, 2.05, None, ("STOP", "NONE", "AWAITING_SECTOR_CHOICE"), 8),
        ("LEFT", ("CONSTRAINED", "BLOCKED", "UNKNOWN"), 2.0, 2.0, None, ("SLOW", "LEFT", "GUIDANCE_ACTIVE"), 9),
        ("FORWARD", ("CONSTRAINED", "BLOCKED", "CONSTRAINED"), 2.0, 2.0, None, ("STOP", "NONE", "GUIDANCE_ACTIVE"), 10),
        # Exactly one tolerance apart is within the tolerance, so rule 5 does not apply.
        ("FORWARD", ("CLEAR", "BLOCKED", "CLEAR"), 2.10, 2.00, None, ("STOP", "NONE", "AWAITING_SECTOR_CHOICE"), 8),
    ]

    def test_the_checking_module_reaches_every_hand_worked_outcome(self):
        for intent, states, left, right, previous, outcome, rule in self.CASES:
            with self.subTest(rule=rule, intent=intent, states=states, left=left, right=right):
                self.assertEqual(expected(intent, states, left, right, previous), outcome)

    def test_the_decision_policy_reaches_every_hand_worked_outcome(self):
        for intent, states, left, right, previous, outcome, rule in self.CASES:
            with self.subTest(rule=rule, intent=intent, states=states, left=left, right=right):
                self.assertEqual(policy(intent, states, left, right, previous), outcome)


class CombinationTests(unittest.TestCase):
    """Section 3.4.8: each sector takes the more restrictive of the depth and object states."""

    THRESHOLDS = {"object_stop_below": 0.70, "object_caution_below": 1.50, "hazard_stop_at_or_below": 2.0}

    def combined(self, depth_state, distance):
        sectors = {"left": {"status": "CLEAR"}, "centre": {"status": depth_state}, "right": {"status": "CLEAR"}}
        objects = [{"bearing": "CENTRE", "distance_m": distance}]
        return check.combined_statuses(sectors, objects, self.THRESHOLDS)["CENTRE"]

    def test_a_near_object_makes_a_clear_sector_blocked(self):
        self.assertEqual(self.combined("CLEAR", 0.60), "BLOCKED")

    def test_an_object_in_the_caution_range_makes_a_clear_sector_constrained(self):
        self.assertEqual(self.combined("CLEAR", 1.20), "CONSTRAINED")

    def test_no_object_makes_a_blocked_sector_less_restrictive(self):
        self.assertEqual(self.combined("BLOCKED", 1.20), "BLOCKED")

    def test_an_object_beyond_the_caution_range_changes_nothing(self):
        self.assertEqual(self.combined("CLEAR", 1.50), "CLEAR")


class AdvisoryTests(unittest.TestCase):
    """Section 3.4.8: the scene advisory is the more severe of the object and sector assessments."""

    THRESHOLDS = {"object_stop_below": hdsg.OBJECT_STOP_BELOW_M, "object_caution_below": 1.50}

    def test_every_sector_combination_gives_the_scene_advisory_section_3_4_8_requires(self):
        disagreements = []
        for states in itertools.product(STATES, repeat=3):
            for object_advisory in ("SAFE", "CAUTION", "STOP"):
                authority = hdsg.determine_authority(
                    "FORWARD", object_advisory, support.sectors(2.0, 2.0, 2.0, states),
                    sector_choice_tolerance_m=TOLERANCE,
                )
                want = check.expected_scene_advisory(object_advisory, dict(zip(check.SECTORS, states)))
                if authority["scene_advisory"] != want:
                    disagreements.append((states, object_advisory, authority["scene_advisory"], want))
        self.assertEqual(disagreements, [])

    def test_the_object_assessment_matches_the_configured_rules(self):
        config = sw.load_yaml(support.CONFIG / "pipeline.yaml")
        minimum = config["risk_rules_baseline"]["caution"]["min_valid_depth_fraction"]
        disagreements = []
        for distance in (None, 0.99, 1.00, 1.49, 1.50, 3.00):
            for fraction in (None, 0.49, 0.50, 0.90):
                objects = [] if distance is None else [{"distance_m": distance}]
                facts = {"objects": objects, "hazards": [], "uncertainty": {"valid_depth_fraction": fraction}}
                got = sw.compute_baseline_risk(facts, config)["risk"].upper()
                want = check.expected_object_advisory(objects, fraction, self.THRESHOLDS, minimum)
                if got != want:
                    disagreements.append((distance, fraction, got, want))
        self.assertEqual(disagreements, [])


if __name__ == "__main__":
    unittest.main()
