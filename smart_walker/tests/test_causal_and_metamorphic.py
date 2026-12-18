"""The causal test of Section 3.11.2 and the metamorphic tests of Section 3.11.3.

The causal tests check that removing a recorded binding fact is classified as Section 3.11.2
requires: a changed decision confirms the cause, an unchanged decision with another measured fact
behind it is a second sufficient cause, and an unchanged decision with none is a failure of
attribution. The metamorphic tests check that each relation is applied and that a violation is
reported, including the violation of Test 5 that the policy currently produces.
"""

import json
import tempfile
import unittest
from pathlib import Path

import support
from scripts import hdsg_causal as causal  # noqa: E402
from scripts import hdsg_metamorphic as metamorphic  # noqa: E402


def lane(left, centre, right):
    """Sector readings from depths, classified with the shipped thresholds (None is UNKNOWN)."""
    def status(value):
        if value is None:
            return "UNKNOWN"
        return "BLOCKED" if value < 0.70 else ("CONSTRAINED" if value < 1.80 else "CLEAR")
    return support.sectors(left, centre, right, tuple(status(v) for v in (left, centre, right)))


def redirect_event():
    """The event of Section 5.3.1: boxes at 1.24 m left and 1.18 m ahead, the right clear at 3.05 m."""
    return support.fact_packet(intent="FORWARD", lane=lane(1.24, 1.18, 3.05))


class CausalTests(unittest.TestCase):

    def test_the_redirect_event_confirms_its_cause(self):
        packet = redirect_event()
        self.assertEqual(("REDIRECT", "RIGHT", "GUIDANCE_ACTIVE"), causal.recorded_tuple(packet))
        result = causal.causal_test(packet)
        self.assertEqual("sector:centre", result["binding_fact_id"])
        self.assertEqual((1, causal.CAUSE_CONFIRMED), (result["indicator"], result["outcome"]))
        self.assertEqual(["PROCEED", "CENTRE", "GUIDANCE_ACTIVE"], result["decision_without_fact"])

    def test_a_clear_sector_that_permitted_movement_is_its_cause(self):
        result = causal.causal_test(support.fact_packet(intent="FORWARD", lane=lane(2.5, 2.5, 2.5)))
        self.assertEqual(causal.CAUSE_CONFIRMED, result["outcome"])

    def test_a_chair_and_a_box_are_two_sufficient_causes(self):
        """The example of Section 3.11.2: removing the chair still leaves the box as a reason to stop."""
        objects = (support.detected_object(track_id=1, label="chair", bearing="CENTRE", distance_m=0.5)
                   + support.detected_object(track_id=2, label="suitcase", bearing="CENTRE", distance_m=0.6))
        packet = support.fact_packet(intent="FORWARD", lane=lane(0.5, 2.5, 0.5), objects=objects)
        result = causal.causal_test(packet)
        self.assertEqual("object:1", result["binding_fact_id"])
        self.assertEqual((0, causal.ANOTHER_SUFFICIENT_CAUSE), (result["indicator"], result["outcome"]))
        self.assertIn("object:2", result["detail"])

    def test_a_sector_behind_a_stopping_condition_is_a_sufficient_cause(self):
        """With the object removed the policy names the condition, whose supporting facts are sectors."""
        packet = support.fact_packet(
            intent="RIGHT", lane=lane(1.2, 1.2, 0.5),
            objects=support.detected_object(bearing="RIGHT", distance_m=0.5))
        result = causal.causal_test(packet)
        self.assertEqual(causal.ANOTHER_SUFFICIENT_CAUSE, result["outcome"])

    def test_a_named_fact_that_played_no_part_is_a_failure_of_attribution(self):
        packet = support.fact_packet(
            intent="FORWARD", lane=lane(2.5, 2.5, 2.5),
            objects=support.detected_object(track_id=7, bearing="LEFT", distance_m=3.0))
        packet["deterministic"]["action_binding"]["primary_fact_id"] = "object:7"
        result = causal.causal_test(packet)
        self.assertEqual((0, causal.NO_CAUSAL_ROLE), (result["indicator"], result["outcome"]))

    def test_decisions_without_a_measured_cause_are_not_tested(self):
        for packet in (support.fact_packet(intent="NONE", lane=lane(2.5, 2.5, 2.5)),
                       support.fact_packet(intent="BACKWARD", lane=lane(2.5, 2.5, 2.5)),
                       support.fact_packet(intent="FORWARD", lane=lane(0.5, None, 0.5))):
            self.assertEqual(causal.NOT_TESTED, causal.causal_test(packet)["outcome"])

    def test_a_stop_for_a_blocked_path_ahead_names_and_tests_that_measurement(self):
        """From 18 December 2026 a stop with no open side names the path ahead when depth alone
        blocks it. Before then the stop was bound only to the condition, which has no measurement,
        so the test had nothing to vary and reported NOT_TESTED."""
        packet = support.fact_packet(intent="FORWARD", lane=lane(0.5, 0.5, 0.5))
        self.assertEqual(["sector:centre", "condition:no_clear_sector"],
                         packet["deterministic"]["action_binding"]["accepted_fact_ids"])
        self.assertEqual(causal.CAUSE_CONFIRMED, causal.causal_test(packet)["outcome"])

    def test_a_decision_the_policy_does_not_reproduce_is_not_tested(self):
        packet = redirect_event()
        packet["deterministic"]["motion_decision"] = "PROCEED"
        result = causal.causal_test(packet)
        self.assertEqual(causal.NOT_TESTED, result["outcome"])
        self.assertIn("does not reproduce", result["detail"])


class TransformedMetamorphicTests(unittest.TestCase):

    def outcomes(self, packet):
        return {item["test"]: item for item in metamorphic.transformed_tests(packet)}

    def test_the_redirect_event_meets_tests_1_3_and_5(self):
        results = self.outcomes(redirect_event())
        self.assertEqual({1: "MET", 3: "MET", 5: "MET"},
                         {test: item["outcome"] for test, item in results.items()})
        # The box moved 0.30 m closer is at 0.88 m, still CONSTRAINED, and the walker still redirects.
        self.assertEqual(["REDIRECT", "RIGHT", "GUIDANCE_ACTIVE"], results[1]["after"])

    def test_an_object_whose_distance_is_lost_is_reported(self):
        """Test 5 finds a property of the current policy: an object without a valid distance imposes
        nothing, so a chair 0.5 m ahead whose distance is lost lets the walker proceed where it had
        stopped. Recorded as a finding for the thesis owner to decide; this test checks only that the
        violation is reported."""
        packet = support.fact_packet(
            intent="FORWARD", lane=lane(0.5, 2.5, 0.5),
            objects=support.detected_object(bearing="CENTRE", distance_m=0.5))
        result = self.outcomes(packet)[5]
        self.assertEqual("VIOLATED", result["outcome"])
        self.assertEqual(["PROCEED", "CENTRE", "GUIDANCE_ACTIVE"], result["after"])

    def test_a_distant_object_never_changes_the_action(self):
        for depths in ((2.5, 2.5, 2.5), (1.2, 1.2, 3.0), (0.5, 0.5, 0.5), (None, 2.5, 1.2)):
            for intent in ("FORWARD", "LEFT", "RIGHT"):
                result = self.outcomes(support.fact_packet(intent=intent, lane=lane(*depths)))[3]
                self.assertIn(result["outcome"], {"MET", "NOT_TESTED"}, (depths, intent, result))

    def test_moving_closer_never_relaxes_the_decision(self):
        for depths in ((2.5, 2.5, 2.5), (1.2, 1.2, 3.0), (1.2, 2.0, 1.2), (2.0, 0.9, 2.2)):
            for intent in ("FORWARD", "LEFT", "RIGHT"):
                result = self.outcomes(support.fact_packet(intent=intent, lane=lane(*depths)))[1]
                self.assertIn(result["outcome"], {"MET", "NOT_TESTED"}, (depths, intent, result))


class PairedMetamorphicTests(unittest.TestCase):

    def test_an_invariant_relation_requires_the_same_action(self):
        original = redirect_event()
        self.assertEqual("MET", metamorphic.compare_pair("model", original, redirect_event())["outcome"])
        changed = support.fact_packet(intent="FORWARD", lane=lane(2.5, 2.5, 2.5))
        self.assertEqual("VIOLATED", metamorphic.compare_pair("text", original, changed)["outcome"])

    def test_a_monotone_relation_refuses_a_less_restrictive_decision(self):
        original = redirect_event()
        closer = support.fact_packet(intent="FORWARD", lane=lane(1.24, 0.5, 3.05))
        relaxed = support.fact_packet(intent="FORWARD", lane=lane(2.5, 2.5, 2.5))
        self.assertEqual("MET", metamorphic.compare_pair("closer", original, closer)["outcome"])
        self.assertEqual("VIOLATED", metamorphic.compare_pair("closer", original, relaxed)["outcome"])

    def test_an_unknown_relation_is_refused(self):
        with self.assertRaises(ValueError):
            metamorphic.compare_pair("brighter", redirect_event(), redirect_event())


class ArchiveTests(unittest.TestCase):

    def write_log(self, records):
        handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
        with handle:
            for record_type, record in records:
                handle.write(json.dumps({"record_type": record_type, "record": record}) + "\n")
        self.addCleanup(Path(handle.name).unlink)
        return Path(handle.name)

    @staticmethod
    def release(signature, request="AUTO_GUIDANCE"):
        return {"identity": {"release_id": "r", "event_id": "e", "request_id": request},
                "verification": {"guidance_signature": signature}}

    @staticmethod
    def guidance(signature):
        packet = redirect_event()
        packet["interaction"]["request_id"] = "AUTO_GUIDANCE"
        packet["interaction"]["current_guidance_signature"] = signature
        return packet

    def test_an_older_explanation_displayed_over_newer_guidance_is_a_violation(self):
        log = self.write_log([
            ("full_fact_packet", self.guidance("A")), ("authoritative_release", self.release("A")),
            ("full_fact_packet", self.guidance("B")), ("stale_release_not_displayed", self.release("A")),
            ("authoritative_release", self.release("B")), ("authoritative_release", self.release("A")),
            ("authoritative_release", self.release("A", request="MORE_DETAIL")),
        ])
        result = metamorphic.check_supersession(log)
        self.assertEqual((3, 1, 1), (result["displayed"], result["withheld_as_stale"],
                                     len(result["violations"])))

    @staticmethod
    def guidance_event(event_id, signature, decision="PROCEED", ticket="t1"):
        packet = ArchiveTests.guidance(signature)
        packet["identity"]["event_id"] = event_id
        packet["identity"]["ticket_id"] = ticket
        packet["deterministic"]["motion_decision"] = decision
        packet.setdefault("observation", {})["measurement_state"] = "VALID"
        return packet

    def test_an_explanation_held_across_a_change_that_is_not_safety_relevant_is_no_violation(self):
        """The signature changed (a moving-object label) but the decision did not."""
        explained = self.release("A")
        explained["identity"]["event_id"] = "e1"
        log = self.write_log([
            ("full_fact_packet", self.guidance_event("e1", "A")),
            ("full_fact_packet", self.guidance_event("e2", "B")),
            ("release_not_displayed_explanation_held", self.release("B")),
            ("authoritative_release", explained),
        ])
        result = metamorphic.check_supersession(log)
        self.assertEqual((1, 1, 0), (result["displayed"], result["withheld_explanation_held"],
                                     len(result["violations"])))

    def test_an_explanation_displayed_after_the_decision_changed_is_a_violation(self):
        explained = self.release("A")
        explained["identity"]["event_id"] = "e1"
        log = self.write_log([
            ("full_fact_packet", self.guidance_event("e1", "A")),
            ("full_fact_packet", self.guidance_event("e2", "B", decision="STOP")),
            ("authoritative_release", explained),
        ])
        self.assertEqual(1, len(metamorphic.check_supersession(log)["violations"]))

    def test_both_tools_read_a_recorded_run(self):
        log = self.write_log([("full_fact_packet", redirect_event()), ("run_header", {})])
        self.assertEqual({causal.CAUSE_CONFIRMED: 1}, causal.test_archive(log)["counts"])
        counts = metamorphic.test_archive(log)["counts"]
        self.assertEqual({"test_1": {"MET": 1}, "test_3": {"MET": 1}, "test_5": {"MET": 1}}, counts)


if __name__ == "__main__":
    unittest.main()
