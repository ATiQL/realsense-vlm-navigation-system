"""The walker's own explanation, used whenever the model's caption is not.

`_fallback_reason` writes it, and the person hears it whenever the model is slow, unavailable or
refused by the gate. It is also the sentence a refused caption falls back to, so it carries the
guarantee the gate now enforces on the model.

Two lists feed it: the facts the decision rests on, and the scene fact giving the context. Each had
its own renderer until 25 August 2026 and the two disagreed.
"""

from __future__ import annotations

import unittest

import support  # noqa: F401
from support import detected_object, event, sectors  # noqa: F401
from scripts import hdsg_runtime as hdsg  # noqa: E402

ALL_CLEAR = sectors(left=3.00, centre=3.10, right=2.90, statuses=("CLEAR", "CLEAR", "CLEAR"))
MIXED = sectors(left=3.13, centre=1.74, right=1.16,
                statuses=("CLEAR", "CONSTRAINED", "CONSTRAINED"))
WORST_UNMEASURED = sectors(left=3.00, centre=3.10, right=None,
                           statuses=("CLEAR", "CLEAR", "UNKNOWN"))


def spoken(lane, object_advisory="CAUTION", objects=()):
    packet, _ = event(lane=lane, object_advisory=object_advisory, objects=objects)
    text, _, _, substitutions = hdsg._fallback_reason(packet)
    return packet, text, substitutions


class ASectorIsDescribedByItsOwnStatus(unittest.TestCase):
    """The scene renderer chose between two wordings with one condition, `has limited clearance at`
    where the status was CONSTRAINED and `is blocked at` otherwise. There are four statuses, so a
    sector measured at 2.90 metres and reading CLEAR was announced as blocked at 2.90 metres.

    That is a false statement about a measurement, spoken to someone who may be relying on it.
    """

    def test_a_clear_sector_in_the_scene_binding_is_called_clear(self):
        packet, text, _ = spoken(ALL_CLEAR)
        self.assertEqual("CLEAR", packet["sectors"]["right"]["status"])
        self.assertEqual("The path ahead is clear for 3.10 metres. "
                         "The right side is clear for 2.90 metres.", text)

    def test_the_scene_really_is_a_clear_sector_here(self):
        """Without this the test above could pass on a scene that never reached the branch."""
        packet, _, _ = spoken(ALL_CLEAR)
        deterministic = packet["deterministic"]
        self.assertTrue(deterministic["scene_fact_required"])
        self.assertEqual(["sector:right"], deterministic["scene_binding"]["accepted_fact_ids"])
        self.assertNotIn("sector:right", deterministic["action_binding"]["accepted_fact_ids"])

    def test_no_object_is_needed_to_reach_it(self):
        """The whole-frame caution rule fires below 0.50 depth coverage while a sector strip stays
        valid down to 0.05, so any coverage between the two gives a caution advisory over three
        clear strips. The two thresholds are asserted because the gap between them is what makes
        this ordinary rather than a corner case."""
        import yaml
        config = yaml.safe_load((support.CONFIG / "pipeline.yaml").read_text(encoding="utf-8"))
        whole_frame = config["risk_rules_baseline"]["caution"]["min_valid_depth_fraction"]
        self.assertEqual(0.50, whole_frame)
        self.assertEqual(0.05, hdsg.SECTOR_MIN_MEASURED_FRACTION)
        self.assertLess(hdsg.SECTOR_MIN_MEASURED_FRACTION, whole_frame)

    def test_a_constrained_sector_keeps_its_wording(self):
        _, text, _ = spoken(MIXED)
        self.assertIn("The path ahead is open for only 1.74 metres.", text)

    def test_a_blocked_sector_keeps_its_wording(self):
        lane = sectors(left=3.13, centre=0.40, right=1.16,
                       statuses=("CLEAR", "BLOCKED", "CONSTRAINED"))
        _, text, _ = spoken(lane)
        self.assertIn("blocked at 0.40 metres", text)

    def test_an_unmeasured_sector_states_the_absence(self):
        _, text, _ = spoken(WORST_UNMEASURED)
        self.assertIn("The free space on the right cannot be measured.", text)

    def test_an_unmeasured_sector_declares_no_measurement(self):
        """The sentence states no number, so no measurement is declared for it."""
        _, _, substitutions = spoken(WORST_UNMEASURED)
        self.assertNotIn("m:sector:right:clearance",
                         [item["measurement_id"] for item in substitutions])

    def test_an_unmeasured_sector_never_carries_a_clearance(self):
        """Why the status lookup's fallback is a crash guard rather than behaviour, and why two
        mutations of it survive this suite.

        `sectors_from_lane_state` forces the clearance to None whenever the status is not CLEAR,
        CONSTRAINED or BLOCKED, so the renderer returns on the missing value before it reaches the
        lookup. Asserted here so the claim is checked rather than asserted in a comment.
        """
        lane = hdsg.sectors_from_lane_state(
            {"depths": [3.0, None, 2.9], "status": ["CLEAR", "MYSTERY", "CLEAR"]})
        self.assertEqual("UNKNOWN", lane["centre"]["status"])
        self.assertIsNone(lane["centre"]["clearance_m"])
        # And a status the converter does not recognise, offered with a reading.
        lane = hdsg.sectors_from_lane_state(
            {"depths": [3.0, 1.5, 2.9], "status": ["CLEAR", "MYSTERY", "CLEAR"]})
        self.assertEqual("UNKNOWN", lane["centre"]["status"])
        self.assertIsNone(lane["centre"]["clearance_m"])


class TheSceneFactIsNamedWhateverItIs(unittest.TestCase):
    """The scene renderer handled only facts beginning with `sector:`. Where the object side
    dominates, the binding records an object as the scene fact, and the walker named nothing: it
    decided the chair was the most notable thing in the scene, recorded that, and did not say it.
    """

    def test_an_object_scene_fact_is_spoken(self):
        packet, text, _ = spoken(ALL_CLEAR, object_advisory="STOP",
                                 objects=detected_object(3, "chair", "LEFT", 0.50))
        self.assertEqual(["object:3"],
                         packet["deterministic"]["scene_binding"]["accepted_fact_ids"])
        self.assertEqual("The path ahead is clear for 3.10 metres. "
                         "A chair is detected on the left at 0.50 metres.", text)

    def test_its_distance_is_declared(self):
        _, _, substitutions = spoken(ALL_CLEAR, object_advisory="STOP",
                                     objects=detected_object(3, "chair", "LEFT", 0.50))
        self.assertIn({"measurement_id": "m:object:3:distance",
                       "formatted_value": "0.50 metres"}, substitutions)

    def test_a_fact_already_in_the_action_binding_is_not_repeated(self):
        """The two lists can name the same sector. The walker redirects out of a centre that is also
        the worst sector in the scene, and the object side raises the advisory high enough for the
        scene fact to be required. Without the guard the sentence appears twice and its measurement
        is declared twice, which the gate counts as two claims and the contribution measure as two
        named facts.
        """
        lane = sectors(left=3.13, centre=1.00, right=1.16,
                       statuses=("CLEAR", "CONSTRAINED", "CONSTRAINED"))
        packet, text, substitutions = spoken(lane, object_advisory="STOP")
        deterministic = packet["deterministic"]
        self.assertTrue(deterministic["scene_fact_required"])
        self.assertIn("sector:centre", deterministic["action_binding"]["accepted_fact_ids"])
        self.assertEqual(["sector:centre"], deterministic["scene_binding"]["accepted_fact_ids"])
        self.assertEqual(1, text.count("1.00 metres"), text)
        self.assertEqual(1, [item["measurement_id"] for item in substitutions]
                         .count("m:sector:centre:clearance"))


class BothListsUseOneRenderer(unittest.TestCase):
    """The two disagreed because each had its own copy. Held so a later change to one is a change to
    both."""

    def test_the_same_sector_reads_the_same_from_either_list(self):
        from_action = hdsg._fallback_reason(spoken(MIXED)[0])[0]
        self.assertIn("The left side is clear for 3.13 metres.", from_action)
        # The same sector, reached through the scene list instead.
        packet, text, _ = spoken(ALL_CLEAR)
        self.assertIn("The right side is clear for 2.90 metres.", text)

    def test_the_renderer_has_one_home(self):
        """Asserted against the source. Two copies of a sentence are what produced both faults, and
        a test that only checks the output would pass again the day someone reintroduces a copy."""
        source = (support.ROOT / "scripts" / "hdsg_runtime.py").read_text(encoding="utf-8")
        body = source.split("def _fallback_reason", 1)[1].split("\ndef ", 1)[0]
        # The predicates are defined once, as SECTOR_STATE_PREDICATES, and the renderer reads them.
        self.assertEqual(1, source.count('"CONSTRAINED": "is open for only {value}"'))
        self.assertEqual(1, body.count("SECTOR_STATE_PREDICATES.get("))
        self.assertNotIn('if fact["status"] == "CONSTRAINED" else', body)


class TheTwoFixedSentencesAreReachable(unittest.TestCase):
    """Both are written out rather than built from a measurement, which in this audit has twice
    meant a branch describing a state nothing produces."""

    def test_reversing_is_produced_by_the_decision_layer(self):
        packet, _ = event(intent="BACKWARD")
        self.assertEqual("REORIENTATION_REQUIRED",
                         packet["deterministic"]["interaction_state"])
        text, _, _, _ = hdsg._fallback_reason(packet)
        self.assertEqual("The area behind the walker has not been observed.", text)

    def test_stabilising_is_produced_by_the_client(self):
        """Asserted against the source: the state is set by the reorientation handler in the guidance
        loop, which needs a camera to reach."""
        source = (support.ROOT / "scripts" / "realsense_vlm_on_change_qwen.py").read_text(
            encoding="utf-8")
        self.assertIn('"interaction_state": "POST_REORIENTATION_STABILISING"', source)


if __name__ == "__main__":
    unittest.main()


class WhyNoGeneratedCaptionIsShown(unittest.TestCase):
    """The release must say why the model's caption is absent, and the answer is not always a
    failure.

    HDSG_INTENT_TRIGGERED_EXPLANATION_POLICY.md sections 5 and 6 call the model on intent expression
    and on a restrictive escalation only. A de-escalation, or a lateral change at an unchanged rank,
    updates the account from the deterministic templates and does not generate. `build_release` had
    no code for that and defaulted to `RG_INTERNAL_GATE_ERROR`, the code meaning the gate itself
    malfunctioned, so the archive filled with malfunction records describing the system working. The
    walker slows and recovers constantly, so a count of gate failures read back from the archive
    could not be separated from ordinary operation.
    """

    def setUp(self):
        self.packet, _ = event()

    def released(self, **kwargs):
        return hdsg.build_release(self.packet, {}, release_id="release_1", **kwargs)

    def test_no_request_is_not_an_internal_error(self):
        verification = self.released()["verification"]
        self.assertEqual(["RG_GENERATION_NOT_REQUESTED"], verification["reason_codes"])
        self.assertEqual("RG_GENERATION_NOT_REQUESTED", verification["primary_reason_code"])

    def test_nothing_was_rejected_because_nothing_was_requested(self):
        self.assertEqual("UNAVAILABLE", self.released()["verification"]["candidate_status"])

    def test_the_person_still_hears_the_full_account(self):
        """The record changed and the sentence did not."""
        self.assertEqual(
            "Change direction and continue towards the left. "
            "The path ahead is open for only 1.74 metres. "
            "The left side is clear for 3.13 metres.",
            self.released()["content"]["caption_text"])

    def test_a_model_that_failed_still_says_so(self):
        verification = self.released(failure_codes=["RG_MODEL_UNAVAILABLE"])["verification"]
        self.assertEqual(["RG_MODEL_UNAVAILABLE"], verification["reason_codes"])
        self.assertEqual("UNAVAILABLE", verification["candidate_status"])

    def test_a_caption_the_gate_refused_still_says_rejected(self):
        """The distinction the code exists to draw. A refusal is a fact about the model and must not
        be swallowed by the new code."""
        verification = self.released(failure_codes=["RG_STATED_VALUE_MISMATCH"])["verification"]
        self.assertEqual(["RG_STATED_VALUE_MISMATCH"], verification["reason_codes"])
        self.assertEqual("REJECTED", verification["candidate_status"])

    def test_the_de_escalation_branch_supplies_no_code(self):
        """Asserted against the source. The branch sits inside the guidance loop and needs a camera
        and a model to reach, and it is the only caller that relies on the default."""
        source = (support.ROOT / "scripts" / "realsense_vlm_on_change_qwen.py").read_text(
            encoding="utf-8")
        self.assertIn("release = hdsg.build_release(\n"
                      "                                packet, {}, "
                      'release_id=allocate("release", "release"),\n'
                      "                            )", source)

    def test_the_code_is_declared_where_it_must_be(self):
        import json
        self.assertIn("RG_GENERATION_NOT_REQUESTED", hdsg.REASON_CODE_ORDER)
        schema = json.loads((support.ROOT / "schemas" / "hdsg.release.v2.schema.json")
                            .read_text(encoding="utf-8"))
        self.assertIn("RG_GENERATION_NOT_REQUESTED",
                      schema["definitions"]["reason_code"]["enum"])

    def test_it_sorts_beside_the_idle_code_and_ahead_of_the_failures(self):
        """It is an account of why no caption was generated, not a failure, so a release carrying it
        alongside anything else must not report the failure as secondary to it."""
        order = hdsg._reason_sort(["RG_STATED_VALUE_MISMATCH", "RG_GENERATION_NOT_REQUESTED"])
        self.assertEqual("RG_GENERATION_NOT_REQUESTED", order[0])
        self.assertLess(hdsg.REASON_CODE_ORDER.index("RG_NO_INTENT_EXPRESSED"),
                        hdsg.REASON_CODE_ORDER.index("RG_GENERATION_NOT_REQUESTED"))
        self.assertLess(hdsg.REASON_CODE_ORDER.index("RG_GENERATION_NOT_REQUESTED"),
                        hdsg.REASON_CODE_ORDER.index("RG_MODEL_UNAVAILABLE"))
