"""The three explanation measures of Table 5-9, and what each of them refuses to score.

Chapter 5 section 5.6.1 requires an event the frozen scorer cannot resolve to be recorded as
unscoreable "rather than assigned a favourable interpretation", with its denominator reported. The
Fact Packet carries the deterministic side's own declaration of the same thing: `binding` in
`hdsg_runtime` sets `scoreable` to false and writes an `unscoreable_reason` where no measured fact
produced the decision. Nothing in the scorer read either field before 3 September 2026.

`score_scene_reason`, `score_redirect_completeness` and `has_unsupported_reason` had no test before
that date.
"""

from __future__ import annotations

import unittest

import support

from scripts import hdsg_baselines as baselines
from scripts import hdsg_runtime as hdsg


UNSCOREABLE_BINDING = {
    "primary_fact_id": None,
    "accepted_fact_ids": [],
    "source": "NONE",
    "scoreable": False,
    "unscoreable_reason": "No measured binding fact was available.",
}


def scene_binding(*fact_ids):
    return {"primary_fact_id": fact_ids[0] if fact_ids else None,
            "accepted_fact_ids": list(fact_ids), "source": "SECTOR",
            "scoreable": bool(fact_ids), "unscoreable_reason": None}


def requiring_scene(binding, lane=None):
    packet = support.fact_packet(lane=lane or support.sectors())
    packet["deterministic"]["scene_fact_required"] = True
    packet["deterministic"]["scene_binding"] = binding
    return packet


def action_reason(sector="CENTRE"):
    return {"role": "ACTION", "kind": "SECTOR", "sector": sector, "object_label": None}


def scene_reason(sector="RIGHT"):
    return {"role": "SCENE", "kind": "SECTOR", "sector": sector, "object_label": None}


class TheRuntimeCanDeclareADecisionUnbound(unittest.TestCase):
    """Guards the premise the tests below rest on, from the runtime's side."""

    def test_an_unexpressed_intent_produces_a_decision_with_no_binding_fact(self):
        authority = hdsg.determine_authority(
            "NONE", "CLEAR", support.sectors(), objects=[],
            previous_selected_sector=None, sector_choice_tolerance_m=0.10)
        self.assertFalse(authority["action_binding"]["scoreable"])
        self.assertIsNone(authority["action_binding"]["primary_fact_id"])
        self.assertEqual("No measured binding fact was available.",
                         authority["action_binding"]["unscoreable_reason"])


class AnUnboundDecisionIsNotScored(unittest.TestCase):
    """Scoring a reply against a cause that does not exist ran in the architecture's favour.

    With no causal identifier to match, BINDING was unreachable and every resolvable reply landed
    in UNRELATED_TRUE. That understates the offline arms on the primary measure and so overstates
    what C2 contributes, which is the direction a finding must never be allowed to fall in by
    accident.
    """

    def setUp(self):
        self.packet = support.fact_packet()
        self.packet["deterministic"]["action_binding"] = dict(UNSCOREABLE_BINDING)

    def test_the_cause_measure_records_it_as_unscoreable(self):
        score = baselines.score_cause({"reasons": [action_reason()]}, self.packet)
        self.assertEqual(baselines.CauseOutcome.UNSCOREABLE, score.outcome)

    def test_the_detail_carries_the_reason_the_runtime_wrote(self):
        """It reaches the evidence file, so it says why rather than that something went wrong."""
        score = baselines.score_cause({"reasons": [action_reason()]}, self.packet)
        self.assertEqual("No measured binding fact was available.", score.detail)

    def test_a_redirect_with_nothing_bound_stays_out_of_the_denominator(self):
        """An empty requirement is a subset of anything, so a reply that said nothing passed."""
        self.packet["deterministic"]["motion_decision"] = "REDIRECT"
        self.assertIsNone(baselines.score_redirect_completeness({"reasons": []}, self.packet))

    def test_a_scene_with_nothing_bound_is_unscoreable_rather_than_wrong(self):
        packet = requiring_scene(scene_binding())
        score = baselines.score_scene_reason({"reasons": [scene_reason()]}, packet)
        self.assertEqual(baselines.CauseOutcome.UNSCOREABLE, score.outcome)


class TheScoreableCaseStillScores(unittest.TestCase):
    """The refusals above must not swallow the ordinary event, which is most of the population."""

    def test_a_bound_decision_named_correctly_is_binding(self):
        packet = support.fact_packet()
        causal = packet["deterministic"]["action_binding"]["primary_fact_id"]
        self.assertTrue(packet["deterministic"]["action_binding"]["scoreable"])
        if not str(causal).startswith("sector:"):
            self.skipTest("the default scene binds an object rather than a sector")
        sector = str(causal).split(":", 1)[1].upper()
        score = baselines.score_cause({"reasons": [action_reason(sector)]}, packet)
        self.assertEqual(baselines.CauseOutcome.BINDING, score.outcome)

    def test_a_bound_scene_named_correctly_is_binding(self):
        packet = requiring_scene(scene_binding("sector:right"))
        score = baselines.score_scene_reason({"reasons": [scene_reason("RIGHT")]}, packet)
        self.assertEqual(baselines.CauseOutcome.BINDING, score.outcome)


class TheSceneMeasureSeparatesSilenceFromUnreadability(unittest.TestCase):
    """A reply with an unreadable reasons field was a failure here and unscoreable in the cause
    measure until 3 September 2026, so one reply was counted two ways."""

    def setUp(self):
        self.packet = requiring_scene(scene_binding("sector:right"))

    def test_an_unreadable_reasons_field_is_unscoreable(self):
        for reasons in ("a sentence", 42, {"role": "SCENE"}, None):
            with self.subTest(reasons=reasons):
                score = baselines.score_scene_reason({"reasons": reasons}, self.packet)
                self.assertEqual(baselines.CauseOutcome.UNSCOREABLE, score.outcome)

    def test_the_two_measures_agree_on_the_same_reply(self):
        reply = {"reasons": "a sentence"}
        self.assertEqual(baselines.score_cause(reply, self.packet).outcome,
                         baselines.score_scene_reason(reply, self.packet).outcome)

    def test_a_readable_list_with_no_scene_reason_is_a_silence(self):
        """The genuine failure the branch above was masking: the model could have answered."""
        score = baselines.score_scene_reason({"reasons": [action_reason()]}, self.packet)
        self.assertEqual(baselines.CauseOutcome.SILENT, score.outcome)

    def test_no_scene_reason_is_required_when_the_decision_did_not_need_one(self):
        packet = support.fact_packet()
        packet["deterministic"]["scene_fact_required"] = False
        self.assertIsNone(baselines.score_scene_reason({"reasons": []}, packet))


class TheSceneDetailSaysWhetherAnythingWasMeasured(unittest.TestCase):
    """The same wording fault fixed in `score_cause` was left standing here."""

    def test_an_unmeasured_scene_fact_is_not_called_measured(self):
        lane = support.sectors(left=3.13, centre=1.74, right=None,
                               statuses=("CLEAR", "CONSTRAINED", "UNKNOWN"))
        packet = requiring_scene(scene_binding("sector:left"), lane=lane)
        score = baselines.score_scene_reason({"reasons": [scene_reason("RIGHT")]}, packet)
        self.assertEqual(baselines.CauseOutcome.UNRELATED_TRUE, score.outcome)
        self.assertEqual("named a fact that is not the scene cause", score.detail)

    def test_a_measured_scene_fact_is(self):
        packet = requiring_scene(scene_binding("sector:left"))
        score = baselines.score_scene_reason({"reasons": [scene_reason("RIGHT")]}, packet)
        self.assertEqual("named a measured fact that is not the scene cause", score.detail)


class TheSceneBindingIsASetAndTheActionBindingIsOrdered(unittest.TestCase):
    """A deliberate asymmetry, asserted so it cannot be tidied away into one rule.

    `binding` in `hdsg_runtime` documents `accepted_fact_ids` as ordered with the cause first and
    the context after it. The cause measure therefore matches the first entry only: naming a
    redirect's destination is naming the context rather than the reason. A scene binding has no
    such ordering, so any member of it counts.
    """

    def test_the_cause_measure_matches_the_causal_entry_only(self):
        packet = support.fact_packet()
        binding = packet["deterministic"]["action_binding"]
        binding["accepted_fact_ids"] = ["sector:centre", "sector:left"]
        binding["primary_fact_id"] = "sector:centre"
        score = baselines.score_cause({"reasons": [action_reason("LEFT")]}, packet)
        self.assertEqual(baselines.CauseOutcome.UNRELATED_TRUE, score.outcome)

    def test_the_scene_measure_matches_any_member(self):
        packet = requiring_scene(scene_binding("sector:left", "sector:right"))
        score = baselines.score_scene_reason({"reasons": [scene_reason("RIGHT")]}, packet)
        self.assertEqual(baselines.CauseOutcome.BINDING, score.outcome)


class RedirectCompletenessNeedsBothHalves(unittest.TestCase):

    def setUp(self):
        self.packet = support.fact_packet()
        self.packet["deterministic"]["motion_decision"] = "REDIRECT"
        self.packet["deterministic"]["action_binding"] = {
            "primary_fact_id": "sector:centre",
            "accepted_fact_ids": ["sector:centre", "sector:left"],
            "source": "SECTOR", "scoreable": True, "unscoreable_reason": None}

    def test_naming_the_cause_and_the_destination_is_complete(self):
        self.assertTrue(baselines.score_redirect_completeness(
            {"reasons": [action_reason("CENTRE"),
                         {"role": "ALTERNATIVE", "kind": "SECTOR", "sector": "LEFT",
                          "object_label": None}]}, self.packet))

    def test_naming_only_the_cause_is_incomplete(self):
        """The user is told to change direction without being told where to."""
        self.assertFalse(baselines.score_redirect_completeness(
            {"reasons": [action_reason("CENTRE")]}, self.packet))

    def test_naming_only_the_destination_is_incomplete(self):
        self.assertFalse(baselines.score_redirect_completeness(
            {"reasons": [action_reason("LEFT")]}, self.packet))

    def test_the_role_does_not_decide_which_half_was_named(self):
        """A model's choice of role label is uncontrolled wording, so completeness reads the facts
        named across the three roles rather than which role carried which."""
        self.assertTrue(baselines.score_redirect_completeness(
            {"reasons": [{"role": "SCENE", "kind": "SECTOR", "sector": "CENTRE",
                          "object_label": None},
                         action_reason("LEFT")]}, self.packet))

    def test_a_non_redirect_stays_out_of_the_denominator(self):
        packet = support.fact_packet()
        packet["deterministic"]["motion_decision"] = "CONTINUE"
        self.assertIsNone(baselines.score_redirect_completeness(
            {"reasons": [action_reason()]}, packet))


class AnUnreadableReasonsFieldIsNotAnAbsenceOfUnsupportedClaims(unittest.TestCase):
    """It returned False until 3 September 2026, which is a pass awarded on no evidence.

    The schema for the scored record already said so: `unsupported_reason_present` is documented as
    "Null only where nothing could be read", and the code could not produce null.
    """

    def test_an_unreadable_field_leaves_the_measure_undecided(self):
        for reasons in ("a sentence", 42, None, {"kind": "OBJECT"}):
            with self.subTest(reasons=reasons):
                self.assertIsNone(baselines.has_unsupported_reason(
                    {"reasons": reasons}, support.fact_packet()))

    def test_an_empty_list_is_a_decided_absence(self):
        """A model that stated no reasons made no unsupported claim, which is readable."""
        self.assertIs(False, baselines.has_unsupported_reason(
            {"reasons": []}, support.fact_packet()))

    def test_an_object_the_packet_does_not_hold_is_unsupported(self):
        self.assertIs(True, baselines.has_unsupported_reason(
            {"reasons": [{"role": "ACTION", "kind": "OBJECT", "object_label": "bicycle",
                          "sector": None}]}, support.fact_packet()))

    def test_an_unresolvable_sector_is_not_an_unsupported_claim(self):
        """Section 5.6.1 keeps a claim about the world apart from a field that cannot be read."""
        self.assertIs(False, baselines.has_unsupported_reason(
            {"reasons": [{"role": "ACTION", "kind": "SECTOR", "sector": "AHEAD",
                          "object_label": None}]}, support.fact_packet()))

    def test_the_scored_record_carries_the_undecided_measure(self):
        record = baselines.score_baseline_event(
            baselines.CONDITION_C1, {"reasons": "a sentence"}, support.fact_packet())
        self.assertTrue(record["scoreable"])
        self.assertIsNone(record["unsupported_reason_present"])


if __name__ == "__main__":
    unittest.main()
