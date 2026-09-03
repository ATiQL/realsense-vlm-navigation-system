"""The offline conditions are scored against the causal fact, not against the whole binding.

Table 5-9's binding causal-reason row compares C0 and C1, scored here, against C2, whose value is
produced by the release gate. The gate requires a caption to name `primary_fact_id`. If this scorer
credits a reply for naming any entry of `accepted_fact_ids`, the two arms of that row are marked
against different criteria and the gap between them is partly a difference in marking.

`score_cause` had no test of any kind until 3 September 2026, which is how the looser rule survived.
It is the primary measure of the chapter that argues the contribution.
"""

from __future__ import annotations

import unittest

import support

from scripts import hdsg_baselines as baselines


def redirect_scene():
    """A chair in the centre forces a redirect to the left.

    The binding is `["object:86", "sector:left"]`: the chair caused the change of direction and the
    left sector is where the person is being sent. This is the shape the archived redirect at
    `logs/archived/test_room_coco/run_20260822_193347.jsonl` carries, with the same identifier.
    """
    chair = support.detected_object(track_id=86, label="chair", bearing="CENTRE", distance_m=0.59)
    return support.fact_packet(
        object_advisory="STOP", objects=chair,
        lane=support.sectors(left=2.21, centre=2.10, right=1.16,
                             statuses=("CLEAR", "CLEAR", "CONSTRAINED")),
    )


def reply(*reasons):
    """A baseline reply carrying only the field `score_cause` reads."""
    return {"reasons": list(reasons)}


def names_object(label, bearing):
    return {"role": "ACTION", "kind": "OBJECT", "object_label": label, "sector": bearing}


def names_sector(bearing):
    return {"role": "ACTION", "kind": "SECTOR", "object_label": None, "sector": bearing}


class TheCausalFactIsWhatCounts(unittest.TestCase):

    def setUp(self):
        self.packet = redirect_scene()

    def test_the_scene_binds_on_the_object_with_the_sector_as_context(self):
        """Guards the premise. Every assertion below is meaningless if the order is not this."""
        binding = self.packet["deterministic"]["action_binding"]
        self.assertEqual("object:86", binding["primary_fact_id"])
        self.assertEqual(["object:86", "sector:left"], binding["accepted_fact_ids"])
        self.assertEqual("REDIRECT", self.packet["deterministic"]["motion_decision"])

    def test_naming_the_obstacle_is_binding(self):
        score = baselines.score_cause(reply(names_object("chair", "CENTRE")), self.packet)
        self.assertEqual(baselines.CauseOutcome.BINDING, score.outcome)
        self.assertEqual("object:86", score.named_fact_id)

    def test_naming_only_the_destination_is_not_binding(self):
        """The reply is true and tells the person nothing about what stopped them.

        Until 3 September 2026 this scored BINDING, because `sector:left` is in the accepted list.
        A caption doing the same thing is refused by the gate as `RG_REQUIRED_FACT_MISSING`, so C1
        was credited for the behaviour C2 is rejected for.
        """
        score = baselines.score_cause(reply(names_sector("LEFT")), self.packet)
        self.assertEqual(baselines.CauseOutcome.UNRELATED_TRUE, score.outcome)
        self.assertEqual("sector:left", score.named_fact_id)

    def test_naming_a_sector_outside_the_binding_is_also_unrelated(self):
        """Both non-causal cases land in one outcome, so the measure does not distinguish them."""
        score = baselines.score_cause(reply(names_sector("RIGHT")), self.packet)
        self.assertEqual(baselines.CauseOutcome.UNRELATED_TRUE, score.outcome)

    def test_only_the_action_reason_is_read(self):
        """A correct cause in a scene clause does not rescue a wrong one in the action clause."""
        score = baselines.score_cause(
            reply(names_sector("LEFT"),
                  {"role": "SCENE", "kind": "OBJECT", "object_label": "chair", "sector": "CENTRE"}),
            self.packet,
        )
        self.assertEqual(baselines.CauseOutcome.UNRELATED_TRUE, score.outcome)


class ASectorToSectorRedirectBindsOnTheSectorBeingLeft(unittest.TestCase):
    """The second shape a redirect takes, and the one with no object in it at all.

    With nothing detected and the centre constrained, the binding is
    `["sector:centre", "sector:left"]`. The centre is why the walker is turning and the left is
    where it is turning to, so naming the left sector again describes the instruction rather than
    its reason.
    """

    def setUp(self):
        self.packet = support.fact_packet(object_advisory="CAUTION", lane=support.sectors())

    def test_the_binding_is_the_constrained_sector_first(self):
        binding = self.packet["deterministic"]["action_binding"]
        self.assertEqual("sector:centre", binding["primary_fact_id"])
        self.assertEqual(["sector:centre", "sector:left"], binding["accepted_fact_ids"])

    def test_naming_the_sector_being_left_is_binding(self):
        score = baselines.score_cause(reply(names_sector("CENTRE")), self.packet)
        self.assertEqual(baselines.CauseOutcome.BINDING, score.outcome)

    def test_naming_the_destination_sector_is_not(self):
        score = baselines.score_cause(reply(names_sector("LEFT")), self.packet)
        self.assertEqual(baselines.CauseOutcome.UNRELATED_TRUE, score.outcome)


class TheSceneReasonKeepsSetMembership(unittest.TestCase):
    """The narrowing applies to the action binding alone, and must not leak to the scene binding.

    A scene binding is a set of facts that each matter, such as the three sector clearances the
    archived event at `logs/archived/test_room_coco/run_20260822_193347.jsonl` line 5 records as
    `["sector:centre", "sector:left", "sector:right"]`. Its first entry is not a cause in the sense
    the action binding uses, so `score_scene_reason` must credit any member.

    The multi-fact shape is written into the packet here because the synthetic scenes the helpers
    build produce single-fact scene bindings, while the archive produces several. Without this the
    test would pass by never exercising the rule.
    """

    def setUp(self):
        self.packet = redirect_scene()
        self.packet["deterministic"]["scene_fact_required"] = True
        self.packet["deterministic"]["scene_binding"] = {
            "primary_fact_id": "object:86",
            "accepted_fact_ids": ["object:86", "sector:right"],
            "source": "BOTH", "scoreable": True, "unscoreable_reason": None,
        }

    def test_the_first_scene_fact_scores_binding(self):
        score = baselines.score_scene_reason(
            {"reasons": [names_object("chair", "CENTRE") | {"role": "SCENE"}]}, self.packet)
        self.assertEqual(baselines.CauseOutcome.BINDING, score.outcome)

    def test_a_later_scene_fact_also_scores_binding(self):
        """Fails if the causal narrowing is ever copied onto this scorer."""
        score = baselines.score_scene_reason(
            {"reasons": [names_sector("RIGHT") | {"role": "SCENE"}]}, self.packet)
        self.assertEqual(baselines.CauseOutcome.BINDING, score.outcome)
        self.assertEqual("sector:right", score.named_fact_id)


class AnUnscoreableBindingIsNotAPass(unittest.TestCase):

    def test_a_packet_with_no_causal_fact_is_unscoreable(self):
        """`binding([], "NONE")` carries a primary of None, and nothing may match it.

        This asserted UNRELATED_TRUE until 3 September 2026, which confirmed only that BINDING was
        unreachable. Unreachable is the fault rather than the property: every resolvable reply then
        landed in UNRELATED_TRUE, which is a mark against the arm on an event the deterministic side
        had already declared unscoreable, and it depressed the offline arms on the primary measure.
        """
        packet = redirect_scene()
        packet["deterministic"]["action_binding"] = {
            "primary_fact_id": None, "accepted_fact_ids": [], "source": "NONE",
            "scoreable": False, "unscoreable_reason": "no binding fact",
        }
        score = baselines.score_cause(reply(names_object("chair", "CENTRE")), packet)
        self.assertEqual(baselines.CauseOutcome.UNSCOREABLE, score.outcome)
        self.assertEqual("no binding fact", score.detail)


if __name__ == "__main__":
    unittest.main()
