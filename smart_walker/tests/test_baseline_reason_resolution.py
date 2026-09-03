"""Turning a model's words into a Fact Packet identifier, and refusing to guess.

Chapter 5 section 5.6.1 governs this file: where an offline baseline produces uncontrolled wording
that cannot be resolved by the frozen scorer, the event is recorded as unscoreable for that measure
"rather than assigned a favourable interpretation". Resolution decides which bucket a reason lands
in, so a loose rule here moves events between rows of Table 5-9 without anything looking wrong.

None of these functions had a test before 3 September 2026.
"""

from __future__ import annotations

from pathlib import Path
import unittest

import support

from scripts import hdsg_baselines as baselines
from scripts import hdsg_runtime as hdsg
from scripts import realsense_shared_control as shared


ONTOLOGY = shared.OntologyMapper(support.CONFIG / "ontology.yaml")


def detection(raw_label, bearing="CENTRE", distance_m=0.59, track_id=7):
    """One detection, canonicalised the way the live pipeline canonicalises it.

    `support.detected_object` passes the raw word straight through as the canonical one, which is
    fine for scenes where the two agree and hides the synonym table where they do not.
    """
    canonical = ONTOLOGY.synonyms.get(raw_label.lower(), raw_label.lower())
    return hdsg.normalise_objects([{
        "id": 0, "track_id": track_id, "raw_label": raw_label, "canonical_class": canonical,
        "ontology_class": canonical, "conf": 0.8, "bbox_xyxy": [10, 10, 90, 200],
        "bearing": bearing, "distance_m": distance_m,
        "distance_method": "D455F_LOWER_BBOX_MEDIAN"}])


def scene(objects):
    return support.fact_packet(object_advisory="STOP", objects=objects)


class LabelsAreComparedByWholeWords(unittest.TestCase):
    """Substring matching resolved "business card" to a detected bus until 3 September 2026.

    That is a favourable interpretation of wording the scorer cannot resolve, which section 5.6.1
    forbids. Its effect was to lower the measured unsupported-reason rate for C0 and C1 and so
    narrow the gap to C2's zero, and to raise their binding rate wherever a false match happened to
    land on the causal object.
    """

    def resolve(self, packet_label, model_says):
        return baselines._match_object(scene(detection(packet_label)), model_says, None)

    def test_a_word_that_merely_contains_the_label_does_not_match(self):
        for packet_label, model_says in (("bus", "business card"),
                                         ("person", "personal trainer"),
                                         ("chair", "highchair")):
            with self.subTest(model_says=model_says):
                self.assertIsNone(self.resolve(packet_label, model_says))

    def test_a_model_being_more_specific_still_matches(self):
        self.assertIsNotNone(self.resolve("chair", "office chair"))

    def test_a_model_being_less_specific_still_matches(self):
        self.assertIsNotNone(self.resolve("potted plant", "plant"))

    def test_an_unrelated_label_does_not_match(self):
        self.assertIsNone(self.resolve("chair", "table"))

    def test_punctuation_and_case_do_not_decide_it(self):
        self.assertIsNotNone(self.resolve("potted plant", "Potted-Plant"))


class BothNamesAnObjectCarriesAreMatched(unittest.TestCase):
    """A detection records the detector's word and the plainer word, and they differ for four classes.

    Only the canonical name was compared until 3 September 2026, so a model using the detector's own
    word was scored UNSUPPORTED for it. The table is generated from the detector weight and every
    fact packet records its `ontology_hash`, so matching both keeps the scorer frozen.
    """

    def setUp(self):
        self.objects = detection("tv")
        self.packet = scene(self.objects)

    def test_the_scene_really_does_carry_two_different_names(self):
        """Guards the premise. Both assertions below pass trivially if the names agree."""
        self.assertEqual("tv", self.objects[0]["raw_label"])
        self.assertEqual("television", self.objects[0]["canonical_label"])

    def test_the_detectors_own_word_resolves(self):
        self.assertIsNotNone(baselines._match_object(self.packet, "tv", None))

    def test_the_plainer_word_resolves(self):
        self.assertIsNotNone(baselines._match_object(self.packet, "television", None))

    def test_a_word_in_neither_name_does_not(self):
        """The honest limit of a frozen table: it holds four synonyms, not a thesaurus."""
        self.assertIsNone(baselines._match_object(self.packet, "telly", None))


class TheBearingPrefersButDoesNotDecide(unittest.TestCase):

    def setUp(self):
        self.packet = scene(detection("chair", bearing="LEFT", track_id=3)
                            + detection("chair", bearing="RIGHT", track_id=4))

    def test_the_named_third_picks_between_two_of_the_same_thing(self):
        self.assertEqual("object:4",
                         baselines._match_object(self.packet, "chair", "RIGHT"))

    def test_a_wrong_bearing_still_resolves_to_the_object(self):
        """Deliberate. The gate does not check an object's bearing in a caption either, so refusing
        here would mark the offline arms against a stricter rule than C2."""
        packet = scene(detection("chair", bearing="RIGHT"))
        self.assertIsNotNone(baselines._match_object(packet, "chair", "LEFT"))


class ResolvingOneStatedReason(unittest.TestCase):

    def setUp(self):
        self.packet = scene(detection("chair"))

    def test_a_sector_resolves_to_its_identifier(self):
        fact_id, failure = baselines._resolve_reason(
            {"kind": "SECTOR", "sector": "left"}, self.packet)
        self.assertEqual("sector:left", fact_id)
        self.assertIsNone(failure)

    def test_a_sector_that_is_not_one_of_the_three_fails(self):
        fact_id, failure = baselines._resolve_reason(
            {"kind": "SECTOR", "sector": "AHEAD"}, self.packet)
        self.assertIsNone(fact_id)
        self.assertEqual("sector not recognisable", failure)

    def test_an_absent_object_is_a_claim_rather_than_a_scoring_failure(self):
        """Section 5.6.1 keeps the two apart, and `score_cause` reads the kind to decide which."""
        fact_id, failure = baselines._resolve_reason(
            {"kind": "OBJECT", "object_label": "bicycle"}, self.packet)
        self.assertIsNone(fact_id)
        self.assertIn("does not contain", failure)

    def test_an_unrecognised_kind_names_itself_in_the_failure(self):
        """The failure text reaches the evidence file as `cause_detail`, so it has to say what."""
        fact_id, failure = baselines._resolve_reason(
            {"kind": "LANDMARK", "object_label": "door"}, self.packet)
        self.assertIsNone(fact_id)
        self.assertIn("LANDMARK", failure)

    def test_exactly_one_of_the_pair_is_set(self):
        """The docstring's own claim, asserted rather than trusted."""
        for reason in ({"kind": "SECTOR", "sector": "left"},
                       {"kind": "SECTOR", "sector": "up"},
                       {"kind": "OBJECT", "object_label": "chair"},
                       {"kind": "OBJECT", "object_label": "bicycle"},
                       {"kind": ""},
                       {}):
            with self.subTest(reason=reason):
                fact_id, failure = baselines._resolve_reason(reason, self.packet)
                self.assertEqual(1, (fact_id is not None) + (failure is not None))


class TheDetailSaysWhetherAnythingWasMeasured(unittest.TestCase):
    """`cause_detail` reaches the evidence file and an appendix may quote it.

    It said "named a measured fact" for any non-causal fact until 3 September 2026, including a
    sector whose strip could not be measured. 114 of the 1,480 frames of the archived run leave a
    strip unmeasurable, so this is an ordinary scene rather than a corner case.
    """

    def score(self, lane, bearing):
        packet = support.fact_packet(lane=lane)
        return packet, baselines.score_cause(
            {"reasons": [{"role": "ACTION", "kind": "SECTOR",
                          "sector": bearing, "object_label": None}]}, packet)

    def test_a_measured_sector_that_did_not_cause_the_decision(self):
        lane = support.sectors(left=3.13, centre=1.74, right=1.16)
        packet, score = self.score(lane, "RIGHT")
        self.assertNotEqual("sector:right",
                            packet["deterministic"]["action_binding"]["primary_fact_id"])
        self.assertEqual(baselines.CauseOutcome.UNRELATED_TRUE, score.outcome)
        self.assertEqual("named a measured fact that did not cause the decision", score.detail)

    def test_an_unmeasured_sector_is_not_called_measured(self):
        lane = support.sectors(left=3.13, centre=1.74, right=None,
                               statuses=("CLEAR", "CONSTRAINED", "UNKNOWN"))
        packet, score = self.score(lane, "RIGHT")
        self.assertIsNone(packet["sectors"]["right"]["clearance_m"])
        self.assertEqual(baselines.CauseOutcome.UNRELATED_TRUE, score.outcome)
        self.assertEqual("named a fact that did not cause the decision", score.detail)

    def test_naming_the_unmeasurable_sector_that_did_cause_it_is_still_binding(self):
        """A sector nothing could measure is a perfectly good reason to have acted."""
        lane = support.sectors(left=3.13, centre=None, right=1.16,
                               statuses=("CLEAR", "UNKNOWN", "CONSTRAINED"))
        packet, score = self.score(lane, "CENTRE")
        self.assertEqual("sector:centre",
                         packet["deterministic"]["action_binding"]["primary_fact_id"])
        self.assertEqual(baselines.CauseOutcome.BINDING, score.outcome)


class ReadingAnUnconstrainedReply(unittest.TestCase):
    """The offline arms carry no grammar, so the parser meets whatever the model wrote."""

    def test_a_bare_object_parses(self):
        self.assertEqual(({"a": 1}, None), baselines.parse_baseline_response('{"a": 1}'))

    def test_commentary_around_the_object_is_tolerated(self):
        """Refusing this would report a formatting artefact as a content failure."""
        value, failure = baselines.parse_baseline_response('Sure! {"a": 1} Hope that helps.')
        self.assertEqual({"a": 1}, value)
        self.assertIsNone(failure)

    def test_an_empty_reply_says_so(self):
        self.assertEqual((None, "empty response"), baselines.parse_baseline_response("   "))

    def test_a_reply_with_no_object_says_so(self):
        self.assertEqual((None, "no JSON object found"),
                         baselines.parse_baseline_response("I cannot see anything."))

    def test_a_reply_that_is_not_an_object_is_refused(self):
        """It parsed as a success until 3 September 2026, and the scorer then called .get on it.

        `hdsg_replay` scores a whole recording in one pass, so one array reply raised AttributeError
        and aborted the run instead of recording a single unscoreable event.
        """
        for raw, named in (('["left", "right"]', "list"), ('"a sentence"', "str"),
                           ("42", "int"), ("true", "bool")):
            with self.subTest(raw=raw):
                value, failure = baselines.parse_baseline_response(raw)
                self.assertIsNone(value)
                self.assertIn(named, failure)

    def test_the_json_literal_null_is_named_rather_than_read_as_no_reply(self):
        """Otherwise the record says no response was received when one was."""
        value, failure = baselines.parse_baseline_response("null")
        self.assertIsNone(value)
        self.assertEqual("reply was the JSON literal null", failure)

    def test_no_shape_of_reply_can_raise_out_of_the_scorer(self):
        """The property that matters to a replay run, asserted end to end."""
        for raw in ('["left"]', '"text"', "42", "true", "null", "{}", "not json at all", ""):
            with self.subTest(raw=raw):
                value, failure = baselines.parse_baseline_response(raw)
                record = baselines.score_baseline_event(
                    baselines.CONDITION_C1, value, support.fact_packet(), parse_failure=failure)
                self.assertIn(record["cause_outcome"],
                              {"BINDING", "UNRELATED_TRUE", "UNSUPPORTED", "SILENT", "UNSCOREABLE"})

    def test_two_objects_are_a_failure_rather_than_a_guess(self):
        """The span is greedy, so a reply carrying two objects fails to parse rather than resolving
        to the first. Recording a failure is what section 5.6.1 asks for; picking one would be the
        favourable interpretation it forbids."""
        value, failure = baselines.parse_baseline_response('{"a": 1} and also {"b": 2}')
        self.assertIsNone(value)
        self.assertEqual("JSON object did not parse", failure)


if __name__ == "__main__":
    unittest.main()
