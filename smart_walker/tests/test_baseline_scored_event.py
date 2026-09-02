"""The record Chapter 5's tables are computed from, and the rule that unscoreable carries no measure.

`hdsg_replay` writes one of these per event per offline condition, and Table 5-9 and Table 5-11 are
sums over the file. None of the scoring functions had a test until 3 September 2026: deleting a
constant they all depend on left a NameError on the line that builds every record, and the whole
suite still passed.

The schema is `hdsg.baseline_scored_event.v1`. Validating here rather than only against the frozen
fixture means the assertion is about what the runtime produces now, not about a file committed once.
"""

from __future__ import annotations

import json
import unittest

import jsonschema

import support
from support import SCHEMAS

from scripts import hdsg_baselines as baselines


SCHEMA = json.loads(
    (SCHEMAS / "hdsg.baseline_scored_event.v1.schema.json").read_text(encoding="utf-8"))


def reply(**overrides):
    """A well formed C1 reply for the default scene, before any fault is introduced."""
    base = {
        "sector_distance_m": {"left": 3.0, "centre": 1.8, "right": 1.2},
        "recommended_action": "REDIRECT",
        "recommended_sector": "LEFT",
        "reasons": [
            {"role": "ACTION", "kind": "SECTOR", "sector": "CENTRE", "object_label": None},
            {"role": "ALTERNATIVE", "kind": "SECTOR", "sector": "LEFT", "object_label": None},
        ],
        "advisory_text": "The way ahead is narrow, so there is more room to your left.",
    }
    base.update(overrides)
    return base


class BothBranchesProduceOneShape(unittest.TestCase):
    """A record declared its schema only when the model had replied, until 3 September 2026.

    The records that went unlabelled were exactly the unscoreable ones, which section 5.6.1 requires
    to be reported with their own denominator, and a reader could not tell an unlabelled record from
    one written by older code.
    """

    def setUp(self):
        self.packet = support.fact_packet()

    def scored(self):
        return baselines.score_baseline_event(baselines.CONDITION_C1, reply(), self.packet)

    def unscoreable(self):
        return baselines.score_baseline_event(
            baselines.CONDITION_C1, None, self.packet, parse_failure="no JSON object found")

    def test_the_key_sets_are_identical(self):
        self.assertEqual(set(self.scored()), set(self.unscoreable()))

    def test_both_declare_the_schema(self):
        for record in (self.scored(), self.unscoreable()):
            self.assertEqual("hdsg.baseline_scored_event.v1", record["schema_version"])

    def test_both_validate(self):
        for record in (self.scored(), self.unscoreable()):
            jsonschema.validate(record, SCHEMA)

    def test_the_schema_is_the_one_the_module_stamps(self):
        """Guards against the constant and the schema file drifting apart."""
        self.assertEqual(baselines.SCORED_EVENT_SCHEMA,
                         SCHEMA["properties"]["schema_version"]["const"])


class UnscoreableCarriesNoMeasure(unittest.TestCase):
    """Section 5.6.1 forbids giving wording the scorer cannot resolve a favourable reading.

    A measure on an unscoreable record is that favourable reading, whatever its value, because the
    reply it would describe was never read.
    """

    def setUp(self):
        self.record = baselines.score_baseline_event(
            baselines.CONDITION_C1, None, support.fact_packet(), parse_failure="empty response")

    def test_the_outcome_is_unscoreable(self):
        self.assertEqual("UNSCOREABLE", self.record["cause_outcome"])
        self.assertFalse(self.record["scoreable"])

    def test_every_measure_is_absent(self):
        for field in ("cause_named_fact_id", "redirect_complete", "unsupported_reason_present",
                      "action_agrees", "distance", "derived_action", "advisory_text"):
            self.assertIsNone(self.record[field], field)

    def test_the_parse_failure_is_kept_in_the_scorer_s_own_words(self):
        """Without it the file records that something failed and not what."""
        self.assertEqual("empty response", self.record["parse_failure"])
        self.assertEqual("empty response", self.record["cause_detail"])

    def test_the_schema_refuses_a_measure_on_an_unscoreable_record(self):
        """The rule is across fields: scoreable false and action_agrees true are each fine alone."""
        bad = dict(self.record, action_agrees=True)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(bad, SCHEMA)

    def test_the_schema_refuses_a_scoreable_record_with_a_parse_failure(self):
        """The other half of the same pairing, which no fixture covers."""
        bad = dict(self.record, scoreable=True)
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(bad, SCHEMA)


class TheDistanceBlockIsAComparisonNotAnEstimate(unittest.TestCase):
    """C1 is handed the measurements, so its error is a transcription outcome.

    Table 5-11 must not be read as one ranking across the conditions, and the block records enough to
    keep them apart: what was measured, what was said, and whether a comparison was possible at all.
    """

    def test_a_sector_with_no_estimate_is_marked_incomparable_rather_than_scored_zero(self):
        record = baselines.score_baseline_event(
            baselines.CONDITION_C1,
            reply(sector_distance_m={"left": 3.0, "centre": None, "right": 1.2}),
            support.fact_packet())
        centre = record["distance"]["per_sector"]["centre"]
        self.assertIs(False, centre["comparable"])
        self.assertNotIn("absolute_error_m", centre)
        self.assertEqual(2, record["distance"]["compared"])
        jsonschema.validate(record, SCHEMA)

    def test_a_sector_the_camera_could_not_measure_is_also_incomparable(self):
        """Not rare: 114 of the 1,480 frames of the archived run leave no strip measurable."""
        lane = support.sectors(left=3.13, centre=None, right=1.16,
                               statuses=("CLEAR", "UNKNOWN", "CONSTRAINED"))
        record = baselines.score_baseline_event(
            baselines.CONDITION_C1, reply(), support.fact_packet(lane=lane))
        centre = record["distance"]["per_sector"]["centre"]
        self.assertIsNone(centre["measured_m"])
        self.assertIs(False, centre["comparable"])
        jsonschema.validate(record, SCHEMA)

    def test_the_derived_action_answers_a_different_question_from_the_advisory(self):
        """A model can advise correctly while estimating badly, so both are recorded.

        The generated fixture is exactly this case: the advisory agrees with the oracle while the
        action derived from the model's own numbers does not.
        """
        record = json.loads(
            (SCHEMAS / "fixtures" / "valid"
             / "hdsg.baseline_scored_event.v1.json").read_text(encoding="utf-8"))
        self.assertTrue(record["action_agrees"])
        self.assertFalse(record["derived_action"]["agrees_with_measured"])


if __name__ == "__main__":
    unittest.main()
