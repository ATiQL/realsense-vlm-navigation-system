"""Records of the kinds the walker wrote in the laboratory must pass their own schemas.

The first full evaluation of the recorded runs (19 December 2026) validated every record in the
31 kept archives against `schemas/` and found 272 that failed. None of the failures was a malformed
record. In each case the runtime wrote what it was designed to write and the schema had not been
updated when the behaviour was added:

- every Full Fact Packet carried the run name given to `--eval_name` (for example
  `T10-narrow_r04`) as its scenario identifier, and the schema required a `scenario_` prefix that
  nothing in the runtime adds (259 records);
- a confirmed moving object is offered to the model with the state MOVING, which the prompt packet
  schema did not list (13 records, CA-M-01 and PG-09 walk-ups);
- the too-narrow opening carries its width as a measurement since b9bff18, and the schema allowed
  no measurement on a condition (2 records, T10-narrow_r04);
- a sector whose strip could not be measured is offered with the state UNKNOWN and no measurement,
  and the schema allowed a sector only CLEAR, CONSTRAINED or BLOCKED with a measurement (1 record).

The generated fixtures did not cover any of these cases, so the fixture tests passed throughout.
Each case is built here from the runtime and validated, so the schema and the runtime cannot drift
apart again on these points unnoticed.
"""

from __future__ import annotations

import json
import unittest

import jsonschema

import support  # noqa: F401
from support import SCHEMAS, detected_object, event, fact_packet, prompt_packet, sectors
from scripts import hdsg_runtime as hdsg  # noqa: E402

NARROW = {"width_m": 0.72, "min_width_m": 0.73, "lookahead_m": 1.5, "too_narrow": True,
          "applicable": True, "reason": None}


def validator(name: str):
    schema = json.loads((SCHEMAS / f"{name}.schema.json").read_text(encoding="utf-8"))
    return jsonschema.validators.validator_for(schema)(schema)


FACT_PACKET = validator("hdsg.fact_packet.v2")
PROMPT_PACKET = validator("hdsg.prompt_packet.v2")


def errors(check, record) -> list[str]:
    return ["/".join(map(str, e.absolute_path)) + ": " + e.message for e in check.iter_errors(record)]


class TheRunNameIsAValidScenarioIdentifier(unittest.TestCase):

    def test_a_recorded_run_name(self):
        packet = fact_packet(response_mode="AUTOMATIC")
        packet["identity"]["scenario_id"] = "T10-narrow_r04"
        self.assertEqual([], errors(FACT_PACKET, packet))

    def test_an_empty_name_is_still_refused(self):
        packet = fact_packet(response_mode="AUTOMATIC")
        packet["identity"]["scenario_id"] = ""
        self.assertNotEqual([], errors(FACT_PACKET, packet))


class TheModelIsOfferedWhatTheRuntimeRecords(unittest.TestCase):

    def test_a_moving_person(self):
        person = detected_object(4, "person", "CENTRE", 0.85, ontology_class="agent")
        person[0]["motion_state"] = "MOVING"
        packet, prompt = event(objects=person, response_mode="AUTOMATIC")
        states = [f["state"] for f in prompt["permitted_facts"] if f["fact_type"] == "OBJECT"]
        self.assertIn("MOVING", states)
        self.assertEqual([], errors(PROMPT_PACKET, prompt))

    def test_the_width_of_a_too_narrow_opening(self):
        lane = sectors(1.48, 1.74, 1.20, ("CONSTRAINED", "CONSTRAINED", "CONSTRAINED"))
        packet, prompt = event(lane=lane, opening=NARROW, response_mode="AUTOMATIC")
        opening = [f for f in prompt["permitted_facts"] if f["fact_id"] == hdsg.OPENING_TOO_NARROW]
        self.assertEqual("/opening/width_m", opening[0]["measurement"]["source_pointer"])
        self.assertEqual([], errors(PROMPT_PACKET, prompt))

    def test_a_sector_that_could_not_be_measured(self):
        lane = sectors(2.50, None, 1.20, ("CLEAR", "UNKNOWN", "CONSTRAINED"))
        packet, prompt = event(lane=lane, response_mode="AUTOMATIC")
        centre = [f for f in prompt["permitted_facts"] if f["fact_id"] == "sector:centre"]
        self.assertEqual(("UNKNOWN", None), (centre[0]["state"], centre[0]["measurement"]))
        self.assertEqual([], errors(PROMPT_PACKET, prompt))

    def test_a_measured_sector_still_needs_its_measurement(self):
        packet, prompt = event(response_mode="AUTOMATIC")
        sector = next(f for f in prompt["permitted_facts"] if f["fact_type"] == "SECTOR")
        sector["measurement"] = None
        self.assertNotEqual([], errors(PROMPT_PACKET, prompt))

    def test_a_condition_cannot_point_at_a_sector_reading(self):
        lane = sectors(1.48, 1.74, 1.20, ("CONSTRAINED", "CONSTRAINED", "CONSTRAINED"))
        packet, prompt = event(lane=lane, opening=NARROW, response_mode="AUTOMATIC")
        opening = next(f for f in prompt["permitted_facts"] if f["fact_id"] == hdsg.OPENING_TOO_NARROW)
        opening["measurement"]["source_pointer"] = "/sectors/centre/clearance_m"
        self.assertNotEqual([], errors(PROMPT_PACKET, prompt))


if __name__ == "__main__":
    unittest.main()
