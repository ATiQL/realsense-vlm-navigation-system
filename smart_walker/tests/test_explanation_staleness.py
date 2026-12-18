"""When a pending automatic explanation is discarded as stale.

Chapter 3 states that a newer safety-relevant event supersedes an older generative request. Until
18 December 2026 any change in the guidance signature discarded the explanation, including a
flickering moving-object label, so almost no model caption reached the person.
"""

from __future__ import annotations

import unittest

import support  # noqa: F401
from scripts import hdsg_runtime as hdsg  # noqa: E402


def packet(decision="PROCEED", sector="CENTRE", advisory="CAUTION", measurement="VALID",
           ticket="ticket_000001"):
    """The parts of a Full Fact Packet the staleness test reads, as at the time of the request."""
    return {
        "identity": {"ticket_id": ticket},
        "observation": {"measurement_state": measurement},
        "deterministic": {"motion_decision": decision, "selected_sector": sector,
                          "scene_advisory": advisory},
    }


def current(decision="PROCEED", sector="CENTRE", advisory="CAUTION", measurement="VALID", **extra):
    """The confirmed authority at the time the reply arrives."""
    authority = {"motion_decision": decision, "selected_sector": sector,
                 "scene_advisory": advisory, "_measurement_state": measurement}
    authority.update(extra)
    return authority


class ASafetyRelevantChangeDiscardsIt(unittest.TestCase):

    def test_the_motion_decision_changed(self):
        self.assertTrue(hdsg.explanation_superseded(packet(), current(decision="STOP"),
                                                    "ticket_000001"))

    def test_the_selected_sector_changed(self):
        self.assertTrue(hdsg.explanation_superseded(packet(), current(sector="LEFT"),
                                                    "ticket_000001"))

    def test_the_measurement_became_invalid(self):
        self.assertTrue(hdsg.explanation_superseded(packet(), current(measurement="PARTIAL"),
                                                    "ticket_000001"))

    def test_the_advisory_became_more_restrictive(self):
        self.assertTrue(hdsg.explanation_superseded(packet(), current(advisory="STOP"),
                                                    "ticket_000001"))

    def test_the_intent_changed(self):
        self.assertTrue(hdsg.explanation_superseded(packet(), current(), "ticket_000002"))

    def test_there_is_no_current_guidance(self):
        """The intent was withdrawn, which resets the confirmed authority."""
        self.assertTrue(hdsg.explanation_superseded(packet(), None, "ticket_000001"))


class OtherChangesKeepIt(unittest.TestCase):

    def test_nothing_changed(self):
        self.assertFalse(hdsg.explanation_superseded(packet(), current(), "ticket_000001"))

    def test_an_object_started_moving(self):
        changed = current(moving_object_fact_ids=["object:2"])
        self.assertFalse(hdsg.explanation_superseded(packet(), changed, "ticket_000001"))

    def test_the_named_fact_changed(self):
        changed = current(scene_binding={"accepted_fact_ids": ["sector:right"]})
        self.assertFalse(hdsg.explanation_superseded(packet(), changed, "ticket_000001"))

    def test_the_advisory_became_less_restrictive(self):
        self.assertFalse(hdsg.explanation_superseded(packet(advisory="STOP"),
                                                     current(advisory="CAUTION"),
                                                     "ticket_000001"))

    def test_the_measurement_recovered(self):
        self.assertFalse(hdsg.explanation_superseded(packet(measurement="PARTIAL"), current(),
                                                     "ticket_000001"))


if __name__ == "__main__":
    unittest.main()
