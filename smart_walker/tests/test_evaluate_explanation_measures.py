"""Tests for reason availability and redirect record completeness in hdsg_evaluate."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import hdsg_evaluate as ev  # noqa: E402


def release(decision="REDIRECT", sector="LEFT", bound=(), reason="The path ahead is blocked."):
    return {"authority": {"motion_decision": decision, "selected_sector": sector},
            "evidence": {"action_binding_fact_ids": list(bound)},
            "content": {"reason_text": reason}}


def packet(intent="FORWARD", objects=()):
    return {"interaction": {"intent": intent}, "objects": list(objects)}


class ReasonAvailabilityTests(unittest.TestCase):
    def test_reason_text_present(self):
        self.assertTrue(ev.reason_available(release()))

    def test_blank_or_missing_reason_text(self):
        self.assertFalse(ev.reason_available(release(reason="  ")))
        self.assertFalse(ev.reason_available(release(reason=None)))


class RedirectCompletenessTests(unittest.TestCase):
    def test_not_a_redirect_is_not_scored(self):
        self.assertIsNone(ev.redirect_complete(packet(), release(decision="STOP")))

    def test_intended_sector_fact_and_alternative(self):
        self.assertTrue(ev.redirect_complete(packet(), release(bound=["sector:centre", "sector:left"])))

    def test_object_in_intended_sector_identifies_it(self):
        objects = [{"fact_id": "object:5", "bearing": "CENTRE"}]
        self.assertTrue(ev.redirect_complete(packet(objects=objects),
                                             release(bound=["object:5", "sector:left"])))

    def test_object_elsewhere_does_not(self):
        objects = [{"fact_id": "object:5", "bearing": "RIGHT"}]
        self.assertFalse(ev.redirect_complete(packet(objects=objects),
                                              release(bound=["object:5", "sector:left"])))

    def test_missing_alternative(self):
        self.assertFalse(ev.redirect_complete(packet(), release(sector=None, bound=["sector:centre"])))


if __name__ == "__main__":
    unittest.main()
