"""The two rules the independent decision check gained after the laboratory recordings.

On 19 December 2026 the check disagreed with five recorded decisions. In each the walker was right
and the check lacked a rule: the too-narrow opening (three stops) and the hold after the walker is
turned round (two turnarounds). These tests build the same situations from the runtime and require
the check to agree, and require it still to disagree when the situation does not apply.
"""

from __future__ import annotations

import unittest

import support  # noqa: F401
from support import event, sectors
from scripts import hdsg_causal as causal  # noqa: E402
from scripts import hdsg_decision_check as check  # noqa: E402

NARROW = {"width_m": 0.72, "min_width_m": 0.73, "lookahead_m": 1.5, "too_narrow": True,
          "applicable": True, "reason": None}
SIDES_CONSTRAINED = sectors(1.48, 1.74, 1.20, ("CONSTRAINED", "CONSTRAINED", "CONSTRAINED"))


class ATooNarrowOpening(unittest.TestCase):

    def test_the_stop_it_causes_is_expected(self):
        packet, _ = event(lane=SIDES_CONSTRAINED, opening=NARROW, response_mode="AUTOMATIC")
        self.assertEqual("STOP", packet["deterministic"]["motion_decision"])
        self.assertIsNone(check.check_packet(packet, 0.5))

    def test_an_opening_wide_enough_is_not_a_reason_to_stop(self):
        packet, _ = event(lane=SIDES_CONSTRAINED, opening=NARROW, response_mode="AUTOMATIC")
        packet["opening"] = dict(NARROW, width_m=0.90, too_narrow=False)
        self.assertIsNotNone(check.check_packet(packet, 0.5))


class TheCausalTestReproducesTheStop(unittest.TestCase):
    """The causal test re-applies the policy; it left the three too-narrow stops untested until
    it passed the recorded opening to the policy."""

    def test_the_stop_is_reproduced(self):
        packet, _ = event(lane=SIDES_CONSTRAINED, opening=NARROW, response_mode="AUTOMATIC")
        self.assertEqual(causal.recorded_tuple(packet), causal.action_tuple(causal.decide(packet)))

    def test_its_binding_fact_is_a_condition(self):
        packet, _ = event(lane=SIDES_CONSTRAINED, opening=NARROW, response_mode="AUTOMATIC")
        self.assertEqual("the binding fact is a condition, not a measurement",
                         causal.causal_test(packet)["detail"])


class TheHoldAfterTurningRound(unittest.TestCase):

    def turned(self, request_id):
        packet, _ = event(intent="BACKWARD", response_mode="AUTOMATIC")
        packet["interaction"]["request_id"] = request_id
        packet["deterministic"]["interaction_state"] = "POST_REORIENTATION_STABILISING"
        return packet

    def test_reassess_after_a_backward_request_starts_the_hold(self):
        self.assertIsNone(check.check_packet(self.turned("REASSESS"), 0.5))

    def test_the_hold_does_not_start_without_reassess(self):
        self.assertIsNotNone(check.check_packet(self.turned("AUTO_GUIDANCE"), 0.5))

    def test_a_backward_request_still_requires_reorientation(self):
        packet, _ = event(intent="BACKWARD", response_mode="AUTOMATIC")
        self.assertIsNone(check.check_packet(packet, 0.5))


if __name__ == "__main__":
    unittest.main()
