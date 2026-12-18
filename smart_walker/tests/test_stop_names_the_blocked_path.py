"""A stop with no open side names what blocks the way, even when the detector names nothing.

Recorded in SD-P-03_r01 on 18 December 2026: a box stack 0.55 metres ahead that the detector did
not label, the left side open for 1.75 metres and the right for 1.20 metres, all three below the
clear line. The stop was bound only to the condition "no clear sector", which carries no
measurement. The model was offered that single fact, wrote "No distance can be measured" and
repeated itself to the token limit, and the deterministic sentence named only the widest side.
"""
from __future__ import annotations

import unittest

import support  # noqa: F401
from support import event, sectors
from scripts import hdsg_runtime as hdsg  # noqa: E402

SD_P_03 = sectors(1.75, 0.55, 1.20, ("CONSTRAINED", "BLOCKED", "CONSTRAINED"))


class TheBlockedPathAheadIsTheCause(unittest.TestCase):

    def test_the_decision_is_still_stop(self):
        packet, _ = event(intent="FORWARD", lane=SD_P_03)
        self.assertEqual(("STOP", "NONE"),
                         (packet["deterministic"]["motion_decision"],
                          packet["deterministic"]["selected_sector"]))

    def test_the_path_ahead_joins_the_action_binding_first(self):
        packet, _ = event(intent="FORWARD", lane=SD_P_03)
        binding = packet["deterministic"]["action_binding"]
        self.assertEqual(["sector:centre", "condition:no_clear_sector"],
                         binding["accepted_fact_ids"])
        self.assertEqual("sector:centre", binding["primary_fact_id"])

    def test_the_model_is_offered_the_measurement(self):
        _, prompt = event(intent="FORWARD", lane=SD_P_03)
        offered = {fact["fact_id"]: fact for fact in prompt["permitted_facts"]}
        self.assertIn("sector:centre", offered)
        self.assertIsNotNone(offered["sector:centre"]["measurement"])

    def test_the_fixed_wording_states_the_cause_then_the_widest_side(self):
        packet, _ = event(intent="FORWARD", lane=SD_P_03)
        text, _, _, substitutions = hdsg._fallback_reason(packet)
        self.assertEqual(
            "The path ahead is blocked at 0.55 metres. No direction is currently clear. "
            "The most open is the left side, open for only 1.75 metres.", text)
        self.assertEqual(["m:sector:centre:clearance", "m:sector:left:clearance"],
                         [item["measurement_id"] for item in substitutions])

    def test_the_widest_side_is_not_named_twice_when_it_is_the_cause(self):
        packet, _ = event(intent="FORWARD", lane=sectors(
            0.40, 0.65, 0.50, ("BLOCKED", "BLOCKED", "BLOCKED")))
        text, _, _, _ = hdsg._fallback_reason(packet)
        self.assertEqual("The path ahead is blocked at 0.65 metres. No direction is currently clear.",
                         text)

    def test_an_unmeasured_path_ahead_keeps_the_condition_alone(self):
        packet, _ = event(intent="FORWARD", lane=sectors(
            1.75, None, 1.20, ("CONSTRAINED", "UNKNOWN", "CONSTRAINED")))
        self.assertEqual(["condition:no_clear_sector"],
                         packet["deterministic"]["action_binding"]["accepted_fact_ids"])


if __name__ == "__main__":
    unittest.main()
