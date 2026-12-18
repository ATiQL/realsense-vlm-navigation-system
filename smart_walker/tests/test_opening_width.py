"""The opening-width check: whether the walker fits through the opening ahead.

Built on 18 December 2026 from Atiq's choices at the laboratory. The rig is 0.533 m wide and the
opening must leave 0.20 m beyond it, so it must be at least 0.73 m wide. The opening is judged at its
narrowest point up to 1.5 m ahead, counting things from 0.10 m above the floor up to the rig's top,
0.884 m. A too-narrow opening makes the path ahead count as blocked. A thing standing on the
walker's own line is left to the distance rules, so the box and person tests keep their results.

The depth images here are drawn from the same camera geometry the walker uses: each vertical slab is
painted into the pixels whose ray meets it, so the measurement is asked to recover a width that was
put there in metres.
"""
from __future__ import annotations

import json
import unittest

import numpy as np

import support
from support import event, sectors
from scripts import hdsg_composed as composed  # noqa: E402
from scripts import hdsg_runtime as hdsg  # noqa: E402

H, W = 480, 640
FX = FY = 385.4
CX, CY = 320.0, 240.0
CAMERA_HEIGHT = 0.648

SETTINGS = {
    "fx": FX, "fy": FY, "cx": CX, "cy": CY, "mirror_view": False,
    "min_opening_width_m": 0.73, "lookahead_m": 1.5,
    "obstacle_min_height_m": 0.10, "obstacle_max_height_m": 0.884,
    "camera_height_m": CAMERA_HEIGHT, "bin_width_m": 0.02, "min_points_per_bin": 5,
    "sample_stride_px": 4,
}


def scene(*slabs):
    """A depth image with each slab painted in: (left x, right x, distance ahead, bottom, top)."""
    depth = np.zeros((H, W), dtype=np.float32)
    for x0, x1, z, h0, h1 in slabs:
        u0 = int(np.ceil(CX + x0 * FX / z))
        u1 = int(np.floor(CX + x1 * FX / z))
        # Height above the floor falls as the row index rises.
        v_top = int(np.ceil(CY + (CAMERA_HEIGHT - h1) * FY / z))
        v_bottom = int(np.floor(CY + (CAMERA_HEIGHT - h0) * FY / z))
        u0, u1 = max(0, u0), min(W - 1, u1)
        v_top, v_bottom = max(0, v_top), min(H - 1, v_bottom)
        if u0 <= u1 and v_top <= v_bottom:
            region = depth[v_top:v_bottom + 1, u0:u1 + 1]
            closer = (region == 0) | (region > z)
            region[closer] = z
    return depth


def measure(depth, **overrides):
    return hdsg.measure_opening(depth, **{**SETTINGS, **overrides})


def doorway(width, z=1.2):
    """Two door posts 0.10 m thick, floor to above the rig, `width` apart and centred."""
    half = width / 2.0
    return scene((-half - 0.10, -half, z, 0.0, 1.5), (half, half + 0.10, z, 0.0, 1.5))


class TheWidthIsRecovered(unittest.TestCase):

    def test_a_doorway_narrower_than_the_minimum_is_too_narrow(self):
        result = measure(doorway(0.62))
        self.assertAlmostEqual(0.62, result["width_m"], delta=0.05)
        self.assertTrue(result["too_narrow"])
        self.assertTrue(result["applicable"])

    def test_a_doorway_wider_than_the_minimum_is_not(self):
        result = measure(doorway(0.90))
        self.assertAlmostEqual(0.90, result["width_m"], delta=0.05)
        self.assertFalse(result["too_narrow"])

    def test_the_narrowest_point_within_range_is_the_one_judged(self):
        """A wide doorway at 1.4 m and a narrow gap nearer, at 0.8 m: the nearer one decides."""
        depth = scene((-0.65, -0.55, 1.4, 0.0, 1.5), (0.55, 0.65, 1.4, 0.0, 1.5),
                      (-0.40, -0.30, 0.8, 0.0, 1.5), (0.30, 0.40, 0.8, 0.0, 1.5))
        result = measure(depth)
        self.assertAlmostEqual(0.60, result["width_m"], delta=0.05)
        self.assertTrue(result["too_narrow"])


class OnlyWhatTheWalkerCouldHitCounts(unittest.TestCase):

    def test_posts_beyond_the_lookahead_are_not_measured(self):
        result = measure(doorway(0.50, z=2.0))
        self.assertIsNone(result["width_m"])
        self.assertEqual("NO_EDGE_IN_RANGE", result["reason"])
        self.assertFalse(result["too_narrow"])

    def test_something_lower_than_ten_centimetres_is_ignored(self):
        half = 0.25
        depth = scene((-half - 0.10, -half, 1.2, 0.0, 0.08), (half, half + 0.10, 1.2, 0.0, 0.08))
        self.assertEqual("NO_EDGE_IN_RANGE", measure(depth)["reason"])

    def test_something_above_the_rig_is_ignored(self):
        half = 0.25
        depth = scene((-half - 0.10, -half, 1.2, 0.95, 1.5), (half, half + 0.10, 1.2, 0.95, 1.5))
        self.assertEqual("NO_EDGE_IN_RANGE", measure(depth)["reason"])

    def test_a_table_top_at_handle_height_counts(self):
        half = 0.25
        depth = scene((-half - 0.30, -half, 1.2, 0.70, 0.80), (half, half + 0.30, 1.2, 0.70, 0.80))
        self.assertTrue(measure(depth)["too_narrow"])


class TheCheckStepsAsideWhereItDoesNotApply(unittest.TestCase):

    def test_a_thing_on_the_walkers_own_line_is_left_to_the_distance_rules(self):
        result = measure(scene((-0.20, 0.20, 1.2, 0.0, 0.6)))
        self.assertFalse(result["applicable"])
        self.assertEqual("OBJECT_ON_PATH", result["reason"])
        self.assertFalse(result["too_narrow"])

    def test_an_edge_on_one_side_only_gives_no_width(self):
        result = measure(scene((-0.45, -0.35, 1.2, 0.0, 1.5)))
        self.assertIsNone(result["width_m"])
        self.assertEqual("NO_EDGE_ON_RIGHT", result["reason"])
        self.assertFalse(result["too_narrow"])

    def test_the_mirrored_view_swaps_the_sides(self):
        result = measure(scene((-0.45, -0.35, 1.2, 0.0, 1.5)), mirror_view=True)
        self.assertEqual("NO_EDGE_ON_LEFT", result["reason"])

    def test_an_unmeasured_path_ahead_is_not_judged(self):
        """SD-P-06_r01: 0.3 m from a wall, almost nothing measured, stray readings made a gap."""
        result = measure(doorway(0.10, z=0.4), path_measured=False)
        self.assertFalse(result["applicable"])
        self.assertEqual("PATH_NOT_MEASURED", result["reason"])
        self.assertFalse(result["too_narrow"])

    def test_no_depth_image_gives_no_record(self):
        self.assertIsNone(measure(None))

    def test_a_few_stray_readings_do_not_make_an_edge(self):
        depth = doorway(0.50, z=2.0)
        depth[300, 200] = 1.0
        depth[304, 200] = 1.0
        self.assertEqual("NO_EDGE_IN_RANGE", measure(depth)["reason"])


NARROW = {"width_m": 0.62, "min_width_m": 0.73, "lookahead_m": 1.5, "too_narrow": True,
          "applicable": True, "reason": None}
WIDE = dict(NARROW, width_m=0.90, too_narrow=False)


class ATooNarrowOpeningBlocksThePathAhead(unittest.TestCase):

    def decide(self, lane, opening, intent="FORWARD", objects=()):
        return hdsg.determine_authority(intent, "CAUTION", lane, objects=list(objects),
                                        sector_choice_tolerance_m=0.10, opening=opening)

    def test_an_open_side_takes_the_walker_round_it(self):
        lane = sectors(2.50, 2.40, 1.20, ("CLEAR", "CLEAR", "CONSTRAINED"))
        authority = self.decide(lane, NARROW)
        self.assertEqual(("REDIRECT", "LEFT"),
                         (authority["motion_decision"], authority["selected_sector"]))
        self.assertEqual([hdsg.OPENING_TOO_NARROW, "sector:left"],
                         authority["action_binding"]["accepted_fact_ids"])

    def test_no_open_side_stops_it(self):
        lane = sectors(1.20, 2.40, 1.20, ("CONSTRAINED", "CLEAR", "CONSTRAINED"))
        authority = self.decide(lane, NARROW)
        self.assertEqual("STOP", authority["motion_decision"])
        self.assertEqual([hdsg.OPENING_TOO_NARROW, "condition:no_clear_sector"],
                         authority["action_binding"]["accepted_fact_ids"])

    def test_a_wide_enough_opening_changes_nothing(self):
        lane = sectors(1.20, 2.40, 1.20, ("CONSTRAINED", "CLEAR", "CONSTRAINED"))
        self.assertEqual(self.decide(lane, None), self.decide(lane, WIDE))
        self.assertEqual("PROCEED", self.decide(lane, WIDE)["motion_decision"])

    def test_an_object_that_already_stops_the_walker_stays_the_cause(self):
        lane = sectors(1.20, 2.40, 1.20, ("CONSTRAINED", "CLEAR", "CONSTRAINED"))
        chair = support.detected_object(bearing="CENTRE", distance_m=0.80)
        authority = self.decide(lane, NARROW, objects=chair)
        self.assertEqual(chair[0]["fact_id"], authority["action_binding"]["primary_fact_id"])

    def test_a_turn_to_the_side_is_not_bound_to_the_opening_ahead(self):
        lane = sectors(2.50, 2.40, 1.20, ("CLEAR", "CLEAR", "CONSTRAINED"))
        authority = self.decide(lane, NARROW, intent="LEFT")
        self.assertEqual(("PROCEED", "LEFT"),
                         (authority["motion_decision"], authority["selected_sector"]))
        self.assertNotIn(hdsg.OPENING_TOO_NARROW, authority["action_binding"]["accepted_fact_ids"])


class TheScreenStatesTheWidth(unittest.TestCase):

    def test_the_redirect_names_the_opening_then_the_open_side(self):
        packet, _ = event(intent="FORWARD", opening=NARROW,
                          lane=sectors(2.50, 2.40, 1.20, ("CLEAR", "CLEAR", "CONSTRAINED")))
        text, _, _, substitutions = hdsg._fallback_reason(packet)
        self.assertTrue(text.startswith(
            "The opening ahead is 0.62 metres wide, too narrow for the walker."), text)
        self.assertIn(hdsg.OPENING_WIDTH_MEASUREMENT_ID,
                      [item["measurement_id"] for item in substitutions])

    def test_the_stop_names_the_opening_first(self):
        packet, _ = event(intent="FORWARD", opening=NARROW,
                          lane=sectors(1.20, 2.40, 1.10, ("CONSTRAINED", "CLEAR", "CONSTRAINED")))
        text, _, _, _ = hdsg._fallback_reason(packet)
        self.assertEqual(
            "The opening ahead is 0.62 metres wide, too narrow for the walker. "
            "No direction is currently clear. The most open is the left side, open for only "
            "1.20 metres.", text)



class TheModelMayStateTheWidth(unittest.TestCase):
    """Until 19 December 2026 the model was told the condition with no number. On its first live
    occurrence (T10-narrow_r01) it had nothing it was permitted to state, repeated "The opening is
    too narrow" until the token limit and took 37 seconds to fail. The width is now a measurement it
    may state, and the gate checks the stated value like any other."""

    def setUp(self):
        self.packet, self.prompt = event(
            intent="FORWARD", opening=NARROW,
            lane=sectors(1.43, 1.74, 1.18, ("CONSTRAINED", "CLEAR", "CONSTRAINED")))

    def declares_width(self, value):
        return {"fact_id": hdsg.OPENING_TOO_NARROW,
                "measurement_id": hdsg.OPENING_WIDTH_MEASUREMENT_ID, "stated_value": value}

    def test_the_model_is_offered_the_width(self):
        offered = {fact["fact_id"]: fact for fact in self.prompt["permitted_facts"]}
        self.assertEqual(hdsg.OPENING_WIDTH_MEASUREMENT_ID,
                         offered[hdsg.OPENING_TOO_NARROW]["measurement"]["measurement_id"])

    def test_the_prompt_marks_the_width_as_the_reason(self):
        text = composed.describe_permitted_facts(self.prompt, self.packet)
        line = next(item for item in text.splitlines() if hdsg.OPENING_TOO_NARROW in item)
        self.assertIn("measured 0.62 metres", line)
        self.assertIn("how wide the opening ahead is", line)
        self.assertTrue(line.endswith("<- the reason for the action"), line)

    def test_the_worked_example_states_a_width_not_a_distance(self):
        """The example once read "The opening too narrow is 0.62 metres away." and was copied."""
        text = composed.worked_examples(self.prompt, self.packet)
        self.assertIn("Write: The opening ahead is 0.62 metres wide, too narrow for the walker.", text)
        self.assertNotIn("away", text)

    def test_the_worked_example_passes_the_gate(self):
        sentence = composed.example_sentence(
            next(f for f in self.prompt["permitted_facts"] if f["fact_id"] == hdsg.OPENING_TOO_NARROW),
            0.62)
        codes, _ = support.gate(support.caption(sentence, [self.declares_width(0.62)]),
                                self.packet, self.prompt)
        self.assertEqual([], codes)

    def test_the_grammar_admits_the_width(self):
        grammar = (support.ROOT / "config" / "hdsg.vlm_caption.v1.gbnf").read_text(encoding="utf-8")
        self.assertIn('"m:opening:ahead:width"', grammar)

    def test_a_correct_width_is_accepted(self):
        candidate = support.caption("The opening ahead is 0.62 metres wide, too narrow for the walker.",
                                    [self.declares_width(0.62)])
        codes, scored = support.gate(candidate, self.packet, self.prompt)
        self.assertEqual([], codes)
        self.assertEqual(["AGREES"], [item["outcome"] for item in scored])

    def test_the_gap_wording_is_read_as_the_opening(self):
        candidate = support.caption("The gap ahead is only 0.62 metres wide.",
                                    [self.declares_width(0.62)])
        codes, _ = support.gate(candidate, self.packet, self.prompt)
        self.assertEqual([], codes)

    def test_a_wrong_width_is_refused(self):
        candidate = support.caption("The opening ahead is 0.55 metres wide, too narrow for the walker.",
                                    [self.declares_width(0.55)])
        codes, _ = support.gate(candidate, self.packet, self.prompt)
        self.assertNotEqual([], codes)

    def test_the_width_given_as_the_path_ahead_is_recorded_as_misattributed(self):
        """Attribution is recorded rather than refused, as decided on 25 August 2026."""
        text = "The path ahead is open for 0.62 metres."
        _, scored = support.gate(support.caption(text, [self.declares_width(0.62)]),
                                 self.packet, self.prompt)
        failures = composed.attribution_failures(text, scored, self.packet)
        self.assertEqual(["MISATTRIBUTED"], [item["reason"] for item in failures])

    def test_the_opening_wording_is_attributed_to_the_opening(self):
        text = "The opening ahead is 0.62 metres wide, too narrow for the walker."
        _, scored = support.gate(support.caption(text, [self.declares_width(0.62)]),
                                 self.packet, self.prompt)
        self.assertEqual([], composed.attribution_failures(text, scored, self.packet))


class TheRecordCarriesTheOpening(unittest.TestCase):

    def test_a_packet_with_the_opening_is_valid(self):
        try:
            import jsonschema
        except ImportError as error:  # pragma: no cover
            raise unittest.SkipTest(f"jsonschema unavailable: {error}")
        schema = json.loads((support.ROOT / "schemas" / "hdsg.fact_packet.v2.schema.json")
                            .read_text(encoding="utf-8"))
        packet, _ = event(intent="FORWARD", opening=NARROW,
                          lane=sectors(2.50, 2.40, 1.20, ("CLEAR", "CLEAR", "CONSTRAINED")))
        jsonschema.Draft7Validator(schema).validate(packet)
        self.assertEqual(NARROW, packet["opening"])

    def test_a_packet_without_it_keeps_its_earlier_shape(self):
        packet, _ = event(intent="FORWARD")
        self.assertNotIn("opening", packet)


if __name__ == "__main__":
    unittest.main()
