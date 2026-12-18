"""What `config/pipeline.yaml` holds, and that the file describes the system that reads it.

No logic lives in the configuration file, so the way it goes wrong is by drifting from the code:
a key nothing reads, a value read from two places, or a comment describing a mechanism that has
since changed. Its digest is folded into every run header, so a run states that it was configured
by this file, and that statement is only worth something if the file is what the run actually read.

The file was never audited before 3 September 2026.
"""

from __future__ import annotations

import unittest

import yaml

import support
from support import CONFIG

from scripts import hdsg_runtime as hdsg


def pipeline():
    return yaml.safe_load((CONFIG / "pipeline.yaml").read_text(encoding="utf-8"))


class AConfiguredValueIsReadOrTheRunRefuses(unittest.TestCase):
    """Every threshold was read behind a bare `except Exception` with a hardcoded fallback.

    A missing or renamed key ran the walker on a value the file did not contain, while the run
    header recorded that file's digest, so the archive stated a configuration that was not the one
    in force. Nothing compared the two and the substitution was silent. Refusing is the standard
    the caption path already holds when its constraint is unavailable.
    """

    def test_a_present_value_is_returned_as_a_number(self):
        self.assertEqual(1.8, hdsg.configured_number(pipeline(), "sector", "clear_at_or_above_m"))

    def test_a_missing_key_names_itself(self):
        """The message is read by whoever started the run, so it says which key rather than that
        something went wrong."""
        with self.assertRaises(RuntimeError) as raised:
            hdsg.configured_number(pipeline(), "sector", "clear_at_or_above_metres")
        self.assertIn("sector.clear_at_or_above_metres", str(raised.exception))

    def test_a_missing_block_names_the_whole_path(self):
        with self.assertRaises(RuntimeError) as raised:
            hdsg.configured_number(pipeline(), "sectors", "clear_at_or_above_m")
        self.assertIn("sectors.clear_at_or_above_m", str(raised.exception))

    def test_a_value_that_is_not_a_number_is_refused(self):
        for value in ("1.8", None, [1.8], {"m": 1.8}, True):
            with self.subTest(value=value):
                with self.assertRaises(RuntimeError):
                    hdsg.configured_number({"sector": {"x": value}}, "sector", "x")

    def test_an_integer_is_accepted_as_a_number(self):
        """`free_space.central_wedge_deg` is written as 20, and a threshold retuned to a whole
        number must not stop the run."""
        self.assertEqual(2.0, hdsg.configured_number({"a": {"b": 2}}, "a", "b"))

    def test_a_block_rather_than_a_value_is_refused(self):
        """A path one level short returns a mapping, which would otherwise reach float() and raise
        somewhere further away from the cause."""
        with self.assertRaises(RuntimeError):
            hdsg.configured_number(pipeline(), "sector")


class TheStopDistanceHasOneHome(unittest.TestCase):
    """The distance at which the walker stops is read from the named safety threshold.

    It was taken from `depth.metric_bins_m.very_close[1]` until 23 August 2026, a presentation band
    that holds the same number, so retuning a caption's wording moved the stopping distance.
    """

    def test_the_stop_distance_and_the_presentation_band_are_separate_keys(self):
        cfg = pipeline()
        self.assertIn("nearest_obstacle_m_lt", cfg["risk_rules_baseline"]["stop"])
        self.assertIn("very_close", cfg["depth"]["metric_bins_m"])

    def test_they_hold_the_same_number_today_which_is_why_the_split_was_invisible(self):
        cfg = pipeline()
        self.assertEqual(cfg["depth"]["metric_bins_m"]["very_close"][1],
                         cfg["risk_rules_baseline"]["stop"]["nearest_obstacle_m_lt"])

    def test_the_runtime_fallback_agrees_with_the_configured_stop_distance(self):
        """`hdsg.OBJECT_STOP_BELOW_M` is what a test packet is built with, so a retune here that is
        not carried across would make every test scene disagree with every run."""
        self.assertEqual(hdsg.OBJECT_STOP_BELOW_M,
                         pipeline()["risk_rules_baseline"]["stop"]["nearest_obstacle_m_lt"])


class TheRuntimeConstantsAgreeWithTheFile(unittest.TestCase):
    """They are the values a test packet is built with rather than a live fallback.

    A disagreement would make every test scene describe a configuration no run uses, which is
    invisible while the tests pass.
    """

    def test_each_constant_matches_its_configured_value(self):
        cfg = pipeline()
        for constant, path in (
            (hdsg.OBJECT_STOP_BELOW_M, ("risk_rules_baseline", "stop", "nearest_obstacle_m_lt")),
            (hdsg.OBJECT_CAUTION_BELOW_M,
             ("risk_rules_baseline", "caution", "nearest_obstacle_m_lt")),
            (hdsg.HAZARD_STOP_AT_OR_BELOW_M,
             ("risk_rules_baseline", "stop", "hazard_within_m_lte")),
            (hdsg.SECTOR_CLEAR_AT_OR_ABOVE_M, ("sector", "clear_at_or_above_m")),
            (hdsg.SECTOR_BAND_TOP_FRACTION, ("sector", "band_top_fraction")),
            (hdsg.SECTOR_BAND_BOTTOM_FRACTION, ("sector", "band_bottom_fraction")),
            (hdsg.SECTOR_MIN_MEASURED_FRACTION, ("sector", "min_measured_fraction")),
        ):
            with self.subTest(path=".".join(path)):
                self.assertEqual(constant, hdsg.configured_number(cfg, *path))


class TheFileDescribesTheSystemThatReadsIt(unittest.TestCase):

    def test_the_file_holds_exactly_the_blocks_the_system_reads(self):
        """Every block is read, `free_space` included since 18 December 2026. A block nothing reads
        reads as an active part of the specification and is not one, which is why four such blocks
        were removed on 23 August 2026."""
        cfg = pipeline()
        self.assertEqual({"depth", "bearing", "free_space", "risk_rules_baseline", "sector"},
                         set(cfg))

    def test_every_free_space_parameter_is_read_by_the_live_script(self):
        """Asserted by naming them, so a parameter added and forgotten does not pass silently. The
        three placeholders this block held until 18 December 2026 were read by nothing."""
        keys = {"min_opening_width_m", "lookahead_m", "obstacle_min_height_m",
                "obstacle_max_height_m", "camera_height_m", "bin_width_m", "min_points_per_bin",
                "sample_stride_px"}
        self.assertEqual(keys, set(pipeline()["free_space"]))
        source = (support.ROOT / "scripts" / "realsense_vlm_on_change_qwen.py").read_text(
            encoding="utf-8")
        for key in sorted(keys):
            with self.subTest(key=key):
                self.assertIn(f'"free_space", "{key}"', source)

    def test_the_opening_minimum_is_the_rig_width_plus_the_margin(self):
        """0.533 m of rig and 0.20 m of margin, both from the laboratory on 18 December 2026."""
        self.assertAlmostEqual(0.533 + 0.20, pipeline()["free_space"]["min_opening_width_m"],
                               places=2)

    def test_the_two_rules_the_file_calls_unfirable_need_the_unread_block_or_an_empty_list(self):
        """`corridor_narrow` reads a corridor width the baseline is never given, the opening check
        acting through the decision instead since 18 December 2026, and `hazard_within`
        needs an object mapped to the hazard class, which no detector class reaches. Both are kept
        because the measurements are wanted; the file says so and the ontology agrees."""
        ontology = yaml.safe_load((CONFIG / "ontology.yaml").read_text(encoding="utf-8"))
        self.assertEqual([], [entry["name"] for entry in ontology["ontology"]
                              if "hazard" in (entry.get("canonical") or [])])
        self.assertIn("corridor_min_width_m_lt", pipeline()["risk_rules_baseline"]["stop"])

    def test_the_distance_bands_match_the_runtime_copy(self):
        """The bands are held twice on purpose, the runtime deriving a band from the measurement
        rather than trusting a label. Held twice means they can disagree."""
        bands = pipeline()["depth"]["metric_bins_m"]
        self.assertEqual(
            [(name.upper(), float(edges[0]), float(edges[1])) for name, edges in bands.items()],
            [(name, float(lower), float(upper))
             for name, lower, upper in hdsg.DISTANCE_BANDS_M])

    def test_the_bands_are_contiguous_and_start_at_zero(self):
        """A gap between two bands is a distance no caption can describe, and an overlap is a
        distance two bands claim."""
        edges = [tuple(pair) for pair in pipeline()["depth"]["metric_bins_m"].values()]
        self.assertEqual(0.0, edges[0][0])
        for lower, upper in zip(edges, edges[1:]):
            self.assertEqual(lower[1], upper[0])


class TheThresholdsAreOrdered(unittest.TestCase):
    """Relations between the numbers, which no single value can be wrong about on its own."""

    def test_stopping_is_nearer_than_cautioning(self):
        cfg = pipeline()
        self.assertLess(cfg["risk_rules_baseline"]["stop"]["nearest_obstacle_m_lt"],
                        cfg["risk_rules_baseline"]["caution"]["nearest_obstacle_m_lt"])

    def test_a_sector_is_blocked_nearer_than_it_is_clear(self):
        """Otherwise a distance would be both blocked and clear, or neither."""
        cfg = pipeline()
        self.assertLess(cfg["risk_rules_baseline"]["stop"]["nearest_obstacle_m_lt"],
                        cfg["sector"]["clear_at_or_above_m"])

    def test_the_reasoning_band_is_below_the_horizon_and_above_the_frame_edge(self):
        cfg = pipeline()
        self.assertLess(cfg["sector"]["band_top_fraction"], cfg["sector"]["band_bottom_fraction"])
        self.assertLessEqual(cfg["sector"]["band_bottom_fraction"], 1.0)

    def test_the_left_boundary_is_left_of_the_right_boundary(self):
        cfg = pipeline()
        self.assertLess(cfg["bearing"]["left_max"], cfg["bearing"]["right_min"])

    def test_the_strip_floor_is_a_fraction(self):
        self.assertTrue(0.0 < pipeline()["sector"]["min_measured_fraction"] < 1.0)

    def test_the_whole_frame_floor_is_a_fraction_and_a_different_measure(self):
        """One governs a single strip and the other the whole view, so they are allowed to differ
        and are asserted to be read from separate keys."""
        cfg = pipeline()
        whole = cfg["risk_rules_baseline"]["caution"]["min_valid_depth_fraction"]
        self.assertTrue(0.0 < whole < 1.0)
        self.assertNotEqual(whole, cfg["sector"]["min_measured_fraction"])


if __name__ == "__main__":
    unittest.main()
