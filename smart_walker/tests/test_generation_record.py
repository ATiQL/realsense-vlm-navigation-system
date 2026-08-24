"""The per-generation telemetry record, which `HDSG_EVALUATION_CONTRACT.md` section 12 requires on
every evaluated event.

It never reaches the display, so nothing here changes what a person hears. What it changes is what
Chapter 5 can say, and a field answering the wrong question is not visible from the outside: the
number it produces looks like a measurement of the system.
"""

from __future__ import annotations

import unittest

import support  # noqa: F401
from support import event  # noqa: F401
from scripts import hdsg_runtime as hdsg  # noqa: E402

WELL_FORMED = '{"caption": "The centre narrows to 1.74 metres.", "assertions": []}'


def record(release, **kwargs):
    packet, _ = event()
    arguments = {"raw_response": WELL_FORMED, "parsed": True, "superseded": False,
                 "queued_ms": 0, "started_ms": 10, "responded_ms": 310, "released_ms": 320}
    arguments.update(kwargs)
    return hdsg.build_generation_response_record(packet, release, **arguments)


def released(**kwargs):
    packet, _ = event()
    return hdsg.build_release(packet, {}, release_id="release_1", **kwargs)


class WhetherTheReplyParsedIsNotWhetherItWasUsed(unittest.TestCase):
    """Two questions were answered by one variable until 25 August 2026.

    When the scene changes while the model is thinking, the client sets its candidate to None, which
    is what stops a late caption reaching the person. The record then read that same cleared
    variable as `candidate is not None` and called it `parsed`. A well-formed reply discarded for
    being late was recorded as one that failed to parse, beside a `declared_assertions` record for
    the same event listing everything the model had declared.

    Any parse-success rate read from the archive counted every stale event as a decoding failure,
    and how large that is depends on how fast the scene changes relative to the model, which is what
    the laboratory session measures.
    """

    def test_a_stale_but_well_formed_reply_counts_as_parsed(self):
        entry = record(released(failure_codes=["RG_STALE_CANDIDATE"]),
                       parsed=True, superseded=True)
        self.assertTrue(entry["parsed"])
        self.assertTrue(entry["superseded_before_release"])

    def test_the_two_facts_are_recorded_apart(self):
        """Staleness is still reported. The fix is that it is reported as staleness rather than as
        a parse failure, so an analysis can separate them."""
        entry = record(released(failure_codes=["RG_STALE_CANDIDATE"]),
                       parsed=True, superseded=True)
        self.assertEqual(["RG_STALE_CANDIDATE"], entry["reason_codes"])
        self.assertEqual("DETERMINISTIC_FALLBACK", entry["release_mode"])

    def test_a_reply_that_really_did_not_parse_says_so(self):
        entry = record(released(failure_codes=["RG_PARSE_FAILURE"]),
                       raw_response="not json at all", parsed=False)
        self.assertFalse(entry["parsed"])

    def test_the_record_takes_the_answer_rather_than_deriving_it(self):
        """Held against the signature. Passing the candidate back would let the same substitution
        happen again, and the fault is invisible from the output alone."""
        import inspect
        parameters = inspect.signature(hdsg.build_generation_response_record).parameters
        self.assertIn("parsed", parameters)
        self.assertNotIn("candidate", parameters)

    def test_the_client_reads_it_before_staleness_clears_the_candidate(self):
        """Asserted against the source: the branch sits in the generation worker and needs a model
        to reach. Order is the whole of the fix, so it is the order that is asserted."""
        source = (support.ROOT / "scripts" / "realsense_vlm_on_change_qwen.py").read_text(
            encoding="utf-8")
        parsed_at = source.index("parsed = candidate is not None")
        cleared_at = source.index("candidate = None\n            release = make_release")
        self.assertLess(parsed_at, cleared_at)
        self.assertIn("parsed=parsed,", source)


class TheRawReplyIsKeptWhateverHappensToIt(unittest.TestCase):
    """Section 12 asks for the raw model response on every evaluated event, and a rejected or stale
    candidate is precisely the case where the text is the evidence."""

    def test_a_stale_reply_keeps_its_text_and_digest(self):
        entry = record(released(failure_codes=["RG_STALE_CANDIDATE"]),
                       parsed=True, superseded=True)
        self.assertEqual(WELL_FORMED, entry["raw_response"])
        self.assertEqual(hdsg.sha256_text(WELL_FORMED), entry["response_sha256"])

    def test_no_reply_carries_no_digest(self):
        entry = record(released(failure_codes=["RG_MODEL_UNAVAILABLE"]),
                       raw_response=None, parsed=False)
        self.assertIsNone(entry["raw_response"])
        self.assertIsNone(entry["response_sha256"])


class TheTimingsMeasureTheStagesTheyName(unittest.TestCase):
    """Diagnostic only. Section 12 asks for timing metadata and excludes latency from the thesis
    outcomes, so these are held for sanity rather than reported."""

    def test_each_stage_is_the_interval_it_names(self):
        entry = record(released(failure_codes=["RG_ACCEPTED"]))
        self.assertEqual({"queue_wait": 10, "generation": 300,
                          "gate_and_render": 10, "pending": 320}, entry["timing_ms"])

    def test_the_pending_window_covers_the_other_three(self):
        """It starts when the interim release publishes the placeholder and ends at release, so it
        is the sum rather than a fourth independent measurement."""
        timing = record(released(failure_codes=["RG_ACCEPTED"]))["timing_ms"]
        self.assertEqual(timing["pending"],
                         timing["queue_wait"] + timing["generation"]
                         + timing["gate_and_render"])

    def test_the_window_starts_after_the_placeholder_is_published(self):
        """`queued_ms` is taken after `publish_release` rather than when the request was built, so
        it marks the moment the placeholder appeared."""
        source = (support.ROOT / "scripts" / "realsense_vlm_on_change_qwen.py").read_text(
            encoding="utf-8")
        published_at = source.index('publish_release(immediate, "authoritative_interim_release")')
        queued_at = source.index('"queued_ms": hdsg.monotonic_time_ms(),')
        self.assertLess(published_at, queued_at)


if __name__ == "__main__":
    unittest.main()
