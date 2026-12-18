"""The typed-question record stores the reply the person read.

Added 18 December 2026 with hdsg.question_record.v2. Before then the record named the route and the
subject event but not the reply: the past-tense opening, the catalogue replies and the deterministic
answer to a rejected candidate were assembled after the release was recorded and appeared nowhere in
the log, and the elapsed time a past-tense opening was worded from could not be recovered at all.
"""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

import support  # noqa: F401

from scripts import hdsg_questions as questions

ROOT = Path(__file__).resolve().parents[1]
SCHEMAS = ROOT / "schemas"


def _validator(version: str):
    import jsonschema

    return jsonschema.Draft7Validator(json.loads(
        (SCHEMAS / f"hdsg.question_record.{version}.schema.json").read_text(encoding="utf-8")))


class TheRecordCarriesTheShownReply(unittest.TestCase):

    def test_a_past_moment_answer_is_stored_with_its_opening_and_elapsed_time(self):
        shown = ("About 9 seconds ago the walker changed direction. The path ahead is blocked at "
                 "0.49 metres.")
        record = questions.build_route_record(
            "Why did you tell me to change direction?", "IN_SCOPE", "ADMISSION_CLASSIFIER", True,
            subject_event_id="evt_000011", asked_at_utc="2026-12-18T11:12:25.000Z",
            answer_text=shown, answer_mode="VLM_ACCEPTED", subject_elapsed_s=9.4321)
        self.assertEqual(record["schema_version"], "hdsg.question_record.v2")
        self.assertEqual(record["answer_text"], shown)
        self.assertEqual(record["answer_mode"], "VLM_ACCEPTED")
        self.assertEqual(record["subject_elapsed_s"], 9.432)
        self.assertEqual(record["asked_at_utc"], "2026-12-18T11:12:25.000Z")
        self.assertEqual([], [e.message for e in _validator("v2").iter_errors(record)])

    def test_a_question_about_the_present_has_no_elapsed_time(self):
        record = questions.build_route_record(
            "What is ahead of me?", "IN_SCOPE", "ADMISSION_CLASSIFIER", True,
            asked_at_utc="2026-12-18T11:12:25.000Z",
            answer_text="Continue forward. The path ahead is clear for 2.03 metres.",
            answer_mode="VLM_ACCEPTED")
        self.assertIsNone(record["subject_elapsed_s"])
        self.assertEqual([], [e.message for e in _validator("v2").iter_errors(record)])

    def test_the_new_fields_are_required_by_the_v2_schema(self):
        record = questions.build_route_record(
            "What is ahead of me?", "IN_SCOPE", "ADMISSION_CLASSIFIER", True)
        del record["answer_text"]
        self.assertTrue(any("answer_text" in e.message
                            for e in _validator("v2").iter_errors(record)))

    def test_version_one_recordings_still_validate_against_version_one(self):
        """Recordings made before 18 December 2026 carry v1 records and stay checkable."""
        old = {
            "schema_version": "hdsg.question_record.v1",
            "question_text": "What is ahead of me?",
            "question_text_sha256": "sha256:" + "0" * 64,
            "resolved_by": "ADMISSION_CLASSIFIER",
            "route": "IN_SCOPE",
            "reached_generation": True,
            "subject_event_id": None,
        }
        self.assertEqual([], [e.message for e in _validator("v1").iter_errors(old)])


class EveryRecordSiteStoresTheReply(unittest.TestCase):
    """Each place the walker writes a question record passes the reply and the time asked.

    Read from the walker source, because the sites are inside the sensing loop and the question
    worker, neither of which can run without the camera.
    """

    def test_every_question_record_call_passes_the_reply_and_the_time_asked(self):
        source = (ROOT / "scripts" / "realsense_vlm_on_change_qwen.py").read_text(encoding="utf-8")
        calls = re.findall(
            r'record\("question_record", questions\.build_route_record\((.*?)\)\)', source,
            flags=re.S)
        self.assertGreaterEqual(len(calls), 4)
        for call in calls:
            self.assertIn("answer_text=", call)
            self.assertIn("answer_mode=", call)
            self.assertIn("asked_at_utc=", call)


if __name__ == "__main__":
    unittest.main()
