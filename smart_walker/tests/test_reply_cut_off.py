"""Cutting off a reply that a newer event has made stale.

The model writes one reply at a time. Until 19 December 2026 a reply being written always ran to its
end. In T10-narrow_r02 a "Slow down" explanation took 28.6 s, the walker stopped 2 s into it, and the
Stop's explanation waited 27 s behind a reply that was then discarded as stale. A newer automatic
event now cuts the old reply off when, and only when, that reply would have been discarded anyway.
"""

from __future__ import annotations

import threading
import unittest

import support  # noqa: F401
from scripts import hdsg_runtime as hdsg  # noqa: E402
from scripts import realsense_vlm_on_change_qwen as client  # noqa: E402
from test_explanation_staleness import current, packet


def inflight(request_id="AUTO_GUIDANCE", **kwargs):
    item = packet(**kwargs)
    item["interaction"] = {"request_id": request_id}
    return item


class WhichRepliesAreCutOff(unittest.TestCase):

    def test_a_stop_cuts_off_the_slow_down_reply(self):
        self.assertTrue(hdsg.cancels_inflight_explanation(
            inflight(decision="SLOW"), "AUTO_GUIDANCE", current(decision="STOP", sector="NONE"),
            "ticket_000001"))

    def test_a_new_direction_cuts_off_the_reply_for_the_old_one(self):
        self.assertTrue(hdsg.cancels_inflight_explanation(
            inflight(), "AUTO_GUIDANCE", current(), "ticket_000002"))

    def test_a_reply_that_is_still_current_is_left_to_finish(self):
        self.assertFalse(hdsg.cancels_inflight_explanation(
            inflight(), "AUTO_GUIDANCE", current(), "ticket_000001"))

    def test_an_answer_the_person_asked_for_is_never_cut_off(self):
        for request_id in ("MORE_DETAIL", "REASSESS"):
            with self.subTest(request_id=request_id):
                self.assertFalse(hdsg.cancels_inflight_explanation(
                    inflight(request_id=request_id), "AUTO_GUIDANCE",
                    current(decision="STOP", sector="NONE"), "ticket_000002"))

    def test_a_reassess_request_does_not_cut_off_guidance(self):
        self.assertFalse(hdsg.cancels_inflight_explanation(
            inflight(), "REASSESS", current(decision="STOP", sector="NONE"), "ticket_000001"))

    def test_nothing_being_written_means_nothing_to_cut_off(self):
        self.assertFalse(hdsg.cancels_inflight_explanation(
            None, "AUTO_GUIDANCE", current(decision="STOP"), "ticket_000001"))

    def test_a_cut_off_reply_is_recorded_as_stale(self):
        self.assertEqual("RG_STALE_CANDIDATE",
                         hdsg.generation_failure_code(hdsg.GenerationCancelled()))


class StreamedResponse:
    """A llama.cpp server-sent event stream, one piece of the reply per line."""

    status_code = 200
    text = ""

    def __init__(self, pieces, on_line=None):
        self.pieces = pieces
        self.on_line = on_line
        self.closed = False

    def iter_lines(self, decode_unicode=True):
        for index, piece in enumerate(self.pieces):
            if self.on_line:
                self.on_line(index)
            yield ('data: {"choices":[{"delta":{"content":%s},"finish_reason":null}]}'
                   % __import__("json").dumps(piece))
            yield ""
        yield "data: [DONE]"

    def close(self):
        self.closed = True


class TheStreamedCall(unittest.TestCase):

    def setUp(self):
        self.original = client._VLM_SESSION.post
        self.sent = {}

    def tearDown(self):
        client._VLM_SESSION.post = self.original

    def serve(self, response):
        def post(url, json=None, **kwargs):
            self.sent.update(json=json, kwargs=kwargs)
            return response
        client._VLM_SESSION.post = post

    def test_the_pieces_join_into_the_same_reply(self):
        response = StreamedResponse(['{"caption": ', '"The path', ' ahead."}'])
        self.serve(response)
        text = client.call_vlm("http://localhost:8080", {"grammar": "g"}, timeout=5,
                               cancel=threading.Event())
        self.assertEqual('{"caption": "The path ahead."}', text)
        self.assertTrue(self.sent["json"]["stream"])
        self.assertEqual("g", self.sent["json"]["grammar"])
        self.assertTrue(response.closed)

    def test_setting_the_event_cuts_the_reply_off_and_closes_the_connection(self):
        cancel = threading.Event()
        response = StreamedResponse(["one ", "two ", "three"],
                                    on_line=lambda index: cancel.set() if index == 1 else None)
        self.serve(response)
        with self.assertRaises(hdsg.GenerationCancelled):
            client.call_vlm("http://localhost:8080", {}, timeout=5, cancel=cancel)
        self.assertTrue(response.closed)

    def test_without_an_event_the_call_is_not_streamed(self):
        class Whole:
            status_code = 200

            def json(self):
                return {"choices": [{"message": {"content": "whole"}}]}

        self.serve(Whole())
        self.assertEqual("whole", client.call_vlm("http://localhost:8080", {}, timeout=5))
        self.assertNotIn("stream", self.sent["kwargs"])


if __name__ == "__main__":
    unittest.main()
