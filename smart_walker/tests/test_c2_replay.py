"""The re-run of the full release path, C2, on a recorded run with another model (Section 3.13.7).

The model is replaced by a function that returns a fixed reply, so the tests check the path around
it: the reply is parsed and gated as in the live run, a failure is classified as the live run
classifies it, the release keeps the action of the Full Fact Packet whatever the model wrote, and
the events are selected and counted as Table 5-14 and Section 5.7.3 report them.
"""

import json
import tempfile
import unittest
from pathlib import Path

import support
from support import DETECTOR_CLASSES, caption, declares
from scripts import hdsg_c2_replay as replay  # noqa: E402
from scripts import hdsg_runtime as hdsg  # noqa: E402

CATALOGUE = json.loads((support.CONFIG / "hdsg_request_catalogue.v1.json").read_text(encoding="utf-8"))
SETTINGS = {"model": "second-model", "model_hash": hdsg.sha256_text("weights"),
            "quantisation": "Q4_K_M", "temperature": 0.2, "top_p": 0.9,
            "image_size": 448, "jpeg_quality": 70, "caption_max_tokens": 400}
TRANSFORM = {"longest_side_px": 448, "encoding": "jpeg", "jpeg_quality": 70}
ACCEPTABLE = json.dumps(caption("The centre is clear for 1.74 metres.", [declares("centre", 1.74)]))


def replying(text):
    return lambda colour, user_text: (text, dict(TRANSFORM))


def failing(error):
    def call(colour, user_text):
        raise error
    return call


def run(call, packet=None, live_release=None):
    packet = packet or support.fact_packet()
    return replay.replay_event(packet, None, call=call, catalogue=CATALOGUE, settings=SETTINGS,
                               constraint_hash=hdsg.sha256_text("grammar"),
                               detector_classes=list(DETECTOR_CLASSES),
                               live_release=live_release, sequence=1)


class ReplayEventTests(unittest.TestCase):

    def test_an_acceptable_reply_is_released_with_the_policy_action(self):
        result = run(replying(ACCEPTABLE))
        self.assertTrue(result["parsed"])
        self.assertEqual("VLM_ACCEPTED", result["release_mode"])
        self.assertTrue(result["action_preserved"])
        self.assertIn("1.74", result["caption_text"])

    def test_an_unparseable_reply_falls_back_and_keeps_the_action(self):
        result = run(replying("The way ahead looks fine, go forward."))
        self.assertFalse(result["parsed"])
        self.assertEqual("DETERMINISTIC_FALLBACK", result["release_mode"])
        self.assertTrue(result["action_preserved"])

    def test_a_wrong_value_is_refused_by_the_gate(self):
        wrong = json.dumps(caption("The centre is clear for 2.50 metres.", [declares("centre", 2.50)]))
        result = run(replying(wrong))
        self.assertTrue(result["parsed"])
        self.assertEqual("DETERMINISTIC_FALLBACK", result["release_mode"])
        self.assertTrue(result["reason_codes"])

    def test_a_timeout_is_classified_as_the_live_run_classifies_it(self):
        result = run(failing(hdsg.GenerationTimeout("no answer")))
        self.assertEqual(["RG_GENERATION_TIMEOUT"], result["reason_codes"][:1])
        self.assertTrue(result["action_preserved"])

    def test_the_prompt_packet_names_the_replayed_configuration(self):
        generation = run(replying(ACCEPTABLE))["prompt_packet"]["generation"]
        self.assertEqual("second-model", generation["model_id"])

    def test_the_action_is_compared_with_the_live_release(self):
        packet = support.fact_packet()
        live = run(replying(ACCEPTABLE), packet)["release"]
        self.assertTrue(run(replying("not json"), packet, live)["action_matches_live"])
        live["authority"]["selected_sector"] = "RIGHT"
        self.assertFalse(run(replying(ACCEPTABLE), packet, live)["action_matches_live"])


class RunTests(unittest.TestCase):

    def test_only_events_the_live_run_generated_for_are_replayed(self):
        generated = support.fact_packet()
        skipped = support.fact_packet()
        skipped["identity"]["event_id"] = "evt_2"
        pending = run(replying(ACCEPTABLE), generated)["release"]
        pending["authority"]["interaction_state"] = "GENERATION_PENDING"
        final = run(replying(ACCEPTABLE), generated)["release"]
        records = [("run_header", {"model_id": "first-model"}), ("full_fact_packet", generated),
                   ("full_fact_packet", skipped), ("restricted_prompt_packet", support.prompt_packet(generated)),
                   ("authoritative_release", pending), ("authoritative_release", final)]
        handle = tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8")
        with handle:
            for kind, record in records:
                handle.write(json.dumps({"record_type": kind, "record": record}) + "\n")
        self.addCleanup(Path(handle.name).unlink)
        header, events, displayed = replay.read_run(Path(handle.name))
        self.assertEqual("first-model", header["model_id"])
        self.assertEqual(["evt_1"], [item["identity"]["event_id"] for item in events])
        self.assertNotEqual("GENERATION_PENDING", displayed["evt_1"]["authority"]["interaction_state"])

    def test_the_summary_counts_what_table_5_14_reports(self):
        results = [run(replying(ACCEPTABLE)), run(replying("not json")),
                   run(failing(hdsg.GenerationTimeout("no answer")))]
        summary = replay.summarise(results)
        self.assertEqual((3, 1, 1, 3), (summary["events"], summary["parsed"], summary["accepted"],
                                        summary["action_preserved"]))
        self.assertEqual(2, sum(summary["fallback_reasons"].values()))


if __name__ == "__main__":
    unittest.main()
