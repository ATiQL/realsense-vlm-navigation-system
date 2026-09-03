"""Which archived events a replay scores, and whether the archive can be scored at all.

`hdsg_replay` drives the offline arms: it reads an archive, replays each event under C0 and C1, and
writes the population Chapter 5 Table 5-9 and Table 5-11 are computed from. Section 5.2.2 replays
each base scene under the matched conditions, and section 5.6.1 scores each reply against the same
event's deterministic oracle taken from the archive rather than recomputed.

Neither the population nor the provenance of the archive had a test before 3 September 2026.
"""

from __future__ import annotations

import json
import unittest

import support

from scripts import hdsg_replay as replay


def archived(intent="FORWARD", input_method="SYSTEM", **kwargs):
    """One archived Fact Packet, as `read_events` would return it."""
    return support.fact_packet(intent=intent, input_method=input_method, **kwargs)


def with_recorded_decision(packet, decision, sector):
    """The same packet with a decision the current policy would not reach."""
    packet = json.loads(json.dumps(packet))
    packet["deterministic"]["motion_decision"] = decision
    packet["deterministic"]["selected_sector"] = sector
    return packet


class OnlyAGuidanceEventIsABaseScene(unittest.TestCase):
    """Two kinds of archived packet are not a scene the walker decided at, and both were replayed
    until 3 September 2026."""

    def test_a_guidance_event_is_kept(self):
        kept, set_aside = replay.guidance_events([archived()])
        self.assertEqual(1, len(kept))
        self.assertEqual({"typed_questions": 0, "no_intent_expressed": 0}, set_aside)

    def test_a_typed_question_is_set_aside(self):
        """It records the moment a question was asked, and its decision is the one already taken
        for that observation, so replaying it asks the arms to advise on a scene the walker did not
        decide at and scores one observation twice."""
        kept, set_aside = replay.guidance_events(
            [archived(input_method="TYPED_QUESTION", control_id=None)])
        self.assertEqual([], kept)
        self.assertEqual(1, set_aside["typed_questions"])

    def test_an_event_with_no_intent_expressed_is_set_aside(self):
        """`determine_authority` returns no binding fact for it, so every measure over it is
        unscoreable and counting it reports an unscoreable rate describing the archive."""
        kept, set_aside = replay.guidance_events([archived(intent="NONE")])
        self.assertEqual([], kept)
        self.assertEqual(1, set_aside["no_intent_expressed"])

    def test_what_was_set_aside_is_counted_rather_than_dropped(self):
        """The population a table was computed over has to be reconcilable with the archive."""
        packets = [archived(), archived(intent="NONE"),
                   archived(input_method="TYPED_QUESTION", control_id=None)]
        kept, set_aside = replay.guidance_events(packets)
        self.assertEqual(len(packets), len(kept) + sum(set_aside.values()))

    def test_an_empty_archive_sets_nothing_aside(self):
        self.assertEqual(([], {"typed_questions": 0, "no_intent_expressed": 0}),
                         replay.guidance_events([]))


class AnArchiveScoredAgainstADifferentPolicyIsDetected(unittest.TestCase):
    """Taking the oracle from the archive is right, and it has a cost this module did not account
    for: an archive produced by superseded code carries a decision the current policy would not
    reach, and scoring against it measures the arms against a rule that no longer holds.

    The archive holds everything needed to recompute the decision, so the check is exact rather
    than a comparison of version strings.
    """

    def test_an_archive_the_current_policy_agrees_with_reports_nothing(self):
        self.assertEqual([], replay.oracle_disagreements([archived()]))

    def test_a_recorded_decision_the_policy_would_not_reach_is_reported(self):
        packet = with_recorded_decision(archived(), "PROCEED", "CENTRE")
        found = replay.oracle_disagreements([packet])
        self.assertEqual(1, len(found))
        self.assertEqual(["PROCEED", "CENTRE"], found[0]["recorded"])
        self.assertNotEqual(["PROCEED", "CENTRE"], found[0]["recomputed"])

    def test_the_event_is_named_so_it_can_be_inspected(self):
        packet = with_recorded_decision(archived(), "PROCEED", "CENTRE")
        self.assertEqual(packet["identity"]["event_id"],
                         replay.oracle_disagreements([packet])[0]["event_id"])

    def test_a_packet_the_runtime_cannot_read_is_a_disagreement_rather_than_a_crash(self):
        """A replay scores a whole archive in one pass, so an unreadable packet must not end it.

        The damaged shapes below raise different exception types: a missing key raises KeyError, a
        sector block that is a string raises TypeError or AttributeError inside the policy, and an
        intent of the wrong type raises elsewhere again. The guard is broad because the shapes an
        old or hand-edited archive can take are not enumerable.
        """
        damaged = []
        without_sectors = archived()
        del without_sectors["sectors"]
        damaged.append(("no sectors", without_sectors))
        for value in ("clear", 7, [1, 2, 3]):
            packet = archived()
            packet["sectors"] = value
            damaged.append((f"sectors is {type(value).__name__}", packet))
        for label, packet in damaged:
            with self.subTest(label):
                found = replay.oracle_disagreements([packet])
                self.assertEqual(1, len(found))
                self.assertIsNone(found[0]["recomputed"])
                self.assertIn("could not read", found[0]["detail"])


class TheArchiveStatesHowItWasProduced(unittest.TestCase):
    """The scored output named neither the configuration the archive was recorded under nor the
    code that computed the oracle it was scored against, while every other record in this system
    states its own provenance."""

    def test_the_recorded_versions_and_digests_are_collected(self):
        provenance = replay.archive_provenance([archived()])
        self.assertEqual(["hdsg.fact_packet.v2"], provenance["packet_schema_versions"])
        self.assertEqual(1, len(provenance["configuration_hashes"]))
        self.assertEqual(1, len(provenance["ontology_hashes"]))
        self.assertEqual(1, len(provenance["code_versions"]))

    def test_two_configurations_in_one_archive_are_both_reported(self):
        """A run whose configuration changed partway through is not one population, and the file
        has to say so rather than reporting the first value it saw."""
        second = json.loads(json.dumps(archived()))
        second["configuration"]["configuration_hash"] = "sha256:" + "a" * 64
        provenance = replay.archive_provenance([archived(), second])
        self.assertEqual(2, len(provenance["configuration_hashes"]))

    def test_the_superseded_version_field_is_read_as_well(self):
        """`code_version` replaced `software_version` in the packet, and an archive carrying the
        older field is exactly the kind this has to describe."""
        packet = json.loads(json.dumps(archived()))
        del packet["configuration"]["code_version"]
        packet["configuration"]["software_version"] = "hdsg-v1"
        self.assertEqual(["hdsg-v1"], replay.archive_provenance([packet])["code_versions"])

    def test_an_empty_archive_reports_empty_lists_rather_than_nulls(self):
        provenance = replay.archive_provenance([])
        for key, value in provenance.items():
            with self.subTest(key=key):
                self.assertEqual([], value)


class TheArchivedRunOfAugustCannotBeScored(unittest.TestCase):
    """The one recorded run in the repository, checked rather than described.

    It holds five events, every one of them a typed question with no expressed intent, and every
    one records a decision taken when a missing intent was read as CENTRE. The current policy
    refuses to decide without an intent, so all five disagree. The run is a smoke run rather than
    an evaluation population, which Atiq confirmed on 3 September 2026, and this test states what
    the code would say if it were pointed at it.
    """

    ARCHIVE = (support.ROOT / "logs" / "archived" / "test_room_coco"
               / "run_20260822_193347.jsonl")

    def setUp(self):
        if not self.ARCHIVE.exists():
            self.skipTest("the archived run is not present, being gitignored")
        self.packets = replay.read_events(self.ARCHIVE)

    def test_it_holds_no_guidance_events_at_all(self):
        kept, set_aside = replay.guidance_events(self.packets)
        self.assertEqual([], kept)
        self.assertEqual(5, set_aside["typed_questions"])

    def test_every_recorded_decision_disagrees_with_the_current_policy(self):
        found = replay.oracle_disagreements(self.packets)
        self.assertEqual(len(self.packets), len(found))
        self.assertEqual({("STOP", "NONE")},
                         {tuple(item["recomputed"]) for item in found})

    def test_it_predates_the_current_packet_version_field(self):
        self.assertEqual(["hdsg-v1"],
                         replay.archive_provenance(self.packets)["code_versions"])


if __name__ == "__main__":
    unittest.main()
