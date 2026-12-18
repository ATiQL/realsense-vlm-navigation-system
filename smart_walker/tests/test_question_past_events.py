"""Answering a question about something the walker has already done.

A typed question was always answered from a Fact Packet built from the frame in front of the camera
at the moment of typing. That answers "what is ahead" correctly and answers "why did we stop" about
the wrong moment: the walker stops, the person looks around, and by the time the question is typed
the obstruction is out of frame, so the reply describes an empty corridor and calls it the reason.

Section 1.3 puts the return path of comprehension at the centre of the aim, the walker accounting
for its own behaviour, and an account of behaviour is an account of something that has already
happened. Added 3 September 2026.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import unittest

import support

from scripts import hdsg_questions as questions


def event(decision, event_id, seconds_ago=0.0, selected="NONE"):
    """One retained event, carrying a decision and a capture time."""
    packet = support.fact_packet()
    packet["identity"]["event_id"] = event_id
    packet["identity"]["observation_id"] = f"obs_{event_id}"
    packet["deterministic"]["motion_decision"] = decision
    packet["deterministic"]["selected_sector"] = selected
    captured = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    packet["observation"]["captured_at_utc"] = captured.isoformat().replace("+00:00", "Z")
    return packet


class AQuestionAboutThePastIsRecognised(unittest.TestCase):
    """A miss falls through to the present, which is the behaviour that stood before, so the
    forms are chosen to be certain rather than exhaustive."""

    def test_the_forms_that_ask_about_a_past_moment(self):
        for question in ("why did we stop", "why did we stop?", "what happened just now",
                         "why were we slowed down", "what was that", "why did it turn",
                         "why we stopped", "what happened back there",
                         "why did the walker change direction earlier"):
            with self.subTest(question=question):
                self.assertTrue(questions.refers_to_past(question))

    def test_a_question_about_the_present_is_not_one(self):
        for question in ("what is ahead", "how far is that chair", "which side should I go",
                         "anything I might trip on", "is it safe to go forward",
                         "what can you see"):
            with self.subTest(question=question):
                self.assertFalse(questions.refers_to_past(question))

    def test_case_and_punctuation_do_not_decide_it(self):
        self.assertTrue(questions.refers_to_past("Why DID we stop?!"))

    def test_a_word_that_merely_contains_a_form_does_not_match(self):
        """Whole words, for the reason the object matcher compares whole words: "didactic" is not
        a past tense and "beforehand" is not a past moment."""
        for question in ("didactic display", "beforehand planning", "wasabi"):
            with self.subTest(question=question):
                self.assertFalse(questions.refers_to_past(question))


class TheModelAndTheFormsAreCombinedAsAUnion(unittest.TestCase):
    """The forms alone were too narrow, raised by Atiq on 3 September 2026.

    "how come we are not moving" and "what made you halt" are questions about a past moment and
    carry none of the forms. The classifier reply gained a `subject` field in
    hdsg.question_route.v2 for that reason. The two signals are combined as a union, so the forms
    are a floor the model can raise and never a ceiling.
    """

    def test_a_phrasing_the_forms_miss_is_caught_by_the_model(self):
        for question in ("how come we are not moving", "what made you halt",
                         "any reason for the pause", "explain that manoeuvre"):
            with self.subTest(question=question):
                self.assertFalse(questions.refers_to_past(question))
                self.assertTrue(questions.is_about_the_past(question, "EARLIER"))

    def test_the_model_cannot_veto_a_form_that_is_there(self):
        """A model answering PRESENT to "why did we stop" does not get to override the word."""
        self.assertTrue(questions.is_about_the_past("why did we stop", "PRESENT"))

    def test_no_reply_from_the_model_leaves_the_forms_standing(self):
        """The classifier is not reached when the keyword filter settles a request for a fresh look,
        and a reply whose subject cannot be read reports None."""
        self.assertTrue(questions.is_about_the_past("why did we stop", None))
        self.assertFalse(questions.is_about_the_past("what is ahead", None))

    def test_a_present_question_stays_present_under_both_signals(self):
        for subject in (None, "PRESENT"):
            with self.subTest(subject=subject):
                self.assertFalse(questions.is_about_the_past("what is ahead", subject))


class TheCandidateEventsAreBoundedAndPrecomputed(unittest.TestCase):
    """The subject is only known once the classifier has answered, on the question worker thread,
    and by then the retention window may have dropped the frame the event was decided from. The
    candidates are therefore held at enqueue time. At most five, so this is bounded where holding
    the whole window per question would not be.
    """

    def setUp(self):
        self.history = [event("PROCEED", "evt_1", 20.0),
                        event("STOP", "evt_2", 14.0),
                        event("REDIRECT", "evt_3", 9.0),
                        event("PROCEED", "evt_4", 2.0)]
        self.candidates = questions.candidate_subject_events(self.history)

    def test_one_entry_per_decision_plus_the_last_change(self):
        self.assertEqual({"PROCEED", "STOP", "REDIRECT", "CHANGE"}, set(self.candidates))

    def test_never_more_than_five(self):
        """Four decisions exist, so five is the ceiling however long the history is."""
        self.assertLessEqual(len(self.candidates), 5)

    def test_the_most_recent_event_carrying_each_decision_is_kept(self):
        self.assertEqual("evt_4", self.candidates["PROCEED"]["identity"]["event_id"])

    def test_the_change_entry_is_the_last_change_of_decision(self):
        self.assertEqual("evt_4", self.candidates["CHANGE"]["identity"]["event_id"])

    def test_an_empty_history_yields_no_candidates(self):
        self.assertEqual({}, questions.candidate_subject_events([]))

    def test_selecting_from_the_candidates_matches_the_named_action(self):
        chosen = questions.subject_from_candidates("why did we stop", self.candidates)
        self.assertEqual("evt_2", chosen["identity"]["event_id"])

    def test_selecting_with_no_action_named_takes_the_change(self):
        chosen = questions.subject_from_candidates("what happened", self.candidates)
        self.assertEqual("evt_4", chosen["identity"]["event_id"])

    def test_an_action_the_history_does_not_hold_falls_back_to_the_change(self):
        chosen = questions.subject_from_candidates("why did we slow down", self.candidates)
        self.assertEqual("evt_4", chosen["identity"]["event_id"])

    def test_selecting_from_nothing_returns_nothing(self):
        self.assertIsNone(questions.subject_from_candidates("why did we stop", {}))


class TheActionAQuestionNamesIsRead(unittest.TestCase):

    def test_each_action_is_recognised_from_ordinary_wording(self):
        for question, decision in (("why did we stop", "STOP"),
                                   ("why are we standing still", "STOP"),
                                   ("why did we slow down", "SLOW"),
                                   ("why were you being careful", "SLOW"),
                                   ("why did we turn", "REDIRECT"),
                                   ("why did we go around it", "REDIRECT"),
                                   ("why did we change direction", "REDIRECT")):
            with self.subTest(question=question):
                self.assertEqual(decision, questions.asked_decision(question))

    def test_a_question_naming_no_action_returns_none(self):
        for question in ("what happened", "what was that", "why did that happen"):
            with self.subTest(question=question):
                self.assertIsNone(questions.asked_decision(question))


class TheEventTheQuestionIsAboutIsSelected(unittest.TestCase):

    def test_the_named_action_selects_the_event_carrying_it(self):
        """The point of the whole change. The stop is two events back and the question is about it."""
        history = [event("PROCEED", "evt_1", 12.0),
                   event("STOP", "evt_2", 8.0),
                   event("PROCEED", "evt_3", 1.0)]
        chosen = questions.select_subject_event("why did we stop", history)
        self.assertEqual("evt_2", chosen["identity"]["event_id"])

    def test_the_most_recent_event_carrying_it_is_chosen(self):
        history = [event("STOP", "evt_1", 30.0),
                   event("PROCEED", "evt_2", 20.0),
                   event("STOP", "evt_3", 5.0)]
        chosen = questions.select_subject_event("why did we stop", history)
        self.assertEqual("evt_3", chosen["identity"]["event_id"])

    def test_a_question_naming_no_action_selects_the_last_change_of_decision(self):
        """Default, and open to revision. A person asks about what changed rather than about a
        decision that has been standing unchanged."""
        history = [event("PROCEED", "evt_1", 20.0),
                   event("REDIRECT", "evt_2", 9.0),
                   event("REDIRECT", "evt_3", 2.0)]
        chosen = questions.select_subject_event("what happened", history)
        self.assertEqual("evt_2", chosen["identity"]["event_id"])

    def test_an_unchanging_history_selects_the_most_recent_event(self):
        history = [event("PROCEED", "evt_1", 8.0), event("PROCEED", "evt_2", 2.0)]
        chosen = questions.select_subject_event("what happened", history)
        self.assertEqual("evt_2", chosen["identity"]["event_id"])

    def test_a_named_action_the_history_does_not_hold_falls_back_to_the_change(self):
        """The walker never slowed, so the question is answered about what it did do rather than
        about nothing. The answer carries the recorded decision, so it cannot claim a slowing."""
        history = [event("PROCEED", "evt_1", 9.0), event("STOP", "evt_2", 3.0)]
        chosen = questions.select_subject_event("why did we slow down", history)
        self.assertEqual("evt_2", chosen["identity"]["event_id"])

    def test_an_empty_history_selects_nothing(self):
        self.assertIsNone(questions.select_subject_event("why did we stop", []))


class TheAnswerIsPlacedInTime(unittest.TestCase):
    """The prefix is built here rather than generated. It carries a clock difference and the
    recorded decision, neither of which is a measurement of the scene, so neither is something the
    entailment gate checks and neither may be left to the model."""

    def test_the_elapsed_time_is_stated_as_a_person_would(self):
        for seconds, phrase in ((0.4, "Just now"), (1.9, "Just now"),
                                (9.3, "About 9 seconds ago"), (45.0, "About 45 seconds ago"),
                                (61.0, "About a minute ago"), (140.0, "About 2 minutes ago")):
            with self.subTest(seconds=seconds):
                self.assertEqual(phrase, questions.elapsed_phrase(seconds))

    def test_an_unreadable_time_says_a_moment_ago_rather_than_a_number(self):
        self.assertEqual("A moment ago", questions.elapsed_phrase(None))

    def test_the_prefix_states_what_the_walker_did(self):
        packet = event("STOP", "evt_2", 8.0)
        self.assertEqual("About 8 seconds ago the walker stopped.",
                         questions.past_answer_prefix(packet, 8.0))

    def test_the_prefix_is_past_tense_for_every_decision(self):
        """A present-tense command is an instruction, and an account of a past moment is not."""
        for decision in ("STOP", "SLOW", "REDIRECT", "PROCEED"):
            with self.subTest(decision=decision):
                prefix = questions.past_answer_prefix(event(decision, "evt_1"), 5.0)
                self.assertIn("the walker", prefix)
                self.assertNotIn("Stop.", prefix)
                self.assertNotIn("Continue forward", prefix)

    def test_an_unknown_decision_is_named_rather_than_dropped(self):
        packet = event("PROCEED", "evt_1")
        packet["deterministic"]["motion_decision"] = "AWAITING"
        self.assertIn("awaiting", questions.past_answer_prefix(packet, 3.0))


class TheElapsedTimeComesFromTheRecord(unittest.TestCase):

    def test_the_capture_time_is_read_back(self):
        packet = event("STOP", "evt_2", 7.0)
        seconds = questions.seconds_since(packet, datetime.now(timezone.utc))
        self.assertIsNotNone(seconds)
        self.assertAlmostEqual(7.0, seconds, delta=1.0)

    def test_an_unreadable_capture_time_is_not_guessed_at(self):
        for stamp in ("not a time", None, 42):
            with self.subTest(stamp=stamp):
                packet = event("STOP", "evt_2")
                packet["observation"]["captured_at_utc"] = stamp
                self.assertIsNone(
                    questions.seconds_since(packet, datetime.now(timezone.utc)))

    def test_a_capture_time_in_the_future_is_refused_rather_than_negative(self):
        """Two clocks, so it can happen. A negative elapsed time would render as a negative number
        of seconds ago."""
        packet = event("STOP", "evt_2", -30.0)
        self.assertIsNone(questions.seconds_since(packet, datetime.now(timezone.utc)))


class TheRecordNamesTheEventThatAnswered(unittest.TestCase):
    """The lesson from the sector already selected, applied here before it costs anything: an
    answer that cannot be traced to the evidence behind it cannot be checked afterwards."""

    def test_a_past_event_answer_names_its_event(self):
        record = questions.build_route_record(
            "why did we stop", "IN_SCOPE", "ADMISSION_CLASSIFIER", True,
            subject_event_id="evt_2")
        self.assertEqual("evt_2", record["subject_event_id"])

    def test_an_answer_about_the_present_names_none(self):
        record = questions.build_route_record(
            "what is ahead", "IN_SCOPE", "ADMISSION_CLASSIFIER", True)
        self.assertIsNone(record["subject_event_id"])

    def test_the_field_is_always_present(self):
        """It is required by the schema, so a declined question carries it too."""
        record = questions.build_route_record(
            "who is the prime minister", "OUT_OF_SCOPE", "ADMISSION_CLASSIFIER", False)
        self.assertIn("subject_event_id", record)


class TheWalkerSaysWhenItNoLongerHasTheMoment(unittest.TestCase):

    def test_the_decline_does_not_offer_an_answer_about_a_different_moment(self):
        text = questions.NO_RETAINED_EVENT_TEXT
        self.assertIn("no longer have that moment", text)
        self.assertIn("now", text)

    def test_it_is_distinct_from_the_out_of_scope_decline(self):
        """A question about the past is in scope. Declining it as out of scope would tell the
        person the walker cannot discuss its own behaviour, which is the opposite of the claim."""
        self.assertNotEqual(questions.NO_RETAINED_EVENT_TEXT, questions.OUT_OF_SCOPE_TEXT)

    def test_the_decline_states_the_window_it_keeps(self):
        self.assertIn("last 30 seconds", questions.NO_RETAINED_EVENT_TEXT)
        self.assertIn("last 10 seconds", questions.no_retained_event_text(10))
        self.assertIn("last 1 second.", questions.no_retained_event_text(1))


class PicturesAreKeptForTheQuestionWindow(unittest.TestCase):
    """A typed question about the past can reach back 30 seconds. The newest picture, which the
    caption, More detail and Reassess are built from, is never dropped whatever the window."""

    def _captured(self, seconds_ago, now=100.0):
        return {f"obs_{i:06d}": now - age for i, age in enumerate(seconds_ago)}

    def test_the_default_window_is_thirty_seconds(self):
        self.assertEqual(questions.QUESTION_MEMORY_S, 30.0)

    def test_pictures_within_the_window_are_kept(self):
        captured = self._captured([29.9, 15.0, 2.0, 0.0])
        self.assertEqual(questions.expired_observations(captured, 100.0, 30.0), [])

    def test_pictures_older_than_the_window_are_dropped_oldest_first(self):
        captured = self._captured([45.0, 31.0, 20.0, 0.0])
        self.assertEqual(questions.expired_observations(captured, 100.0, 30.0),
                         ["obs_000000", "obs_000001"])

    def test_a_question_typed_a_minute_after_a_stop_finds_nothing_but_one_after_twenty_seconds_does(self):
        # The TQ_r01 case: the only change was about a minute before the question.
        self.assertIn("obs_000000", questions.expired_observations(
            self._captured([65.0, 0.0]), 100.0, 30.0))
        self.assertNotIn("obs_000000", questions.expired_observations(
            self._captured([20.0, 0.0]), 100.0, 30.0))

    def test_the_newest_picture_is_never_dropped(self):
        captured = self._captured([90.0, 60.0])
        self.assertEqual(questions.expired_observations(captured, 100.0, 0.0), ["obs_000000"])
        self.assertEqual(questions.expired_observations({"obs_000009": 0.0}, 100.0, 0.0), [])


if __name__ == "__main__":
    unittest.main()
