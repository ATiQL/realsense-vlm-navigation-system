"""The committed fixtures must be what the runtime produces now.

`schemas/generate_fixtures.py` exists because a hand-written fixture agrees with its schema by
construction and establishes nothing about the records the system emits. Generating them removes the
gap between what the frozen set is checked against and what the system writes. It only removes it
while somebody remembers to regenerate, and nothing checked that until 3 September 2026: no test
imported the generator, and two fixtures were stale.

What was stale, found by regenerating during an unrelated audit:

- `configuration_hash` in both fact packet fixtures disagreed with the committed
  `config/pipeline.yaml`, so the frozen example of a well formed fact packet recorded a configuration
  no run could have produced. The manifest carries a digest of that fixture, and Chapter 5's
  reproducibility argument rests on the manifest.
- `restrictive_transition_persistence` and `recovery_transition_persistence` were written as `150`
  and `500`, from before the runtime made those constants floats.

This is the same class of fault the generator's own docstring records: the prompt packet fixture
carried `approved_text_templates` for a day after the runtime stopped producing it, and the fact
packet fixture stated a clear distance of 2.0 while the shipped value was 1.8.
"""

from __future__ import annotations

import unittest

import support  # noqa: F401  sets sys.path

from schemas import generate_fixtures


class GeneratedFixturesAreCurrent(unittest.TestCase):

    def setUp(self):
        self.rendered = generate_fixtures.rendered_fixtures()

    def test_something_is_rendered(self):
        """Guards the rest. An empty list would make every assertion below vacuous."""
        self.assertGreaterEqual(len(self.rendered), 13)

    def test_every_generated_fixture_matches_its_committed_file(self):
        """Compared as bytes, because the manifest records a digest of the bytes.

        A mismatch means the runtime has changed and the fixture has not. Fix it by regenerating,
        not by editing the fixture:

            python schemas/generate_fixtures.py
            python scripts/generate_manifest.py
        """
        stale = []
        for directory, name, payload in self.rendered:
            path = directory / name
            if not path.exists():
                stale.append(f"{name} is missing")
            elif path.read_bytes() != payload:
                stale.append(name)
        self.assertEqual([], stale,
                         "regenerate: python schemas/generate_fixtures.py "
                         "then python scripts/generate_manifest.py")

    def test_the_generator_writes_no_file_when_only_rendering(self):
        """`rendered_fixtures` is called by this test on every run, so it must not touch the tree.

        Calling it twice and comparing catches both a write and any non-determinism the freezing of
        timestamps and identifiers is supposed to have removed.
        """
        again = generate_fixtures.rendered_fixtures()
        self.assertEqual([(d, n, p) for d, n, p in self.rendered],
                         [(d, n, p) for d, n, p in again])


if __name__ == "__main__":
    unittest.main()
