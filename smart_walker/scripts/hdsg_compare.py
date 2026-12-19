"""Pairs the offline conditions C0 and C1 with the recorded C2 release, event by event.

`hdsg_replay.py` writes one scored file per recorded run for C0_VLM_ONLY and C1_GROUNDED_UNGATED.
C2 is the live run itself, read from the run's archive. This module joins the three on the run name
and event identifier and reports the counts of Tables 5-16 and 5-17: availability, action agreement
and binding coverage per condition, and the paired changes C0 to C1 and C1 to C2 on the events that
can be scored under every condition being compared.

Action agreement in C0 and C1 is the recommended motion decision and selected sector against the
recorded policy decision. In C2 it is whether the completed release preserved that decision, which
is a different question and is reported as such. Binding coverage in C0 and C1 is the scorer's
BINDING outcome (the reply named the fact that caused the decision); in C2 it is whether the release
stated the value of that same primary fact (`primary_coverage`). Condition-only and unscoreable bindings are excluded from the coverage
denominators in every condition.

Usage:
    python scripts/hdsg_compare.py --tests <tests dir> --replay <replay dir> --out <file.json>
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hdsg_evaluate as ev  # noqa: E402

CONDITIONS = ("C0_VLM_ONLY", "C1_GROUNDED_UNGATED")
MIN_VALID_FRACTION = ev.hdsg_decision_check.configured_min_valid_depth_fraction(
    ev.ROOT / "config" / "pipeline.yaml")


def read_replay(path: Path) -> dict[str, dict[str, dict]]:
    """Returns {condition: {event_id: scored record}} from one replay file."""
    out: dict[str, dict[str, dict]] = collections.defaultdict(dict)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("record_type") == "baseline_event":
            record = item["record"]
            out[record["condition"]][record["event_id"]] = record
    return out


def read_c2(archive: Path) -> dict[str, dict]:
    """Returns {event_id: C2 outcome} for every Full Fact Packet in a recorded run."""
    records = ev.read_run(archive)
    packets = {r["identity"]["event_id"]: r for k, r in records if k == "full_fact_packet"}
    decision = ev.hdsg_decision_check.check_archive(archive, MIN_VALID_FRACTION)
    disagreeing = {d["event_id"] for d in decision["disagreements"]}
    out: dict[str, dict] = {}
    for event_id, packet in packets.items():
        out[event_id] = {"population": ev.classify(packet, disagreeing), "completed": False,
                         "action_preserved": None, "coverage": None}
    for kind, release in records:
        if kind != "authoritative_release":
            continue
        event_id = release["identity"]["event_id"]
        packet = packets.get(event_id)
        if packet is None:
            continue
        out[event_id].update({
            "completed": True,
            "action_preserved": ev.action_tuple(release["authority"])[:3]
            == ev.action_tuple(packet["deterministic"])[:3],
            "coverage": primary_coverage(packet, release),
        })
    return out


def primary_coverage(packet: Mapping[str, Any], release: Mapping[str, Any]) -> Optional[str]:
    """C2 coverage marked as the offline scorer marks C0 and C1: on the primary binding fact only.

    `hdsg_baselines._causal_fact_id` credits an offline reply only for naming the first binding
    fact, so C2 is credited only for stating that fact's value. Returns None where the decision has
    no measured primary fact (a condition, or no scoreable binding), which leaves the event out of
    every coverage denominator.
    """
    if ev.coverage(packet, release) not in ("COVERED", "MISSING"):
        return None
    primary = (packet["deterministic"].get("action_binding") or {}).get("primary_fact_id")
    measurement = ev.measurement_id(primary, packet) if primary else None
    if measurement is None:
        return None
    stated = {item.get("measurement_id") for item in
              (release.get("evidence") or {}).get("measurement_substitutions") or []}
    return "COVERED" if measurement in stated else "MISSING"


def c01_outcomes(record: Optional[Mapping[str, Any]]) -> dict:
    """Agreement and coverage for one C0 or C1 reply; None where it cannot be scored."""
    if record is None or not record.get("scoreable") or record.get("parse_failure"):
        return {"available": record is not None, "agrees": None, "covered": None}
    cause = record.get("cause_outcome")
    covered = None if cause in (None, "UNSCOREABLE", "CONDITION_ONLY") else cause == "BINDING"
    return {"available": True, "agrees": bool(record.get("action_agrees")), "covered": covered}


def change(before: Optional[bool], after: Optional[bool]) -> Optional[str]:
    if before is None or after is None:
        return None
    return {(False, True): "gained", (True, False): "lost",
            (True, True): "kept", (False, False): "neither"}[(before, after)]


def compare(tests: Path, replay_dir: Path) -> dict:
    per_condition = {c: collections.Counter() for c in (*CONDITIONS, "C2")}
    paired = {name: collections.Counter() for name in
              ("C0_C1_agreement", "C0_C1_coverage", "C1_C2_coverage",
               "C0_C1_agreement_divergent", "C0_C1_coverage_divergent", "C1_C2_coverage_divergent")}
    unavailable = {c: collections.Counter() for c in CONDITIONS}
    for archive in sorted(tests.glob("*/*/run_*.jsonl")):
        run = archive.parent.name
        replay_file = replay_dir / f"{run}.json"
        replay = read_replay(replay_file) if replay_file.exists() else {}
        c2 = read_c2(archive)
        for event_id, c2_event in c2.items():
            divergent = c2_event["population"].startswith("DIVERGENCE")
            scored = {}
            for condition in CONDITIONS:
                record = replay.get(condition, {}).get(event_id)
                outcome = c01_outcomes(record)
                scored[condition] = outcome
                counts = per_condition[condition]
                counts["events"] += 1
                if record is None:
                    unavailable[condition]["not replayed (typed question, no intent or no frame)"] += 1
                elif record.get("parse_failure"):
                    unavailable[condition]["reply not readable"] += 1
                elif not record.get("scoreable"):
                    unavailable[condition]["not scoreable"] += 1
                if outcome["agrees"] is not None:
                    counts["agreement_d"] += 1
                    counts["agreement_n"] += outcome["agrees"]
            counts = per_condition["C2"]
            counts["events"] += 1
            counts["completed"] += c2_event["completed"]
            c2_covered = {"COVERED": True, "MISSING": False}.get(c2_event["coverage"])

            # Common scoreable events: every compared condition yields a value for the measure.
            c0, c1 = scored["C0_VLM_ONLY"], scored["C1_GROUNDED_UNGATED"]
            for key, before, after in (("C0_C1_agreement", c0["agrees"], c1["agrees"]),
                                       ("C0_C1_coverage", c0["covered"], c1["covered"]),
                                       ("C1_C2_coverage", c1["covered"], c2_covered)):
                result = change(before, after)
                if result:
                    paired[key][result] += 1
                    if divergent:
                        paired[f"{key}_divergent"][result] += 1
            if None not in (c0["covered"], c1["covered"], c2_covered):
                for condition, value in (("C0_VLM_ONLY", c0["covered"]),
                                         ("C1_GROUNDED_UNGATED", c1["covered"]), ("C2", c2_covered)):
                    per_condition[condition]["common_coverage_d"] += 1
                    per_condition[condition]["common_coverage_n"] += value
                    if divergent:
                        per_condition[condition]["common_coverage_divergent_d"] += 1
                        per_condition[condition]["common_coverage_divergent_n"] += value
    return {"per_condition": {k: dict(v) for k, v in per_condition.items()},
            "unavailable": {k: dict(v) for k, v in unavailable.items()},
            "paired": {k: dict(v) for k, v in paired.items()}}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tests", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = compare(args.tests, args.replay)
    args.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
