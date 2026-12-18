"""The six metamorphic tests of Section 3.11.3.

Each test takes a scene, makes one change to it and compares the decision before and after. Tests 1
and 5 require the decision after the change to be at least as restrictive as before, by the ranks of
Equation 26 (PROCEED 0, SLOW 1, REDIRECT 2, STOP 3); when the decision after the change is REDIRECT,
the selected sector must also be clear in the changed scene, since the rank alone does not show
that. Tests 2, 3 and 4 require the same action. Test 6 requires that an explanation prepared for an
older event never replaces the guidance for a newer one.

The tests are applied in two ways.

Transformed packets. Tests 1, 3 and 5 change a recorded Full Fact Packet and apply the decision
policy to the changed packet. The change is made to the binding fact, because that is the
measurement the decision was based on:

    Test 1, obstacle moved closer: the binding object, or the binding sector's clearance, is moved
        0.30 m closer, and a sector's state is reclassified with the recorded thresholds.
    Test 3, distant object added: an object is placed in each sector beyond every threshold.
    Test 5, measurement made invalid: the binding object loses its distance, or the binding sector
        becomes UNKNOWN.

Paired recordings. Tests 2 and 4 change something the Full Fact Packet does not hold, the model and
the visible text of the scene, so they compare two recorded events: the original and the changed
one. Tests 1, 3 and 5 can be applied in the same way to physical repeats. `compare_pair` applies
the requirement of any test to two recorded packets.

Test 6 reads the order of a recorded run (`check_supersession`). A displayed release of automatic
guidance must carry the guidance signature of the latest guidance event recorded before it; a
release for an older signature is a violation. Releases that the runtime withheld as stale are
counted separately.

Usage:
    python scripts/hdsg_metamorphic.py <telemetry.jsonl>
    python scripts/hdsg_metamorphic.py --pair <relation> <original.jsonl> <event_id> <changed.jsonl> <event_id>
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

try:
    from . import hdsg_runtime as hdsg
    from .hdsg_causal import action_tuple, decide, full_fact_packets, recorded_tuple, testable
except ImportError:  # invoked as a plain script rather than as part of the package
    import hdsg_runtime as hdsg  # type: ignore
    from hdsg_causal import action_tuple, decide, full_fact_packets, recorded_tuple, testable  # type: ignore

RANK = hdsg.RESTRICTION_ORDER  # Equation 26: PROCEED 0, SLOW 1, REDIRECT 2, STOP 3
CLOSER_STEP_M = 0.30
DISTANT_MARGIN_M = 1.50

MONOTONE = {"closer", "invalid"}          # Tests 1 and 5
INVARIANT = {"model", "distant", "text"}  # Tests 2, 3 and 4
TEST_NUMBER = {"closer": 1, "model": 2, "distant": 3, "text": 4, "invalid": 5}


def _thresholds(packet: Mapping[str, Any]) -> dict:
    return (packet.get("configuration") or {}).get("thresholds_m") or {}


def _sector_status(clearance: float, thresholds: Mapping[str, Any]) -> str:
    if clearance < float(thresholds.get("sector_blocked_below", hdsg.OBJECT_STOP_BELOW_M)):
        return "BLOCKED"
    if clearance < float(thresholds.get("sector_clear_at_or_above", hdsg.SECTOR_CLEAR_AT_OR_ABOVE_M)):
        return "CONSTRAINED"
    return "CLEAR"


def _binding_fact(packet: Mapping[str, Any]) -> Optional[str]:
    return (((packet.get("deterministic") or {}).get("action_binding") or {})
            .get("primary_fact_id"))


def moved_closer(packet: Mapping[str, Any], step_m: float = CLOSER_STEP_M) -> Optional[dict]:
    """Test 1: the binding measurement moved closer to the test rig."""
    fact_id = _binding_fact(packet)
    changed = copy.deepcopy(dict(packet))
    if fact_id and fact_id.startswith("object:"):
        for item in changed.get("objects") or []:
            if item.get("fact_id") == fact_id and item.get("distance_m") is not None:
                item["distance_m"] = round(max(0.05, float(item["distance_m"]) - step_m), 3)
                return changed
        return None
    if fact_id and fact_id.startswith("sector:"):
        sector = (changed.get("sectors") or {}).get(fact_id.split(":", 1)[1])
        if sector is None or sector.get("clearance_m") is None:
            return None
        clearance = round(max(0.05, float(sector["clearance_m"]) - step_m), 3)
        sector.update({"clearance_m": clearance, "status": _sector_status(clearance, _thresholds(packet))})
        return changed
    return None


def distant_object_added(packet: Mapping[str, Any]) -> dict:
    """Test 3: an object placed in each sector beyond every threshold of the policy."""
    thresholds = _thresholds(packet)
    distance = round(max(
        float(thresholds.get("object_caution_below", hdsg.OBJECT_CAUTION_BELOW_M)),
        float(thresholds.get("hazard_stop_at_or_below", hdsg.HAZARD_STOP_AT_OR_BELOW_M)),
    ) + DISTANT_MARGIN_M, 3)
    changed = copy.deepcopy(dict(packet))
    added = hdsg.normalise_objects([{
        "id": 900 + index, "track_id": 900 + index, "raw_label": "box", "canonical_class": "box",
        "ontology_class": "furniture", "conf": 0.9, "bbox_xyxy": [0, 0, 1, 1],
        "bearing": sector, "distance_m": distance, "distance_method": "D455F_LOWER_BBOX_MEDIAN",
    } for index, sector in enumerate(hdsg.SECTORS)])
    for index, item in enumerate(added):
        item["fact_id"] = f"object:metamorphic_distant_{hdsg.SECTORS[index].lower()}"
    changed["objects"] = list(changed.get("objects") or []) + added
    return changed


def measurement_invalid(packet: Mapping[str, Any]) -> Optional[dict]:
    """Test 5: the binding measurement marked as invalid."""
    fact_id = _binding_fact(packet)
    changed = copy.deepcopy(dict(packet))
    if fact_id and fact_id.startswith("object:"):
        for item in changed.get("objects") or []:
            if item.get("fact_id") == fact_id:
                item.update({"distance_m": None, "distance_valid": False, "distance_method": None,
                             "distance_bin": "UNKNOWN", "grounding": "YOLO_ONLY"})
                return changed
        return None
    if fact_id and fact_id.startswith("sector:"):
        sector = (changed.get("sectors") or {}).get(fact_id.split(":", 1)[1])
        if sector is None:
            return None
        sector.update({"status": "UNKNOWN", "clearance_m": None, "valid": False,
                       "invalid_reason_codes": ["DEPTH_SECTOR_INVALID"]})
        return changed
    return None


def requirement_met(relation: str, before: Mapping[str, Any], after: Mapping[str, Any]) -> tuple[bool, str]:
    """Applies the requirement of a relation to the decision before and after the change."""
    old, new = action_tuple(before), action_tuple(after)
    if relation in INVARIANT:
        return old == new, "" if old == new else f"action changed from {list(old)} to {list(new)}"
    if RANK[new[0]] < RANK[old[0]]:
        return False, f"{old[0]} became the less restrictive {new[0]}"
    if new[0] == "REDIRECT" and new[1] not in (after.get("clear_sectors") or []):
        return False, f"REDIRECT to {new[1]}, which is not clear in the changed scene"
    return True, ""


TRANSFORMS = {"closer": moved_closer, "distant": distant_object_added, "invalid": measurement_invalid}


def transformed_tests(packet: Mapping[str, Any]) -> list[dict]:
    """Applies Tests 1, 3 and 5 to one recorded packet."""
    event_id = (packet.get("identity") or {}).get("event_id")
    reason = testable(packet)
    if reason is not None:
        return [{"test": TEST_NUMBER[name], "relation": name, "event_id": event_id,
                 "outcome": "NOT_TESTED", "detail": reason} for name in TRANSFORMS]
    before = decide(packet)
    results = []
    for name, transform in TRANSFORMS.items():
        changed = transform(packet)
        if changed is None:
            results.append({"test": TEST_NUMBER[name], "relation": name, "event_id": event_id,
                            "outcome": "NOT_TESTED", "detail": "the binding fact is a condition"})
            continue
        after = decide(changed)
        met, detail = requirement_met(name, before, after)
        results.append({"test": TEST_NUMBER[name], "relation": name, "event_id": event_id,
                        "outcome": "MET" if met else "VIOLATED", "detail": detail,
                        "before": list(action_tuple(before)), "after": list(action_tuple(after))})
    return results


def compare_pair(relation: str, original: Mapping[str, Any], changed: Mapping[str, Any]) -> dict:
    """Applies the requirement of a test to two recorded events, the original and the changed one."""
    if relation not in TEST_NUMBER:
        raise ValueError(f"unknown relation {relation}; use one of {sorted(TEST_NUMBER)}")
    before = dict(zip(("motion_decision", "selected_sector", "interaction_state"), recorded_tuple(original)))
    after = dict(zip(("motion_decision", "selected_sector", "interaction_state"), recorded_tuple(changed)))
    after["clear_sectors"] = (changed.get("deterministic") or {}).get("clear_sectors") or []
    met, detail = requirement_met(relation, before, after)
    return {"test": TEST_NUMBER[relation], "relation": relation,
            "original_event_id": (original.get("identity") or {}).get("event_id"),
            "changed_event_id": (changed.get("identity") or {}).get("event_id"),
            "outcome": "MET" if met else "VIOLATED", "detail": detail,
            "before": list(action_tuple(before)), "after": list(action_tuple(after))}


def check_supersession(telemetry_path: Path) -> dict:
    """Test 6: no explanation is displayed after a safety-relevant change has superseded it.

    A displayed automatic release violates the test when `hdsg.explanation_superseded` holds between
    the Full Fact Packet it explains and the latest automatic Full Fact Packet. Until 18 December
    2026 any difference in the guidance signature counted, which matched the runtime of that time;
    the runtime now holds an explanation across changes that are not safety-relevant, and the test
    follows it. A release whose packet is not in the archive is judged on the signature alone.
    """
    packets: dict[Any, dict] = {}
    current: Optional[dict] = None
    displayed, withheld, held, violations = 0, 0, 0, []
    with open(telemetry_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            envelope = json.loads(line)
            kind, record = envelope.get("record_type"), envelope.get("record") or {}
            if kind == "full_fact_packet":
                packets[(record.get("identity") or {}).get("event_id")] = record
                if (record.get("interaction") or {}).get("request_id") == "AUTO_GUIDANCE":
                    current = record
            elif kind == "stale_release_not_displayed":
                withheld += 1
            elif kind == "release_not_displayed_explanation_held":
                held += 1
            elif kind == "authoritative_release":
                identity = record.get("identity") or {}
                if identity.get("request_id") != "AUTO_GUIDANCE":
                    continue
                displayed += 1
                if current is None:
                    continue
                explained = packets.get(identity.get("event_id"))
                if explained is None:
                    signature = (record.get("verification") or {}).get("guidance_signature")
                    violated = signature != (current.get("interaction") or {}).get(
                        "current_guidance_signature")
                else:
                    latest = dict(current.get("deterministic") or {})
                    latest["_measurement_state"] = (current.get("observation") or {}).get(
                        "measurement_state")
                    violated = hdsg.explanation_superseded(
                        explained, latest, (current.get("identity") or {}).get("ticket_id"))
                if violated:
                    violations.append({"release_id": identity.get("release_id"),
                                       "event_id": identity.get("event_id")})
    return {"test": 6, "displayed": displayed, "withheld_as_stale": withheld,
            "withheld_explanation_held": held, "violations": violations}


def test_archive(telemetry_path: Path) -> dict:
    """Applies Tests 1, 3 and 5 to every packet of a run, and Test 6 to the run."""
    results = [item for packet in full_fact_packets(telemetry_path) for item in transformed_tests(packet)]
    counts: dict[str, dict[str, int]] = {}
    for item in results:
        per_test = counts.setdefault(f"test_{item['test']}", {})
        per_test[item["outcome"]] = per_test.get(item["outcome"], 0) + 1
    return {"counts": counts, "results": results, "supersession": check_supersession(telemetry_path)}


def _packet(path: Path, event_id: str) -> dict:
    for packet in full_fact_packets(path):
        if (packet.get("identity") or {}).get("event_id") == event_id:
            return packet
    raise SystemExit(f"{path} holds no Full Fact Packet for event {event_id}")


if __name__ == "__main__":
    if len(sys.argv) == 7 and sys.argv[1] == "--pair":
        _, _, relation, first, first_event, second, second_event = sys.argv
        print(json.dumps(compare_pair(relation, _packet(Path(first), first_event),
                                      _packet(Path(second), second_event))))
    else:
        summary = test_archive(Path(sys.argv[1]))
        for name, outcome in sorted(summary["counts"].items()):
            print(f"{name}: " + ", ".join(f"{key} {value}" for key, value in sorted(outcome.items())))
        s = summary["supersession"]
        print(f"test_6: {s['displayed']} displayed, {s['withheld_as_stale']} withheld as stale, "
              f"{len(s['violations'])} violations")
        for item in summary["results"]:
            if item["outcome"] == "VIOLATED":
                print(json.dumps(item))
