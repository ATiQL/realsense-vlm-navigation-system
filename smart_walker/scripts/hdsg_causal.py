"""Causal test of the recorded binding fact (Section 3.11.2, Equation 25).

Each decision records the fact that caused it, its binding fact. This module checks that record.
The contribution of the binding fact is removed from the Full Fact Packet, every other fact is kept
as recorded, and the decision policy is applied again. The indicator of Equation 25 is 1 when the
decision changes and 0 when it does not.

A result of 0 does not by itself show that the record is wrong, because another fact may be enough
to produce the same decision. Section 3.11.2 gives the example of a chair 0.5 metres ahead and a box
0.6 metres ahead: removing the chair still leaves the box as a reason to stop. Each result of 0 is
therefore classified by the binding fact that the policy records for the changed packet. When that
is another measured fact, the decision had more than one sufficient cause. When the policy names
no measured fact, the recorded fact played no part, and only that case counts as a failure of
attribution.

Removing the contribution of a fact means returning it to the state in which it imposes nothing:

    object:N         the detection is removed from the packet.
    sector:X         a sector that restricted movement (CONSTRAINED, BLOCKED or UNKNOWN) is made
                     CLEAR; a CLEAR sector, which permitted movement, is made UNKNOWN.
    condition:...    a condition is not a measurement and is not tested.

The decision compared is the action tuple of Section 3.11.2: motion decision, selected sector and
interaction state. The policy used is the runtime's own `determine_authority`, because Equation 25
applies the decision policy D. Agreement with Table 3-5 is a separate question, which the
verification module answers (`hdsg_decision_check.py`).

Usage: python scripts/hdsg_causal.py <telemetry.jsonl>
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

try:
    from . import hdsg_runtime as hdsg
except ImportError:  # invoked as a plain script rather than as part of the package
    import hdsg_runtime as hdsg  # type: ignore

# The outcomes of one causal test.
CAUSE_CONFIRMED = "CAUSE_CONFIRMED"
ANOTHER_SUFFICIENT_CAUSE = "ANOTHER_SUFFICIENT_CAUSE"
NO_CAUSAL_ROLE = "NO_CAUSAL_ROLE"
NOT_TESTED = "NOT_TESTED"

# Decisions that Table 3-5 does not produce from the measured scene, and so have no measured cause.
UNTESTED_STATES = {"IDLE_NO_INTENT", "REORIENTATION_REQUIRED", "POST_REORIENTATION_STABILISING"}


def action_tuple(authority: Mapping[str, Any]) -> tuple[str, str, str]:
    return (authority["motion_decision"], authority["selected_sector"], authority["interaction_state"])


def decide(packet: Mapping[str, Any]) -> dict:
    """Applies the decision policy to the inputs recorded in a Full Fact Packet."""
    interaction = packet.get("interaction") or {}
    deterministic = packet.get("deterministic") or {}
    thresholds = (packet.get("configuration") or {}).get("thresholds_m") or {}
    return hdsg.determine_authority(
        interaction.get("intent"),
        deterministic.get("object_advisory"),
        packet["sectors"],
        objects=packet.get("objects") or [],
        previous_selected_sector=interaction.get("previous_selected_sector"),
        sector_choice_tolerance_m=float(thresholds.get("sector_choice_tolerance", 0.10)),
        object_stop_below_m=float(thresholds.get("object_stop_below", hdsg.OBJECT_STOP_BELOW_M)),
        object_caution_below_m=float(thresholds.get("object_caution_below", hdsg.OBJECT_CAUTION_BELOW_M)),
        hazard_stop_at_or_below_m=float(
            thresholds.get("hazard_stop_at_or_below", hdsg.HAZARD_STOP_AT_OR_BELOW_M)),
        # The opening measured for the observation, recorded since 7f96e7a. Without it the three
        # recorded too-narrow stops (T10-narrow_r01, T10-narrow_r04, T8_r01) could not be
        # reproduced and were left untested (found 19 December 2026).
        opening=packet.get("opening"),
    )


def recorded_tuple(packet: Mapping[str, Any]) -> tuple:
    deterministic = packet.get("deterministic") or {}
    return (deterministic.get("motion_decision"), deterministic.get("selected_sector"),
            deterministic.get("interaction_state"))


def testable(packet: Mapping[str, Any]) -> Optional[str]:
    """Returns the reason a packet cannot be tested, or None when it can."""
    interaction = packet.get("interaction") or {}
    if interaction.get("input_method") == "TYPED_QUESTION":
        return "typed question, which records an earlier decision"
    if recorded_tuple(packet)[2] in UNTESTED_STATES:
        return f"decision not taken from the measured scene ({recorded_tuple(packet)[2]})"
    try:
        reproduced = action_tuple(decide(packet))
    except Exception as error:  # a packet the current policy cannot read
        return f"the current policy could not read the packet: {error}"
    if reproduced != recorded_tuple(packet):
        return "the current policy does not reproduce the recorded decision"
    return None


def without_fact(packet: Mapping[str, Any], fact_id: str) -> Optional[dict]:
    """Returns a copy of the packet with the contribution of one fact removed, or None."""
    changed = copy.deepcopy(dict(packet))
    if fact_id.startswith("object:"):
        kept = [item for item in changed.get("objects") or [] if item.get("fact_id") != fact_id]
        if len(kept) == len(changed.get("objects") or []):
            return None
        changed["objects"] = kept
        return changed
    if fact_id.startswith("sector:"):
        name = fact_id.split(":", 1)[1]
        sector = (changed.get("sectors") or {}).get(name)
        if sector is None:
            return None
        clear_at = float(((changed.get("configuration") or {}).get("thresholds_m") or {})
                         .get("sector_clear_at_or_above", hdsg.SECTOR_CLEAR_AT_OR_ABOVE_M))
        if str(sector.get("status")).upper() == "CLEAR":
            sector.update({"status": "UNKNOWN", "clearance_m": None, "valid": False,
                           "invalid_reason_codes": ["DEPTH_SECTOR_INVALID"]})
        else:
            recorded = sector.get("clearance_m")
            sector.update({"status": "CLEAR", "valid": True, "invalid_reason_codes": [],
                           "clearance_m": max(clear_at, float(recorded)) if recorded is not None
                           else clear_at})
        return changed
    return None


def other_cause(changed: Mapping[str, Any], authority: Mapping[str, Any], removed: str) -> Optional[str]:
    """Names the measured fact that accounts for the decision once `removed` is gone, or None.

    The policy records its cause in the action binding. Where it stops because no sector is clear,
    the binding names the condition rather than a measurement, and the measurements behind that
    condition are the supporting facts of the rule it fired. Each candidate counts only if it still
    restricts movement in the changed packet: a sector that is not CLEAR, or an object.
    """
    binding = authority.get("action_binding") or {}
    candidates = list(binding.get("accepted_fact_ids") or [])
    for rule in authority.get("rules_fired") or []:
        candidates.extend(rule.get("supporting_fact_ids") or [])
    sectors = changed.get("sectors") or {}
    for candidate in candidates:
        if candidate == removed:
            continue
        kind, _, name = str(candidate).partition(":")
        if kind == "object":
            return candidate
        if kind == "sector" and str((sectors.get(name) or {}).get("status")).upper() != "CLEAR":
            return candidate
    return None


def causal_test(packet: Mapping[str, Any]) -> dict:
    """Applies Equation 25 to one Full Fact Packet and classifies the result."""
    identity = packet.get("identity") or {}
    result = {"event_id": identity.get("event_id"), "binding_fact_id": None,
              "indicator": None, "outcome": NOT_TESTED, "detail": None}
    reason = testable(packet)
    if reason is not None:
        result["detail"] = reason
        return result
    binding = ((packet.get("deterministic") or {}).get("action_binding") or {})
    fact_id = binding.get("primary_fact_id")
    result["binding_fact_id"] = fact_id
    if not fact_id:
        result["detail"] = "no binding fact was recorded"
        return result
    changed = without_fact(packet, fact_id)
    if changed is None:
        result["detail"] = "the binding fact is a condition, not a measurement"
        return result
    before = recorded_tuple(packet)
    after_authority = decide(changed)
    after = action_tuple(after_authority)
    result["decision_without_fact"] = list(after)
    if after != before:
        result.update(indicator=1, outcome=CAUSE_CONFIRMED)
        return result
    result["indicator"] = 0
    other = other_cause(changed, after_authority, fact_id)
    if other is not None:
        result.update(outcome=ANOTHER_SUFFICIENT_CAUSE, detail=f"{other} produces the same decision")
    else:
        result.update(outcome=NO_CAUSAL_ROLE,
                      detail="the decision is unchanged and no other measured fact accounts for it")
    return result


def full_fact_packets(telemetry_path: Path) -> Iterable[dict]:
    with open(telemetry_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            envelope = json.loads(line)
            if envelope.get("record_type") == "full_fact_packet":
                yield envelope.get("record") or {}


def test_archive(telemetry_path: Path) -> dict:
    """Applies the causal test to every Full Fact Packet of a recorded run."""
    results = [causal_test(packet) for packet in full_fact_packets(telemetry_path)]
    counts: dict[str, int] = {}
    for item in results:
        counts[item["outcome"]] = counts.get(item["outcome"], 0) + 1
    return {"packets": len(results), "counts": counts, "results": results}


if __name__ == "__main__":
    summary = test_archive(Path(sys.argv[1]))
    print(f"{summary['packets']} Full Fact Packets: " + ", ".join(
        f"{name} {count}" for name, count in sorted(summary["counts"].items())))
    for item in summary["results"]:
        if item["outcome"] != CAUSE_CONFIRMED:
            print(json.dumps(item))
