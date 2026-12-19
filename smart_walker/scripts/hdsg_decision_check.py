"""Independent checking module for the decision policy, written from Table 3-5 of the thesis.

Section 3.10.4 defines the decision ground truth as the guidance that Table 3-5 requires for a
given set of inputs, and requires a separate checking module that computes it. This module is that
check. It is written from the rules as the thesis states them (Section 3.4.8 for combining the
object and sector evidence, Section 3.4.9 and Table 3-5 for the decision) and it does not import
or call `hdsg_runtime`. Agreement between the two therefore means that two separately written
implementations reach the same decision, which a recomputation with the runtime's own function
cannot show.

Two uses follow Section 3.10.4. The first is exhaustive: every combination of sector states,
intended directions and previous selections is given to both implementations
(tests/test_decision_ground_truth.py). The second is applied to the Full Fact Packets of a recorded
run, through `check_archive`, and reports every recorded decision that differs from the expected one.

Clearances are compared in whole millimetres. Table 3-5 selects the side with the larger clearance
only when the two differ by more than the tolerance, so two clearances exactly one tolerance apart
are within it. Comparing the metre values as binary floating-point numbers would decide that case
by rounding error, since 2.10 minus 2.00 is slightly more than 0.10 in that representation.

The scene advisory is checked against the rule added to Section 3.4.8 on 15 December 2026: it is
the more severe of an object assessment and a sector assessment. The object assessment is STOP when
the nearest detected object is closer than the blocking threshold, CAUTION when it is closer than
the caution distance or when less than the configured share of the measured band returned valid
depth, and SAFE otherwise. The sector assessment is SAFE when all three combined sectors are CLEAR,
STOP when none is, and CAUTION otherwise. The share of valid depth is not recorded in the Full Fact
Packet, so `check_archive` takes it from the configuration file.

Two rules were added on 19 December 2026, after the first check of the laboratory recordings found
five decisions that the walker took correctly and this module could not reproduce, because neither
it nor Table 3-5 stated them:

- An opening ahead narrower than the walker needs makes the centre sector BLOCKED, unless the centre
  is already UNKNOWN (Section 4.4, the opening-width check). The packet records the measured opening
  and whether it was too narrow, so the rule is applied from that record. Three recorded stops
  (T10-narrow_r01, T10-narrow_r04, T8_r01) rest on it.
- After a backward request, the user turns the walker and selects Reassess. The decision for that
  request is STOP with no sector and the state POST_REORIENTATION_STABILISING, and it is held until
  the new view has been steady for the configured number of observations (Section 4.7.3). Only the
  first decision of the hold is a separate event in the record, so the check covers that decision;
  the end of the hold depends on a run of observations that the packets do not record. Two recorded
  turnarounds (SD-P-06_r01, CR-D-01_r01) contain it.

Both are applied in `check_packet` rather than in `expected_decision`, which keeps the exhaustive
comparison with the runtime's `determine_authority` unchanged: that function does not apply the
hold, which the walker loop applies over successive observations.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

SECTORS = ("LEFT", "CENTRE", "RIGHT")
RESTRICTIVENESS = {"CLEAR": 0, "CONSTRAINED": 1, "BLOCKED": 2, "UNKNOWN": 3}

# Table 3-5 leaves the interaction state blank for ordinary guidance. The records name that state
# GUIDANCE_ACTIVE.
ORDINARY = "GUIDANCE_ACTIVE"

# How near each sector is to each intended direction (Table 3-5, rule 4, and the example in
# Section 3.4.9: a user who wants to turn left is redirected to the centre before the right).
NEARNESS = {
    "LEFT": {"CENTRE": 1, "RIGHT": 2},
    "CENTRE": {"LEFT": 1, "RIGHT": 1},
    "RIGHT": {"CENTRE": 1, "LEFT": 2},
}


def _millimetres(value_m: Any) -> int:
    return int(round(float(value_m) * 1000.0))


def expected_decision(intent: Optional[str], statuses: Mapping[str, str],
                      clearances_m: Mapping[str, Any], previous_selected: Optional[str],
                      tolerance_m: float) -> tuple[str, str, str]:
    """Returns (motion decision, selected sector, interaction state) as Table 3-5 requires.

    `statuses` and `clearances_m` are keyed LEFT, CENTRE and RIGHT and hold the combined sector
    states of Section 3.4.8. The rules are applied in the order of the table, and the first rule
    whose situation matches decides.
    """
    intent = (intent or "NONE").upper()
    # Rule 1: no intended direction.
    if intent == "NONE":
        return "STOP", "NONE", "IDLE_NO_INTENT"
    # Rule 2: a request to move backwards.
    if intent == "BACKWARD":
        return "STOP", "NONE", "REORIENTATION_REQUIRED"
    intended = {"FORWARD": "CENTRE", "LEFT": "LEFT", "RIGHT": "RIGHT"}[intent]
    state = statuses[intended]
    # Rule 3: the intended sector is clear.
    if state == "CLEAR":
        return "PROCEED", intended, ORDINARY
    alternatives = [s for s in SECTORS if s != intended and statuses[s] == "CLEAR"]
    if alternatives:
        nearest = min(NEARNESS[intended][s] for s in alternatives)
        best = [s for s in alternatives if NEARNESS[intended][s] == nearest]
        # Rule 4: one clear sector is nearest to the intended direction.
        if len(best) == 1:
            return "REDIRECT", best[0], ORDINARY
        # Rules 5 to 8 apply only to CENTRE with both sides clear.
        left, right = _millimetres(clearances_m["LEFT"]), _millimetres(clearances_m["RIGHT"])
        if abs(left - right) > _millimetres(tolerance_m):                       # rule 5
            return "REDIRECT", "LEFT" if left > right else "RIGHT", ORDINARY
        if previous_selected in ("LEFT", "RIGHT"):                               # rule 6
            return "REDIRECT", previous_selected, ORDINARY
        if state == "CONSTRAINED":                                               # rule 7
            return "SLOW", "CENTRE", ORDINARY
        return "STOP", "NONE", "AWAITING_SECTOR_CHOICE"                          # rule 8
    # Rule 9: the intended sector is constrained and no other sector is clear.
    if state == "CONSTRAINED":
        return "SLOW", intended, ORDINARY
    # Rule 10: the intended sector is blocked or unknown and no other sector is clear.
    return "STOP", "NONE", ORDINARY


def combined_statuses(sectors: Mapping[str, Mapping[str, Any]], objects: Iterable[Mapping[str, Any]],
                      thresholds_m: Mapping[str, Any]) -> dict[str, str]:
    """Combines the sector and object evidence as Section 3.4.8 states it.

    Each detected object with a measured distance gives its sector a state from the object
    thresholds recorded in the packet, and each sector takes whichever state is more restrictive.
    An object marked as a hazard is treated as blocking at the recorded hazard distance, which is a
    threshold the configuration records.
    """
    states = {name: str((sectors.get(name.lower()) or {}).get("status") or "UNKNOWN").upper()
              for name in SECTORS}
    for name in SECTORS:
        if states[name] not in RESTRICTIVENESS:
            states[name] = "UNKNOWN"
    for item in objects or []:
        distance = item.get("distance_m")
        bearing = str(item.get("bearing") or "").upper()
        if distance is None or bearing not in states:
            continue
        distance = float(distance)
        if distance < float(thresholds_m["object_stop_below"]) or (
                item.get("is_hazard") and distance <= float(thresholds_m["hazard_stop_at_or_below"])):
            state = "BLOCKED"
        elif distance < float(thresholds_m["object_caution_below"]):
            state = "CONSTRAINED"
        else:
            continue
        if RESTRICTIVENESS[state] > RESTRICTIVENESS[states[bearing]]:
            states[bearing] = state
    return states


ADVISORY_SEVERITY = {"SAFE": 0, "CAUTION": 1, "STOP": 2}


def expected_object_advisory(objects: Iterable[Mapping[str, Any]], valid_depth_fraction: Optional[float],
                             thresholds_m: Mapping[str, Any], min_valid_depth_fraction: float) -> str:
    """The object assessment of Section 3.4.8, from the nearest detected object and the depth coverage."""
    distances = [float(item["distance_m"]) for item in objects or []
                 if isinstance(item.get("distance_m"), (int, float))]
    nearest = min(distances) if distances else None
    if nearest is not None and nearest < float(thresholds_m["object_stop_below"]):
        return "STOP"
    if nearest is not None and nearest < float(thresholds_m["object_caution_below"]):
        return "CAUTION"
    if valid_depth_fraction is not None and float(valid_depth_fraction) < float(min_valid_depth_fraction):
        return "CAUTION"
    return "SAFE"


def expected_scene_advisory(object_advisory: str, statuses: Mapping[str, str]) -> str:
    """The scene advisory of Section 3.4.8: the more severe of the object and sector assessments."""
    clear = sum(1 for name in SECTORS if statuses[name] == "CLEAR")
    sector_advisory = "SAFE" if clear == 3 else ("STOP" if clear == 0 else "CAUTION")
    return max((str(object_advisory).upper(), sector_advisory), key=ADVISORY_SEVERITY.__getitem__)


def check_packet(packet: Mapping[str, Any], min_valid_depth_fraction: float) -> Optional[dict]:
    """Returns a description of the disagreement if the recorded action tuple is not the expected one."""
    interaction = packet.get("interaction") or {}
    thresholds = (packet.get("configuration") or {}).get("thresholds_m") or {}
    sectors = packet.get("sectors") or {}
    objects = packet.get("objects") or []
    statuses = combined_statuses(sectors, objects, thresholds)
    opening = packet.get("opening") or {}
    if opening.get("too_narrow") and statuses["CENTRE"] != "UNKNOWN":
        statuses["CENTRE"] = "BLOCKED"
    clearances = {name: (sectors.get(name.lower()) or {}).get("clearance_m") or 0.0 for name in SECTORS}
    intent = str(interaction.get("intent") or "NONE").upper()
    if intent == "BACKWARD" and interaction.get("request_id") == "REASSESS":
        decision = ("STOP", "NONE", "POST_REORIENTATION_STABILISING")
    else:
        decision = expected_decision(interaction.get("intent"), statuses, clearances,
                                     interaction.get("previous_selected_sector"),
                                     float(thresholds.get("sector_choice_tolerance", 0.10)))
    object_advisory = expected_object_advisory(
        objects, (packet.get("observation") or {}).get("depth_valid_fraction"), thresholds,
        min_valid_depth_fraction)
    expected = (expected_scene_advisory(object_advisory, statuses),) + decision
    deterministic = packet.get("deterministic") or {}
    recorded = (deterministic.get("scene_advisory"), deterministic.get("motion_decision"),
                deterministic.get("selected_sector"), deterministic.get("interaction_state"))
    if recorded == expected:
        return None
    return {"event_id": (packet.get("identity") or {}).get("event_id"),
            "intent": interaction.get("intent"), "states": statuses,
            "recorded": list(recorded), "expected": list(expected)}


def check_archive(path: Path, min_valid_depth_fraction: float) -> dict:
    """Checks every Full Fact Packet of a recorded run and returns the counts and disagreements."""
    checked, disagreements = 0, []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record.get("record_type") != "full_fact_packet":
                continue
            packet = record.get("record") or {}
            checked += 1
            result = check_packet(packet, min_valid_depth_fraction)
            if result is not None:
                disagreements.append(result)
    return {"checked": checked, "disagreements": disagreements}


def configured_min_valid_depth_fraction(config_path: Path) -> float:
    """Reads the share of valid depth below which the object assessment is CAUTION."""
    import yaml
    with open(config_path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    return float(config["risk_rules_baseline"]["caution"]["min_valid_depth_fraction"])


if __name__ == "__main__":
    config_file = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "config" / "pipeline.yaml"
    summary = check_archive(Path(sys.argv[1]), configured_min_valid_depth_fraction(config_file))
    print(f"{summary['checked']} Full Fact Packets checked, "
          f"{len(summary['disagreements'])} disagree with Section 3.4.8 and Table 3-5")
    for item in summary["disagreements"]:
        print(json.dumps(item))
