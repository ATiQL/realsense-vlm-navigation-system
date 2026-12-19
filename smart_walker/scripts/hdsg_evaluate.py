"""Computes the Chapter 5 results that the recorded runs supply, across every run in a folder.

Each recorded run is a JSONL archive of the four records and the decisions made while the walker
ran. The per-run tools (`hdsg_decision_check`, `hdsg_causal`, `hdsg_metamorphic`,
`hdsg_contribution`) each answer one question about one run. This module applies all of them to
every run under one folder, adds the counts that no single tool produces (schema conformance,
action preservation, divergence, generation outcomes, binding coverage, timing), and writes one
JSON file with the totals and the per-run figures, so that every number in Chapter 5 can be traced
to a run and an event.

Nothing here calls the model or the camera. The C0 and C1 replies and the second C2 configuration
need the model server and are produced by `hdsg_replay.py` and `hdsg_c2_replay.py`.

USAGE

    python scripts/hdsg_evaluate.py --tests "../thesis/DTR Thesis/Eval/tests" \
        --out "../thesis/DTR Thesis/Eval/results/live_runs.json"
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import jsonschema  # noqa: E402

import hdsg_causal  # noqa: E402
import hdsg_contribution  # noqa: E402
import hdsg_decision_check  # noqa: E402
import hdsg_metamorphic  # noqa: E402

SCHEMA_DIR = ROOT / "schemas"
RELEASE_KINDS = (
    "authoritative_interim_release",
    "authoritative_release",
    "release_not_displayed_explanation_held",
    "stale_release_not_displayed",
    "question_release",
)
ACTION_FIELDS = ("scene_advisory", "motion_decision", "selected_sector")
DIVERGENT = ("SLOW", "STOP", "REDIRECT")


def read_run(path: Path) -> list[tuple[str, dict]]:
    """Returns the (record type, record) pairs of one archive in the order they were written."""
    records = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                envelope = json.loads(line)
                records.append((envelope.get("record_type"), envelope.get("record") or {}))
    return records


def load_validators() -> dict[str, Any]:
    """Builds one validator for each schema file, keyed by the schema version it declares."""
    validators = {}
    for path in SCHEMA_DIR.glob("hdsg.*.schema.json"):
        schema = json.loads(path.read_text(encoding="utf-8"))
        version = path.name[: -len(".schema.json")]
        validators[version] = jsonschema.validators.validator_for(schema)(schema)
    return validators


def schema_failures(records: Iterable[tuple[str, dict]], validators: Mapping[str, Any]) -> dict:
    """Validates every record that declares a schema version and counts the failures by version."""
    checked: collections.Counter = collections.Counter()
    failed: list[dict] = []
    for kind, record in records:
        version = record.get("schema_version") if isinstance(record, dict) else None
        if not version or version not in validators:
            continue
        checked[version] += 1
        errors = list(validators[version].iter_errors(record))
        if errors:
            failed.append({"record_type": kind, "schema": version,
                           "first_error": errors[0].message[:300]})
    return {"checked": dict(checked), "failed": failed}


def action_tuple(source: Mapping[str, Any]) -> tuple:
    return tuple(source.get(name) for name in ACTION_FIELDS)


def preservation(records: list[tuple[str, dict]]) -> dict:
    """Compares the action fields of every release with the Full Fact Packet of its event.

    The interaction state is compared only for completed releases. An interim release carries
    GENERATION_PENDING while the explanation is prepared, by design, so its state differs from the
    packet's without the action having changed.
    """
    packets = {r["identity"]["event_id"]: r for k, r in records if k == "full_fact_packet"}
    compared = 0
    differing: list[dict] = []
    no_packet = 0
    by_kind: collections.Counter = collections.Counter()
    for kind, record in records:
        if kind not in RELEASE_KINDS:
            continue
        event_id = (record.get("identity") or {}).get("event_id")
        packet = packets.get(event_id)
        if packet is None:
            no_packet += 1
            continue
        decided = packet["deterministic"]
        released = record.get("authority") or {}
        compared += 1
        by_kind[kind] += 1
        same = action_tuple(released) == action_tuple(decided)
        if kind != "authoritative_interim_release" and kind != "question_release":
            same = same and released.get("interaction_state") == decided.get("interaction_state")
        if not same:
            differing.append({"record_type": kind, "event_id": event_id,
                              "released": [released.get(n) for n in ACTION_FIELDS + ("interaction_state",)],
                              "decided": [decided.get(n) for n in ACTION_FIELDS + ("interaction_state",)]})
    return {"compared": compared, "by_kind": dict(by_kind), "differing": differing,
            "release_without_packet": no_packet}


def classify(packet: Mapping[str, Any], disagreeing: set) -> str:
    """Places one Full Fact Packet in the populations of Table 5-11."""
    event_id = packet["identity"]["event_id"]
    intent = (packet.get("interaction") or {}).get("intent") or "NONE"
    decision = packet["deterministic"]["motion_decision"]
    if event_id in disagreeing:
        return "POLICY_MISMATCH"
    if intent == "NONE":
        return "NO_INTENT"
    if intent == "BACKWARD":
        return "BACKWARD_REORIENTATION"
    if decision == "PROCEED":
        return "AGREEMENT"
    return f"DIVERGENCE_{decision}"


def measurement_id(fact_id: str, packet: Mapping[str, Any]) -> Optional[str]:
    """Returns the measurement identifier a binding fact is stated through, if it has one."""
    if fact_id.startswith("sector:"):
        name = fact_id.split(":", 1)[1]
        sector = (packet.get("sectors") or {}).get(name) or {}
        return f"m:sector:{name}:clearance" if sector.get("clearance_m") is not None else None
    if fact_id.startswith("object:"):
        for item in packet.get("objects") or []:
            if item.get("fact_id") == fact_id and item.get("distance_valid"):
                return f"m:object:{fact_id.split(':', 1)[1]}:distance"
        return None
    if fact_id == "condition:opening_too_narrow":
        opening = packet.get("opening") or {}
        return "m:opening:ahead:width" if opening.get("width_m") is not None else None
    return None


def coverage(packet: Mapping[str, Any], release: Mapping[str, Any]) -> str:
    """Scores whether a completed release states the recorded reason for its decision.

    COVERED: a measured binding fact of the action is stated with its value. MISSING: the binding
    has a measured fact and none of its measured facts is stated. CONDITION_ONLY: every accepted
    binding fact is a condition with no value (for example no clear sector, or the rear not being
    observed), which Section 3.9.4 assesses separately. UNSCOREABLE: the decision records no
    scoreable binding, which is the case when no direction has been chosen.
    """
    binding = packet["deterministic"].get("action_binding") or {}
    if not binding.get("scoreable", True) or not binding.get("accepted_fact_ids"):
        return "UNSCOREABLE"
    stated = {item.get("measurement_id") for item in
              (release.get("evidence") or {}).get("measurement_substitutions") or []}
    measured = [measurement_id(f, packet) for f in binding["accepted_fact_ids"]]
    measured = [m for m in measured if m]
    if not measured:
        return "CONDITION_ONLY"
    return "COVERED" if any(m in stated for m in measured) else "MISSING"


def reason_available(release: Mapping[str, Any]) -> bool:
    """Reason availability: the completed release contains reason text, whatever its content."""
    return bool(((release.get("content") or {}).get("reason_text") or "").strip())


INTENDED_SECTOR = {"FORWARD": "CENTRE", "LEFT": "LEFT", "RIGHT": "RIGHT"}


def redirect_complete(packet: Mapping[str, Any], release: Mapping[str, Any]) -> Optional[bool]:
    """Redirect record completeness for one release, or None when it is not a REDIRECT.

    The release is complete when its authoritative fields identify both the selected alternative
    (a selected sector) and the unavailable intended sector. The intended sector is identified
    either by its own sector fact or by an object fact whose bearing is that sector, since a person
    or obstacle in the intended direction is the recorded reason for leaving it. The check reads
    record fields only; it does not assess the sentence.
    """
    authority = release.get("authority") or {}
    if authority.get("motion_decision") != "REDIRECT":
        return None
    intended = INTENDED_SECTOR.get((packet.get("interaction") or {}).get("intent"))
    if intended is None or not authority.get("selected_sector"):
        return False
    bound = set((release.get("evidence") or {}).get("action_binding_fact_ids") or [])
    bearings = {o.get("fact_id"): o.get("bearing") for o in packet.get("objects") or []}
    return f"sector:{intended.lower()}" in bound or \
        any(bearings.get(fact) == intended for fact in bound)


def generation(records: list[tuple[str, dict]]) -> dict:
    """Counts the path from a generation request to a published explanation."""
    prompts = [r for k, r in records if k == "restricted_prompt_packet"]
    responses = [r for k, r in records if k == "generation_response"]
    responded = {(r.get("event_id"), r.get("request_id")) for r in responses}
    no_response = [p["routing"]["event_id"] for p in prompts
                   if (p["routing"]["event_id"], p["routing"]["request_id"]) not in responded]
    codes: collections.Counter = collections.Counter()
    outcome: collections.Counter = collections.Counter()
    latency_ms: list[float] = []
    for r in responses:
        reason = tuple(r.get("reason_codes") or [])
        codes["+".join(reason)] += 1
        if r.get("superseded_before_release"):
            outcome["superseded"] += 1
        elif not r.get("parsed"):
            outcome["parse_failure"] += 1
        elif r.get("release_mode") == "VLM_ACCEPTED":
            outcome["accepted"] += 1
        else:
            outcome["rejected_by_gate"] += 1
        if r.get("parsed"):
            outcome["parsed"] += 1
        timing = r.get("timing_ms") or {}
        if r.get("release_mode") == "VLM_ACCEPTED" and timing.get("generation") is not None:
            latency_ms.append(float(timing["generation"]))
    cancelled = sum(1 for k, _ in records if k == "generation_cancelled")
    return {"requests": len(prompts), "responses": len(responses), "no_response": len(no_response),
            "cancelled": cancelled, "outcome": dict(outcome), "reason_codes": dict(codes),
            "accepted_generation_ms": latency_ms}


def evaluate_run(path: Path, validators: Mapping[str, Any], min_valid_fraction: float) -> dict:
    records = read_run(path)
    header = next((r for k, r in records if k == "run_header"), {})
    summary = next((r for k, r in records if k == "recording_summary"), {})
    packets = [r for k, r in records if k == "full_fact_packet"]
    commits = sorted({((r.get("configuration") or {}).get("code_version") or {}).get("commit", "")[:7]
                      for r in packets} - {""})
    stops = sorted({(r.get("configuration") or {}).get("thresholds_m", {}).get("object_stop_below")
                    for r in packets} - {None})

    decision = hdsg_decision_check.check_archive(path, min_valid_fraction)
    disagreeing = {d["event_id"] for d in decision["disagreements"]}
    causal = hdsg_causal.test_archive(path)
    metamorphic = hdsg_metamorphic.test_archive(path)
    contribution = hdsg_contribution.compare_run(path)

    populations = collections.Counter(classify(p, disagreeing) for p in packets)
    by_event = {p["identity"]["event_id"]: p for p in packets}
    cover: collections.Counter = collections.Counter()
    cover_divergent: collections.Counter = collections.Counter()
    missing: list[dict] = []
    release_modes: collections.Counter = collections.Counter()
    reasons: collections.Counter = collections.Counter()
    reasons_divergent: collections.Counter = collections.Counter()
    redirects: collections.Counter = collections.Counter()
    for kind, release in records:
        if kind != "authoritative_release":
            continue
        verification = release.get("verification") or {}
        source = "GENERATED" if verification.get("release_mode") == "VLM_ACCEPTED" else "DETERMINISTIC"
        release_modes[f"{source}:{verification.get('primary_reason_code')}"] += 1
        packet = by_event.get(release["identity"]["event_id"])
        if packet is None:
            continue
        result = coverage(packet, release)
        cover[f"{source}:{result}"] += 1
        divergent = classify(packet, disagreeing).startswith("DIVERGENCE")
        if divergent:
            cover_divergent[f"{source}:{result}"] += 1
        available = "REASON" if reason_available(release) else "NO_REASON"
        reasons[f"{source}:{available}"] += 1
        if divergent:
            reasons_divergent[f"{source}:{available}"] += 1
        complete = redirect_complete(packet, release)
        if complete is not None:
            redirects[f"{source}:{'COMPLETE' if complete else 'INCOMPLETE'}"] += 1
        if result == "MISSING":
            missing.append({"event_id": packet["identity"]["event_id"], "source": source,
                            "binding": packet["deterministic"]["action_binding"]["accepted_fact_ids"],
                            "caption": (release.get("content") or {}).get("caption_text")})

    diagnostics = collections.Counter()
    for kind, record in records:
        if kind == "declared_assertions":
            s = record.get("summary") or {}
            diagnostics["assertion_records"] += 1
            diagnostics["declared"] += s.get("declared", 0)
            diagnostics["agreeing"] += s.get("agreeing", 0)
            diagnostics["disagreeing"] += s.get("disagreeing", 0)
            diagnostics["attribution_flagged_records"] += 1 if s.get("attribution_failures") else 0
            diagnostics["named_absent_flagged_records"] += 1 if s.get("named_absent_class") else 0

    return {
        "run": header.get("evaluation_name") or path.parent.name,
        "test_folder": path.parent.parent.name,
        "archive": str(path),
        "commits": commits,
        "object_stop_below_m": stops,
        "frames": summary.get("written"),
        "records": dict(collections.Counter(k for k, _ in records)),
        "schema": schema_failures(records, validators),
        "decision_check": {"checked": decision["checked"], "disagreements": decision["disagreements"]},
        "preservation": preservation(records),
        "causal": {"packets": causal["packets"], "counts": causal["counts"],
                   "not_confirmed": [r for r in causal["results"]
                                     if r["outcome"] not in (hdsg_causal.CAUSE_CONFIRMED,)]},
        "metamorphic": {"counts": metamorphic["counts"],
                        "violations": [r for r in metamorphic["results"] if r["outcome"] == "VIOLATED"],
                        "supersession": metamorphic["supersession"]},
        "populations": dict(populations),
        "generation": generation(records),
        "release_modes": dict(release_modes),
        "coverage": dict(cover),
        "coverage_divergent": dict(cover_divergent),
        "coverage_missing": missing,
        "reason_availability": dict(reasons),
        "reason_availability_divergent": dict(reasons_divergent),
        "redirect_completeness": dict(redirects),
        "diagnostics": dict(diagnostics),
        "contribution": contribution["summary"],
    }


def add(total: dict, part: Mapping[str, Any]) -> None:
    for key, value in part.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            total[key] = total.get(key, 0) + value


def totals(runs: list[dict]) -> dict:
    """Adds the per-run counts into the figures reported in Chapter 5."""
    out: dict[str, Any] = {"runs": len(runs)}
    records: dict = {}
    populations: dict = {}
    cover: dict = {}
    cover_div: dict = {}
    reasons: dict = {}
    reasons_div: dict = {}
    redirects: dict = {}
    modes: dict = {}
    outcome: dict = {}
    codes: dict = {}
    diagnostics: dict = {}
    causal: dict = {}
    meta: dict = collections.defaultdict(dict)
    schema_checked: dict = {}
    latency: list[float] = []
    gen = {"requests": 0, "responses": 0, "no_response": 0, "cancelled": 0}
    pres = {"compared": 0, "differing": 0, "release_without_packet": 0}
    t6 = {"displayed": 0, "withheld_as_stale": 0, "withheld_explanation_held": 0, "violations": 0}
    for run in runs:
        add(records, run["records"])
        add(populations, run["populations"])
        add(cover, run["coverage"])
        add(cover_div, run["coverage_divergent"])
        add(reasons, run["reason_availability"])
        add(reasons_div, run["reason_availability_divergent"])
        add(redirects, run["redirect_completeness"])
        add(modes, run["release_modes"])
        add(outcome, run["generation"]["outcome"])
        add(codes, run["generation"]["reason_codes"])
        add(diagnostics, run["diagnostics"])
        add(causal, run["causal"]["counts"])
        add(schema_checked, run["schema"]["checked"])
        for name, counts in run["metamorphic"]["counts"].items():
            add(meta[name], counts)
        for key in gen:
            gen[key] += run["generation"][key]
        latency.extend(run["generation"]["accepted_generation_ms"])
        pres["compared"] += run["preservation"]["compared"]
        pres["differing"] += len(run["preservation"]["differing"])
        pres["release_without_packet"] += run["preservation"]["release_without_packet"]
        s = run["metamorphic"]["supersession"]
        t6["displayed"] += s["displayed"]
        t6["withheld_as_stale"] += s["withheld_as_stale"]
        t6["withheld_explanation_held"] += s["withheld_explanation_held"]
        t6["violations"] += len(s["violations"])
    out.update({
        "frames": sum(r["frames"] or 0 for r in runs),
        "records": records,
        "schema_checked": schema_checked,
        "schema_failed": sum(len(r["schema"]["failed"]) for r in runs),
        "decision_checked": sum(r["decision_check"]["checked"] for r in runs),
        "decision_disagreements": sum(len(r["decision_check"]["disagreements"]) for r in runs),
        "preservation": pres,
        "causal": causal,
        "metamorphic": dict(meta),
        "supersession": t6,
        "populations": populations,
        "generation": dict(gen, outcome=outcome, reason_codes=codes),
        "accepted_generation_s": None if not latency else {
            "n": len(latency),
            "median": round(statistics.median(latency) / 1000, 1),
            "min": round(min(latency) / 1000, 1),
            "max": round(max(latency) / 1000, 1),
        },
        "release_modes": modes,
        "coverage": cover,
        "coverage_divergent": cover_div,
        "reason_availability": reasons,
        "reason_availability_divergent": reasons_div,
        "redirect_completeness": redirects,
        "diagnostics": diagnostics,
    })
    return out


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tests", type=Path, required=True, help="folder holding one folder per test")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "config" / "pipeline.yaml")
    args = parser.parse_args(argv)
    validators = load_validators()
    fraction = hdsg_decision_check.configured_min_valid_depth_fraction(args.config)
    archives = sorted(args.tests.glob("*/*/run_*.jsonl"))
    runs = [evaluate_run(path, validators, fraction) for path in archives]
    result = {"totals": totals(runs), "runs": runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    print(json.dumps(result["totals"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
