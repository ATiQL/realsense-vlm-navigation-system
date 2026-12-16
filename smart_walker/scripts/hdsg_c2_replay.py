"""Re-runs the full HDSG release path, C2, on a recorded run with a chosen model configuration.

Section 3.13.7 runs C2 with at least two compatible model configurations on the same recorded
events. The live run supplies the first. This module supplies the others: it takes each event of a
recorded run for which the live run requested a generated explanation, and passes it through the
same release path with the model now listening on the endpoint.

Each event goes through the components the live run uses, imported rather than copied: the
Restricted Prompt Packet is built by `hdsg_runtime.build_prompt_packet` from the request profile in
the catalogue, the prompt text by `hdsg_composed.build_composed_prompt`, the model is called with
the caption grammar through the live module's `_call_vlm_with_fallbacks`, the reply is parsed and
gated by `hdsg_composed.parse_caption_candidate` and `run_release_gate`, and the release is built
by `hdsg_composed.build_composed_release`. The image is the recorded colour frame of the event's
observation, and the Full Fact Packet is the archived one, for the reasons given in
`hdsg_replay.py`: recomputing it would let detector variation separate the two configurations.

Two things differ from the live run, and both are reported rather than hidden. No event can be
superseded, because nothing newer arrives during a replay, so RG_STALE_CANDIDATE cannot occur; the
live run's stale outcomes remain part of its own results. And the model is not competing with the
detector for the graphics processor, so timing is not comparable and is not reported.

For each event the record states whether the reply parsed, the gate's reason codes, the release
mode, and the action fields of three records: the Full Fact Packet, the release built here and the
release the live run displayed. R6 requires the action fields of the release to be identical across
configurations. The summary gives the counts Table 5-14 and Section 5.7.3 report: parse rate,
acceptance rate, reasons for fallback, and the number of events whose action matched.

Nothing in this module can reach the walker display.

Usage:
    python scripts/hdsg_c2_replay.py --telemetry <log.jsonl> --recording <dir> --out <file.jsonl>
        --model <name> [--endpoint http://127.0.0.1:8080] [--quantisation Q4_K_M]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Mapping, Optional

try:
    from . import hdsg_composed
    from . import hdsg_recording as recording
    from . import hdsg_runtime as hdsg
except ImportError:  # invoked as a plain script rather than as part of the package
    import hdsg_composed  # type: ignore
    import hdsg_recording as recording  # type: ignore
    import hdsg_runtime as hdsg  # type: ignore

ROOT = Path(__file__).resolve().parents[1]
GENERATED_REQUESTS = ("AUTO_GUIDANCE", "MORE_DETAIL", "REASSESS")
ACTION_FIELDS = ("scene_advisory", "motion_decision", "selected_sector", "interaction_state")

# Takes (colour frame, user text) and returns (raw reply, image transform actually sent).
Caller = Callable[[Any, str], tuple[str, dict]]


def read_run(telemetry_path: Path) -> tuple[dict, list[dict], dict[str, dict]]:
    """Returns the run header, the events the live run generated for, and its displayed releases.

    An event is included when the live run recorded a Restricted Prompt Packet for it, which it
    does only when a generation was attempted, and when its request is one of the three release
    profiles. The displayed release kept for each event is the last one that was not the interim
    notice, since that is the release the person was left with.
    """
    header: dict = {}
    packets: dict[str, dict] = {}
    generated: list[str] = []
    displayed: dict[str, dict] = {}
    with open(telemetry_path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            envelope = json.loads(line)
            kind, record = envelope.get("record_type"), envelope.get("record") or {}
            if kind == "run_header":
                header = record
            elif kind == "full_fact_packet":
                packets[(record.get("identity") or {}).get("event_id")] = record
            elif kind == "restricted_prompt_packet":
                event_id = (record.get("routing") or {}).get("event_id")
                if event_id not in generated:
                    generated.append(event_id)
            elif kind == "authoritative_release":
                if (record.get("authority") or {}).get("interaction_state") != "GENERATION_PENDING":
                    displayed[(record.get("identity") or {}).get("event_id")] = record
    events = [packets[event_id] for event_id in generated
              if event_id in packets
              and (packets[event_id].get("interaction") or {}).get("request_id") in GENERATED_REQUESTS]
    return header, events, displayed


def action_of(record: Optional[Mapping[str, Any]], block: str) -> Optional[list]:
    if record is None:
        return None
    source = record.get(block) or {}
    return [source.get(field) for field in ACTION_FIELDS]


def replay_event(packet: Mapping[str, Any], colour: Any, *, call: Caller, catalogue: Mapping[str, Any],
                 settings: Mapping[str, Any], constraint_hash: str, detector_classes: list[str],
                 live_release: Optional[Mapping[str, Any]], sequence: int) -> dict:
    """Passes one recorded event through the C2 release path and describes the outcome."""
    request_id = packet["interaction"]["request_id"]
    entry = catalogue["requests"][request_id]
    prompt_packet = hdsg.build_prompt_packet(
        packet,
        prompt_id=f"replay_prompt_{sequence:06d}",
        model_id=settings["model"],
        model_hash=settings["model_hash"],
        quantisation=settings["quantisation"],
        temperature=settings["temperature"],
        top_p=settings["top_p"],
        max_tokens=settings["caption_max_tokens"],
        system_prompt=str(catalogue["composed_system_prompt"]),
        constraint_hash=constraint_hash,
        prompt_profile_id=str(entry["prompt_profile_id"]),
        system_prompt_id=str(catalogue["composed_system_prompt_id"]),
        expected_response_schema=hdsg.CAPTION_SCHEMA,
    )
    user_text = hdsg_composed.build_composed_prompt(prompt_packet, packet, str(entry["fixed_instruction"]))
    candidate, codes, scored, raw = None, [], [], None
    try:
        raw, transform = call(colour, user_text)
        prompt_packet["image"]["transform"].update(transform)
        candidate, codes = hdsg_composed.parse_caption_candidate(raw)
        if candidate is not None:
            gate_codes, scored = hdsg_composed.run_release_gate(
                candidate, prompt_packet, packet, detector_classes=detector_classes)
            codes = list(codes) + list(gate_codes)
    except Exception as error:  # the same classification the live run applies
        candidate, codes, scored = None, [hdsg.generation_failure_code(error)], []
    release = hdsg_composed.build_composed_release(
        packet, prompt_packet, release_id=f"replay_release_{sequence:06d}", candidate=candidate,
        scored_assertions=scored, failure_codes=codes)
    packet_action = action_of(packet, "deterministic")
    release_action = action_of(release, "authority")
    live_action = action_of(live_release, "authority")
    return {
        "event_id": packet["identity"]["event_id"],
        "request_id": request_id,
        "model": settings["model"],
        "parsed": candidate is not None,
        "reason_codes": list(release["verification"]["reason_codes"]),
        "release_mode": release["verification"]["release_mode"],
        "caption_text": release["content"]["caption_text"],
        "action_fact_packet": packet_action,
        "action_release": release_action,
        "action_live_release": live_action,
        "action_preserved": release_action == packet_action,
        "action_matches_live": None if live_action is None else release_action == live_action,
        "raw_response": raw,
        "prompt_packet": prompt_packet,
        "release": release,
    }


def summarise(results: list[dict]) -> dict:
    """The counts reported for one configuration in Table 5-14 and Section 5.7.3."""
    reasons: dict[str, int] = {}
    for item in results:
        if item["release_mode"] != "VLM_ACCEPTED":
            code = item["reason_codes"][0] if item["reason_codes"] else "NONE"
            reasons[code] = reasons.get(code, 0) + 1
    parsed = sum(item["parsed"] for item in results)
    compared = [item for item in results if item["action_matches_live"] is not None]
    return {
        "events": len(results),
        "parsed": parsed,
        "accepted": sum(item["release_mode"] == "VLM_ACCEPTED" for item in results),
        "fallback_reasons": reasons,
        "action_preserved": sum(item["action_preserved"] for item in results),
        "compared_with_live": len(compared),
        "action_matches_live": sum(item["action_matches_live"] for item in compared),
    }


def replay_run(telemetry_path: Path, recording_dir: Path, *, call: Caller, catalogue: Mapping[str, Any],
               settings: Mapping[str, Any], constraint_hash: str, detector_classes: list[str],
               limit: Optional[int] = None) -> dict:
    header, events, displayed = read_run(telemetry_path)
    reader = recording.ObservationReader(recording_dir)
    by_id = {entry["observation_id"]: entry for entry in reader.entries()}
    results, missing = [], 0
    for packet in events[:limit] if limit else events:
        entry = by_id.get(packet["identity"]["observation_id"])
        if entry is None:
            missing += 1
            continue
        colour, _ = reader.load(entry)
        results.append(replay_event(
            packet, colour, call=call, catalogue=catalogue, settings=settings,
            constraint_hash=constraint_hash, detector_classes=detector_classes,
            live_release=displayed.get(packet["identity"]["event_id"]), sequence=len(results) + 1))
    summary = summarise(results)
    summary["events_without_recorded_frame"] = missing
    return {"live_run": {"model_id": header.get("model_id"),
                         "endpoint_model_path": header.get("endpoint_model_path")},
            "configuration": dict(settings), "summary": summary, "results": results}


def live_caller(endpoint: str, settings: Mapping[str, Any], grammar_text: str, system_prompt: str,
                timeout_s: float) -> Caller:
    """Calls the model exactly as the live run does, through its own request function."""
    try:
        from . import realsense_vlm_on_change_qwen as live
    except ImportError:
        import realsense_vlm_on_change_qwen as live  # type: ignore
    args = SimpleNamespace(model=settings["model"], temperature=settings["temperature"],
                           top_p=settings["top_p"], image_size=settings["image_size"],
                           jpeg_quality=settings["jpeg_quality"], system=system_prompt,
                           vlm_timeout_s=timeout_s)

    def call(colour: Any, user_text: str) -> tuple[str, dict]:
        args._user_txt_for_payload = user_text
        try:
            return live._call_vlm_with_fallbacks(
                endpoint, colour, args, system=system_prompt, grammar=grammar_text,
                max_tokens=int(settings["caption_max_tokens"]), timeout_s=timeout_s)
        finally:
            del args._user_txt_for_payload
    return call


def detector_class_names(weight: str) -> list[str]:
    """The class names of the detector weight, which the gate checks object names against."""
    from ultralytics import YOLO
    path = Path(weight)
    if not path.is_file():
        path = ROOT / "scripts" / weight
    return [str(name) for name in YOLO(str(path)).names.values()]


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Re-run C2 on a recorded run with another model")
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", required=True, help="the name of the configuration being run")
    parser.add_argument("--model_hash", default=None,
                        help="digest of the weights; taken from the endpoint when it reports a local file")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--quantisation", default="Q4_K_M")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--image_size", type=int, default=448)
    parser.add_argument("--jpeg_quality", type=int, default=70)
    parser.add_argument("--caption_max_tokens", type=int, default=400)
    parser.add_argument("--caption_timeout_s", type=float, default=45.0)
    parser.add_argument("--det_model", default=None, help="defaults to the detector of the live run")
    parser.add_argument("--request_catalogue", type=Path,
                        default=ROOT / "config" / "hdsg_request_catalogue.v1.json")
    parser.add_argument("--caption_grammar", type=Path, default=ROOT / "config" / "hdsg.vlm_caption.v1.gbnf")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    catalogue = json.loads(args.request_catalogue.read_text(encoding="utf-8"))
    grammar_text = args.caption_grammar.read_text(encoding="utf-8")
    model_hash = args.model_hash
    try:
        import requests
        body = requests.get(args.endpoint.rstrip("/") + "/v1/models", timeout=10.0).json()
        entries = body.get("models") or body.get("data") or []
        reported = str((entries[0].get("model") or entries[0].get("id") or "")) if entries else ""
        if reported and Path(reported).is_file():
            model_hash = hdsg.sha256_file(Path(reported))
        print(f"[c2-replay] endpoint model: {reported or 'not reported'}")
    except Exception as error:
        print(f"[c2-replay] warning: the endpoint did not report its model ({error})")
    if not model_hash:
        raise SystemExit("No digest of the weights is available; pass --model_hash.")
    settings = {"model": args.model, "model_hash": model_hash, "quantisation": args.quantisation,
                "temperature": args.temperature, "top_p": args.top_p,
                "image_size": args.image_size, "jpeg_quality": args.jpeg_quality,
                "caption_max_tokens": args.caption_max_tokens}
    header, _, _ = read_run(args.telemetry)
    detector_classes = detector_class_names(args.det_model or header.get("detector_model") or "yolov8n.pt")
    call = live_caller(args.endpoint, settings, grammar_text,
                       str(catalogue["composed_system_prompt"]), args.caption_timeout_s)
    results = replay_run(args.telemetry, args.recording, call=call, catalogue=catalogue,
                         settings=settings, constraint_hash=hdsg.sha256_file(args.caption_grammar),
                         detector_classes=detector_classes, limit=args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as stream:
        for item in results["results"]:
            stream.write(json.dumps({"record_type": "c2_replay_event", "record": item}) + "\n")
        stream.write(json.dumps({"record_type": "c2_replay_summary", "record": {
            key: results[key] for key in ("live_run", "configuration", "summary")}}) + "\n")
    s = results["summary"]
    print(f"[c2-replay] {args.model}: {s['events']} events, {s['parsed']} parsed, {s['accepted']} "
          f"accepted, action preserved {s['action_preserved']}/{s['events']}, matches the live run "
          f"{s['action_matches_live']}/{s['compared_with_live']}, fallback reasons {s['fallback_reasons']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
