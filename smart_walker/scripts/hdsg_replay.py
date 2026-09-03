"""Replays a recorded run through the offline comparison conditions and scores it.

Chapter 5 section 5.2.2 replays each base scene under C0_VLM_ONLY, C1_GROUNDED_UNGATED and
C2_FULL_HDSG "using the same observation and intent". This module supplies that replay for the
two offline conditions.

**Why the Fact Packet comes from the archive rather than being recomputed.** Section 5.6.1 scores
the offline responses "against the same event's Full Fact Packet and deterministic oracle". The
Fact Packet recorded during the live run *is* that record: it holds the measurements, the intent,
the deterministic decision and the binding facts as they stood. Recomputing it from the recorded
frames would introduce detector nondeterminism between the condition being scored and the record
it is scored against, and would make a replay disagree with the run it is meant to reproduce.
The recording supplies the image the model sees; the archive supplies what the walker measured.

**C2 is not re-run here.** Its released output is already in the archive, produced by the live
release path under the frozen configuration. Re-running it would sample a fresh candidate from a
non-deterministic model and would not be the release the archive records.

Nothing in this module can reach the walker display, per section 5.2.3.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Optional

try:
    from . import hdsg_baselines as baselines
    from . import hdsg_recording as recording
    from . import hdsg_runtime as hdsg
except ImportError:  # invoked as a plain script rather than as part of the package
    import hdsg_baselines as baselines  # type: ignore
    import hdsg_recording as recording  # type: ignore
    import hdsg_runtime as hdsg  # type: ignore


# A responder takes (prompt, colour frame) and returns the model's raw reply. Injected rather
# than constructed here so the replay can be exercised without a model server, and so a run can
# be repeated against a different endpoint without touching this module.
Responder = Callable[[str, Any], str]


@dataclass
class ReplayEvent:
    """One archived event paired with the frame that produced it."""

    fact_packet: dict
    colour: Any
    depth_m: Any
    observation_id: str


def read_events(telemetry_path: Path) -> list[dict]:
    """Returns the Full Fact Packets from a telemetry archive, in recorded order."""
    packets: list[dict] = []
    for line in Path(telemetry_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        envelope = json.loads(line)
        if envelope.get("record_type") == "full_fact_packet":
            packets.append(envelope["record"])
    return packets


def guidance_events(packets: list[dict]) -> tuple[list[dict], dict]:
    """Returns the packets that record a guidance decision, and what was set aside.

    Section 5.2.2 replays each base scene under the matched conditions. A base scene is an event at
    which the walker decided what to do. Two kinds of archived packet are not that, and both were
    replayed until 3 September 2026:

    A typed question records the moment a question was asked. Its decision is the one already taken
    for that observation, so replaying it asks C0 and C1 to advise on a scene the walker did not
    decide at, and it scores one observation twice where a guidance packet for the same observation
    also exists.

    An event with no expressed intent has no direction to assess, and `determine_authority` returns
    no binding fact for it, so every measure over it is unscoreable. Counting such events into the
    population reports an unscoreable rate that describes the archive rather than the arms.

    Both counts are returned rather than dropped, so the population a table was computed over can
    be reconciled with the archive it came from.
    """
    kept: list[dict] = []
    set_aside = {"typed_questions": 0, "no_intent_expressed": 0}
    for packet in packets:
        interaction = packet.get("interaction") or {}
        if interaction.get("input_method") == "TYPED_QUESTION":
            set_aside["typed_questions"] += 1
            continue
        if str(interaction.get("intent") or "NONE").upper() == "NONE":
            set_aside["no_intent_expressed"] += 1
            continue
        kept.append(packet)
    return kept, set_aside


def oracle_disagreements(packets: list[dict]) -> list[dict]:
    """Returns the archived events whose recorded decision the current policy would not reach.

    Section 5.6.1 scores an offline reply against the same event's deterministic oracle, taken from
    the archive rather than recomputed, so that detector nondeterminism cannot separate a condition
    from the record it is scored against. That is right, and it has a cost this module did not
    account for: an archive produced by superseded code carries an oracle the current policy would
    not produce, and scoring against it measures the arms against a rule that no longer holds.

    The archive holds everything needed to recompute the decision, so the check is exact rather
    than a comparison of version strings. It reads the intent, the object advisory, the sectors,
    the objects and the recorded thresholds, and compares the decision the current policy reaches
    with the one recorded.

    Reproduced on the run of 22 August 2026: all five of its events record a decision taken with no
    expressed intent, which the policy of that date read as CENTRE and the current policy refuses.
    Every one disagrees.
    """
    disagreements: list[dict] = []
    for packet in packets:
        deterministic = packet.get("deterministic") or {}
        thresholds = (packet.get("configuration") or {}).get("thresholds_m") or {}
        try:
            recomputed = hdsg.determine_authority(
                (packet.get("interaction") or {}).get("intent"),
                deterministic.get("object_advisory"),
                packet["sectors"],
                objects=packet.get("objects") or [],
                previous_selected_sector=(
                    (packet.get("interaction") or {}).get("previous_selected_sector")
                ),
                sector_choice_tolerance_m=float(
                    thresholds.get("sector_choice_tolerance", 0.10)
                ),
            )
        except Exception as error:  # a packet the current runtime cannot even read is a disagreement
            disagreements.append({
                "event_id": (packet.get("identity") or {}).get("event_id"),
                "recorded": [deterministic.get("motion_decision"),
                             deterministic.get("selected_sector")],
                "recomputed": None,
                "detail": f"the current policy could not read the packet: {error}",
            })
            continue
        recorded = (deterministic.get("motion_decision"), deterministic.get("selected_sector"))
        current = (recomputed["motion_decision"], recomputed["selected_sector"])
        if recorded != current:
            disagreements.append({
                "event_id": (packet.get("identity") or {}).get("event_id"),
                "recorded": list(recorded),
                "recomputed": list(current),
                "detail": None,
            })
    return disagreements


def archive_provenance(packets: list[dict]) -> dict:
    """Returns what the archive says about how it was produced.

    Written into the results so the evidence file for a table states its own provenance, as every
    other record in this system does. The scored output carried none until 3 September 2026: it
    named neither the model that answered, nor the configuration the archive was recorded under,
    nor the code that computed the oracle it was scored against.
    """
    def distinct(reader) -> list:
        seen: list = []
        for packet in packets:
            try:
                value = reader(packet)
            except Exception:
                value = None
            if value is not None and value not in seen:
                seen.append(value)
        return seen

    return {
        "packet_schema_versions": distinct(lambda item: item.get("schema_version")),
        "configuration_hashes": distinct(
            lambda item: item["configuration"]["configuration_hash"]),
        "ontology_hashes": distinct(lambda item: item["configuration"]["ontology_hash"]),
        # `code_version` replaced `software_version` in the packet, so both are read: an archive
        # carrying the older field is exactly the kind this module has to be able to describe.
        "code_versions": distinct(
            lambda item: item["configuration"].get("code_version")
            or item["configuration"].get("software_version")),
    }


def pair_with_recording(packets: list[dict], recording_dir: Path) -> Iterator[ReplayEvent]:
    """Yields archived events that have a recorded frame, in order.

    An event whose frame is missing is skipped rather than replayed against a substitute, since
    a condition scored on a different observation is not a matched comparison.
    """
    reader = recording.ObservationReader(recording_dir)
    by_id = {entry["observation_id"]: entry for entry in reader.entries()}
    for packet in packets:
        observation_id = packet["identity"]["observation_id"]
        entry = by_id.get(observation_id)
        if entry is None:
            continue
        colour, depth_m = reader.load(entry)
        yield ReplayEvent(packet, colour, depth_m, observation_id)


def replay_event(event: ReplayEvent, condition: str, respond: Responder) -> dict:
    """Runs one offline condition over one archived event and scores the reply."""
    prompt = baselines.build_baseline_prompt(condition, event.fact_packet)
    try:
        raw = respond(prompt, event.colour)
    except Exception as error:  # a model or transport failure is an unscoreable event, not a zero
        scored = baselines.score_baseline_event(
            condition, None, event.fact_packet, parse_failure=f"responder failed: {error}"
        )
        scored["raw_response"] = None
        return scored

    response, failure = baselines.parse_baseline_response(raw)
    scored = baselines.score_baseline_event(
        condition, response, event.fact_packet, parse_failure=failure
    )
    # The raw reply is retained for the same reason the live path retains it: a rejected or
    # unreadable response is precisely the case where the text is the evidence.
    scored["raw_response"] = raw
    scored["observation_id"] = event.observation_id
    return scored


def replay_run(telemetry_path: Path, recording_dir: Path, respond: Responder,
               conditions: tuple[str, ...] = baselines.OFFLINE_CONDITIONS,
               limit: Optional[int] = None) -> dict:
    """Replays an archived run under the offline conditions and returns scored results.

    Returns the per-event scores and the per-condition summaries that populate Chapter 5
    Table 5-9 and Table 5-11.
    """
    for condition in conditions:
        if condition not in baselines.OFFLINE_CONDITIONS:
            raise ValueError(f"{condition} cannot be replayed offline")

    packets = read_events(Path(telemetry_path))
    provenance = archive_provenance(packets)
    guidance, set_aside = guidance_events(packets)
    disagreements = oracle_disagreements(guidance)
    events = list(pair_with_recording(guidance, Path(recording_dir)))
    if limit is not None:
        events = events[:limit]

    scored: dict[str, list[dict]] = {condition: [] for condition in conditions}
    for event in events:
        for condition in conditions:
            scored[condition].append(replay_event(event, condition, respond))

    return {
        "archived_events": len(packets),
        "guidance_events": len(guidance),
        "set_aside": set_aside,
        "provenance": provenance,
        # An archive whose recorded decisions the current policy would not reach cannot be scored
        # against the current scorer, and the count is reported rather than raised on, so that a
        # partial disagreement can be inspected instead of stopping the run.
        "oracle_disagreements": len(disagreements),
        "oracle_disagreement_events": disagreements[:20],
        "replayed_events": len(events),
        "skipped_without_frame": len(guidance) - len(events),
        "conditions": list(conditions),
        "scored": scored,
        "summary": {
            condition: baselines.summarise_condition(results)
            for condition, results in scored.items()
        },
    }


def write_results(results: Mapping[str, Any], output_path: Path) -> Path:
    """Writes the scored population as JSONL, with the summaries as the final record."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for condition, entries in results["scored"].items():
            for entry in entries:
                stream.write(json.dumps(
                    {"record_type": "baseline_event", "condition": condition, "record": entry},
                    separators=(",", ":"), ensure_ascii=True,
                ) + "\n")
        stream.write(json.dumps(
            {"record_type": "baseline_summary", "record": {
                "archived_events": results["archived_events"],
                "guidance_events": results.get("guidance_events"),
                "set_aside": results.get("set_aside"),
                "provenance": results.get("provenance"),
                "oracle_disagreements": results.get("oracle_disagreements"),
                "oracle_disagreement_events": results.get("oracle_disagreement_events"),
                "replayed_events": results["replayed_events"],
                "skipped_without_frame": results["skipped_without_frame"],
                "summary": results["summary"],
            }},
            separators=(",", ":"), ensure_ascii=True,
        ) + "\n")
    return output_path


def http_responder(endpoint: str, model: str, *, temperature: float = 0.2,
                   top_p: float = 0.9, max_tokens: int = 400,
                   image_size: int = 448, jpeg_quality: int = 70,
                   timeout_s: float = 60.0) -> Responder:
    """Builds a responder that calls an OpenAI-compatible endpoint.

    No grammar is attached. The offline conditions are unconstrained by definition, and
    constraining their output would make them a weaker form of C2 rather than a comparison
    against it.
    """
    import base64

    import cv2
    import requests

    session = requests.Session()

    def respond(prompt: str, colour: Any) -> str:
        height, width = colour.shape[:2]
        scale = float(image_size) / float(max(height, width))
        if scale < 1.0:
            colour = cv2.resize(
                colour, (max(1, round(width * scale)), max(1, round(height * scale))),
                interpolation=cv2.INTER_AREA,
            )
        ok, buffer = cv2.imencode(".jpg", colour, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
        if not ok:
            raise RuntimeError("could not encode the replay frame")
        encoded = base64.b64encode(buffer.tobytes()).decode("ascii")
        payload = {
            "model": model,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
                    {"type": "text", "text": prompt},
                ],
            }],
            "temperature": float(temperature),
            "top_p": float(top_p),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        reply = session.post(
            endpoint.rstrip("/") + "/v1/chat/completions", json=payload, timeout=timeout_s
        )
        if reply.status_code >= 400:
            raise RuntimeError(f"replay request failed: {reply.status_code} {reply.text[:200]}")
        return reply.json()["choices"][0]["message"]["content"]

    return respond


def main(argv: Optional[list[str]] = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="Replay a recorded HDSG run through the offline comparison conditions"
    )
    parser.add_argument("--telemetry", type=Path, required=True,
                        help="the run's JSONL archive")
    parser.add_argument("--recording", type=Path, required=True,
                        help="the run's RGB-D recording directory")
    parser.add_argument("--out", type=Path, required=True,
                        help="where to write the scored population")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen3-vl-4b-instruct")
    parser.add_argument("--conditions", nargs="+", default=list(baselines.OFFLINE_CONDITIONS),
                        choices=list(baselines.OFFLINE_CONDITIONS))
    parser.add_argument("--limit", type=int, default=None,
                        help="replay only the first N events, for a smoke run")
    args = parser.parse_args(argv)

    responder = http_responder(args.endpoint, args.model)
    results = replay_run(
        args.telemetry, args.recording, responder,
        conditions=tuple(args.conditions), limit=args.limit,
    )
    path = write_results(results, args.out)

    print(f"[replay] archived events: {results['archived_events']}, "
          f"guidance events: {results['guidance_events']}")
    print(f"[replay] set aside: {results['set_aside']['typed_questions']} typed question(s), "
          f"{results['set_aside']['no_intent_expressed']} with no intent expressed")
    print(f"[replay] replayed: {results['replayed_events']}, "
          f"skipped without a frame: {results['skipped_without_frame']}")
    if results["oracle_disagreements"]:
        # Printed rather than only written, because it invalidates every number below it.
        print(f"[replay] WARNING: {results['oracle_disagreements']} archived event(s) record a "
              f"decision the current policy would not reach. The arms are being scored against an "
              f"oracle this code does not produce.")
    for condition, summary in results["summary"].items():
        binding = summary["binding_causal_reason"]
        agreement = summary["guidance_agreement"]
        print(f"[replay] {condition}: "
              f"binding reason {binding['n']}/{binding['d']}, "
              f"guidance agreement {agreement['n']}/{agreement['d']}, "
              f"parse failures {summary['parse_failures']}")
    print(f"[replay] written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
