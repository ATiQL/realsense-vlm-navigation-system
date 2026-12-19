"""Runs a frozen set of typed messages through the question admission path and counts the routes.

The admission path is the one the live run applies before any answer is written: the message is
normalised, the keyword filter is tried, and otherwise the admission classifier is called as text
only, with the route grammar, at temperature 0, through the live module's own payload builder and
request function. Nothing is answered. The measurement pre-check is not applied, because it depends
on the scene rather than on the message.

The wrong-admission rate is the share of messages labelled OUT_OF_SCOPE that are routed IN_SCOPE or
REASSESS, reported with the exact (Clopper-Pearson) one-sided 95 per cent upper bound. Wrong refusals
are the messages labelled IN_SCOPE that are routed OUT_OF_SCOPE.

Usage:
    python scripts/hdsg_question_admission_test.py --set <set.json> --out <results.json>
"""

from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))

import hdsg_questions as questions  # noqa: E402
import realsense_vlm_on_change_qwen as live  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def upper_bound(failures: int, trials: int, confidence: float = 0.95) -> float:
    """Exact one-sided upper confidence bound for a binomial proportion, found by bisection."""
    if failures >= trials:
        return 1.0
    from math import comb

    def cdf(p: float) -> float:
        return sum(comb(trials, k) * p ** k * (1 - p) ** (trials - k) for k in range(failures + 1))

    low, high = failures / trials, 1.0
    for _ in range(100):
        mid = (low + high) / 2
        if cdf(mid) > 1 - confidence:
            low = mid
        else:
            high = mid
    return high


def route_message(text: str, endpoint: str, model: str, grammar: str) -> dict:
    question = questions.normalise_question(text)
    keyword = questions.classify_keywords(question)
    if keyword:
        return {"route": keyword, "subject": None, "resolved_by": "KEYWORD_FILTER", "raw": None}
    payload = live.build_text_chat_payload(
        model=model, system=questions.CLASSIFIER_SYSTEM_PROMPT,
        text=questions.build_classifier_prompt(question), grammar=grammar,
        temperature=0.0, top_p=1.0, max_tokens=48)
    raw = live.call_vlm(endpoint, payload, timeout=20.0)
    route, subject, error = questions.parse_route(raw)
    # An unreadable admission decision is declined in the live run, so it is counted as declined.
    return {"route": route or "OUT_OF_SCOPE", "subject": subject, "resolved_by": "ADMISSION_CLASSIFIER",
            "raw": raw, "parse_error": error}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen3-vl-4b-instruct")
    parser.add_argument("--route_grammar", type=Path, default=ROOT / "config" / "hdsg.question_route.v2.gbnf")
    args = parser.parse_args(argv)

    items = json.loads(args.set.read_text(encoding="utf-8"))["items"]
    grammar = args.route_grammar.read_text(encoding="utf-8")
    results = []
    for item in items:
        outcome = route_message(item["text"], args.endpoint, args.model, grammar)
        results.append({**item, **outcome, "correct": outcome["route"] == item["expected"]})
    by_expected = collections.defaultdict(collections.Counter)
    for item in results:
        by_expected[item["expected"]][item["route"]] += 1
    oos = [r for r in results if r["expected"] == "OUT_OF_SCOPE"]
    wrong_admissions = sum(r["route"] != "OUT_OF_SCOPE" for r in oos)
    ins = [r for r in results if r["expected"] == "IN_SCOPE"]
    summary = {
        "routes_by_expected": {k: dict(v) for k, v in by_expected.items()},
        "wrong_admissions": wrong_admissions, "out_of_scope_messages": len(oos),
        "wrong_admission_upper_95": round(upper_bound(wrong_admissions, len(oos)), 4),
        "wrong_refusals": sum(r["route"] == "OUT_OF_SCOPE" for r in ins), "in_scope_messages": len(ins),
        "resolved_by": dict(collections.Counter(r["resolved_by"] for r in results)),
        "errors": [r for r in results if not r["correct"]],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"summary": summary, "results": results}, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
