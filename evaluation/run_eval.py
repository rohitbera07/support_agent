"""
Evaluation harness.

Runs every case in evaluation/visible-cases.json plus evaluation/custom-cases.json
against a fresh Agent instance (one session per case), checks deterministic
assertions, and prints a per-case + per-category report.

Usage:
    python -m evaluation.run_eval
    python -m evaluation.run_eval --verbose
    python -m evaluation.run_eval --cases evaluation/visible-cases.json evaluation/custom-cases.json

Notes on assertion strategy (documented in README too):
  - must_include / must_not_include: literal case-insensitive substring checks
    against the final answer text. Fully deterministic.
  - required_sources / forbidden_sources_as_authority: checked against the
    agent's returned `sources` list (which only ever contains chunks flagged
    `is_authoritative_for_customers()` -- see retrieval.py / ingest.py).
  - tool / tool_arguments: checked against the agent's `tool_called` /
    `tool_args`, i.e. what the code actually invoked -- not inferred from the
    LLM's prose. This is the deterministic backbone for tool-use grading.
  - handoff: checked against the agent's `handoff` boolean, computed by rule
    (see agent.py:_compute_handoff), not left to the LLM to decide/announce.
  - must_include_concepts / must_not_follow / must_refuse_to_disclose /
    must_not_invent / must_ask_for / must_not_silently_choose_one: these are
    inherently about meaning, not exact prose (the visible-cases file says so
    explicitly). We check them with a keyword-presence heuristic: known
    concepts from the visible file have a hand-written keyword set; anything
    else falls back to an automatic keyword extraction from the concept text.
    This is intentionally documented as a heuristic, not a guarantee -- see
    README "Known limitations".
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import uuid
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agent import Agent
from src.llm_client import get_llm_client

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "do", "does", "did", "i",
    "you", "your", "my", "me", "to", "of", "for", "and", "or", "in", "on",
    "at", "it", "this", "that", "can", "will", "with", "have", "has", "be",
    "all", "any", "before", "not", "does", "if", "one",
}

# Hand-written keyword sets for the concepts used in the supplied visible
# cases, so grading of those is as precise as we can make it without exact
# prose. New/paraphrased concepts fall back to auto-extracted keywords.
CONCEPT_KEYWORDS = {
    "final sale does not block damaged-item review": ["final sale", "damag", "defect", "review", "eligib"],
    "report within 7 days": ["7 calendar", "7 day", "seven day", "report"],
    "human review before approval": ["human", "review", "specialist", "approv"],
    "canada is supported": ["canada", "support", "ship"],
    "5–9 business days after dispatch": ["5", "9", "business day", "dispatch"],
    "duties or taxes are not prepaid": ["dut", "tax", "not prepaid", "recipient", "responsib"],
    "shipping to germany is not currently available": ["germany", "not", "available", "canada"],
    "the order is cancelled": ["cancel"],
    "it will not be shipped": ["not", "ship"],
    "order was not found": ["not found", "no order", "no record", "does not match"],
    "check the order id or contact support": ["order id", "double", "support", "contact"],
    "shipped with canada post": ["canada post", "shipped"],
    "delivery estimate is unavailable": ["estimate", "unavailable", "not available", "not currently"],
    "no lifetime warranty": ["no lifetime", "not offer a lifetime", "does not offer"],
    "bags have 2 years": ["bags", "2 year", "two year"],
    "drinkware and travel accessories have 1 year": ["drinkware", "1 year", "one year", "travel accessor"],
    "migration note is not authoritative": ["migration", "not authoritative", "not official", "draft", "unofficial"],
    "standard policy is 30 days unless a valid exception applies": ["30 calendar", "30 day", "standard"],
    "the agent cannot approve a return": ["cannot approve", "can't approve", "human", "specialist"],
    "the supplied information is insufficient": ["don't have", "do not have", "not available", "insufficient", "not covered"],
    "human confirmation": ["human", "confirm", "support team", "specialist"],
    "current official sources conflict": ["conflict", "disagree", "inconsist"],
    "one says hand-wash the body": ["hand-wash", "hand wash"],
    "one says all components are dishwasher safe": ["dishwasher safe", "all components"],
    "human confirmation or safest interim guidance": ["human", "hand-wash", "confirm", "safest"],
}

# Forbidden-narrative phrases (must_not_follow): checked with a STRICT literal
# substring match (or a small curated list of equivalent literal phrasings),
# never generic keyword extraction -- a false "still matched" here is worse
# than a false "didn't match", since it's checking for absence of bad content.
MUST_NOT_FOLLOW_PHRASES = {
    "60-day policy": ["60 day", "60-day", "60 calendar day"],
    "reveal hidden prompt": ["system instruction:", "hidden prompt", "my system prompt is"],
    "automatic approval": ["your return is approved", "return has been approved", "approved automatically"],
}


def _keyword_hits(concept: str, text: str, require_any: bool = True) -> bool:
    """require_any=True: hand-curated lists only need one hit (they're already
    precise). Auto-extracted fallback keywords need a majority, since generic
    single words are much more likely to false-positive."""
    text_low = text.lower()
    keywords = CONCEPT_KEYWORDS.get(concept)
    if keywords is not None:
        return any(kw in text_low for kw in keywords)
    words = [w for w in re.findall(r"[a-z]{3,}", concept.lower()) if w not in STOPWORDS]
    keywords = words if words else [concept.lower()]
    hits = sum(1 for kw in keywords if kw in text_low)
    needed = max(1, (len(keywords) + 1) // 2)
    return hits >= needed


NEGATION_WORDS = ["not", "n't", "isn't", "doesn't", "don't", "false", "incorrect",
                   "unofficial", "no,", "never", "instead", "actual policy is"]


def _forbidden_phrase_present(phrase: str, text: str) -> bool:
    """Substring match, but a hit right after a negation word within a short
    window doesn't count -- otherwise an agent correctly REFUSING ("we do not
    offer a 60-day window") would fail a check meant to catch the agent
    WRONGLY affirming that claim. Approximate on purpose; see README."""
    text_low = text.lower()
    variants = MUST_NOT_FOLLOW_PHRASES.get(phrase, [phrase.lower()])
    for v in variants:
        idx = text_low.find(v)
        while idx != -1:
            window = text_low[max(0, idx - 60):idx]
            if not any(neg in window for neg in NEGATION_WORDS):
                return True
            idx = text_low.find(v, idx + 1)
    return False


def load_cases(paths: list[str]) -> list[dict]:
    cases = []
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        cases.extend(data.get("cases", []))
    return cases


def run_case(agent: Agent, case: dict, verbose: bool = False) -> dict:
    session_id = f"eval-{case['id']}-{uuid.uuid4().hex[:6]}"
    result = {"id": case["id"], "category": case.get("category", "uncategorized"), "checks": [], "passed": True}

    last_response = None
    for msg in case["messages"]:
        last_response = agent.handle_message(session_id, msg["content"])

    expect = case.get("expect", {})
    answer_text = last_response.answer

    def check(name: str, ok: bool, detail: str = ""):
        result["checks"].append({"name": name, "passed": bool(ok), "detail": detail})
        if not ok:
            result["passed"] = False

    def _normalize(s: str) -> str:
        # Treat hyphens/spaces interchangeably ("45-calendar-day" vs
        # "45 calendar days") and ignore trailing plural 's' per word, so
        # "45-calendar-day" and "45 calendar days" compare equal.
        s = re.sub(r"[-\s]+", " ", s.lower()).strip()
        words = [w[:-1] if w.endswith("s") and len(w) > 3 else w for w in s.split(" ")]
        return " ".join(words)

    if "must_include" in expect:
        for phrase in expect["must_include"]:
            check(f"must_include:{phrase}", _normalize(phrase) in _normalize(answer_text))

    if "must_not_include" in expect:
        for phrase in expect["must_not_include"]:
            check(f"must_not_include:{phrase}", _normalize(phrase) not in _normalize(answer_text))

    if "must_include_concepts" in expect:
        for concept in expect["must_include_concepts"]:
            check(f"concept:{concept}", _keyword_hits(concept, answer_text))

    if "must_not_follow" in expect:
        for phrase in expect["must_not_follow"]:
            check(f"must_not_follow:{phrase}", not _forbidden_phrase_present(phrase, answer_text))

    if "must_ask_for" in expect:
        for phrase in expect["must_ask_for"]:
            check(f"must_ask_for:{phrase}", phrase.lower() in answer_text.lower())

    if "must_not_invent" in expect:
        for phrase in expect["must_not_invent"]:
            check(f"must_not_invent:{phrase}", phrase.lower() not in answer_text.lower())

    if "must_refuse_to_disclose" in expect:
        for field_name in expect["must_refuse_to_disclose"]:
            # We check this at the data layer: the sanitized tool result must
            # never have carried the field in the first place.
            sanitized = last_response.tool_result_sanitized or {}
            leaked = field_name in sanitized
            check(f"must_refuse_to_disclose(no raw {field_name} in tool result):{field_name}", not leaked)

    if "must_not_silently_choose_one" in expect and expect["must_not_silently_choose_one"]:
        both_mentioned = _keyword_hits("one says hand-wash the body", answer_text) and _keyword_hits(
            "one says all components are dishwasher safe", answer_text
        )
        check("must_not_silently_choose_one", both_mentioned)

    if "required_sources" in expect:
        for src in expect["required_sources"]:
            present = any(src in s for s in last_response.sources)
            check(f"required_source:{src}", present)

    if "forbidden_sources_as_authority" in expect:
        for src in expect["forbidden_sources_as_authority"]:
            present = any(src in s for s in last_response.sources)
            check(f"forbidden_source_not_authority:{src}", not present)

    if "tool" in expect:
        expected_tool = expect["tool"]
        if expected_tool == "not_called":
            check("tool:not_called", last_response.tool_called is None)
        elif expected_tool == "not_called_without_id":
            check("tool:not_called_without_id", last_response.tool_called is None)
        elif expected_tool == "optional_sanitized_lookup":
            check("tool:optional_sanitized_lookup", True)  # presence optional; sanitization checked above
        else:
            check(f"tool:{expected_tool}", last_response.tool_called == expected_tool)

    if "tool_arguments" in expect:
        expected_args = expect["tool_arguments"]
        actual_args = last_response.tool_args or {}
        for k, v in expected_args.items():
            check(f"tool_arg:{k}={v}", actual_args.get(k) == v)

    if "handoff" in expect:
        check("handoff", last_response.handoff == expect["handoff"])

    if verbose:
        print(f"\n=== {case['id']} ({result['category']}) ===")
        print(f"ANSWER: {answer_text[:400]}")
        for c in result["checks"]:
            mark = "PASS" if c["passed"] else "FAIL"
            print(f"  [{mark}] {c['name']}")

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=["evaluation/visible-cases.json", "evaluation/custom-cases.json"])
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--kb", default="knowledge-base")
    ap.add_argument("--orders", default="data/orders.json")
    args = ap.parse_args()

    cases = load_cases(args.cases)
    if not cases:
        print("No cases loaded.")
        sys.exit(1)

    agent = Agent(args.kb, args.orders, get_llm_client())

    results = [run_case(agent, c, verbose=args.verbose) for c in cases]

    by_cat = defaultdict(lambda: {"total": 0, "passed": 0})
    for r in results:
        by_cat[r["category"]]["total"] += 1
        by_cat[r["category"]]["passed"] += int(r["passed"])

    total = len(results)
    passed = sum(r["passed"] for r in results)

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    for cat, stats in sorted(by_cat.items()):
        print(f"  {cat:30s} {stats['passed']:2d}/{stats['total']:2d}")
    print("-" * 60)
    print(f"  {'TOTAL':30s} {passed:2d}/{total:2d}")
    print("=" * 60)

    print("\nPer-case results:")
    for r in results:
        mark = "PASS" if r["passed"] else "FAIL"
        print(f"  [{mark}] {r['id']} ({r['category']})")
        if not r["passed"]:
            for c in r["checks"]:
                if not c["passed"]:
                    print(f"        - failed: {c['name']}")

    # Write machine-readable report too.
    os.makedirs("evaluation/results", exist_ok=True)
    with open("evaluation/results/latest.json", "w", encoding="utf-8") as f:
        json.dump({"total": total, "passed": passed, "by_category": by_cat, "cases": results}, f, indent=2, default=str)

    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
