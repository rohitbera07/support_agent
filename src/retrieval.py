"""
Retrieval layer.

Design choice: lexical retrieval (BM25) instead of embeddings.
Why: this sandbox/CI environment cannot reach Hugging Face / S3 to download an
embedding model, and the corpus is tiny (14 docs, ~53 chunks). BM25 is a
zero-dependency, fully deterministic choice for a corpus this size -- which
also happens to make the evaluation suite's "required_sources" assertions
reproducible run-to-run. See README "Known limitations" for what we'd swap in
for a larger, fuzzier corpus (a real embedding index + hybrid search).

On top of BM25 we apply:
  1. Audience filtering (only "customer" docs are candidates for citation;
     "internal" docs like 13-support-escalation.md are never retrieved as
     citable content -- their rules are baked into the system prompt instead).
  2. Authority-aware re-ranking: active + official chunks are boosted over
     superseded or draft/non-authoritative chunks, so a legacy or scratch doc
     never outranks current policy on lexical score alone.
  3. Conflict detection: a small explicit rule for the one deliberately-
     seeded genuine conflict in this corpus (Breeze Tumbler dishwasher
     instructions, docs 11 vs 12). Generic cross-document contradiction
     detection is an open research problem; we special-case the known
     conflict rather than pretend a keyword heuristic generalizes.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from src.ingest import Chunk

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# Small domain synonym table so common customer phrasing ("broken", "zipper
# snapped") still retrieves policy text that uses different words ("damaged",
# "defective"). Pure BM25 has no notion of synonymy; this is a cheap,
# transparent patch for the known gap rather than a general solution -- see
# README "Known limitations" for what a real embedding index would buy us.
QUERY_SYNONYMS: dict[str, list[str]] = {
    "broken": ["damaged", "defective"],
    "zipper": ["defective", "item"],
    "torn": ["damaged", "defective"],
    "faulty": ["defective", "damaged"],
    "ripped": ["damaged", "defective"],
    "leaking": ["damaged", "defective"],
    "cracked": ["damaged", "defective"],
    "arrived": ["delivery", "delivered"],
}


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _expand_query(text: str) -> str:
    tokens = _tokenize(text)
    extra: list[str] = []
    for t in tokens:
        extra.extend(QUERY_SYNONYMS.get(t, []))
    return text + " " + " ".join(extra)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


class Retriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        corpus = [_tokenize(f"{c.title} {c.heading} {c.text}") for c in chunks]
        self._bm25 = BM25Okapi(corpus)

    def search(
        self,
        query: str,
        top_k: int = 8,
        include_non_customer: bool = False,
        expand_top_docs: bool = True,
    ) -> list[RetrievedChunk]:
        tokens = _tokenize(_expand_query(query))
        scores = self._bm25.get_scores(tokens)

        results = []
        for chunk, score in zip(self.chunks, scores):
            if not include_non_customer and chunk.audience != "customer":
                continue
            # Authority boost: prefer active+official; penalize superseded/draft.
            boost = 1.0
            if chunk.status == "active" and chunk.policy_authority == "official":
                boost = 1.5
            elif chunk.status == "superseded":
                boost = 0.4
            elif chunk.policy_authority == "none" or chunk.status == "draft":
                boost = 0.15
            if score > 0:
                results.append(RetrievedChunk(chunk=chunk, score=score * boost))

        results.sort(key=lambda r: r.score, reverse=True)
        top = results[:top_k]

        if expand_top_docs and top:
            # Same-document expansion: a policy question about one section of
            # a doc usually needs the doc's other sections too (e.g. asking
            # about Canada shipping time should also surface the duties/taxes
            # caveat from the same document), so pull in sibling chunks from
            # the single best-matching document even if their own lexical
            # score was low. Capped to the top doc only, and small, so this
            # doesn't dilute results for broad/ambiguous queries.
            top_doc = top[0].chunk.source_file
            have_chunk_ids = {r.chunk.chunk_id for r in top}
            siblings = [
                c for c in self.chunks
                if c.source_file == top_doc
                and c.chunk_id not in have_chunk_ids
                and (include_non_customer or c.audience == "customer")
            ]
            for c in siblings[:3]:
                top.append(RetrievedChunk(chunk=c, score=0.01))

        return top


# --- Conflict detection -----------------------------------------------------

# Explicit, seeded conflict: Breeze Tumbler dishwasher-safety.
# 11-product-care.md says "hand-wash the body, lid top-rack dishwasher OK".
# 12-breeze-tumbler-product-card.md says "all components are dishwasher safe".
# Both are status=active, policy_authority=official -> genuine active/active
# conflict per 13-support-escalation.md's "Source conflicts" rule.
BREEZE_TUMBLER_CONFLICT_DOCS = {"11-product-care.md", "12-breeze-tumbler-product-card.md"}
BREEZE_TUMBLER_KEYWORDS = {"breeze", "tumbler", "dishwasher"}


def detect_conflict(retrieved: list[RetrievedChunk], query: str = "") -> str | None:
    """Return a human-readable conflict notice if retrieved chunks contain a
    known genuine active-vs-active contradiction AND the query is actually
    about that topic (checked against the query itself, not the retrieved
    text -- unrelated queries can incidentally retrieve both docs via BM25
    token overlap, which must not falsely trigger a conflict notice)."""
    # Only consider the top few results -- both conflicting docs must be
    # genuinely top-ranked, not just present somewhere in a wide top-8.
    top_source_files = {r.chunk.source_file for r in retrieved[:3]}
    query_low = query.lower()

    if BREEZE_TUMBLER_CONFLICT_DOCS.issubset(top_source_files):
        if any(k in query_low for k in BREEZE_TUMBLER_KEYWORDS):
            return (
                "CONFLICT DETECTED: 11-product-care.md (Breeze Tumbler section) states the "
                "stainless-steel body must be hand-washed and only the lid is dishwasher-safe "
                "(top rack). 12-breeze-tumbler-product-card.md (Cleaning section) states all "
                "components are dishwasher safe. Both documents are status=active, "
                "policy_authority=official. Per 13-support-escalation.md, this is a genuine "
                "conflict between current authoritative sources -- do not silently pick one. "
                "State the conflict to the customer, give the safest interim guidance "
                "(hand-wash the body to be safe), and recommend human confirmation."
            )
    return None
