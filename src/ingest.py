"""
Knowledge-base ingestion.

Loads every .md file in knowledge-base/, parses YAML front matter, and splits
the body into chunks at '##' heading boundaries. Each chunk keeps the parent
document's metadata so retrieval/ranking can use it (status, policy_authority,
audience, supersedes/superseded_by, etc.) without re-parsing later.

We deliberately do NOT filter out non-customer / non-official / draft docs at
ingest time -- 13-support-escalation.md (internal) and 14-internal-content-
migration-notes.md (draft, policy_authority: none) still get chunked so the
system *knows they exist* for things like "is this authoritative", but the
retriever (see retrieval.py) excludes them from what can be cited as policy
authority for customers.
"""
from __future__ import annotations

import re
import glob
import os
from dataclasses import dataclass, field
from typing import Optional

import yaml

FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n(.*)$", re.DOTALL)
HEADING_RE = re.compile(r"^##\s+(.*)$", re.MULTILINE)


@dataclass
class Chunk:
    chunk_id: str
    source_file: str
    doc_id: str
    title: str
    heading: str
    text: str
    status: str
    policy_authority: str
    audience: str
    effective_date: Optional[str] = None
    last_reviewed: Optional[str] = None
    supersedes: Optional[str] = None
    superseded_by: Optional[str] = None
    superseded_date: Optional[str] = None
    customer_answering: Optional[bool] = None

    def is_authoritative_for_customers(self) -> bool:
        """Whether this chunk may be cited as current policy authority."""
        if self.customer_answering is False:
            return False
        return (
            self.status == "active"
            and self.policy_authority == "official"
            and self.audience == "customer"
        )

    def citation(self) -> str:
        return f"{self.source_file} — {self.heading}" if self.heading else self.source_file


def _parse_file(path: str) -> list[Chunk]:
    with open(path, "r", encoding="utf-8") as f:
        raw = f.read()

    m = FRONTMATTER_RE.match(raw)
    if not m:
        # No frontmatter -- treat whole file as one chunk with minimal metadata.
        meta = {}
        body = raw
    else:
        meta = yaml.safe_load(m.group(1)) or {}
        body = m.group(2)

    source_file = os.path.basename(path)
    doc_id = meta.get("document_id", source_file)
    title = meta.get("title", source_file)
    status = meta.get("status", "unknown")
    policy_authority = meta.get("policy_authority", "unknown")
    audience = meta.get("audience", "unknown")

    # Split body into sections at '##' headings. Keep the doc's H1/intro as
    # a chunk too (heading = "Overview") if there's meaningful text before
    # the first '##'.
    chunks: list[Chunk] = []
    headings = list(HEADING_RE.finditer(body))

    def make_chunk(heading: str, text: str, idx: int) -> Optional[Chunk]:
        text = text.strip()
        if not text:
            return None
        return Chunk(
            chunk_id=f"{doc_id}::{idx}",
            source_file=source_file,
            doc_id=doc_id,
            title=title,
            heading=heading,
            text=text,
            status=status,
            policy_authority=policy_authority,
            audience=audience,
            effective_date=meta.get("effective_date"),
            last_reviewed=meta.get("last_reviewed"),
            supersedes=meta.get("supersedes"),
            superseded_by=meta.get("superseded_by"),
            superseded_date=meta.get("superseded_date"),
            customer_answering=meta.get("customer_answering"),
        )

    if not headings:
        c = make_chunk("Overview", body, 0)
        if c:
            chunks.append(c)
        return chunks

    # Text before first heading (usually just the H1 title line / intro).
    pre = body[: headings[0].start()]
    pre = re.sub(r"^#\s+.*$", "", pre, flags=re.MULTILINE).strip()
    if pre:
        c = make_chunk("Overview", pre, 0)
        if c:
            chunks.append(c)

    for i, h in enumerate(headings):
        start = h.end()
        end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
        heading_text = h.group(1).strip()
        section_text = body[start:end]
        c = make_chunk(heading_text, section_text, i + 1)
        if c:
            chunks.append(c)

    return chunks


def load_knowledge_base(kb_dir: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(glob.glob(os.path.join(kb_dir, "*.md"))):
        chunks.extend(_parse_file(path))
    return chunks


if __name__ == "__main__":
    import sys
    kb = load_knowledge_base(sys.argv[1] if len(sys.argv) > 1 else "knowledge-base")
    for c in kb:
        print(f"[{c.source_file}] status={c.status} authority={c.policy_authority} :: {c.heading}")
    print(f"\nTotal chunks: {len(kb)}")
