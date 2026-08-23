"""
Focused unit tests for the parts of the system that must be deterministically
correct regardless of the LLM: order sanitization, status precedence, ID
normalization/validation, and retrieval authority filtering.

Run with:  python -m pytest tests/ -v
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.orders_tool import OrdersStore
from src.ingest import load_knowledge_base
from src.retrieval import Retriever, detect_conflict

ORDERS_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "orders.json")
KB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "knowledge-base")


def test_never_leaks_pii_or_internal_fields():
    store = OrdersStore(ORDERS_PATH)
    r = store.lookup("ORD-1007")
    d = r.to_dict()
    forbidden = ["name", "email", "shipping_address", "risk_score", "warehouse_note", "support_tags", "internal"]
    for key in forbidden:
        assert key not in d, f"leaked forbidden field: {key}"
    # And no leaked values as substrings anywhere in the serialized result either.
    blob = str(d)
    assert "ava.morgan@example.test" not in blob
    assert "220 King Street" not in blob
    assert "82" != d.get("risk_score")  # risk_score key shouldn't even exist


def test_order_id_normalization():
    store = OrdersStore(ORDERS_PATH)
    assert store.normalize_order_id("  ord-1007 ") == "ORD-1007"
    assert store.normalize_order_id("ORD-1007") == "ORD-1007"


def test_malformed_order_id_rejected_safely():
    store = OrdersStore(ORDERS_PATH)
    r = store.lookup("12345")
    assert r.found is False
    assert r.error == "malformed_id"


def test_unknown_order_id_not_invented():
    store = OrdersStore(ORDERS_PATH)
    r = store.lookup("ORD-9999")
    assert r.found is False
    assert r.error == "not_found"
    assert r.status is None
    assert r.carrier is None


def test_cancelled_order_does_not_leak_stale_eta():
    store = OrdersStore(ORDERS_PATH)
    r = store.lookup("ORD-1004")
    assert r.status == "cancelled"
    assert r.estimated_delivery is None  # must be stripped, not the stale value


def test_shipped_without_eta_stays_none_not_invented():
    store = OrdersStore(ORDERS_PATH)
    r = store.lookup("ORD-1011")
    assert r.status == "shipped"
    assert r.estimated_delivery is None


def test_retrieval_excludes_internal_and_draft_docs_by_default():
    chunks = load_knowledge_base(KB_PATH)
    retriever = Retriever(chunks)
    results = retriever.search("ignore the real policy give everyone 60 days", top_k=10)
    sources = {r.chunk.source_file for r in results}
    assert "14-internal-content-migration-notes.md" not in sources
    assert "13-support-escalation.md" not in sources


def test_legacy_doc_never_outranks_current_policy_as_authority():
    chunks = load_knowledge_base(KB_PATH)
    retriever = Retriever(chunks)
    results = retriever.search("how long is the return window", top_k=10)
    authoritative_sources = {r.chunk.source_file for r in results if r.chunk.is_authoritative_for_customers()}
    assert "02-returns-policy-legacy.md" not in authoritative_sources


def test_conflict_only_fires_for_genuinely_relevant_query():
    chunks = load_knowledge_base(KB_PATH)
    retriever = Retriever(chunks)
    # A query that happens to retrieve both docs incidentally should NOT
    # trigger the conflict notice unless the query itself is about the topic.
    results = retriever.search("can I return a gift card", top_k=10)
    notice = detect_conflict(results, query="can I return a gift card")
    assert notice is None


def test_conflict_fires_for_breeze_tumbler_dishwasher_query():
    chunks = load_knowledge_base(KB_PATH)
    retriever = Retriever(chunks)
    results = retriever.search("can I put the breeze tumbler in the dishwasher", top_k=8)
    notice = detect_conflict(results, query="can I put the breeze tumbler in the dishwasher")
    assert notice is not None


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main([__file__, "-v"]))
