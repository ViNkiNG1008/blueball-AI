"""Unit tests for the document pipeline, cost tracking and graph helpers."""
import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import rag
from graph_builder import (
    SOURCE_NOTE,
    count_tool_rounds,
    document_sources,
    drop_old_tool_traffic,
    tools_used,
)
from usage import call_cost, summarize, usage_entry


# ---- rag.py ----

def test_load_text_file_keeps_its_name():
    docs = rag.load_file("notes.md", b"# Title\nSome text.")
    assert len(docs) == 1
    assert docs[0].metadata == {"source": "notes.md"}


def test_load_rejects_unsupported_type():
    with pytest.raises(ValueError):
        rag.load_file("sheet.xlsx", b"data")


def test_index_files_builds_a_searchable_store():
    store, names, warnings = rag.index_files(
        [("a.txt", b"The mascot is a blue owl named Pixel."),
         ("b.txt", b"Leave policy: 27 days of paid leave.")],
        DeterministicFakeEmbedding(size=32),
    )
    assert names == ["a.txt", "b.txt"]
    assert warnings == []
    assert store.index.ntotal == 2


def test_index_files_skips_large_and_empty_files(monkeypatch):
    monkeypatch.setattr(rag, "MAX_FILE_MB", 0.00001)  # about 10 bytes
    store, names, warnings = rag.index_files(
        [("big.txt", b"x" * 100), ("small.txt", b"   ")],
        DeterministicFakeEmbedding(size=32),
    )
    assert store is None and names == []
    assert "over" in warnings[0] and "No text" in warnings[1]


def test_search_tool_labels_passages_with_their_source():
    store, _, _ = rag.index_files([("policy.txt", b"Taxis are paid at cost.")],
                                  DeterministicFakeEmbedding(size=32))
    output = rag.make_document_search_tool(store).invoke({"query": "taxi"})
    assert output.startswith("[policy.txt]\n")


# ---- usage.py ----

def test_call_cost_uses_price_per_million_tokens():
    # 1M input at $0.15 + 1M output at $0.60
    assert call_cost("openai/gpt-oss-120b", 1_000_000, 1_000_000) == pytest.approx(0.75)


def test_unknown_model_costs_nothing():
    assert call_cost("some/new-model", 1000, 1000) == 0


def test_summarize_counts_only_model_calls_but_all_time():
    response = AIMessage(content="hi", usage_metadata={
        "input_tokens": 10, "output_tokens": 5, "total_tokens": 15})
    entries = [usage_entry("solve", "openai/gpt-oss-120b", response, 1.0),
               usage_entry("tools", None, seconds=2.0)]
    totals = summarize(entries)
    assert totals["llm_calls"] == 1
    assert totals["input_tokens"] == 10 and totals["output_tokens"] == 5
    assert totals["seconds"] == 3.0


# ---- graph_builder.py helpers ----

def tool_turn(question, call_id):
    return [
        HumanMessage(content=question),
        AIMessage(content="", tool_calls=[
            {"name": "search_documents", "args": {"query": question}, "id": call_id}]),
        ToolMessage(content="[a.pdf, page 2]\ntext\n\n---\n\n[b.txt]\nmore",
                    name="search_documents", tool_call_id=call_id),
    ]


def test_old_tool_traffic_is_dropped_but_current_turn_kept():
    history = (tool_turn("first", "1") + [AIMessage(content="answer 1")]
               + tool_turn("second", "2"))
    kept = drop_old_tool_traffic(history)
    assert [m.content for m in kept if isinstance(m, HumanMessage)] == ["first", "second"]
    assert "answer 1" in [m.content for m in kept]
    tool_messages = [m for m in kept if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in tool_messages] == ["2"]


def test_tool_rounds_counted_since_latest_question():
    history = (tool_turn("first", "1") + [AIMessage(content="a")]
               + tool_turn("second", "2"))
    assert count_tool_rounds(history) == 1


def test_tools_used_and_sources_for_latest_question():
    messages = tool_turn("q", "1")
    assert tools_used(messages) == ["search_documents"]
    assert document_sources(messages) == ["a.pdf, page 2", "b.txt"]


def test_source_note_is_removed_before_readability_scoring():
    text = "Rs 900 a day. (Source: travel_policy.md, page 3)"
    assert SOURCE_NOTE.sub("", text).strip() == "Rs 900 a day."
