"""
API tests. The LangGraph agent and the embedding model are replaced with
fakes, so these run in seconds, offline, and spend no API tokens.
"""
import groq
import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.messages import AIMessage, ToolMessage

import api


class FakeGraph:
    """Stands in for the compiled agent: answers every question as if it
    had searched the documents once."""

    def __init__(self, vector_store=None, doc_names=None, error=None):
        self.vector_store = vector_store
        self.doc_names = doc_names
        self.error = error
        self.inputs = []

    def invoke(self, state):
        self.inputs.append(state["messages"])
        if self.error:
            raise self.error
        call = AIMessage(content="", tool_calls=[
            {"name": "search_documents", "args": {"query": "q"}, "id": "call_1"}])
        result = ToolMessage(content="[policy.txt]\nHotels: Rs 8,000 a night.",
                             name="search_documents", tool_call_id="call_1")
        answer = AIMessage(content="Rs 8,000 a night. (Source: policy.txt)")
        return {
            "messages": state["messages"] + [call, result, answer],
            "full_answer": "The policy sets Rs 8,000 per night.",
            "usage": [{"node": "solve", "model": "openai/gpt-oss-120b",
                       "input_tokens": 100, "output_tokens": 20,
                       "cost_usd": 0.0001, "seconds": 0.5}],
        }


@pytest.fixture
def graphs(monkeypatch):
    """Every graph the API builds, newest last."""
    built = []

    def fake_build_graph(vector_store=None, doc_names=None, **kwargs):
        built.append(FakeGraph(vector_store, doc_names))
        return built[-1]

    monkeypatch.setattr(api, "build_graph", fake_build_graph)
    monkeypatch.setattr(api, "get_embeddings",
                        lambda: DeterministicFakeEmbedding(size=32))
    api._sessions.clear()
    return built


@pytest.fixture
def client(graphs):
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_chat_starts_a_session_and_returns_answer(client):
    response = client.post("/chat", json={"message": "Hotel limit?"})
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"]
    assert body["answer"] == "Rs 8,000 a night. (Source: policy.txt)"
    assert body["full_answer"] == "The policy sets Rs 8,000 per night."
    assert body["sources"] == ["policy.txt"]
    assert body["tools_used"] == ["search_documents"]
    assert body["usage"]["llm_calls"] == 1
    assert body["usage"]["input_tokens"] == 100


def test_chat_keeps_history_within_a_session(client, graphs):
    first = client.post("/chat", json={"message": "First question"}).json()
    client.post("/chat", json={"message": "Follow-up",
                               "session_id": first["session_id"]})
    second_input = graphs[-1].inputs[-1]
    assert second_input[0].content == "First question"
    assert second_input[-1].content == "Follow-up"


def test_chat_with_unknown_session_is_404(client):
    response = client.post("/chat", json={"message": "Hi", "session_id": "nope"})
    assert response.status_code == 404


def test_chat_rejects_empty_message(client):
    assert client.post("/chat", json={"message": ""}).status_code == 422


def test_upload_indexes_files_and_rebuilds_the_graph(client, graphs):
    response = client.post("/documents", files=[
        ("files", ("policy.txt", b"Hotels: Rs 8,000 a night in Mumbai.", "text/plain")),
    ])
    assert response.status_code == 200
    body = response.json()
    assert body["documents"] == ["policy.txt"]
    assert body["warnings"] == []
    latest = graphs[-1]
    assert latest.vector_store is not None
    assert latest.doc_names == ["policy.txt"]


def test_upload_skips_unsupported_and_empty_files(client, graphs):
    response = client.post("/documents", files=[
        ("files", ("notes.docx", b"binary", "application/octet-stream")),
        ("files", ("empty.txt", b"   ", "text/plain")),
    ])
    body = response.json()
    assert body["documents"] == []
    assert len(body["warnings"]) == 2
    assert graphs[-1].vector_store is None


def test_upload_to_existing_session_keeps_the_same_id(client):
    session_id = client.post("/chat", json={"message": "Hi"}).json()["session_id"]
    response = client.post("/documents", data={"session_id": session_id}, files=[
        ("files", ("policy.md", b"# Policy\nTaxis are paid at cost.", "text/markdown")),
    ])
    assert response.json()["session_id"] == session_id


def test_rate_limit_returns_503(client, graphs):
    session_id = client.post("/chat", json={"message": "Hi"}).json()["session_id"]
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    graphs[-1].error = groq.RateLimitError(
        "Rate limit reached", response=httpx.Response(429, request=request), body=None)
    response = client.post("/chat", json={"message": "Again", "session_id": session_id})
    assert response.status_code == 503
    assert "rate limit" in response.json()["detail"]


def test_delete_session(client):
    session_id = client.post("/chat", json={"message": "Hi"}).json()["session_id"]
    assert client.delete(f"/sessions/{session_id}").status_code == 204
    assert client.delete(f"/sessions/{session_id}").status_code == 404
    response = client.post("/chat", json={"message": "Hi", "session_id": session_id})
    assert response.status_code == 404


def test_oldest_sessions_are_dropped(client, monkeypatch):
    monkeypatch.setattr(api, "MAX_SESSIONS", 2)
    ids = [client.post("/chat", json={"message": "Hi"}).json()["session_id"]
           for _ in range(3)]
    assert ids[0] not in api._sessions
    assert ids[1] in api._sessions and ids[2] in api._sessions
