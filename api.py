"""
REST API for Blueball AI, built with FastAPI.

It runs the same LangGraph agent as the Streamlit app, so other software
(a web or mobile front end, another backend service) can use the bot
over HTTP and get JSON back.

Endpoints:
    GET    /health                   is the service up
    POST   /documents                upload files to a session
    POST   /chat                     ask a question in a session
    DELETE /sessions/{session_id}    forget a session's documents and history

A session holds one conversation: its uploaded documents (a FAISS index
in memory) and its chat history. Sessions live only in this process's
memory; the oldest are dropped once there are more than MAX_SESSIONS.

Run it:   uvicorn api:app --reload
Docs:     http://127.0.0.1:8000/docs
"""

import threading
import uuid
from collections import OrderedDict
from functools import lru_cache

import groq
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from graph_builder import build_graph, document_sources, tools_used
from rag import SUPPORTED_TYPES, FastEmbedEmbeddings, index_files
from usage import summarize

load_dotenv()

MAX_SESSIONS = 100

app = FastAPI(
    title="Blueball AI API",
    description="Ask questions in plain language, optionally about your own "
                "uploaded documents.",
    version="1.0.0",
)


class Session:
    def __init__(self):
        self.store = None          # FAISS index of uploaded documents
        self.doc_names: list[str] = []
        self.messages: list = []   # chat history, as LangChain messages
        self.graph = build_graph()


_sessions: OrderedDict[str, Session] = OrderedDict()
_lock = threading.Lock()


@lru_cache(maxsize=1)
def get_embeddings() -> FastEmbedEmbeddings:
    """Loaded once, on the first upload, and shared by all sessions."""
    return FastEmbedEmbeddings()


def get_session(session_id: str | None) -> tuple[str, Session]:
    """Returns the session, or a new one if no id is given. An unknown
    id is a 404, so a client notices its session has expired."""
    with _lock:
        if session_id is None:
            session_id = uuid.uuid4().hex
            _sessions[session_id] = Session()
            while len(_sessions) > MAX_SESSIONS:
                _sessions.popitem(last=False)  # drop the oldest
        elif session_id not in _sessions:
            raise HTTPException(404, f"Unknown session: {session_id}")
        _sessions.move_to_end(session_id)
        return session_id, _sessions[session_id]


# ---- Request and response models (these also drive the /docs page) ----

class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000,
                         examples=["What is the hotel limit for Band B in Mumbai?"])
    session_id: str | None = Field(
        default=None, description="Leave out to start a new conversation.")


class Usage(BaseModel):
    llm_calls: int
    input_tokens: int
    output_tokens: int
    cost_usd: float
    seconds: float


class ChatResponse(BaseModel):
    session_id: str
    answer: str = Field(description="The short, simplified answer.")
    full_answer: str | None = Field(description="The full reasoning behind it.")
    sources: list[str] = Field(description="Documents (and pages) the answer drew on.")
    tools_used: list[str]
    usage: Usage


class DocumentsResponse(BaseModel):
    session_id: str
    documents: list[str] = Field(description="Files indexed and ready to search.")
    warnings: list[str] = Field(description="Files that were skipped, and why.")


# ---- Endpoints ----

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/documents", response_model=DocumentsResponse)
def upload_documents(
    files: list[UploadFile] = File(description="PDF, TXT or MD files, up to 10 MB each."),
    session_id: str | None = Form(default=None),
):
    """Indexes the files for the session, replacing any it had before.
    The chat history is kept."""
    session_id, session = get_session(session_id)
    allowed = tuple(f".{t}" for t in SUPPORTED_TYPES)
    uploads, warnings = [], []
    for f in files:
        name = f.filename or "unnamed"
        if not name.lower().endswith(allowed):
            warnings.append(f"{name} is not a PDF, TXT or MD file and was skipped.")
            continue
        uploads.append((name, f.file.read()))

    store, names, index_warnings = (
        index_files(uploads, get_embeddings()) if uploads else (None, [], [])
    )
    session.store, session.doc_names = store, names
    session.graph = build_graph(vector_store=store, doc_names=names)
    return DocumentsResponse(session_id=session_id, documents=names,
                             warnings=warnings + index_warnings)


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    session_id, session = get_session(request.session_id)
    history = session.messages + [HumanMessage(content=request.message)]
    try:
        result = session.graph.invoke({"messages": history})
    except groq.RateLimitError:
        raise HTTPException(503, "The AI provider's rate limit was reached. "
                                 "Please try again in a few minutes.")
    except groq.APIError:
        raise HTTPException(502, "Couldn't reach the AI provider. Please try again.")

    session.messages = result["messages"]
    usage = summarize(result.get("usage", []))
    return ChatResponse(
        session_id=session_id,
        answer=result["messages"][-1].content,
        full_answer=result.get("full_answer"),
        sources=document_sources(result["messages"]),
        tools_used=tools_used(result["messages"]),
        usage=Usage(**usage),
    )


@app.delete("/sessions/{session_id}", status_code=204)
def delete_session(session_id: str):
    with _lock:
        if _sessions.pop(session_id, None) is None:
            raise HTTPException(404, f"Unknown session: {session_id}")
