<p align="center">
  <img src="assets/bb.jpg" alt="Blueball AI logo" width="120" />
</p>

# Blueball AI: Skip the Irritation

A conversational AI chatbot built with a LangGraph state-graph workflow and
Groq-hosted LLMs, delivering low-latency, context-aware responses through a
Streamlit interface.

Tavily search is wired in as a tool node, so the agent can fetch live web
results and ground its answers in current information beyond the model's
training data. Visitors can also upload their own PDF, TXT or Markdown
files in the sidebar and ask questions about them (RAG): the files are
split into passages, embedded, and searched through a second tool, so
answers can quote and cite the documents. The graph is split into two stages — a **solve** stage that
reasons through the question with no length constraint, and a **simplify**
stage that rephrases that already-correct answer into short, plain
language. A readability check scores every simplified answer and sends it
back for a rewrite (up to two tries) if it's still too dense — so brevity
never comes at the cost of the reasoning stage cutting corners.

## How it works

```
START -> solve (Groq LLM, reasons fully - no brevity limit)
              |
     conditional edge: tool call requested?
       YES -> tools (Tavily search, or search_documents
                     if files were uploaded) -> back to solve
       NO  -> simplify (rephrases into short, plain language)
                    |
              simplicity_check (scores readability)
                    |
       conditional edge: passes the bar, or out of retries?
       YES -> END
       NO  -> request_rewrite -> back to simplify
```

`solve` is the only stage allowed to reason and use the search tools. It's
told explicitly to work through every part of a multi-step question before
concluding, rather than jumping to a shortcut answer. Its raw output is
never shown to the user directly — `simplify` turns it into a short,
jargon-free version, and `simplicity_check` (using the `textstat` library's
Flesch reading-ease score) verifies that version is actually easy to read
before it's shown. If it fails the check, `request_rewrite` sends it back
to `simplify` with specific feedback — never back to `solve`, so a retry
can't accidentally change what the answer says, only how it's phrased.

A system prompt is prepended to every LLM call to set the assistant's
persona and behavior, and the full conversation history is resent on every
turn so multi-turn context (e.g. follow-up questions like "how old is he?")
works correctly.

- `state.py` — the shared state passed between nodes: conversation
  history, plus the fields driving the readability loop (`full_answer`,
  `readability_score`, `revision_count`, `feedback`), and `usage`, one
  record per model call or tool run.
- `llm.py` — sets up the Groq-hosted LLMs via `langchain_groq.ChatGroq`:
  `MAIN_MODEL` for `solve`, and a smaller `SIMPLIFY_MODEL` for
  `simplify`.
- `usage.py` — token, time and cost tracking: the price table per model
  and helpers to record and total each call.
- `rag.py` — the document pipeline: reads uploaded files (PDF via
  `pypdf`, plain text for .txt/.md), splits them into ~800-character
  passages, embeds them with `fastembed` (`BAAI/bge-small-en-v1.5`, runs
  on the CPU with no PyTorch), indexes them in a FAISS vector store,
  and exposes the `search_documents` tool that returns the top 4
  passages labelled with file name and page.
- `search_tool.py` — wraps the Tavily search API as a LangChain tool
  (basic search depth, for fast responses).
- `graph_builder.py` — builds the state-graph: the solve/simplify split,
  the simplicity-check retry loop, all nodes, edges, and system prompts.
- `app.py` — the Streamlit chat UI, including the sidebar document
  uploader, the circular logo rendering, and an optional "See the full reasoning" expander showing `solve`'s
  un-simplified answer.
- `api.py` — the REST API (FastAPI): the same agent over HTTP, with
  sessions that hold each conversation's documents and history.
- `tests/` — `pytest` tests for the API and the core helpers. The model
  and embeddings are replaced with fakes, so they run offline in seconds.
- `evals/` — the evaluation suite: sample documents, test questions
  with reference answers, the runner, and the latest results.
- `assets/` — static assets (app logo).

## Usage and cost tracking

Every model call records its tokens, cost and time in the graph state
(`usage.py` has the price table). Each turn logs a line like this on the
server:

```
[readability=81.2, revisions=0, tools=['search_documents'], llm_calls=2, tokens=1630+212, cost=$0.00044, seconds=2.9]
```

The sidebar also has a collapsed "Usage this session" panel with the
running totals.

To cut cost, `simplify` runs on the smaller `gpt-oss-20b` model. It only
rephrases an answer `solve` has already worked out, so it doesn't need
the bigger model. The evaluations below measure what that saves, and
whether it costs any accuracy.

## REST API

`api.py` serves the same agent over HTTP with FastAPI, so a web or
mobile front end, or another backend service, can use it and get JSON
back. Interactive docs are at `/docs` once it's running.

| Method | Path | Does |
|---|---|---|
| `GET` | `/health` | Status check |
| `POST` | `/documents` | Upload PDF, TXT or MD files (multipart) to a session; returns the indexed files and any skipped ones |
| `POST` | `/chat` | `{"message": ..., "session_id": ...}` → the answer, full reasoning, sources, tools used, and tokens/cost |
| `DELETE` | `/sessions/{session_id}` | Forget a session's documents and history |

Leave out `session_id` to start a new session; the response returns its
id. Sessions are kept in memory (the 100 most recent). A rate limit at
the model provider returns `503` with a "try again" message.

```
curl -X POST http://127.0.0.1:8000/documents -F "files=@policy.pdf"
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" \
     -d '{"session_id": "<id from above>", "message": "What is the hotel limit in Mumbai?"}'
```

## Evaluations

`evals/run.py` asks 16 test questions over two sample policy documents
(a travel and expense policy and a corporate card FAQ for a fictional
company) through the same graph the app runs, and measures:

- **Answer accuracy**: an LLM judge compares each answer with a
  reference answer in `evals/cases.json`.
- **Retrieval hit rate**: whether the passages `search_documents`
  returned contain the evidence the answer needs.
- **Right tool used**: documents searched when they should be, no tool
  for small talk.
- **Latency, tokens and cost** per question, from the usage records.

The questions cover direct lookups, multi-step questions (for example,
an intern's hotel limit for 2 nights in Delhi), questions the documents
can't answer (the bot must say so, not invent a value) and small talk.

Each configuration (which model runs `solve` and `simplify`) is scored
separately, so the cost saving of the smaller model can be weighed
against any accuracy loss. The run writes a comparison table to
`evals/RESULTS.md` and per-question details to `evals/results/`.

## Setup

1. Clone this repo and `cd` into it.
2. Create a virtual environment and install dependencies:
```
   python -m venv venv
   venv\Scripts\activate      # Windows
   source venv/bin/activate   # macOS/Linux
   pip install -r requirements.txt
```
3. Copy `.env.example` to `.env` and fill in your own keys:
   - `GROQ_API_KEY` — from [console.groq.com](https://console.groq.com)
   - `TAVILY_API_KEY` — from [tavily.com](https://tavily.com)
4. Run it:
```
   streamlit run app.py
```
5. Run the REST API instead (docs at http://127.0.0.1:8000/docs):
```
   uvicorn api:app --reload
```
6. Run the tests (no API keys needed):
```
   pip install -r requirements-dev.txt
   pytest
```
7. Optional: run the evaluations. One full run uses about 100,000
   tokens of the 120B model, half of Groq's free daily allowance, and
   takes about 15 minutes because of the per-minute limit:
```
   python evals/run.py
```

## Notes

- Uploaded documents live only in the visitor's session (the FAISS
  index is kept in memory, not saved): nothing is
  written to disk or shared with other visitors, and they're gone when
  the tab is closed. Files over 10 MB are skipped, and scanned PDFs
  (images with no text layer) can't be read.
- The embedding model (~130 MB) is downloaded the first time someone
  uploads a file after the server starts, so that first upload takes a
  little longer. It's then cached for every visitor.
- Tool calls and tool results from earlier turns are left out of what
  `solve` sees, so document passages and web results don't pile up in
  every prompt. Chunk size, overlap and passages per search are
  constants at the top of `rag.py`.
- `solve` may run at most `MAX_TOOL_ROUNDS` (3) searches per question;
  after that it must answer from what it found. Without the cap, a
  model looking for something that isn't there keeps searching.
- The upload limit is set to 10 MB in `.streamlit/config.toml`.
- The models are set in `llm.py`, and can be overridden with the
  `MAIN_MODEL` and `SIMPLIFY_MODEL` environment variables. Groq periodically retires older model
  IDs — if you hit a `groq.NotFoundError: model does not exist`, check
  [Groq's model list](https://console.groq.com/docs/models) and update the
  model names (and their prices in `usage.py`) accordingly.
- Groq is inference-only — there's no fine-tuning here. Behavior is shaped
  entirely through the system prompts in `graph_builder.py`.
- The readability bar (`READABILITY_THRESHOLD`) and retry limit
  (`MAX_REVISIONS`) are constants at the top of `graph_builder.py` if you
  want to tune how strict or lenient the simplify loop is.