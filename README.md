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
  `readability_score`, `revision_count`, `feedback`).
- `llm.py` — sets up the Groq-hosted LLM via `langchain_groq.ChatGroq`.
- `rag.py` — the document pipeline: reads uploaded files (PDF via
  `pypdf`, plain text for .txt/.md), splits them into ~800-character
  passages, embeds them with `fastembed` (`BAAI/bge-small-en-v1.5`, runs
  on the CPU with no PyTorch), stores them in an in-memory vector store,
  and exposes the `search_documents` tool that returns the top 4
  passages labelled with file name and page.
- `search_tool.py` — wraps the Tavily search API as a LangChain tool
  (basic search depth, for fast responses).
- `graph_builder.py` — builds the state-graph: the solve/simplify split,
  the simplicity-check retry loop, all nodes, edges, and system prompts.
- `app.py` — the Streamlit chat UI, including the sidebar document
  uploader, the circular logo rendering, and an optional "See the full reasoning" expander showing `solve`'s
  un-simplified answer.
- `assets/` — static assets (app logo).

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

## Notes

- Uploaded documents live only in the visitor's session: nothing is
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

- The LLM model is set in `llm.py`. Groq periodically retires older model
  IDs — if you hit a `groq.NotFoundError: model does not exist`, check
  [Groq's model list](https://console.groq.com/docs/models) and update the
  `model=` value accordingly.
- Groq is inference-only — there's no fine-tuning here. Behavior is shaped
  entirely through the system prompts in `graph_builder.py`.
- The readability bar (`READABILITY_THRESHOLD`) and retry limit
  (`MAX_REVISIONS`) are constants at the top of `graph_builder.py` if you
  want to tune how strict or lenient the simplify loop is.