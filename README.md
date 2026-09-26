# Blueball AI: Skip the Irritation

A conversational AI chatbot built with a LangGraph state-graph workflow and
Groq-hosted LLMs, delivering low-latency, context-aware responses through a
Streamlit interface.

Tavily search is wired in as a tool node, so the agent can fetch live web
results and ground its answers in current information beyond the model's
training data. Graph-based conditional routing lets the agent decide, per
query, whether to answer directly or call the search tool — and if it
searches, it loops back and synthesizes the retrieved content into a final
response.

## How it works

```
START -> chatbot node (Groq LLM)
              |
       conditional edge: did the model request a tool call?
              |
        NO -> END (direct answer)
        YES -> tools node (Tavily search) -> back to chatbot node -> END
```

A system prompt is prepended to every LLM call to set the assistant's
persona and behavior, and the full conversation history is resent on every
turn so multi-turn context (e.g. follow-up questions like "how old is he?")
works correctly.

- `state.py` — the shared state object passed between nodes (conversation
  history).
- `llm.py` — sets up the Groq-hosted LLM via `langchain_groq.ChatGroq`.
- `search_tool.py` — wraps the Tavily search API as a LangChain tool
  (basic search depth, for fast responses).
- `graph_builder.py` — builds the actual state-graph: nodes, edges, the
  conditional routing logic, and the system prompt.
- `app.py` — the Streamlit chat UI, including the circular logo rendering.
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

- The LLM model is set in `llm.py`. Groq periodically retires older model
  IDs — if you hit a `groq.NotFoundError: model does not exist`, check
  [Groq's model list](https://console.groq.com/docs/models) and update the
  `model=` value accordingly.
- Groq is inference-only — there's no fine-tuning here. Behavior is shaped
  entirely through the system prompt in `graph_builder.py`.