# Netra AI — LLM-Powered Chatbot with Live Web Search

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

- `state.py` — the shared state object passed between nodes (conversation
  history).
- `llm.py` — sets up the Groq-hosted LLM via `langchain_groq.ChatGroq`.
- `search_tool.py` — wraps the Tavily search API as a LangChain tool.
- `graph_builder.py` — builds the actual state-graph: nodes, edges, and the
  conditional routing logic.
- `app.py` — the Streamlit chat UI.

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
