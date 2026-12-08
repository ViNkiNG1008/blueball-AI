import groq
import streamlit as st
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from langchain_core.messages import AIMessage, HumanMessage

from graph_builder import build_graph
from rag import (
    MAX_CHUNKS,
    MAX_FILE_MB,
    SUPPORTED_TYPES,
    FastEmbedEmbeddings,
    build_vector_store,
    load_file,
    split_documents,
)
from usage import summarize

load_dotenv()  # loads GROQ_API_KEY / TAVILY_API_KEY from a local .env file


def load_logo(path: str, size: int = 120) -> Image.Image:
    """Center-crops an image to a square and masks it into a circle,
    so any source photo renders as a clean round logo."""
    img = Image.open(path).convert("RGBA")
    w, h = img.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    img = img.crop((left, top, left + side, top + side)).resize((size, size))

    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((0, 0, size, size), fill=255)
    img.putalpha(mask)
    return img


logo = load_logo("assets/bb.jpg", size=120)

st.set_page_config(page_title="Blueball AI", page_icon=logo)

col1, col2 = st.columns([1, 8])
with col1:
    st.image(logo, width=60)
with col2:
    st.title("Blueball AI: Skip the Irritation")

st.caption("LangGraph + Groq + Tavily + RAG")


@st.cache_resource(show_spinner="Loading the embedding model...")
def get_embeddings() -> FastEmbedEmbeddings:
    """Loaded once per server and shared by every visitor - only the
    vector stores are per session."""
    return FastEmbedEmbeddings()


def index_files(files) -> tuple:
    """Reads, chunks and embeds the uploaded files. Returns the vector
    store (or None), the names that were indexed, and any warnings."""
    chunks, names, warnings = [], [], []
    for f in files:
        if f.size > MAX_FILE_MB * 1024 * 1024:
            warnings.append(f"{f.name} is over {MAX_FILE_MB} MB and was skipped.")
            continue
        try:
            documents = load_file(f.name, f.getvalue())
        except Exception as error:
            warnings.append(f"Couldn't read {f.name}: {error}")
            continue
        if not documents:
            warnings.append(
                f"No text found in {f.name} (a scanned PDF has no text to read)."
            )
            continue
        chunks.extend(split_documents(documents))
        names.append(f.name)

    if len(chunks) > MAX_CHUNKS:
        warnings.append(
            f"The documents are long, so only the first {MAX_CHUNKS} "
            "passages were indexed."
        )
        chunks = chunks[:MAX_CHUNKS]

    store = build_vector_store(chunks, get_embeddings()) if chunks else None
    return store, names, warnings


if "messages" not in st.session_state:
    st.session_state.messages = []
if "usage" not in st.session_state:
    st.session_state.usage = []  # every model call this session
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0
if "doc_key" not in st.session_state:
    st.session_state.doc_key = ()
    st.session_state.doc_names = []
    st.session_state.doc_warnings = []

with st.sidebar:
    st.header("Your documents")
    uploaded = st.file_uploader(
        f"Upload PDF, TXT or MD files (up to {MAX_FILE_MB} MB each) "
        "and ask questions about them.",
        type=SUPPORTED_TYPES,
        accept_multiple_files=True,
        key=f"uploader_{st.session_state.uploader_key}",
    )

    # Re-index (and rebuild the graph) only when the set of files changes.
    doc_key = tuple((f.name, f.size) for f in uploaded or [])
    if doc_key != st.session_state.doc_key or "graph" not in st.session_state:
        store = None
        names, warnings = [], []
        if doc_key:
            with st.spinner("Indexing your documents..."):
                store, names, warnings = index_files(uploaded)
        st.session_state.graph = build_graph(vector_store=store, doc_names=names)
        st.session_state.doc_key = doc_key
        st.session_state.doc_names = names
        st.session_state.doc_warnings = warnings

    for warning in st.session_state.doc_warnings:
        st.warning(warning)
    if st.session_state.doc_names:
        st.success("Ready to answer from: " + ", ".join(st.session_state.doc_names))
        if st.button("Clear documents"):
            # A new widget key empties the uploader on the next rerun.
            st.session_state.uploader_key += 1
            st.rerun()


def is_visible(msg) -> bool:
    """Only user turns and final assistant answers are shown. Tool calls
    and tool results (web results, document passages) stay in the
    history for the model but aren't chat bubbles."""
    if isinstance(msg, HumanMessage):
        return True
    return isinstance(msg, AIMessage) and not msg.tool_calls and bool(msg.content)


# Re-render the conversation so far on every rerun.
for msg in st.session_state.messages:
    if not is_visible(msg):
        continue
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

user_input = st.chat_input("Ask me anything...")

if user_input:
    st.session_state.messages.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        result = None
        with st.spinner("Thinking..."):
            try:
                result = st.session_state.graph.invoke(
                    {"messages": st.session_state.messages}
                )
            except groq.RateLimitError as error:
                # Free-tier token limits: say so plainly instead of
                # showing visitors a traceback. Details go to the logs.
                print(f"[rate limit] {error}", flush=True)
                st.session_state.messages.pop()  # let them ask again
                st.warning(
                    "Blueball AI has reached its usage limit with the AI "
                    "provider for now. Please try again in a few minutes."
                )
            except groq.APIError as error:
                print(f"[groq error] {error}", flush=True)
                st.session_state.messages.pop()
                st.error("Couldn't reach the AI service. Please try again.")

        if result is not None:
            st.session_state.messages = result["messages"]
            final_answer = st.session_state.messages[-1].content
            st.markdown(final_answer)

            # Print-only, server-side check - shows up in your deployment
            # logs, not on the page, so you can still verify the loop is
            # working without exposing raw metrics to visitors.
            turn_start = max(
                i for i, m in enumerate(result["messages"])
                if isinstance(m, HumanMessage)
            )
            tools_used = [
                call["name"]
                for m in result["messages"][turn_start:]
                if isinstance(m, AIMessage)
                for call in m.tool_calls
            ]
            turn_usage = summarize(result.get("usage", []))
            st.session_state.usage += result.get("usage", [])
            print(
                f"[readability={result.get('readability_score')}, "
                f"revisions={result.get('revision_count')}, "
                f"tools={tools_used}, "
                f"llm_calls={turn_usage['llm_calls']}, "
                f"tokens={turn_usage['input_tokens']}+{turn_usage['output_tokens']}, "
                f"cost=${turn_usage['cost_usd']:.5f}, "
                f"seconds={turn_usage['seconds']:.1f}]",
                flush=True,
            )

            full_answer = result.get("full_answer")
            if full_answer:
                with st.expander("See the full reasoning"):
                    st.markdown(full_answer)

# Session usage, collapsed at the bottom of the sidebar. Drawn last so it
# includes the turn that just ran.
if st.session_state.usage:
    totals = summarize(st.session_state.usage)
    with st.sidebar.expander("Usage this session"):
        st.markdown(
            f"- Model calls: {totals['llm_calls']}\n"
            f"- Tokens: {totals['input_tokens']:,} in, "
            f"{totals['output_tokens']:,} out\n"
            f"- Estimated cost: ${totals['cost_usd']:.4f}\n"
            f"- Model and search time: {totals['seconds']:.1f} s"
        )
