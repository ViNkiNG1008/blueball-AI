import streamlit as st
from dotenv import load_dotenv
from PIL import Image, ImageDraw
from langchain_core.messages import HumanMessage

from graph_builder import build_graph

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

st.caption("LangGraph + Groq + Tavily")

# Build the graph once per browser session and cache it in session_state.
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()

if "messages" not in st.session_state:
    st.session_state.messages = []

# Re-render the conversation so far on every rerun.
for msg in st.session_state.messages:
    role = "user" if isinstance(msg, HumanMessage) else "assistant"
    with st.chat_message(role):
        st.markdown(msg.content)

user_input = st.chat_input("Ask me anything...")

if user_input:
    st.session_state.messages.append(HumanMessage(content=user_input))
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = st.session_state.graph.invoke(
                {"messages": st.session_state.messages}
            )
            st.session_state.messages = result["messages"]
            final_answer = st.session_state.messages[-1].content
            st.markdown(final_answer)

            # Print-only, server-side check - shows up in your deployment
            # logs, not on the page, so you can still verify the loop is
            # working without exposing raw metrics to visitors.
            print(
                f"[readability={result.get('readability_score')}, "
                f"revisions={result.get('revision_count')}]"
            )

        full_answer = result.get("full_answer")
        if full_answer:
            with st.expander("See the full reasoning"):
                st.markdown(full_answer)