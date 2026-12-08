from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import RemoveMessage
from langgraph.prebuilt import ToolNode
import re
import time

import textstat

from state import State
from llm import MAIN_MODEL, SIMPLIFY_MODEL, get_llm
from search_tool import get_search_tool
from rag import make_document_search_tool
from usage import usage_entry


SOLVE_SYSTEM_PROMPT = SystemMessage(content=(
    "You are the reasoning stage of an assistant. Answer the question "
    "completely and correctly - work through every part of a multi-step "
    "or multi-statement question explicitly before concluding, rather "
    "than jumping to a shortcut answer. Don't worry about brevity or "
    "simple language here; a later step handles rephrasing. If you're "
    "unsure or the question needs current information, use the search "
    "tool rather than guessing."
))

SIMPLIFY_SYSTEM_PROMPT = SystemMessage(content=(
    "You'll be given a correct, complete answer to a question. Rewrite "
    "it in plain, everyday language and short sentences - do NOT change "
    "the conclusion or add new reasoning, only rephrase it. Keep it to "
    "2-4 sentences by default, or a short list of at most 4 bullet "
    "points if steps were involved. Lead with the answer itself in the "
    "first sentence. If the answer names its sources (uploaded "
    "documents, pages or websites), keep a short mention of them at "
    "the end, like '(Source: report.pdf, page 3)'. Keep any "
    "instruction to the user accurate - for example, documents are "
    "uploaded in the sidebar, not pasted into the chat."
))

READABILITY_THRESHOLD = 70
MAX_REVISIONS = 2
# Tool rounds (web or document searches) 'solve' may use per question.
# Without a cap a model that can't find something keeps searching, and
# each extra round adds seconds plus rate-limit waits.
MAX_TOOL_ROUNDS = 3

NO_DOCUMENTS_PROMPT = SystemMessage(content=(
    "No documents are uploaded right now. If the user asks about a "
    "document, file or handbook of theirs, tell them to upload it in "
    "the sidebar first - don't search the web for it."
))

OUT_OF_SEARCHES_PROMPT = SystemMessage(content=(
    "You've used all the searches allowed for this question. Answer now "
    "with what you have. If it isn't enough, say plainly what you "
    "couldn't find."
))

# "(Source: report.pdf, page 3)" notes are left out of the readability
# score - file names and page numbers read as "hard" words and would
# trigger rewrites that can't make them any simpler.
SOURCE_NOTE = re.compile(r"\(\s*sources?\s*:[^)]*\)", re.IGNORECASE)


def documents_prompt(doc_names: list[str]) -> SystemMessage:
    """Extra instruction for 'solve', only added when the visitor has
    uploaded documents in this session."""
    return SystemMessage(content=(
        "The user has uploaded these documents: "
        + ", ".join(doc_names)
        + ". For any question that could be about them, call the "
        "search_documents tool first and base your answer on the "
        "passages it returns, naming the file (and page) you used. If "
        "the passages don't cover the question, say so plainly, then "
        "use web search only if the question needs outside information."
    ))


def count_tool_rounds(messages: list) -> int:
    """How many times 'solve' has called tools since the latest user turn."""
    count = 0
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            break
        if isinstance(m, AIMessage) and m.tool_calls:
            count += 1
    return count


def results_as_text(messages: list) -> list:
    """
    For the final answer once searches run out: the current turn's tool
    calls are replaced by their results as plain text. Groq rejects a
    call without tools if the model still tries to use one, and that's
    far less likely when no tool traffic is left in the prompt.
    """
    last_user = max(
        i for i, m in enumerate(messages) if isinstance(m, HumanMessage)
    )
    results = [
        m.content for m in messages[last_user:] if isinstance(m, ToolMessage)
    ]
    return drop_old_tool_traffic(messages[:last_user + 1]) + [
        SystemMessage(content=(
            "Search results gathered for this question:\n\n"
            + "\n\n---\n\n".join(results)
        )),
        OUT_OF_SEARCHES_PROMPT,
    ]


def drop_old_tool_traffic(messages: list) -> list:
    """
    Tool calls and their results (web results, document passages) stay
    in the history, which is resent on every turn. Only the current
    turn needs them, so earlier ones are dropped from what 'solve' sees
    to keep the prompt small. The stored history is not changed.
    """
    last_user = max(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
        default=0,
    )
    return [
        m for i, m in enumerate(messages)
        if i >= last_user
        or not (isinstance(m, ToolMessage)
                or (isinstance(m, AIMessage) and m.tool_calls))
    ]


def current_turn(messages: list) -> list:
    """The messages from the latest user question onward."""
    last_user = max(
        (i for i, m in enumerate(messages) if isinstance(m, HumanMessage)),
        default=0,
    )
    return messages[last_user:]


def tools_used(messages: list) -> list[str]:
    """Names of the tools called while answering the latest question."""
    return [
        call["name"]
        for m in current_turn(messages)
        if isinstance(m, AIMessage)
        for call in m.tool_calls
    ]


def document_sources(messages: list) -> list[str]:
    """Documents (and pages) that search_documents returned for the
    latest question - each passage starts with a '[file, page N]' label."""
    sources = []
    for m in current_turn(messages):
        if isinstance(m, ToolMessage) and m.name == "search_documents":
            for label in re.findall(r"^\[(.+?)\]$", m.content, re.MULTILINE):
                if label not in sources:
                    sources.append(label)
    return sources


def build_graph(vector_store=None, doc_names=None,
                main_model=MAIN_MODEL, simplify_model=SIMPLIFY_MODEL,
                max_retries=2):
    """
    Builds and compiles the agent's state-graph.

    Flow:
      START -> solve -> (tool call?) -> tools -> solve -> ...
                        (tools = Tavily, plus search_documents if uploaded)
                      -> (final answer) -> simplify -> simplicity_check
                                                            |
                                          passes, or out of retries -> END
                                          too complex -> request_rewrite -> simplify

    'solve' does the reasoning and never adds a final answer to the
    visible 'messages' - only to 'full_answer' - so there's nothing to
    remove when 'simplify' turns it into a short version. On a retry,
    'simplify' is the only node that ever removes a message (its own
    previous attempt), which avoids the earlier bug where two different
    nodes each tried to clean up "the last draft."

    If 'vector_store' is given (the visitor uploaded documents), a
    'search_documents' tool is added next to Tavily, and 'solve' is
    told which files exist. Without it, the graph works as before.

    'solve' runs on 'main_model'; 'simplify' only rephrases, so it can
    use a smaller 'simplify_model'. Every model call and tool run adds
    an entry to 'usage' (tokens, cost, seconds).
    """
    llm = get_llm(main_model, max_retries)
    simplify_llm = get_llm(simplify_model, max_retries)
    tools = [get_search_tool()]
    system_prompts = [SOLVE_SYSTEM_PROMPT]
    if vector_store is not None:
        tools.append(make_document_search_tool(vector_store))
        system_prompts.append(documents_prompt(doc_names or []))
    else:
        system_prompts.append(NO_DOCUMENTS_PROMPT)
    llm_with_tools = llm.bind_tools(tools)

    def solve_node(state: State):
        started = time.perf_counter()
        if count_tool_rounds(state["messages"]) >= MAX_TOOL_ROUNDS:
            # Out of searches: call the model without tools so it has to
            # answer from what it already found.
            response = llm.invoke(system_prompts + results_as_text(state["messages"]))
        else:
            messages = system_prompts + drop_old_tool_traffic(state["messages"])
            response = llm_with_tools.invoke(messages)
        usage = [usage_entry("solve", main_model, response,
                             time.perf_counter() - started)]
        if getattr(response, "tool_calls", None):
            # Tool call: this DOES need to be visible, so ToolNode and
            # the model can see it on the next turn.
            return {"messages": [response], "needs_tools": True, "usage": usage}
        # Final answer: kept private in full_answer. Never added to
        # messages - only the simplified version will be.
        return {"full_answer": response.content, "needs_tools": False,
                "usage": usage}

    tool_node = ToolNode(tools)

    def tools_node(state: State):
        started = time.perf_counter()
        result = tool_node.invoke(state)
        result["usage"] = [usage_entry("tools", None,
                                       seconds=time.perf_counter() - started)]
        return result

    def route_after_solve(state: State):
        if state.get("needs_tools"):
            return "tools"
        return "simplify"

    def simplify_node(state: State):
        full_answer = state.get("full_answer", "")
        revision_count = state.get("revision_count", 0)

        messages = [SIMPLIFY_SYSTEM_PROMPT]
        feedback = state.get("feedback")
        if feedback:
            messages.append(SystemMessage(content=feedback))
        messages.append(HumanMessage(content=full_answer))

        started = time.perf_counter()
        short_response = simplify_llm.invoke(messages)
        usage = [usage_entry("simplify", simplify_model, short_response,
                             time.perf_counter() - started)]

        update_messages = []
        if revision_count > 0:
            # A retry: remove our own previous attempt before adding the
            # new one. Nothing else ever touches this message, so it's
            # guaranteed to still be there.
            previous_attempt = state["messages"][-1]
            update_messages.append(RemoveMessage(id=previous_attempt.id))
        update_messages.append(short_response)

        return {"messages": update_messages, "feedback": None, "usage": usage}

    def simplicity_check_node(state: State):
        last_message = state["messages"][-1]
        text = SOURCE_NOTE.sub("", last_message.content).strip()
        score = textstat.flesch_reading_ease(text)
        return {"readability_score": score}

    def route_after_check(state: State):
        score = state.get("readability_score", 100)
        revision_count = state.get("revision_count", 0)
        if score >= READABILITY_THRESHOLD or revision_count >= MAX_REVISIONS:
            return "end"
        return "revise"

    def request_rewrite_node(state: State):
        score = state.get("readability_score", 0)
        revision_count = state.get("revision_count", 0)
        return {
            "feedback": (
                f"That version scored {score:.0f} on a plain-language "
                f"readability scale (aim for {READABILITY_THRESHOLD}+). "
                "Rewrite it using shorter sentences and simpler, everyday "
                "words. Keep the same conclusion - only change the phrasing."
            ),
            "revision_count": revision_count + 1,
        }

    graph = StateGraph(State)

    graph.add_node("solve", solve_node)
    graph.add_node("tools", tools_node)
    graph.add_node("simplify", simplify_node)
    graph.add_node("simplicity_check", simplicity_check_node)
    graph.add_node("request_rewrite", request_rewrite_node)

    graph.add_edge(START, "solve")

    graph.add_conditional_edges(
        "solve",
        route_after_solve,
        {"tools": "tools", "simplify": "simplify"},
    )
    graph.add_edge("tools", "solve")

    graph.add_edge("simplify", "simplicity_check")

    graph.add_conditional_edges(
        "simplicity_check",
        route_after_check,
        {"end": END, "revise": "request_rewrite"},
    )
    graph.add_edge("request_rewrite", "simplify")

    return graph.compile()