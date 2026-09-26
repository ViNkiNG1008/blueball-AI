from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import RemoveMessage
from langgraph.prebuilt import ToolNode
import textstat

from state import State
from llm import get_llm
from search_tool import get_search_tool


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
    "first sentence."
))

READABILITY_THRESHOLD = 70
MAX_REVISIONS = 2


def build_graph():
    """
    Builds and compiles the agent's state-graph.

    Flow:
      START -> solve -> (tool call?) -> tools -> solve -> ...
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
    """
    llm = get_llm()
    search_tool = get_search_tool()
    llm_with_tools = llm.bind_tools([search_tool])

    def solve_node(state: State):
        messages = [SOLVE_SYSTEM_PROMPT] + state["messages"]
        response = llm_with_tools.invoke(messages)
        if getattr(response, "tool_calls", None):
            # Tool call: this DOES need to be visible, so ToolNode and
            # the model can see it on the next turn.
            return {"messages": [response], "needs_tools": True}
        # Final answer: kept private in full_answer. Never added to
        # messages - only the simplified version will be.
        return {"full_answer": response.content, "needs_tools": False}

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

        short_response = llm.invoke(messages)

        update_messages = []
        if revision_count > 0:
            # A retry: remove our own previous attempt before adding the
            # new one. Nothing else ever touches this message, so it's
            # guaranteed to still be there.
            previous_attempt = state["messages"][-1]
            update_messages.append(RemoveMessage(id=previous_attempt.id))
        update_messages.append(short_response)

        return {"messages": update_messages, "feedback": None}

    def simplicity_check_node(state: State):
        last_message = state["messages"][-1]
        score = textstat.flesch_reading_ease(last_message.content)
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
    graph.add_node("tools", ToolNode([search_tool]))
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