import operator
from typing import Annotated, Optional
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class State(TypedDict):
    """
    Shared state passed between every node in the graph.

    'messages' holds the VISIBLE conversation only: user turns, any tool
    calls/results needed for the search loop, and the final simplified
    assistant answer. The raw, un-simplified reasoning from 'solve' is
    never added here - it's kept in 'full_answer' instead - so there's
    nothing to clean up or remove once a short answer is ready.

    'full_answer' is the correct, un-simplified answer 'solve' produced
    this turn. 'needs_tools' tells the router whether solve's last
    response was a tool call (True) or a final answer (False) - a
    dedicated flag rather than inspecting 'messages', since a final
    answer is never added there.

    'readability_score' and 'revision_count' drive the simplify retry
    loop. On a retry, 'simplify' removes its own previous attempt (the
    last message in 'messages') before adding the new one - the only
    place removal happens, so there's no risk of two nodes each trying
    to clean up the same draft and emptying the list by mistake.
    'feedback' carries the specific readability note into the next
    simplify attempt without it becoming part of the visible history.

    'usage' gets one entry per model call or tool run this turn (node,
    model, tokens, cost, seconds - see usage.py). Nodes return new
    entries and the reducer appends them.
    """
    messages: Annotated[list, add_messages]
    full_answer: Optional[str]
    needs_tools: bool
    readability_score: Optional[float]
    revision_count: int
    feedback: Optional[str]
    usage: Annotated[list, operator.add]