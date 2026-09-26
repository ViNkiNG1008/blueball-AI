from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph.message import add_messages


class State(TypedDict):
    """
    Shared state passed between every node in the graph.

    'messages' holds the full conversation so far (user turns + AI turns +
    any tool results). `add_messages` is a special reducer: instead of
    overwriting the list on every node update, it appends new messages
    onto the existing ones.
    """
    messages: Annotated[list, add_messages]
