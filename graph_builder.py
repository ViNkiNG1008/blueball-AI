from langchain_core.messages import SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition

from state import State
from llm import get_llm
from search_tool import get_search_tool


SYSTEM_PROMPT = SystemMessage(content=(
    "You are Blueball AI, a helpful assistant focused on giving clear, "
    "direct answers. When you're unsure or the question needs current "
    "information, use the search tool rather than guessing."
))


def build_graph():
    """
    Builds and compiles the agent's state-graph.

    Flow:
      START -> chatbot -> (conditional edge) -> tools -> chatbot -> END
                                              -> END (if no tool call needed)

    The chatbot node calls the LLM. If the LLM decides it needs live
    information, it returns a "tool call" instead of a plain answer.
    `tools_condition` (built into LangGraph) checks for that and routes
    to the tools node if so, or straight to END if the model answered
    directly. After the tool runs, execution loops back to the chatbot
    node so the LLM can turn the search results into a final answer.
    """
    llm = get_llm()
    search_tool = get_search_tool()

    # Giving the LLM the tool doesn't mean it will always use it -
    # the model itself decides, per query, whether a tool call is needed.
    llm_with_tools = llm.bind_tools([search_tool])

    def chatbot_node(state: State):
        messages = [SYSTEM_PROMPT] + state["messages"]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    graph = StateGraph(State)

    graph.add_node("chatbot", chatbot_node)
    graph.add_node("tools", ToolNode([search_tool]))

    graph.add_edge(START, "chatbot")

    # Conditional edge: tools_condition inspects the chatbot node's last
    # output. If it contains a tool call -> routes to "tools".
    # If not -> routes to END.
    graph.add_conditional_edges("chatbot", tools_condition)

    # After the tool runs, always loop back to the chatbot so it can
    # synthesize the search results into a final response.
    graph.add_edge("tools", "chatbot")

    return graph.compile()