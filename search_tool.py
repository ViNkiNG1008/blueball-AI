import os
from langchain_community.tools.tavily_search import TavilySearchResults


def get_search_tool() -> TavilySearchResults:
    """
    Wraps the Tavily search API as a LangChain "tool" object. Once this
    is bound to the LLM (see graph_builder.py), the model can decide on
    its own to call this tool when it needs live, current information
    that isn't in its training data.
    """
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    if not tavily_api_key:
        raise ValueError(
            "TAVILY_API_KEY not set. Add it to your .env file "
            "(see .env.example)."
        )

    return TavilySearchResults(
    max_results=3,
    search_depth="basic",
    tavily_api_key=tavily_api_key,
)
