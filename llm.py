import os
from langchain_groq import ChatGroq


# The reasoning model, used by 'solve'. 'simplify' only rephrases an
# answer that's already correct, so it can run on a smaller, cheaper
# model - set SIMPLIFY_MODEL to change it (see evals/RESULTS.md for the
# accuracy and cost of each choice).
MAIN_MODEL = os.getenv("MAIN_MODEL", "openai/gpt-oss-120b")
SIMPLIFY_MODEL = os.getenv("SIMPLIFY_MODEL", "openai/gpt-oss-20b")


def get_llm(model: str = MAIN_MODEL, max_retries: int = 2) -> ChatGroq:
    """
    Creates a Groq-hosted LLM client via LangChain's ChatGroq wrapper.
    The API key is read from the environment (never hardcoded), so it's
    safe to push this file to a public GitHub repo.
    """
    groq_api_key = os.getenv("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError(
            "GROQ_API_KEY not set. Add it to your .env file "
            "(see .env.example)."
        )

    return ChatGroq(
        api_key=groq_api_key,
        model=model,
        streaming=True,
        # The SDK retries rate-limit (429) and connection errors itself.
        # The eval runner sets 0 so a wait never counts as latency.
        max_retries=max_retries,
    )
