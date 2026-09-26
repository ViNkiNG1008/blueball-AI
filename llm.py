import os
from langchain_groq import ChatGroq


def get_llm() -> ChatGroq:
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
        model="openai/gpt-oss-120b",
        streaming=True,
    )
