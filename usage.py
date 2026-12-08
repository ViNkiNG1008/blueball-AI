"""
Token, time and cost tracking for every model call.

Each graph node that calls the model (or runs a tool) adds one entry to
the state's 'usage' list. app.py totals them per session; the eval
runner totals them per question.
"""

# US$ per 1 million tokens: (input, output). Groq's model pages and its
# model list have shown different figures - check
# https://console.groq.com/docs/models and update these if they change.
PRICES_PER_MILLION = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
}


def call_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """Cost of one call in US$. Unknown models count as 0 so a missing
    price never breaks the app - add the model to the table instead."""
    input_price, output_price = PRICES_PER_MILLION.get(model, (0.0, 0.0))
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def usage_entry(node: str, model: str | None, response=None, seconds: float = 0.0) -> dict:
    """One record for the 'usage' list. 'response' is the AIMessage the
    model returned (its usage_metadata holds the token counts); tool
    runs pass no response and only record time."""
    meta = getattr(response, "usage_metadata", None) or {}
    input_tokens = meta.get("input_tokens", 0)
    output_tokens = meta.get("output_tokens", 0)
    return {
        "node": node,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": call_cost(model, input_tokens, output_tokens) if model else 0.0,
        "seconds": round(seconds, 3),
    }


def summarize(entries: list[dict]) -> dict:
    """Totals across usage entries: model calls, tokens, cost and time."""
    model_calls = [e for e in entries if e.get("model")]
    return {
        "llm_calls": len(model_calls),
        "input_tokens": sum(e["input_tokens"] for e in model_calls),
        "output_tokens": sum(e["output_tokens"] for e in model_calls),
        "cost_usd": sum(e["cost_usd"] for e in model_calls),
        "seconds": sum(e["seconds"] for e in entries),
    }
