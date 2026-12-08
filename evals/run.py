"""
Evaluation runner: measures accuracy, latency and cost of the chatbot.

It indexes the sample documents in evals/docs, asks every question in
evals/cases.json through the real graph (same code the app runs), and
scores each answer:

- correct          an LLM judge compares the answer with the reference
- retrieval_hit    the passages search_documents returned contain the
                   evidence the answer needs
- right_tool       documents were searched when they should be, and no
                   tool ran for small talk
- latency, tokens and cost, from the graph's per-call usage records

The graph runs with the SDK's automatic retries off. A question that hits
a rate limit or a dropped connection is run again from the start after a
pause, so latency only measures attempts that ran without waiting.

Each configuration (which model runs each step) is scored separately, so
you can see what a cheaper model costs in accuracy. Results go to
evals/results/<config>.json and a comparison table to evals/RESULTS.md.

Usage (from the project folder):
    python evals/run.py                      # all configurations
    python evals/run.py --configs baseline   # just one
    python evals/run.py --limit 3            # first 3 questions, quick check
"""

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage  # noqa: E402

from graph_builder import build_graph  # noqa: E402
from llm import get_llm  # noqa: E402
from rag import FastEmbedEmbeddings, build_vector_store, load_file, split_documents  # noqa: E402
from usage import summarize, usage_entry  # noqa: E402

EVALS = ROOT / "evals"
RESULTS = EVALS / "results"

CONFIGS = {
    "baseline": {
        "main_model": "openai/gpt-oss-120b",
        "simplify_model": "openai/gpt-oss-120b",
    },
    "cheap-simplify": {
        "main_model": "openai/gpt-oss-120b",
        "simplify_model": "openai/gpt-oss-20b",
    },
}
JUDGE_MODEL = "openai/gpt-oss-120b"

JUDGE_PROMPT = """You grade a chatbot's answer against a reference answer.

Question: {question}
Reference: {reference}
Chatbot answer: {answer}

The answer is correct if it gives the same key facts and numbers as the
reference and doesn't contradict it. Extra detail that is true and
harmless is fine, and so is a source note. If the reference says the
documents don't cover the question, the answer is correct only if it
says the information isn't available and doesn't invent a specific
value or name."""


class Verdict(BaseModel):
    correct: bool = Field(description="True if the answer is correct")
    reason: str = Field(description="One short sentence explaining the grade")


def build_store():
    chunks = []
    for path in sorted((EVALS / "docs").iterdir()):
        chunks += split_documents(load_file(path.name, path.read_bytes()))
    names = sorted(p.name for p in (EVALS / "docs").iterdir())
    return build_vector_store(chunks, FastEmbedEmbeddings()), names


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


TRANSIENT_ERRORS = ("RateLimitError", "APIConnectionError", "APITimeoutError",
                    "ReadError", "ConnectError", "RemoteProtocolError")
MAX_ATTEMPTS = 4


def run_with_retries(graph, judge, case: dict) -> dict:
    """Runs a question again from the start after a rate limit or a
    dropped connection, so those waits don't count as latency."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            row = run_case(graph, judge, case)
            row["attempts"] = attempt
            return row
        except Exception as error:
            if type(error).__name__ not in TRANSIENT_ERRORS or attempt == MAX_ATTEMPTS:
                raise
            wait = 15 * attempt
            print(f"   {type(error).__name__} on {case['id']}, retrying in {wait}s")
            time.sleep(wait)


def run_case(graph, judge, case: dict) -> dict:
    started = time.perf_counter()
    result = graph.invoke({"messages": [HumanMessage(content=case["question"])]})
    latency = time.perf_counter() - started

    messages = result["messages"]
    answer = messages[-1].content
    tools_used = [
        call["name"]
        for m in messages if isinstance(m, AIMessage)
        for call in m.tool_calls
    ]
    retrieved = normalize(" ".join(
        m.content for m in messages
        if isinstance(m, ToolMessage) and m.name == "search_documents"
    ))

    if case["expected_tool"] == "none":
        right_tool = not tools_used
    else:
        right_tool = case["expected_tool"] in tools_used

    retrieval_hit = None
    if case["evidence"]:
        retrieval_hit = all(normalize(e) in retrieved for e in case["evidence"])

    judge_started = time.perf_counter()
    verdict = judge.invoke(JUDGE_PROMPT.format(
        question=case["question"], reference=case["reference"], answer=answer,
    ))
    judge_seconds = time.perf_counter() - judge_started

    usage = summarize(result.get("usage", []))
    return {
        "id": case["id"],
        "category": case["category"],
        "question": case["question"],
        "answer": answer,
        "correct": verdict["parsed"].correct if verdict["parsed"] else False,
        "judge_reason": verdict["parsed"].reason if verdict["parsed"] else "judge output unreadable",
        "retrieval_hit": retrieval_hit,
        "right_tool": right_tool,
        "tools_used": tools_used,
        "latency_s": round(latency, 2),
        "revisions": result.get("revision_count", 0) or 0,
        "usage": usage,
        "usage_by_call": result.get("usage", []),
        "judge_usage": usage_entry("judge", JUDGE_MODEL, verdict["raw"], judge_seconds),
    }


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))
    return ordered[index]


def summarize_run(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]
    hits = [r["retrieval_hit"] for r in ok if r["retrieval_hit"] is not None]
    latencies = [r["latency_s"] for r in ok]
    by_category = {}
    for r in ok:
        by_category.setdefault(r["category"], []).append(r["correct"])
    return {
        "questions": len(rows),
        "errors": len(rows) - len(ok),
        # Errors are reported separately, not counted as wrong answers.
        "accuracy": sum(r["correct"] for r in ok) / len(ok) if ok else 0,
        "retried_questions": sum(r.get("attempts", 1) > 1 for r in ok),
        "accuracy_by_category": {
            k: sum(v) / len(v) for k, v in sorted(by_category.items())
        },
        "retrieval_hit_rate": sum(hits) / len(hits) if hits else None,
        "right_tool_rate": sum(r["right_tool"] for r in ok) / len(ok) if ok else 0,
        "latency_avg_s": statistics.mean(latencies) if latencies else 0,
        "latency_p50_s": percentile(latencies, 50) if latencies else 0,
        "latency_p95_s": percentile(latencies, 95) if latencies else 0,
        "llm_calls_avg": statistics.mean(r["usage"]["llm_calls"] for r in ok) if ok else 0,
        "tokens_avg": statistics.mean(
            r["usage"]["input_tokens"] + r["usage"]["output_tokens"] for r in ok
        ) if ok else 0,
        "cost_per_question_usd": statistics.mean(r["usage"]["cost_usd"] for r in ok) if ok else 0,
        "cost_total_usd": sum(r["usage"]["cost_usd"] for r in ok),
        "judge_cost_usd": sum(r["judge_usage"]["cost_usd"] for r in ok),
        "revisions_avg": statistics.mean(r["revisions"] for r in ok) if ok else 0,
    }


def write_report(summaries: dict, runs: dict):
    def pct(x):
        return "n/a" if x is None else f"{x:.0%}"

    names = list(summaries)
    rows = [
        ("Answer accuracy", lambda s: pct(s["accuracy"])),
        ("Retrieval hit rate", lambda s: pct(s["retrieval_hit_rate"])),
        ("Right tool used", lambda s: pct(s["right_tool_rate"])),
        ("Latency avg / p95 (s)", lambda s: f"{s['latency_avg_s']:.1f} / {s['latency_p95_s']:.1f}"),
        ("LLM calls per question", lambda s: f"{s['llm_calls_avg']:.1f}"),
        ("Tokens per question", lambda s: f"{s['tokens_avg']:,.0f}"),
        ("Cost per 1,000 questions", lambda s: f"${s['cost_per_question_usd'] * 1000:.2f}"),
        ("Rewrites per answer", lambda s: f"{s['revisions_avg']:.2f}"),
        ("Questions retried after a rate limit", lambda s: str(s["retried_questions"])),
        ("Errors (left out of accuracy)", lambda s: str(s["errors"])),
    ]
    first = summaries[names[0]]
    lines = [
        "# Evaluation results",
        "",
        f"{first['questions']} questions over the sample documents in `evals/docs`, "
        "run with `python evals/run.py`. Latency is per question, end to end, "
        "on Groq's free tier; questions that hit a rate limit are rerun and only "
        "the clean attempt is timed. Answers are graded by an LLM judge "
        f"(`{JUDGE_MODEL}`) against reference answers in `evals/cases.json`; "
        "the judge's cost is not included below. Costs use the prices in `usage.py`.",
        "",
        "| Metric | " + " | ".join(f"`{n}`" for n in names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for label, fn in rows:
        lines.append(f"| {label} | " + " | ".join(fn(summaries[n]) for n in names) + " |")

    lines += ["", "Models per configuration:", ""]
    for n in names:
        c = CONFIGS[n]
        lines.append(f"- `{n}`: solve on `{c['main_model']}`, simplify on `{c['simplify_model']}`")

    lines += ["", "## Accuracy by question type", "",
              "| Type | " + " | ".join(f"`{n}`" for n in names) + " |",
              "|---|" + "---|" * len(names)]
    categories = sorted({c for s in summaries.values() for c in s["accuracy_by_category"]})
    for cat in categories:
        lines.append(f"| {cat} | " + " | ".join(
            pct(summaries[n]["accuracy_by_category"].get(cat)) for n in names) + " |")

    lines += ["", "## Failed questions", ""]
    any_failed = False
    for n in names:
        for r in runs[n]:
            if "error" in r:
                any_failed = True
                lines.append(f"- `{n}` / `{r['id']}`: error - {r['error']}")
            elif not r["correct"] or not r["right_tool"] or r["retrieval_hit"] is False:
                any_failed = True
                problems = []
                if not r["correct"]:
                    problems.append(f"wrong answer ({r['judge_reason']})")
                if not r["right_tool"]:
                    problems.append(f"tools used: {r['tools_used'] or 'none'}")
                if r["retrieval_hit"] is False:
                    problems.append("evidence not retrieved")
                lines.append(f"- `{n}` / `{r['id']}`: " + "; ".join(problems))
    if not any_failed:
        lines.append("None.")
    (EVALS / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--configs", default=",".join(CONFIGS),
                        help="comma-separated: " + ", ".join(CONFIGS))
    parser.add_argument("--limit", type=int, help="only the first N questions")
    parser.add_argument("--delay", type=float, default=2.0,
                        help="seconds to wait between questions (rate limits)")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    cases = json.loads((EVALS / "cases.json").read_text(encoding="utf-8"))[: args.limit]
    store, doc_names = build_store()
    judge = get_llm(JUDGE_MODEL).with_structured_output(Verdict, include_raw=True)
    RESULTS.mkdir(exist_ok=True)

    summaries, runs = {}, {}
    for name in args.configs.split(","):
        graph = build_graph(vector_store=store, doc_names=doc_names,
                            max_retries=0, **CONFIGS[name])
        rows = []
        print(f"\n== {name} ==")
        for case in cases:
            try:
                row = run_with_retries(graph, judge, case)
                mark = "PASS" if row["correct"] and row["right_tool"] else "FAIL"
                print(f"{mark} {case['id']:<24} {row['latency_s']:>5.1f}s "
                      f"${row['usage']['cost_usd']:.5f} tools={row['tools_used']}")
            except Exception as error:  # keep going; the error is reported
                row = {"id": case["id"], "category": case["category"],
                       "correct": False, "error": f"{type(error).__name__}: {error}"[:300]}
                print(f"ERROR {case['id']}: {row['error']}")
            rows.append(row)
            time.sleep(args.delay)

        summaries[name] = summarize_run(rows)
        runs[name] = rows
        (RESULTS / f"{name}.json").write_text(
            json.dumps({"config": CONFIGS[name], "summary": summaries[name], "cases": rows},
                       indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        s = summaries[name]
        print(f"accuracy {s['accuracy']:.0%} | retrieval {s['retrieval_hit_rate'] or 0:.0%} | "
              f"p95 {s['latency_p95_s']:.1f}s | ${s['cost_per_question_usd'] * 1000:.2f} per 1k questions")

    write_report(summaries, runs)
    print(f"\nWrote {EVALS / 'RESULTS.md'}")


if __name__ == "__main__":
    main()
