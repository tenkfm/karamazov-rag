"""Baseline for the global questions: the whole novel in the context.

Claude (src.generate.MODEL) gets the full text of the novel, about 660k
tokens, in the system prompt and answers evals/global_questions.jsonl
from it; an LLM judge (Opus) grades correctness against the reference
answer, as in evals/run_gen_evals.py. This shows how good an answer can
be when nothing is lost to retrieval or summaries, and what it costs.

The novel is sent with prompt caching: the first request writes the
cache, the next ones read it, so the questions run one after another.
Answers and verdicts are cached in evals/cache/; results go to
evals/results/longctx_YYYY-MM-DD_HHMM.json.

    uv run python -m evals.run_long_context
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime
from typing import Any

import anthropic

from evals.add_gold import read_jsonl
from evals.run_evals import CACHE_DIR, git_state, load_cache, results_path, save_cache
from evals.run_gen_evals import CORRECTNESS, GLOBAL_PATH, JUDGE_EFFORT, JUDGE_MODEL
from src.config import ROOT, with_retries
from src.generate import EFFORT, FALLBACK_BETA, FALLBACK_MODELS, MAX_TOKENS, MODEL, ask_claude, get_client

NOVEL_PATH = ROOT / "data" / "processed" / "karamazov_clean.md"
ANSWER_CACHE_PATH = CACHE_DIR / "long_context.json"
JUDGE_CACHE_PATH = CACHE_DIR / "long_context_judge.json"
RESULTS_PREFIX = "longctx_"

# USD per million tokens for MODEL (Sonnet 5.5): input, 5-minute cache
# write (1.25 x input), cache read, output.
PRICES = {"input": 2.00, "cache_write": 2.50, "cache_read": 0.10, "output": 10.00}

SYSTEM_PROMPT = """\
You answer questions about Fyodor Dostoyevsky's novel The Brothers \
Karamazov, in Constance Garnett's English translation, for a reader of \
the novel. Its full text follows. Answer from this text; say where things \
happen (for example, "in Book V"). Write a clear answer of one to three \
short paragraphs, at most about 250 words, in plain English."""

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}

JUDGE_PROMPT = """\
You grade the answers of a question-answering system about Fyodor \
Dostoyevsky's novel The Brothers Karamazov. You get a general question \
about the novel, a reference answer written by a person, and the \
system's answer.

correctness, compared with the reference answer:
- "correct": the answer covers the main points of the reference. It may \
word them differently, leave out minor details, or add details that do \
not contradict it.
- "partial": it covers some of the main points but misses others, or \
makes a wrong claim of some importance.
- "incorrect": its main claims contradict the reference answer, or it \
answers a different question.
- "no_answer": it gives no answer.

reason: one or two sentences."""

JUDGE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "correctness": {"type": "string", "enum": list(CORRECTNESS)},
        "reason": {"type": "string"},
    },
    "required": ["correctness", "reason"],
    "additionalProperties": False,
}

JUDGE_TEMPLATE = """\
Question: {question}

Reference answer: {reference}

System answer: {answer}"""


def key(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def ask_with_novel(novel: str, question: str) -> dict[str, Any]:
    """One request with the novel cached in the system prompt."""
    fallback = MODEL in FALLBACK_MODELS
    started = time.perf_counter()
    response = with_retries(lambda: get_client().beta.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        betas=[FALLBACK_BETA] if fallback else anthropic.omit,
        fallbacks="default" if fallback else anthropic.omit,
        system=[
            {"type": "text", "text": SYSTEM_PROMPT},
            {"type": "text", "text": novel, "cache_control": {"type": "ephemeral"}},
        ],
        output_config={"effort": EFFORT, "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA}},
        messages=[{"role": "user", "content": question}],
    ))
    seconds = round(time.perf_counter() - started, 1)
    u = response.usage
    text = next((b.text for b in response.content if b.type == "text"), "")
    stop_reason = str(response.stop_reason)
    return {
        "answer": json.loads(text)["answer"] if stop_reason not in ("refusal", "max_tokens") else None,
        "stop_reason": stop_reason,
        "seconds": seconds,
        "input_tokens": u.input_tokens,
        "cache_write_tokens": u.cache_creation_input_tokens or 0,
        "cache_read_tokens": u.cache_read_input_tokens or 0,
        "output_tokens": u.output_tokens,
    }


def cost(r: dict[str, Any]) -> float:
    return (r["input_tokens"] * PRICES["input"] + r["cache_write_tokens"] * PRICES["cache_write"]
            + r["cache_read_tokens"] * PRICES["cache_read"]
            + r["output_tokens"] * PRICES["output"]) / 1_000_000


def main() -> int:
    novel = NOVEL_PATH.read_text(encoding="utf-8")
    questions = read_jsonl(GLOBAL_PATH)
    answers = load_cache(ANSWER_CACHE_PATH)
    verdicts = load_cache(JUDGE_CACHE_PATH)
    print(f"{len(questions)} global questions, model {MODEL}, the whole novel in context")

    results: list[dict[str, Any]] = []
    try:
        for q in questions:
            a_key = key(MODEL, EFFORT, SYSTEM_PROMPT, OUTPUT_SCHEMA, novel, q["question"])
            if a_key not in answers:
                answers[a_key] = ask_with_novel(novel, q["question"])
                r = answers[a_key]
                print(f"  {q['id']}: {r['seconds']} s, cache write {r['cache_write_tokens']:,}, "
                      f"read {r['cache_read_tokens']:,}, ${cost(r):.3f}")
            r = answers[a_key]
            verdict: dict[str, Any] | None = None
            if r["answer"]:
                prompt = JUDGE_TEMPLATE.format(question=q["question"], reference=q["answer"],
                                               answer=r["answer"])
                j_key = key(JUDGE_MODEL, JUDGE_EFFORT, JUDGE_PROMPT, JUDGE_SCHEMA, prompt)
                if j_key not in verdicts:
                    verdicts[j_key] = ask_claude(prompt, JUDGE_PROMPT, JUDGE_SCHEMA,
                                                 JUDGE_EFFORT, JUDGE_MODEL)[0]
                verdict = verdicts[j_key]
            results.append({"id": q["id"], "kind": q["kind"], "question": q["question"], **r,
                            "cost_usd": round(cost(r), 4),
                            "correctness": verdict["correctness"] if verdict else None,
                            "judge_reason": verdict["reason"] if verdict else None})
    finally:
        save_cache(ANSWER_CACHE_PATH, answers)
        save_cache(JUDGE_CACHE_PATH, verdicts)

    n = len(results)
    counts = {v: sum(r["correctness"] == v for r in results) for v in CORRECTNESS}
    print("\n" + "  ".join(f"{v} {c}" for v, c in counts.items()) + f"  (n={n})")
    for r in results:
        if r["correctness"] != "correct":
            print(f"\n{r['id']} {r['correctness']}: {r['question']}\n  judge: {r['judge_reason']}")
    total_cost = sum(r["cost_usd"] for r in results)
    seconds = sorted(r["seconds"] for r in results)
    print(f"\ncost ${total_cost:.2f} in all, ${total_cost / n:.3f} per question; "
          f"time per question: median {seconds[n // 2]} s, max {seconds[-1]} s")

    now = datetime.now()
    report = {
        "created_at": now.isoformat(timespec="seconds"),
        "config": {"model": MODEL, "effort": EFFORT, "judge_model": JUDGE_MODEL,
                   "prices_per_mtok": PRICES, **git_state()},
        "metrics": {"n": n, **counts, "cost_usd": round(total_cost, 3)},
        "questions": results,
    }
    path = results_path(now, RESULTS_PREFIX)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
