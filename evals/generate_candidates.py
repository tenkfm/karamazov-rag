"""Generate candidate retrieval-eval questions with Claude.

Samples chunks from the chunks table, asks Claude for one question per
chunk whose answer is in that chunk, checks the quote, computes
gold_chunk_ids and writes evals/candidates.jsonl (source="generated").

Candidates are for review: copy the good ones into evals/questions.jsonl.

    uv run python -m evals.generate_candidates
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import anthropic
import psycopg

from evals.add_gold import find_gold, load_chunk_texts, normalize, write_jsonl
from src.config import DATABASE_URL, ROOT, with_retries

OUT_PATH = ROOT / "evals" / "candidates.jsonl"

N_CANDIDATES = 60
SEED = 42
MIN_CHUNK_TOKENS = 200  # only chunks longer than this
SECTIONS = ("Part I", "Part II", "Part III", "Part IV", "Epilogue")
TYPES = ("keyword", "paraphrase")  # generated types, assigned in equal shares

MODEL = "claude-sonnet-5-5"
EFFORT = "medium"
MAX_TOKENS = 8000
FALLBACK_BETA = "server-side-fallback-2026-07-01"
WORKERS = 4  # parallel Claude requests

QUOTE_MIN_WORDS = 5
QUOTE_MAX_WORDS = 25

SYSTEM_PROMPT = """\
You write evaluation questions for a search system over Fyodor Dostoyevsky's \
novel The Brothers Karamazov, in Constance Garnett's English translation. \
The search system splits the whole novel into passages of about 500 tokens \
and must find the passage that answers a question. You are shown one \
passage and write one question that this passage answers. The questions \
measure whether search finds the right passage, so they must sound like \
what a reader of the novel would ask, not like text copied from the page."""

TYPE_RULES = {
    "keyword": """\
Type "keyword": you may use character names and other proper nouns from \
the passage. Every other word must be your own: do not reuse the \
passage's rare words or distinctive phrases.""",
    "paraphrase": """\
Type "paraphrase": do not reuse the passage's rare words, distinctive \
phrases or proper nouns. Refer to characters by their role or a short \
description (for example "the youngest Karamazov brother", "the elder at \
the monastery") so the question stays unambiguous without their names.""",
}

USER_TEMPLATE = """\
<passage location="{path}">
{text}
</passage>

Write one question of type "{qtype}" about this passage.

Requirements:
1. The question has one clear, specific answer, and that answer is stated \
in this passage. Avoid questions the novel answers in many places (such as \
who someone's father is); ask about something particular to this passage.
2. The question stands on its own: never mention "the passage", "the text" \
or "this chapter".
3. {type_rule}
4. "answer" is the short reference answer: a few words or one sentence.
5. "quote" is the exact sentence or phrase from the passage that states the \
answer, copied character for character (keep its punctuation, curly quotes \
and _underscores_), {min_words} to {max_words} words long, from one place \
in the passage without ellipses.
6. "type" is "{qtype}".{feedback}"""

RETRY_FEEDBACK = """

Your previous attempt was rejected: {reason} Write a new question and quote \
that meet every requirement."""

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "type": {"type": "string", "enum": list(TYPES)},
        "answer": {"type": "string"},
        "quote": {"type": "string"},
    },
    "required": ["question", "type", "answer", "quote"],
    "additionalProperties": False,
}

Chunk = dict[str, Any]


@dataclass
class Outcome:
    chunk: Chunk
    qtype: str
    candidate: dict[str, str] | None = None
    skip_reason: str | None = None
    attempts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0


# --- step 1: sample chunks -------------------------------------------------


def sample_chunks() -> list[tuple[Chunk, str]]:
    """N_CANDIDATES chunks, equal per section, each with an assigned type."""
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute(
            "SELECT id, part, path, text FROM chunks WHERE n_tokens > %s ORDER BY id",
            (MIN_CHUNK_TOKENS,),
        ).fetchall()
    by_section: dict[str, list[Chunk]] = {s: [] for s in SECTIONS}
    for chunk_id, part, path, text in rows:
        by_section[part].append({"id": chunk_id, "path": path, "text": text})

    rng = random.Random(SEED)
    per_section = N_CANDIDATES // len(SECTIONS)
    picked: list[tuple[Chunk, str]] = []
    for section in SECTIONS:
        chunks = rng.sample(by_section[section], per_section)
        types = [TYPES[i % len(TYPES)] for i in range(per_section)]
        rng.shuffle(types)
        picked.extend(zip(chunks, types))
    return picked


# --- step 2: ask Claude ------------------------------------------------------


def ask_claude(
    client: anthropic.Anthropic, chunk: Chunk, qtype: str, feedback: str
) -> tuple[dict[str, str] | None, str | None, int, int]:
    """One request. Returns (candidate, refusal_reason, input_tokens, output_tokens)."""
    prompt = USER_TEMPLATE.format(
        path=chunk["path"],
        text=chunk["text"],
        qtype=qtype,
        type_rule=TYPE_RULES[qtype],
        min_words=QUOTE_MIN_WORDS,
        max_words=QUOTE_MAX_WORDS,
        feedback=feedback,
    )
    response = with_retries(
        lambda: client.beta.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            system=SYSTEM_PROMPT,
            output_config={
                "effort": EFFORT,
                "format": {"type": "json_schema", "schema": OUTPUT_SCHEMA},
            },
            messages=[{"role": "user", "content": prompt}],
        )
    )
    usage = response.usage
    tokens = (usage.input_tokens, usage.output_tokens)
    if response.stop_reason == "refusal":
        return None, "refusal", *tokens
    if response.stop_reason == "max_tokens":
        return None, "max_tokens", *tokens
    text = next((b.text for b in response.content if b.type == "text"), "")
    return json.loads(text), None, *tokens


def validate(candidate: dict[str, str], chunk: Chunk) -> str | None:
    """Reason the candidate is rejected, or None if it is fine."""
    quote = candidate["quote"]
    if normalize(quote) not in normalize(chunk["text"]):
        return f"the quote {quote!r} is not an exact substring of the passage."
    n_words = len(quote.split())
    if not QUOTE_MIN_WORDS <= n_words <= QUOTE_MAX_WORDS:
        return (f"the quote has {n_words} words, it must have "
                f"{QUOTE_MIN_WORDS} to {QUOTE_MAX_WORDS}.")
    return None


def generate_one(client: anthropic.Anthropic, chunk: Chunk, qtype: str) -> Outcome:
    """Ask for a question; on a bad quote retry once, then skip."""
    outcome = Outcome(chunk, qtype)
    feedback = ""
    for _ in range(2):
        outcome.attempts += 1
        candidate, refusal, n_in, n_out = ask_claude(client, chunk, qtype, feedback)
        outcome.input_tokens += n_in
        outcome.output_tokens += n_out
        if candidate is None:
            outcome.skip_reason = f"stop_reason {refusal}"
            return outcome
        reason = validate(candidate, chunk)
        if reason is None:
            outcome.candidate = candidate
            outcome.skip_reason = None
            return outcome
        outcome.skip_reason = reason
        feedback = RETRY_FEEDBACK.format(reason=reason)
    return outcome


# --- step 3: gold ids and output -------------------------------------------


def to_record(n: int, outcome: Outcome, chunks: dict[str, str]) -> dict[str, Any]:
    assert outcome.candidate is not None
    c = outcome.candidate
    return {
        "id": f"q{n:03d}",
        "question": c["question"],
        "type": c["type"],
        "answer": c["answer"],
        "quote": c["quote"],
        "gold_chunk_ids": find_gold(c["quote"], chunks),
        "source": "generated",
        "source_chunk_id": outcome.chunk["id"],
    }


def main() -> int:
    picked = sample_chunks()
    print(f"sampled {len(picked)} chunks; asking {MODEL} ({WORKERS} in parallel)")

    # max_retries=0: 429/5xx are retried by with_retries, not twice by the SDK.
    client = anthropic.Anthropic(max_retries=0)
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        outcomes = list(pool.map(lambda p: generate_one(client, *p), picked))

    chunks = load_chunk_texts()
    records: list[dict[str, Any]] = []
    for outcome in outcomes:
        if outcome.candidate is None:
            print(f"WARNING: skipped {outcome.chunk['id']}: {outcome.skip_reason}",
                  file=sys.stderr)
            continue
        records.append(to_record(len(records) + 1, outcome, chunks))
    write_jsonl(records, OUT_PATH)

    retried = sum(o.attempts > 1 for o in outcomes)
    types = Counter(r["type"] for r in records)
    sections = Counter(r["source_chunk_id"].split("-")[0] for r in records)
    n_in = sum(o.input_tokens for o in outcomes)
    n_out = sum(o.output_tokens for o in outcomes)
    multi_gold = sum(len(r["gold_chunk_ids"]) > 1 for r in records)

    print(f"\nWrote {OUT_PATH.relative_to(ROOT)}")
    print(f"generated: {len(records)}, skipped: {len(outcomes) - len(records)}, "
          f"retried once: {retried}")
    print(f"type:      {dict(types)}")
    print(f"section:   {dict(sorted(sections.items()))}")
    print(f"gold:      {multi_gold} questions with more than one gold chunk")
    print(f"Anthropic tokens: input {n_in:,}, output {n_out:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
