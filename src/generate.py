"""Answer questions about The Brothers Karamazov from retrieved passages.

Steps: retrieve the top-k chunks (src.retrieve, default mode), number
them as passages, ask Claude to answer only from those passages and cite
them, map the cited passage numbers back to chunk ids, then check that
every quote in the answer occurs in a cited passage.

Claude knows the novel well, so the prompt forbids answering from memory:
if the passages do not contain the answer, it says so and sets
answerable to false. The prompt is the main guard; the quote check is
the one done in code. An answer with a quote not found in its cited
passages has quotes_verified=False. Claims without quotes are not
checked here (evals/run_gen_evals.py has an LLM judge for that).

Usage:
    from src.generate import answer_question
    answer_question("Who tells the story of the Grand Inquisitor?")

    uv run python -m src.generate "Who tells the story of the Grand Inquisitor?"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Callable
from functools import cache
from typing import Any

import anthropic

from src.config import normalize, with_retries
from src.retrieve import DEFAULT_MODE, MODES, Result, retrieve

K = 5  # passages given to Claude

MODEL = "claude-opus-5-5"
EFFORT = "medium"
MAX_TOKENS = 8000  # includes adaptive thinking
FALLBACK_BETA = "server-side-fallback-2026-07-01"

# Quote check. A quote is text in double quotes; "..." or "…" inside it
# skips words. Quote marks are ignored when comparing, because a quote
# inside a quote may turn "..." into '...'.
QUOTE_RE = re.compile(r'["“]([^"“”]+)["”]')
ELLIPSIS_RE = re.compile(r"\.\.\.|…")
QUOTE_MARKS_RE = re.compile(r"['\"]")  # after normalize, which folds curly ones
QUOTE_EDGES = " .,;:!?'\"—-"
MIN_QUOTE_CHARS = 4  # shorter pieces are not checked
QUOTE_STATUSES = ("cited", "uncited", "not_found")

SYSTEM_PROMPT = """\
You answer questions about Fyodor Dostoyevsky's novel The Brothers \
Karamazov, in Constance Garnett's English translation, for a reader of \
the novel. You are given numbered passages from the novel, found by a \
search system for this question.

Answer only from these passages. You may know the novel well, but do not \
use that knowledge: the reader needs an answer they can check in the \
passages shown. If the passages do not contain the answer, say so plainly \
in one or two sentences and set "answerable" to false; do not guess and \
do not fill the gap from memory. If you also say what the passages do \
cover, cite it like any other statement. If the question assumes \
something the passages contradict, say so and cite them. If they contain \
only part of the answer, give that part, say what is missing, and set \
"answerable" to true.

Write a short, direct answer: one to four sentences, in plain English. \
After each statement, put the numbers of the passages that support it in \
square brackets, like [2] or [1][3]. Quote a few words from a passage when \
the exact wording matters. "citations" lists every passage number you cite \
in the answer."""

USER_TEMPLATE = """\
{passages}

Question: {question}"""

PASSAGE_TEMPLATE = """\
<passage n="{n}" location="{path}">
{text}
</passage>"""

OUTPUT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "answerable": {"type": "boolean"},
        "citations": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["answer", "answerable", "citations"],
    "additionalProperties": False,
}

Answer = dict[str, Any]  # {question, answer, answerable, citations, passages, ...}
QuoteCheck = dict[str, str]  # {quote, status}
ClaudeReply = tuple[dict[str, Any] | None, str, int, int]  # output, stop_reason, tokens in, out


@cache
def get_client() -> anthropic.Anthropic:
    # max_retries=0: 429/5xx are retried by with_retries, not twice by the SDK.
    return anthropic.Anthropic(max_retries=0)


# --- steps -----------------------------------------------------------------


def build_prompt(question: str, passages: list[Result]) -> str:
    """User message: the passages numbered from 1, then the question."""
    blocks = [
        PASSAGE_TEMPLATE.format(n=n, path=p["path"], text=p["text"])
        for n, p in enumerate(passages, start=1)
    ]
    return USER_TEMPLATE.format(passages="\n\n".join(blocks), question=question)


def ask_claude(
    prompt: str,
    system: str = SYSTEM_PROMPT,
    schema: dict[str, Any] = OUTPUT_SCHEMA,
    effort: str = EFFORT,
) -> ClaudeReply:
    """One request with JSON output. Returns (parsed output or None,
    stop_reason, input tokens, output tokens). The evals judge reuses it
    with its own system prompt and schema."""
    response = with_retries(
        lambda: get_client().beta.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            system=system,
            output_config={
                "effort": effort,
                "format": {"type": "json_schema", "schema": schema},
            },
            messages=[{"role": "user", "content": prompt}],
        )
    )
    stop_reason = str(response.stop_reason)
    tokens = (response.usage.input_tokens, response.usage.output_tokens)
    if stop_reason in ("refusal", "max_tokens"):
        return None, stop_reason, *tokens
    text = next((b.text for b in response.content if b.type == "text"), "")
    return json.loads(text), stop_reason, *tokens


def resolve_citations(numbers: list[int], passages: list[Result]) -> tuple[list[Result], list[int]]:
    """Cited passages in citation order, without repeats; and invalid numbers."""
    cited: list[Result] = []
    invalid: list[int] = []
    seen: set[int] = set()
    for n in numbers:
        if not 1 <= n <= len(passages):
            invalid.append(n)
        elif n not in seen:
            seen.add(n)
            cited.append({**passages[n - 1], "n": n})
    return cited, invalid


def for_quotes(text: str) -> str:
    """Normalized text without quote marks."""
    return QUOTE_MARKS_RE.sub("", normalize(text))


def quote_pieces(quote: str) -> list[str]:
    """Parts of a quote between ellipses, long enough to check."""
    pieces = (for_quotes(piece).strip(QUOTE_EDGES) for piece in ELLIPSIS_RE.split(quote))
    return [piece for piece in pieces if len(piece) >= MIN_QUOTE_CHARS]


def check_quotes(answer: str, cited: list[Result], passages: list[Result]) -> list[QuoteCheck]:
    """Each quoted phrase: "cited" if it occurs in a cited passage,
    "uncited" if only in another passage shown, "not_found" otherwise."""
    cited_texts = [for_quotes(c["text"]) for c in cited]
    shown_texts = [for_quotes(p["text"]) for p in passages]
    checks: list[QuoteCheck] = []
    for quote in QUOTE_RE.findall(answer):
        pieces = quote_pieces(quote)
        if not pieces:
            continue
        if all(any(piece in text for text in cited_texts) for piece in pieces):
            status = "cited"
        elif all(any(piece in text for text in shown_texts) for piece in pieces):
            status = "uncited"
        else:
            status = "not_found"
        checks.append({"quote": quote, "status": status})
    return checks


def answer_from_passages(
    question: str,
    passages: list[Result],
    *,
    ask: Callable[[str], ClaudeReply] = ask_claude,
) -> Answer:
    """Answer the question from the given passages.

    Returns {question, answer, answerable, citations: [{n, id, path, ...}],
    invalid_citations, quotes: [{quote, status}], quotes_verified,
    passages, stop_reason, input_tokens, output_tokens}. answer is None
    if Claude refused or ran out of tokens. ask can be replaced, e.g. by a
    cached version in evals.
    """
    output, stop_reason, n_in, n_out = ask(build_prompt(question, passages))
    if output is None:
        cited, invalid, quotes = [], [], []
    else:
        cited, invalid = resolve_citations(output["citations"], passages)
        quotes = check_quotes(output["answer"], cited, passages)
    return {
        "question": question,
        "answer": output["answer"] if output else None,
        "answerable": output["answerable"] if output else None,
        "citations": cited,
        "invalid_citations": invalid,
        "quotes": quotes,
        "quotes_verified": all(q["status"] == "cited" for q in quotes),
        "passages": passages,
        "stop_reason": stop_reason,
        "input_tokens": n_in,
        "output_tokens": n_out,
    }


def answer_question(
    question: str,
    k: int = K,
    mode: str = DEFAULT_MODE,
    part: str | None = None,
    book: str | None = None,
) -> Answer:
    """Retrieve k passages and answer the question from them."""
    passages = retrieve(question, k=k, mode=mode, part=part, book=book)
    return answer_from_passages(question, passages)


# --- CLI -------------------------------------------------------------------


def print_answer(result: Answer) -> None:
    print(f"Q: {result['question']}\n")
    if result["answer"] is None:
        print(f"No answer: stop_reason {result['stop_reason']}")
    else:
        print(result["answer"])
        print(f"\nanswerable: {result['answerable']}")
    cited = {c["n"] for c in result["citations"]}
    print("\nPassages (* = cited):")
    for n, p in enumerate(result["passages"], start=1):
        mark = "*" if n in cited else " "
        print(f" {mark}[{n}] {p['path']:34} {p['id']}")
    if result["invalid_citations"]:
        print(f"WARNING: invalid citation numbers {result['invalid_citations']}")
    for q in result["quotes"]:
        if q["status"] != "cited":
            where = "only in an uncited passage" if q["status"] == "uncited" else "in no passage"
            print(f"WARNING: quote found {where}: {q['quote']!r}")
    if result["quotes"]:
        verified = sum(q["status"] == "cited" for q in result["quotes"])
        print(f"quotes verified: {verified}/{len(result['quotes'])}")
    print(f"\nAnthropic tokens: input {result['input_tokens']:,}, "
          f"output {result['output_tokens']:,}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Answer a question about the novel.")
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=K, help=f"passages to use (default {K})")
    parser.add_argument("--mode", choices=MODES, default=DEFAULT_MODE)
    parser.add_argument("--part", help='e.g. "Part II" or "Epilogue"')
    parser.add_argument("--book", help='e.g. "Book V"')
    args = parser.parse_args()
    print_answer(answer_question(args.question, args.k, args.mode, args.part, args.book))
    return 0


if __name__ == "__main__":
    sys.exit(main())
