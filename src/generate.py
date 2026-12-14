"""Answer questions about The Brothers Karamazov from retrieved passages.

Steps: number the passages, ask Claude to answer only from them and cite
them, map the cited passage numbers back to chunk ids, then check that
every quote in the answer occurs in a cited passage.

Claude knows the novel well, so the prompt forbids answering from memory:
if the passages do not contain the answer, it says so and sets
answerable to false. The prompt is the main guard; the quote check is
the one done in code. An answer with a quote not found in its cited
passages has quotes_verified=False. Claims without quotes are not
checked here (evals/run_gen_evals.py has an LLM judge for that).

Passages are either excerpts of the novel (chunks) or summaries of it
(src/summarize.py, chosen by src/route.py); each kind has its own system
prompt. Answers can be streamed: Claude replies in JSON, and AnswerStream
pulls the text of the "answer" field out of it as it arrives.

The whole path, route -> passages -> answer, is in src/answer.py:
    uv run python -m src.answer "Who tells the story of the Grand Inquisitor?"
    uv run python -m src.generate "..."   # the same
"""

from __future__ import annotations

import json
import queue
import re
import sys
import threading
from collections.abc import Callable, Iterator
from functools import cache
from typing import Any

import anthropic

from src.config import normalize, with_retries
from src.retrieve import Result

K = 5  # passages given to Claude

# Sonnet: about half the price of Opus per question. Haiku was 40 times
# cheaper but much weaker on questions answered in dialogue (see README,
# generation evals).
MODEL = "claude-sonnet-5-5"
EFFORT = "medium"  # set explicitly: Sonnet's default is high
MAX_TOKENS = 8000  # includes adaptive thinking

# Server-side fallback on a refusal; Haiku has none, so it is only sent
# for the models that support it (e.g. Opus as the evals judge).
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = frozenset({
    "claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5",
    "claude-sonnet-5-5",
})

# USD per million tokens (input, output), for the cost shown in the UI.
PRICES_PER_MTOK = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),
}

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

SUMMARY_SYSTEM_PROMPT = """\
You answer questions about Fyodor Dostoyevsky's novel The Brothers \
Karamazov, in Constance Garnett's English translation, for a reader of \
the novel. You are given numbered summaries of the novel, its books and \
chapters, or notes on characters taken from them, chosen for this \
question. They were written from the text of the novel; they are not its \
words.

Answer only from these summaries. You may know the novel well, but do not \
use that knowledge: the reader needs an answer they can check in the \
summaries shown. If they do not contain the answer, say so plainly in one \
or two sentences and set "answerable" to false; do not fill the gap from \
memory. If they contain only part of the answer, give that part, say what \
is missing, and set "answerable" to true. If the question assumes \
something they contradict, say so and cite them.

Write a clear answer of one to three short paragraphs, at most about 250 \
words, in plain English. Follow the order of the story where it matters \
and say where things happen (for example, "in Book V"). After each \
statement, put the numbers of the summaries that support it in square \
brackets, like [2] or [1][3]. Do not put words in quotation marks: the \
summaries are not the novel's text. "citations" lists every number you \
cite in the answer."""

USER_TEMPLATE = """\
{passages}

Question: {question}"""

PASSAGE_TEMPLATE = """\
<passage n="{n}" location="{path}">
{text}
</passage>"""

SUMMARY_TEMPLATE = """\
<summary n="{n}" of="{path}: {title}">
{text}
</summary>"""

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
Ask = Callable[[str, str], ClaudeReply]  # (prompt, system) -> reply

# Start of the "answer" string in Claude's JSON reply.
ANSWER_START_RE = re.compile(r'"answer"\s*:\s*"')


@cache
def get_client() -> anthropic.Anthropic:
    # max_retries=0: 429/5xx are retried by with_retries, not twice by the SDK.
    return anthropic.Anthropic(max_retries=0)


# --- steps -----------------------------------------------------------------


def is_summary(passage: Result) -> bool:
    return passage.get("kind") == "summary"


def format_passage(n: int, p: Result) -> str:
    if is_summary(p):
        return SUMMARY_TEMPLATE.format(n=n, path=p["path"], title=p["title"], text=p["text"])
    return PASSAGE_TEMPLATE.format(n=n, path=p["path"], text=p["text"])


def system_for(passages: list[Result]) -> str:
    """The summary prompt if the passages are summaries, else the excerpt one."""
    return SUMMARY_SYSTEM_PROMPT if passages and is_summary(passages[0]) else SYSTEM_PROMPT


def build_prompt(question: str, passages: list[Result]) -> str:
    """User message: the passages numbered from 1, then the question."""
    blocks = [format_passage(n, p) for n, p in enumerate(passages, start=1)]
    return USER_TEMPLATE.format(passages="\n\n".join(blocks), question=question)


def request(
    prompt: str, system: str, schema: dict[str, Any], effort: str, model: str
) -> dict[str, Any]:
    """Arguments of one Messages API request with JSON output."""
    fallback = model in FALLBACK_MODELS
    return {
        "model": model,
        "max_tokens": MAX_TOKENS,
        "betas": [FALLBACK_BETA] if fallback else anthropic.omit,
        "fallbacks": "default" if fallback else anthropic.omit,
        "system": system,
        "output_config": {"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        "messages": [{"role": "user", "content": prompt}],
    }


def parse_reply(message: Any) -> ClaudeReply:
    """(parsed output or None, stop_reason, input tokens, output tokens)."""
    stop_reason = str(message.stop_reason)
    tokens: tuple[int, int] = (message.usage.input_tokens, message.usage.output_tokens)
    if stop_reason in ("refusal", "max_tokens"):
        return None, stop_reason, *tokens
    text = next((b.text for b in message.content if b.type == "text"), "")
    return json.loads(text), stop_reason, *tokens


def ask_claude(
    prompt: str,
    system: str = SYSTEM_PROMPT,
    schema: dict[str, Any] = OUTPUT_SCHEMA,
    effort: str = EFFORT,
    model: str = MODEL,
) -> ClaudeReply:
    """One request with JSON output. The evals judge reuses it with its own
    system prompt, schema and model."""
    args = request(prompt, system, schema, effort, model)
    return parse_reply(with_retries(lambda: get_client().beta.messages.create(**args)))


class AnswerStream:
    """Pulls the text of the "answer" string out of a JSON reply streamed
    in pieces. feed() returns the newly decoded characters."""

    def __init__(self) -> None:
        self.buffer = ""
        self.start: int | None = None  # index after the opening quote
        self.end: int | None = None  # index of the closing quote
        self.sent = 0  # decoded characters already returned

    def feed(self, piece: str) -> str:
        self.buffer += piece
        if self.start is None:
            match = ANSWER_START_RE.search(self.buffer)
            if match is None:
                return ""
            self.start = match.end()
        if self.end is None:
            self.end = closing_quote(self.buffer, self.start)
        raw = self.buffer[self.start:self.end]
        text = decode_json_prefix(raw)
        new = text[self.sent:]
        self.sent = len(text)
        return new


def closing_quote(text: str, start: int) -> int | None:
    """Index of the first unescaped double quote at or after start."""
    escaped = False
    for i in range(start, len(text)):
        if escaped:
            escaped = False
        elif text[i] == "\\":
            escaped = True
        elif text[i] == '"':
            return i
    return None


def decode_json_prefix(raw: str) -> str:
    """Decode the body of a JSON string that may end in a cut-off escape
    (like \\u00): drop up to its last 6 characters until it parses."""
    for cut in range(7):
        try:
            text: str = json.loads('"' + raw[: len(raw) - cut] + '"')
        except json.JSONDecodeError:
            continue
        if text and "\ud800" <= text[-1] <= "\udbff":  # half of a surrogate pair
            text = text[:-1]
        return text
    return ""


def ask_claude_stream(
    prompt: str, system: str, on_text: Callable[[str], None], model: str = MODEL
) -> ClaudeReply:
    """Like ask_claude, but streams: on_text gets each new piece of the
    answer text. A retry after a mid-stream error would send the text again;
    rate limits and overload errors come before the first piece."""
    args = request(prompt, system, OUTPUT_SCHEMA, EFFORT, model)

    def run() -> Any:
        answer = AnswerStream()
        with get_client().beta.messages.stream(**args) as stream:
            for piece in stream.text_stream:
                if new := answer.feed(piece):
                    on_text(new)
            return stream.get_final_message()

    return parse_reply(with_retries(run))


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Price of one request, if the model's price is known."""
    if model not in PRICES_PER_MTOK:
        return None
    price_in, price_out = PRICES_PER_MTOK[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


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
    ask: Ask = ask_claude,
) -> Answer:
    """Answer the question from the given passages.

    Returns {question, answer, answerable, citations: [{n, id, path, ...}],
    invalid_citations, quotes: [{quote, status}], quotes_verified,
    passages, stop_reason, input_tokens, output_tokens}. answer is None
    if Claude refused or ran out of tokens. ask can be replaced, e.g. by a
    cached version in evals. The system prompt depends on the kind of
    passages (system_for).
    """
    output, stop_reason, n_in, n_out = ask(build_prompt(question, passages), system_for(passages))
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


def stream_answer(question: str, passages: list[Result]) -> Iterator[str | Answer]:
    """Answer from the given passages as a generator: str pieces of the
    answer text while it is written, then the full Answer."""
    pieces: queue.Queue[str | Answer | BaseException] = queue.Queue()

    def work() -> None:
        try:
            def ask(prompt: str, system: str) -> ClaudeReply:
                return ask_claude_stream(prompt, system, pieces.put)

            pieces.put(answer_from_passages(question, passages, ask=ask))
        except BaseException as error:  # handed to the caller's thread
            pieces.put(error)

    threading.Thread(target=work, daemon=True).start()
    while True:
        item = pieces.get()
        if isinstance(item, BaseException):
            raise item
        yield item
        if not isinstance(item, str):
            return


# --- CLI -------------------------------------------------------------------


def print_answer(result: Answer, streamed: bool = False) -> None:
    """Everything about an answer; with streamed=True the question and the
    answer text were already printed."""
    if not streamed:
        print(f"Q: {result['question']}\n")
    if result["answer"] is None:
        print(f"No answer: stop_reason {result['stop_reason']}")
    else:
        if not streamed:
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
    cost = cost_usd(MODEL, result["input_tokens"], result["output_tokens"])
    cost_text = f", ${cost:.4f}" if cost is not None else ""
    print(f"\n{MODEL} tokens: input {result['input_tokens']:,}, "
          f"output {result['output_tokens']:,}{cost_text}")


def main() -> int:
    from src.answer import main as answer_main  # src.answer imports this module

    return answer_main()


if __name__ == "__main__":
    sys.exit(main())
