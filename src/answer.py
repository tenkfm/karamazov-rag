"""Answer a question about The Brothers Karamazov: the whole path.

1. route (src/route.py): fact, overview or character;
2. passages: chunks for a fact, summaries otherwise;
3. answer (src/generate.py): Claude answers only from the passages and
   cites them; quotes are checked against the cited passages.

Usage:
    from src.answer import answer_question
    answer_question("How does Ivan change over the novel?")

    uv run python -m src.answer "How does Ivan change over the novel?"
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable

from src.generate import (
    MODEL,
    Answer,
    ClaudeReply,
    answer_from_passages,
    ask_claude_stream,
    print_answer,
)
from src.route import build_context, plan_question


def answer_question(question: str, on_text: Callable[[str], None] | None = None) -> Answer:
    """Route, gather passages, answer. With on_text, the answer is streamed
    to it as it is written. The Answer gets the plan under "plan"."""
    plan, _, _ = plan_question(question)
    passages = build_context(question, plan)
    if on_text is None:
        answer = answer_from_passages(question, passages)
    else:
        def ask(prompt: str, system: str) -> ClaudeReply:
            return ask_claude_stream(prompt, system, on_text)

        answer = answer_from_passages(question, passages, ask=ask)
    return {**answer, "plan": plan}


def main() -> int:
    parser = argparse.ArgumentParser(description="Answer a question about the novel.")
    parser.add_argument("question")
    args = parser.parse_args()
    print(f"Q: {args.question}\n")

    def show(piece: str) -> None:
        print(piece, end="", flush=True)

    result = answer_question(args.question, on_text=show)
    print()
    plan = result["plan"]
    print(f"\nroute: {plan['route']}"
          + (f", characters: {', '.join(plan['characters'])}" if plan["characters"] else "")
          + (f", books: {', '.join(plan['books'])}" if plan["books"] else "")
          + f"; model {MODEL}")
    print_answer(result, streamed=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
