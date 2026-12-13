"""Recompute gold_chunk_ids of eval questions from their quotes.

A chunk is gold for a question if its text contains the question's quote,
compared case-insensitively and ignoring extra whitespace (see normalize).
Recomputing from quotes keeps the gold set valid after re-chunking.

When the book states the answer in more than one place, in different words,
list the other passages in the optional "extra_quotes"; chunks containing
any of the quotes are gold.

Fails, without writing anything, if a quote is found in no chunk.

    uv run python -m evals.add_gold                      # evals/questions.jsonl
    uv run python -m evals.add_gold evals/candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import psycopg

from src.config import DATABASE_URL, ROOT

DEFAULT_PATH = ROOT / "evals" / "questions.jsonl"

# Typographic variants folded together, so a quote typed with straight
# quotes still matches the book's curly ones.
CHAR_MAP = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "_": ""})

Question = dict[str, Any]


def normalize(text: str) -> str:
    """Lowercase, collapse whitespace, fold quote marks, drop _italic_ marks."""
    return re.sub(r"\s+", " ", text.translate(CHAR_MAP)).strip().casefold()


def load_chunk_texts() -> dict[str, str]:
    """All chunks from the chunks table: id -> normalized text."""
    with psycopg.connect(DATABASE_URL) as conn:
        rows = conn.execute("SELECT id, text FROM chunks ORDER BY id").fetchall()
    return {chunk_id: normalize(text) for chunk_id, text in rows}


def find_gold(quote: str, chunks: dict[str, str]) -> list[str]:
    """Ids of all chunks whose text contains quote."""
    needle = normalize(quote)
    if not needle:
        return []
    return [chunk_id for chunk_id, text in chunks.items() if needle in text]


def question_quotes(question: Question) -> list[str]:
    """The main quote followed by the optional extra_quotes."""
    return [question["quote"], *question.get("extra_quotes", [])]


def find_question_gold(
    question: Question, chunks: dict[str, str]
) -> tuple[list[str], list[str]]:
    """(gold chunk ids for all quotes in chunk order, quotes found nowhere)."""
    found: set[str] = set()
    missing: list[str] = []
    for quote in question_quotes(question):
        ids = find_gold(quote, chunks)
        if not ids:
            missing.append(quote)
        found.update(ids)
    return [chunk_id for chunk_id in chunks if chunk_id in found], missing


def read_jsonl(path: Path) -> list[Question]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[Question], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", nargs="?", type=Path, default=DEFAULT_PATH)
    path: Path = parser.parse_args().path.resolve()

    questions = read_jsonl(path)
    chunks = load_chunk_texts()

    missing: list[tuple[Question, str]] = []
    changed = 0
    for q in questions:
        gold, not_found = find_question_gold(q, chunks)
        missing.extend((q, quote) for quote in not_found)
        if gold != q.get("gold_chunk_ids"):
            changed += 1
        q["gold_chunk_ids"] = gold

    if missing:
        print(f"ERROR: {len(missing)} quote(s) not found in any chunk:", file=sys.stderr)
        for q, quote in missing:
            print(f"  {q['id']}: {quote!r}", file=sys.stderr)
        print(f"Nothing written to {path}.", file=sys.stderr)
        return 1

    write_jsonl(questions, path)
    multi = sum(len(q["gold_chunk_ids"]) > 1 for q in questions)
    print(f"{path}: {len(questions)} questions, "
          f"gold changed for {changed}, {multi} with more than one gold chunk")
    return 0


if __name__ == "__main__":
    sys.exit(main())
