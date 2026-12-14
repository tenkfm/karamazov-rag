"""Choose what the answer is built from: chunks of text or summaries.

Chunks answer questions about a fact in one place; questions about the
whole novel, a book, a theme or a character's development need the
summaries made by src/summarize.py. A small, fast model (Haiku) sorts
each question into one of three routes:

- fact:      top K chunks, as in src/retrieve.py (most questions)
- overview:  the novel's summary and all book summaries, plus the chapter
             summaries closest to the question; if the question names
             books, those books and all their chapters instead
- character: the notes on the named characters from every summary that
             has them, in reading order: the novel, each book, each
             chapter (limited to the named books, if any)

Usage:
    from src.route import plan_question, build_context
    plan = plan_question("How does Ivan change over the novel?")
    passages = build_context("How does Ivan change over the novel?", plan)
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Any

from pgvector import Vector
from psycopg.rows import dict_row

from src.generate import K, ClaudeReply, ask_claude
from src.retrieve import (
    DEFAULT_MODE,
    Embedder,
    Reranker,
    Result,
    embed_query,
    get_conn,
    rerank,
    retrieve_candidates,
)
from src.summarize import CHARACTERS

ROUTES = ("fact", "overview", "character")
ROUTER_MODEL = "claude-haiku-5-5"
ROUTER_EFFORT = "low"
OVERVIEW_CHAPTERS = 5  # chapter summaries added to an overview by similarity
MAX_CHARACTERS = 3

Plan = dict[str, Any]  # {route, characters, books}


@cache
def load_summaries() -> list[dict[str, Any]]:
    """All summaries, novel first, then books and chapters in reading order."""
    with get_conn().cursor(row_factory=dict_row) as cur:
        rows = cur.execute("""
            SELECT id, level, seq, book_id, path, title, summary, characters
            FROM summaries
            ORDER BY CASE level WHEN 'novel' THEN 0 WHEN 'book' THEN 1 ELSE 2 END, seq
        """).fetchall()
    if not rows:
        raise RuntimeError("table summaries is empty: run uv run python -m src.summarize")
    return rows


@cache
def book_ids() -> tuple[str, ...]:
    return tuple(s["id"] for s in load_summaries() if s["level"] == "book")


@cache
def router_prompt() -> str:
    books = "\n".join(
        f"- {s['id']}: {s['path']}. {s['title']}" for s in load_summaries() if s["level"] == "book"
    )
    characters = "\n".join(f"- {name}: {who}" for name, who in CHARACTERS.items())
    return f"""\
You route a reader's question about Fyodor Dostoyevsky's novel The \
Brothers Karamazov to the material that can answer it.

route:
- "fact": about a particular detail, statement or moment, which a few \
passages of the text can answer. This includes what a character did, said \
or thought at a particular moment, and why. Most questions are facts.
- "overview": about the whole novel, a part or a book: what it is about, \
its plot, structure or ending; a theme or idea that runs through the \
novel; or an episode or storyline spread over several chapters. Asking \
what happens in a whole episode (for example the preliminary \
investigation, or the night at Mokroe), or what a story told inside the \
novel or a long chapter is about, is an overview, not a fact.
- "character": about how a character develops or changes, their role or \
part in the whole story or a book, or what happens between characters \
over the novel and how their relationship develops.

characters: the characters a "character" question is about (at most \
{MAX_CHARACTERS}); otherwise leave it empty. Use exactly these names:
{characters}

books: if the question is limited to some books, their ids ("Part II" \
means all its books); otherwise leave it empty:
{books}"""


def router_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "route": {"type": "string", "enum": list(ROUTES)},
            "characters": {"type": "array", "items": {"type": "string", "enum": list(CHARACTERS)}},
            "books": {"type": "array", "items": {"type": "string", "enum": list(book_ids())}},
        },
        "required": ["route", "characters", "books"],
        "additionalProperties": False,
    }


def ask_router(question: str) -> ClaudeReply:
    return ask_claude(question, router_prompt(), router_schema(), ROUTER_EFFORT, ROUTER_MODEL)


def plan_question(
    question: str, ask: Callable[[str], ClaudeReply] = ask_router
) -> tuple[Plan, int, int]:
    """(plan, router input tokens, output tokens). Falls back to "fact" if
    the router gives no answer; a character route with no characters
    becomes an overview."""
    output, _, n_in, n_out = ask(question)
    if output is None:
        return {"route": "fact", "characters": [], "books": []}, n_in, n_out
    plan: Plan = {
        "route": output["route"],
        "characters": output["characters"][:MAX_CHARACTERS],
        "books": output["books"],
    }
    if plan["route"] == "character" and not plan["characters"]:
        plan["route"] = "overview"
    return plan, n_in, n_out


# --- context ---------------------------------------------------------------


def as_passage(s: dict[str, Any], text: str, score: float | None = None) -> Result:
    return {"id": f"summary:{s['id']}", "path": s["path"], "title": s["title"],
            "kind": "summary", "level": s["level"], "score": score, "text": text}


def overview_context(question: str, books: list[str], embed: Embedder) -> list[Result]:
    summaries = load_summaries()
    if books:
        chosen = [s for s in summaries if s["book_id"] in books and s["level"] in ("book", "chapter")]
        chosen.sort(key=lambda s: (books.index(s["book_id"]), s["level"] != "book", s["seq"]))
        return [as_passage(s, s["summary"]) for s in chosen]

    passages = [as_passage(s, s["summary"]) for s in summaries if s["level"] in ("novel", "book")]
    rows = get_conn().execute(
        """SELECT id, 1 - (embedding <=> %(q)s) FROM summaries WHERE level = 'chapter'
           ORDER BY embedding <=> %(q)s LIMIT %(n)s""",
        {"q": Vector(list(embed(question))), "n": OVERVIEW_CHAPTERS},
    ).fetchall()
    similarity = {r[0]: float(r[1]) for r in rows}
    passages += [  # in reading order
        as_passage(s, s["summary"], round(similarity[s["id"]], 4))
        for s in summaries if s["id"] in similarity
    ]
    return passages


def character_context(characters: list[str], books: list[str]) -> list[Result]:
    passages: list[Result] = []
    for s in load_summaries():
        if books and s["level"] != "novel" and s["book_id"] not in books:
            continue
        notes = [f"{c['name']}: {c['notes']}" for c in s["characters"] if c["name"] in characters]
        if notes:
            passages.append(as_passage(s, "\n".join(notes)))
    return passages


def build_context(
    question: str,
    plan: Plan,
    *,
    embed: Embedder = embed_query,
    reranker: Reranker = rerank,
) -> list[Result]:
    """Passages for the answer. embed and reranker can be replaced, e.g. by
    cached versions in evals."""
    if plan["route"] == "overview":
        return overview_context(question, plan["books"], embed)
    if plan["route"] == "character":
        return character_context(plan["characters"], plan["books"])
    return retrieve_candidates(question, DEFAULT_MODE, embed=embed, reranker=reranker)[:K]
