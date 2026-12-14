"""Summarize the novel at three levels: chapters, books, the whole novel.

Chunks answer questions about a fact in one place. Questions about the
whole novel, a book, or how a character changes need an overview that no
five chunks give; these summaries are that overview (see src/route.py).

Input:  data/processed/karamazov_clean.md
Output: data/processed/summaries.jsonl and table `summaries` in Postgres

Steps:
1. Chapter summaries: one Claude request per chapter, from its full text.
   Each has a summary and notes per character (canonical names, see
   CHARACTERS): what they do, say, feel, learn in the chapter.
2. Book summaries (12 books and the epilogue), from the chapter summaries.
3. A summary of the novel, from the book summaries.
4. Embed the summaries with Voyage and store them in `summaries`.

Every summary is appended to summaries.jsonl as soon as it is written; a
re-run skips the ones already there, so an interrupted run resumes.

    uv run python -m src.summarize
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from src.chunk import Chapter, read_chapters
from src.config import DATABASE_URL, DIMENSION, EMBED_MODEL, ROOT, with_retries
from src.generate import ask_claude, cost_usd
from src.retrieve import get_client as get_voyage

IN_PATH = ROOT / "data" / "processed" / "karamazov_clean.md"
OUT_PATH = ROOT / "data" / "processed" / "summaries.jsonl"

# Opus: written once and read by every overview answer, so worth the best
# model (about $4 for the whole novel).
MODEL = "claude-opus-5-5"
EFFORT = "medium"
WORKERS = 8

NOVEL_ID = "novel"
NOVEL_TITLE = "The Brothers Karamazov"

# Canonical names, so a character's notes can be collected across chapters
# whatever name the text uses. Also the choices of the router.
CHARACTERS = {
    "Fyodor Pavlovitch": "the father, Fyodor Pavlovitch Karamazov",
    "Dmitri": "Dmitri Fyodorovitch, Mitya, the eldest son",
    "Ivan": "Ivan Fyodorovitch, the second son",
    "Alyosha": "Alexey Fyodorovitch, Alyosha, Alyoshka, the youngest son",
    "Smerdyakov": "Pavel Fyodorovitch Smerdyakov, the servant",
    "Grigory": "Grigory Vassilyevitch, the old servant",
    "Marfa": "Marfa Ignatyevna, Grigory's wife",
    "Zossima": "Father Zossima, the elder",
    "Grushenka": "Agrafena Alexandrovna Svyetlov",
    "Katerina Ivanovna": "Katya, Katerina Ivanovna Verhovtsev, Dmitri's betrothed",
    "Madame Hohlakov": "Katerina Ospovna Hohlakov, Lise's mother",
    "Lise": "Lise Hohlakov",
    "Rakitin": "Mihail Rakitin, the seminarist",
    "Miüsov": "Pyotr Alexandrovitch Miüsov",
    "Father Paissy": "Father Paissy",
    "Father Ferapont": "Father Ferapont",
    "Kolya": "Kolya Krassotkin",
    "Ilusha": "Ilusha Snegiryov",
    "Snegiryov": "Captain Nikolay Ilyitch Snegiryov, Ilusha's father",
    "Perhotin": "Pyotr Ilyitch Perhotin, the official",
    "Samsonov": "Kuzma Samsonov, the merchant",
    "the Pole": "Mussyalovitch, Grushenka's former lover, and his companion Vrublevsky",
    "Kalganov": "Kalganov",
    "Maximov": "Maximov",
    "Trifon Borissovitch": "the innkeeper at Mokroe",
    "Lizaveta": "Lizaveta Smerdyastchaya, Smerdyakov's mother",
    "Markel": "Zossima's elder brother",
    "the mysterious visitor": "the man who confesses a murder in Zossima's story",
    "the Grand Inquisitor": "the old Cardinal in Ivan's poem",
    "the devil": "Ivan's visitor in his nightmare",
    "Ippolit Kirillovitch": "the prosecutor",
    "Fetyukovitch": "the defence counsel",
    "Nikolay Parfenovitch": "the investigating lawyer",
    "Herzenstube": "the old doctor",
}

CHARACTER_LIST = "\n".join(f"- {name}: {who}" for name, who in CHARACTERS.items())

CHAPTER_PROMPT = f"""\
You summarize one chapter of Fyodor Dostoyevsky's novel The Brothers \
Karamazov, in Constance Garnett's translation, for a system that answers \
readers' questions about the novel from such summaries.

Write only what this chapter says. Do not add what you know from other \
chapters or about the novel; do not interpret beyond the text.

summary: 150 to 300 words. What happens, in order; who says or does what \
that matters; facts that are revealed; the ideas argued in conversations. \
Plain English, present tense, no quotations.

characters: for each character below who appears or is discussed in a way \
that matters, 1 to 3 sentences: what they do, say, feel or learn here, and \
what the chapter shows about their state or attitude, or a change in it. \
Use exactly these names:
{CHARACTER_LIST}"""

BOOK_PROMPT = f"""\
You summarize one book of Fyodor Dostoyevsky's novel The Brothers \
Karamazov from summaries of its chapters, for a system that answers \
readers' questions about the novel. Use only these summaries.

summary: 250 to 450 words. The main events of the book in order, how they \
connect, and the ideas it is built around.

characters: for each character who matters in this book, 1 to 3 \
sentences: their part in it, and how their state, attitude or \
relationships develop over the book. Use exactly these names:
{CHARACTER_LIST}"""

NOVEL_PROMPT = f"""\
You summarize Fyodor Dostoyevsky's novel The Brothers Karamazov from \
summaries of its books, for a system that answers readers' questions \
about the novel. Use only these summaries.

summary: 500 to 800 words. What the novel is about; its main plot from \
beginning to end, part by part; and its main themes.

characters: for each main character, 2 to 4 sentences: their part in the \
novel and how they change from beginning to end. Use exactly these names:
{CHARACTER_LIST}"""

SUMMARY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "characters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "enum": list(CHARACTERS)},
                    "notes": {"type": "string"},
                },
                "required": ["name", "notes"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["summary", "characters"],
    "additionalProperties": False,
}

SCHEMA_SQL = f"""
CREATE TABLE IF NOT EXISTS summaries (
    id          text PRIMARY KEY,
    level       text NOT NULL,      -- chapter, book or novel
    seq         integer NOT NULL,   -- reading order within the level
    part        text,
    book_id     text,               -- p2-b5 or ep; NULL for the novel
    path        text NOT NULL,
    title       text NOT NULL,
    summary     text NOT NULL,
    characters  jsonb NOT NULL,     -- [{{name, notes}}]
    embedding   vector({DIMENSION})
);
"""

UPSERT_SQL = """
INSERT INTO summaries (id, level, seq, part, book_id, path, title, summary, characters, embedding)
VALUES (%(id)s, %(level)s, %(seq)s, %(part)s, %(book_id)s, %(path)s, %(title)s,
        %(summary)s, %(characters)s, %(embedding)s)
ON CONFLICT (id) DO UPDATE SET
    level = EXCLUDED.level, seq = EXCLUDED.seq, part = EXCLUDED.part,
    book_id = EXCLUDED.book_id, path = EXCLUDED.path, title = EXCLUDED.title,
    summary = EXCLUDED.summary, characters = EXCLUDED.characters,
    embedding = EXCLUDED.embedding
"""

Summary = dict[str, Any]


# --- helpers ---------------------------------------------------------------


def book_id(chapter: Chapter) -> str:
    """p2-b5 for Part II Book V; ep for the epilogue."""
    return "ep" if chapter.part_num is None else f"p{chapter.part_num}-b{chapter.book_num}"


def load_done(path: Path) -> dict[str, Summary]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {s["id"]: s for s in (json.loads(line) for line in f if line.strip())}


def append(path: Path, summary: Summary) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")


def as_source(s: Summary) -> str:
    """A summary as input for the level above."""
    characters = "\n".join(f"- {c['name']}: {c['notes']}" for c in s["characters"])
    return f"## {s['path']}: {s['title']}\n\n{s['summary']}\n\nCharacters:\n{characters}"


class Spend:
    def __init__(self) -> None:
        self.requests = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def add(self, n_in: int, n_out: int) -> None:
        self.requests += 1
        self.input_tokens += n_in
        self.output_tokens += n_out


def summarize(system: str, text: str, spend: Spend) -> dict[str, Any]:
    output, stop_reason, n_in, n_out = ask_claude(text, system, SUMMARY_SCHEMA, EFFORT, MODEL)
    spend.add(n_in, n_out)
    if output is None:
        raise RuntimeError(f"no summary: stop_reason {stop_reason}")
    return output


# --- steps -----------------------------------------------------------------


def summarize_chapters(chapters: list[Chapter], done: dict[str, Summary], spend: Spend) -> None:
    """Step 1: one request per chapter not yet summarized, WORKERS at a time."""
    todo = [(seq, c) for seq, c in enumerate(chapters, start=1) if c.id not in done]
    print(f"1. chapters: {len(chapters) - len(todo)} done, {len(todo)} to write")

    def work(seq: int, c: Chapter) -> Summary:
        text = f"{c.path}: {c.chapter}\n\n" + "\n\n".join(c.paragraphs)
        output = summarize(CHAPTER_PROMPT, text, spend)
        return {"id": c.id, "level": "chapter", "seq": seq, "part": c.part,
                "book_id": book_id(c), "path": c.path, "title": c.chapter, **output}

    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(work, seq, c) for seq, c in todo]
        for n, future in enumerate(as_completed(futures), start=1):
            summary = future.result()
            append(OUT_PATH, summary)
            done[summary["id"]] = summary
            print(f"   {n}/{len(todo)} {summary['path']}")


def summarize_books(chapters: list[Chapter], done: dict[str, Summary], spend: Spend) -> None:
    """Step 2: one request per book, from its chapter summaries."""
    books: dict[str, list[Chapter]] = {}
    for c in chapters:
        books.setdefault(book_id(c), []).append(c)
    todo = [b for b in books if b not in done]
    print(f"2. books: {len(books) - len(todo)} done, {len(todo)} to write")

    def work(seq: int, bid: str) -> Summary:
        first = books[bid][0]
        book = first.book or first.part  # the epilogue has no books
        path = first.part if bid == "ep" else f"{first.part} > {book.split('.')[0]}"
        title = book
        sources = "\n\n".join(as_source(done[c.id]) for c in books[bid])
        output = summarize(BOOK_PROMPT, f"{path}: {title}\n\n{sources}", spend)
        return {"id": bid, "level": "book", "seq": seq, "part": first.part,
                "book_id": bid, "path": path, "title": title, **output}

    order = list(books)
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(work, order.index(b) + 1, b) for b in todo]
        for future in as_completed(futures):
            summary = future.result()
            append(OUT_PATH, summary)
            done[summary["id"]] = summary
            print(f"   {summary['path']}")


def summarize_novel(done: dict[str, Summary], spend: Spend) -> None:
    """Step 3: the whole novel, from the book summaries."""
    if NOVEL_ID in done:
        print("3. novel: done")
        return
    print("3. novel: writing")
    books = sorted((s for s in done.values() if s["level"] == "book"), key=lambda s: s["seq"])
    output = summarize(NOVEL_PROMPT, "\n\n".join(as_source(s) for s in books), spend)
    summary = {"id": NOVEL_ID, "level": "novel", "seq": 0, "part": None, "book_id": None,
               "path": NOVEL_TITLE, "title": NOVEL_TITLE, **output}
    append(OUT_PATH, summary)
    done[NOVEL_ID] = summary


def store(summaries: list[Summary]) -> int:
    """Step 4: embed every summary and upsert it; returns Voyage tokens."""
    texts = [f"{s['path']}: {s['title']}\n\n{s['summary']}" for s in summaries]
    result = with_retries(lambda: get_voyage().embed(
        texts, model=EMBED_MODEL, input_type="document", output_dimension=DIMENSION
    ))
    with psycopg.connect(DATABASE_URL) as conn:
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(conn)
        conn.execute(SCHEMA_SQL)
        with conn.cursor() as cur:
            cur.executemany(UPSERT_SQL, [
                {**{k: s[k] for k in ("id", "level", "seq", "part", "book_id", "path", "title", "summary")},
                 "characters": Jsonb(s["characters"]),
                 "embedding": Vector([float(x) for x in e])}
                for s, e in zip(summaries, result.embeddings)
            ])
        count = conn.execute("SELECT count(*) FROM summaries").fetchone()
    print(f"4. stored {len(summaries)} summaries, table has {count[0] if count else 0} rows")
    return result.total_tokens


def main() -> int:
    chapters = read_chapters(IN_PATH.read_text(encoding="utf-8"))
    done = load_done(OUT_PATH)
    spend = Spend()
    summarize_chapters(chapters, done, spend)
    summarize_books(chapters, done, spend)
    summarize_novel(done, spend)

    order = {"novel": 0, "book": 1, "chapter": 2}
    summaries = sorted(done.values(), key=lambda s: (order[s["level"]], s["seq"]))
    # Rewrite the file in reading order (appends came in completion order).
    OUT_PATH.write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in summaries),
                        encoding="utf-8")
    voyage_tokens = store(summaries)

    cost = cost_usd(MODEL, spend.input_tokens, spend.output_tokens) or 0.0
    print(f"\n{MODEL}: {spend.requests} requests, input {spend.input_tokens:,}, "
          f"output {spend.output_tokens:,} tokens, ${cost:.2f}; Voyage {voyage_tokens:,} tokens")
    return 0


if __name__ == "__main__":
    sys.exit(main())
