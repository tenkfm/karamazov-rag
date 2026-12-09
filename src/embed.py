"""Embed chunks with Voyage AI and store them in Postgres + pgvector.

Input:  data/processed/chunks.jsonl
Output: table `chunks` in Postgres (DATABASE_URL from .env)

Steps:
1. Create the vector extension, the `chunks` table and its HNSW index
   if they don't exist.
2. Find chunks that still need an embedding. A chunk is skipped if its row
   already has an embedding for the same text, so a re-run spends no tokens.
3. Embed chunk text (without the chapter heading) with voyage-4,
   1024 dimensions, input_type="document", in batches of 128.
   Retry on 429 and 5xx with exponential backoff.
4. Upsert each batch (ON CONFLICT (id) DO UPDATE).
5. Check: row count matches chunks.jsonl, no NULL embeddings, and a
   smoke-test query finds the Grand Inquisitor chapter in the top 5.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, TypeVar

import psycopg
import voyageai
import voyageai.error
from dotenv import load_dotenv
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "processed" / "chunks.jsonl"

MODEL = "voyage-4"
DIMENSION = 1024
BATCH_SIZE = 128
MAX_RETRIES = 6
BACKOFF_BASE_SECONDS = 1.0  # waits 1, 2, 4, 8, 16, 32 s

METADATA_FIELDS = ("source", "title", "author", "translator")

SMOKE_QUESTION = "Who tells the story of the Grand Inquisitor and to whom?"
SMOKE_EXPECTED_PATH = "Part II > Book V > Chapter V"

SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id         text PRIMARY KEY,
    part       text NOT NULL,
    book       text,
    chapter    text NOT NULL,
    path       text NOT NULL,
    seq        integer NOT NULL,
    parent_id  text NOT NULL,
    n_tokens   integer NOT NULL,
    text       text NOT NULL,
    metadata   jsonb NOT NULL,
    embedding  vector({DIMENSION})
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
"""

UPSERT_SQL = """
INSERT INTO chunks
    (id, part, book, chapter, path, seq, parent_id, n_tokens, text, metadata, embedding)
VALUES
    (%(id)s, %(part)s, %(book)s, %(chapter)s, %(path)s, %(seq)s, %(parent_id)s,
     %(n_tokens)s, %(text)s, %(metadata)s, %(embedding)s)
ON CONFLICT (id) DO UPDATE SET
    part = EXCLUDED.part,
    book = EXCLUDED.book,
    chapter = EXCLUDED.chapter,
    path = EXCLUDED.path,
    seq = EXCLUDED.seq,
    parent_id = EXCLUDED.parent_id,
    n_tokens = EXCLUDED.n_tokens,
    text = EXCLUDED.text,
    metadata = EXCLUDED.metadata,
    embedding = EXCLUDED.embedding
"""

Chunk = dict[str, Any]
T = TypeVar("T")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --- Step 1: schema --------------------------------------------------------


def connect(database_url: str) -> psycopg.Connection[Any]:
    """Connect, create schema and register the pgvector type."""
    conn = psycopg.connect(database_url)
    conn.execute(SCHEMA_SQL)
    conn.commit()
    register_vector(conn)  # needs the extension to exist
    return conn


# --- Step 2: what to embed -------------------------------------------------


def chunks_to_embed(conn: psycopg.Connection[Any], chunks: list[Chunk]) -> list[Chunk]:
    """Chunks without a stored embedding, or whose stored text changed."""
    rows = conn.execute("SELECT id, text FROM chunks WHERE embedding IS NOT NULL")
    embedded = {row[0]: row[1] for row in rows}
    return [c for c in chunks if embedded.get(c["id"]) != c["text"]]


# --- Step 3: Voyage embeddings ---------------------------------------------


def is_retryable(error: voyageai.error.VoyageError) -> bool:
    """True for rate limits (429) and server errors (5xx)."""
    status = error.http_status
    if isinstance(status, int):
        return status == 429 or status >= 500
    return isinstance(
        error,
        (
            voyageai.error.RateLimitError,
            voyageai.error.ServerError,
            voyageai.error.ServiceUnavailableError,
        ),
    )


def with_retries(call: Callable[[], T]) -> T:
    """Run call, retrying 429/5xx errors with exponential backoff."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return call()
        except voyageai.error.VoyageError as error:
            if not is_retryable(error) or attempt == MAX_RETRIES:
                raise
            wait = BACKOFF_BASE_SECONDS * 2**attempt
            print(f"  Voyage error {error.http_status}, retry in {wait:.0f}s")
            time.sleep(wait)
    raise AssertionError("unreachable")


def embed_texts(
    client: voyageai.Client, texts: list[str], input_type: str
) -> tuple[list[list[float]], int]:
    """Embed texts; return (embeddings, total_tokens)."""
    result = with_retries(
        lambda: client.embed(
            texts,
            model=MODEL,
            input_type=input_type,
            output_dimension=DIMENSION,
        )
    )
    embeddings = [[float(x) for x in e] for e in result.embeddings]
    return embeddings, result.total_tokens


def batches(items: list[T], size: int) -> Iterator[list[T]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


# --- Step 4: upsert --------------------------------------------------------


def to_row(chunk: Chunk, embedding: list[float]) -> dict[str, Any]:
    row = {k: v for k, v in chunk.items() if k not in METADATA_FIELDS}
    row["metadata"] = Jsonb({k: chunk[k] for k in METADATA_FIELDS})
    row["embedding"] = Vector(embedding)
    return row


def embed_and_store(
    conn: psycopg.Connection[Any], client: voyageai.Client, chunks: list[Chunk]
) -> int:
    """Embed chunks in batches and upsert them; return Voyage tokens used.

    Each batch is committed on its own, so an interrupted run resumes
    from the first batch that was not stored.
    """
    total_tokens = 0
    n_batches = (len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE
    for i, batch in enumerate(batches(chunks, BATCH_SIZE), start=1):
        embeddings, tokens = embed_texts(
            client, [c["text"] for c in batch], input_type="document"
        )
        total_tokens += tokens
        with conn.cursor() as cur:
            cur.executemany(UPSERT_SQL, [to_row(c, e) for c, e in zip(batch, embeddings)])
        conn.commit()
        print(f"  batch {i}/{n_batches}: {len(batch)} chunks, {tokens:,} tokens")
    return total_tokens


# --- Step 5: checks --------------------------------------------------------


def check_table(conn: psycopg.Connection[Any], expected_rows: int) -> bool:
    row = conn.execute(
        "SELECT count(*), count(*) FILTER (WHERE embedding IS NULL) FROM chunks"
    ).fetchone()
    assert row is not None
    total, nulls = row
    ok = total == expected_rows and nulls == 0
    mark = "ok" if ok else "FAIL"
    print(f"rows: {total} (expected {expected_rows}), NULL embeddings: {nulls}  {mark}")
    return ok


def smoke_test(conn: psycopg.Connection[Any], client: voyageai.Client) -> tuple[bool, int]:
    """Search the smoke question; return (expected path in top 5, tokens)."""
    [query], tokens = embed_texts(client, [SMOKE_QUESTION], input_type="query")
    rows = conn.execute(
        """
        SELECT id, path, embedding <=> %s AS distance
        FROM chunks
        ORDER BY distance
        LIMIT 5
        """,
        (Vector(query),),
    ).fetchall()

    print(f"\nsmoke test: {SMOKE_QUESTION}")
    for chunk_id, path, distance in rows:
        print(f"  {distance:.4f}  {path:32}  {chunk_id}")
    ok = any(path == SMOKE_EXPECTED_PATH for _, path, _ in rows)
    print(f"{SMOKE_EXPECTED_PATH} in top 5: {'ok' if ok else 'FAIL'}")
    return ok, tokens


def main() -> int:
    load_dotenv(ROOT / ".env")
    database_url = os.environ["DATABASE_URL"]
    client = voyageai.Client(api_key=os.environ["VOYAGE_API_KEY"])

    chunks = load_chunks(IN_PATH)
    with connect(database_url) as conn:
        todo = chunks_to_embed(conn, chunks)
        print(f"chunks: {len(chunks)}, to embed: {len(todo)}, "
              f"skipped: {len(chunks) - len(todo)}")
        doc_tokens = embed_and_store(conn, client, todo)

        table_ok = check_table(conn, len(chunks))
        smoke_ok, query_tokens = smoke_test(conn, client)

    print(f"\nVoyage total_tokens: {doc_tokens + query_tokens:,} "
          f"(documents {doc_tokens:,}, query {query_tokens:,})")
    return 0 if table_ok and smoke_ok else 1


if __name__ == "__main__":
    sys.exit(main())
