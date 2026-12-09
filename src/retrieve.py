"""Retrieve chunks of The Brothers Karamazov for RAG.

Three modes, to compare on evals:

- vector:         top-N by cosine distance to the Voyage query embedding
- hybrid:         vector + Postgres full-text search, merged with
                  Reciprocal Rank Fusion
- hybrid+rerank:  top-N after fusion, reranked by Voyage rerank-2.5

Usage:
    from src.retrieve import retrieve
    retrieve("Who killed Fyodor Pavlovitch?", k=5, mode="hybrid+rerank")

CLI (prints top 5 for each mode):
    uv run python -m src.retrieve "question"
"""

from __future__ import annotations

import os
import sys
from functools import cache
from typing import Any

import psycopg
from dotenv import load_dotenv
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import sql
from voyageai.client import Client

from src.embed import DIMENSION, ROOT, with_retries

EMBED_MODEL = "voyage-4"
RERANK_MODEL = "rerank-2.5"
TOP_N = 50  # candidates from each search, and passed to the reranker
RRF_K = 60  # Reciprocal Rank Fusion constant
TS_CONFIG = "english"
KEYWORD_OPERATOR = "or"  # "or": any word matches; "and": all words must match
HNSW_EF_SEARCH = 100  # must be >= TOP_N, default 40 would cap results

MODES = ("vector", "hybrid", "hybrid+rerank")

KEYWORD_SCHEMA_SQL = sql.SQL("""
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS tsv tsvector
    GENERATED ALWAYS AS (to_tsvector({cfg}, text)) STORED;
CREATE INDEX IF NOT EXISTS chunks_tsv_gin_idx ON chunks USING gin (tsv);
""").format(cfg=sql.Literal(TS_CONFIG))

Result = dict[str, Any]  # {id, path, score, text}


# --- connections -----------------------------------------------------------


@cache
def get_conn() -> psycopg.Connection[Any]:
    """One connection per process, with the keyword column and index."""
    load_dotenv(ROOT / ".env")
    conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)
    register_vector(conn)
    conn.execute(KEYWORD_SCHEMA_SQL)
    conn.execute("SELECT set_config('hnsw.ef_search', %s, false)", (str(HNSW_EF_SEARCH),))
    # With a part/book filter, keep scanning the index until LIMIT is filled.
    conn.execute("SET hnsw.iterative_scan = strict_order")
    return conn


@cache
def get_client() -> Client:
    load_dotenv(ROOT / ".env")
    return Client(api_key=os.environ["VOYAGE_API_KEY"])


def where_clause(part: str | None, book: str | None) -> tuple[sql.Composable, dict[str, Any]]:
    """WHERE for the optional filters.

    part: "Part II" or "Epilogue". book: "Book V" or the full
    "Book V. Pro And Contra".
    """
    conditions: list[sql.Composable] = []
    params: dict[str, Any] = {}
    if part:
        conditions.append(sql.SQL("AND part = %(part)s"))
        params["part"] = part
    if book:
        conditions.append(
            sql.SQL("AND (book = %(book)s OR split_part(book, '.', 1) = %(book)s)")
        )
        params["book"] = book
    return sql.SQL(" ").join(conditions), params


# --- steps -----------------------------------------------------------------


@cache
def embed_query(query: str) -> tuple[float, ...]:
    """Embed the question as a Voyage query (cached per question)."""
    result = with_retries(
        lambda: get_client().embed(
            [query],
            model=EMBED_MODEL,
            input_type="query",
            output_dimension=DIMENSION,
        )
    )
    return tuple(float(x) for x in result.embeddings[0])


def vector_search(
    query: str, part: str | None = None, book: str | None = None, n: int = TOP_N
) -> list[Result]:
    """Top-n chunks by cosine distance; score = cosine similarity."""
    filters, params = where_clause(part, book)
    params |= {"q": Vector(list(embed_query(query))), "n": n}
    query_sql = sql.SQL("""
        SELECT id, path, text, 1 - (embedding <=> %(q)s) AS score
        FROM chunks
        WHERE embedding IS NOT NULL {filters}
        ORDER BY embedding <=> %(q)s
        LIMIT %(n)s
    """).format(filters=filters)
    rows = get_conn().execute(query_sql, params).fetchall()
    return [{"id": r[0], "path": r[1], "score": float(r[3]), "text": r[2]} for r in rows]


def tsquery_sql(operator: str) -> sql.Composable:
    """SQL expression turning the question %(q)s into a tsquery.

    "or":  any word of the question matches, e.g. 'mitya' | 'dream' | 'babe'.
           Built from the question's lexemes, so stop words are dropped.
    "and": websearch_to_tsquery, every word must be in the chunk.
    """
    cfg = sql.Literal(TS_CONFIG)
    if operator == "or":
        return sql.SQL("""(
            SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery
            FROM unnest(to_tsvector({cfg}, %(q)s))
        )""").format(cfg=cfg)
    if operator == "and":
        return sql.SQL("websearch_to_tsquery({cfg}, %(q)s)").format(cfg=cfg)
    raise ValueError(f"operator must be 'or' or 'and', got {operator!r}")


def keyword_search(
    query: str,
    part: str | None = None,
    book: str | None = None,
    n: int = TOP_N,
    operator: str = KEYWORD_OPERATOR,
) -> list[Result]:
    """Top-n chunks by full-text match; score = ts_rank_cd.

    With operator="or" (default) a chunk matches on any word of the question,
    and ts_rank_cd puts chunks with more and denser matches higher.
    """
    filters, params = where_clause(part, book)
    params |= {"q": query, "n": n}
    query_sql = sql.SQL("""
        SELECT id, path, text, ts_rank_cd(tsv, tsq) AS score
        FROM chunks, (SELECT {tsq} AS tsq) AS q
        WHERE tsv @@ tsq {filters}
        ORDER BY score DESC, id
        LIMIT %(n)s
    """).format(tsq=tsquery_sql(operator), filters=filters)
    rows = get_conn().execute(query_sql, params).fetchall()
    return [{"id": r[0], "path": r[1], "score": float(r[3]), "text": r[2]} for r in rows]


def rrf_fuse(*ranked_lists: list[Result], k: int = RRF_K) -> list[Result]:
    """Reciprocal Rank Fusion: score = sum of 1 / (k + rank), rank from 1."""
    scores: dict[str, float] = {}
    by_id: dict[str, Result] = {}
    for results in ranked_lists:
        for rank, result in enumerate(results, start=1):
            scores[result["id"]] = scores.get(result["id"], 0.0) + 1 / (k + rank)
            by_id.setdefault(result["id"], result)
    ordered = sorted(scores, key=lambda i: scores[i], reverse=True)
    return [{**by_id[i], "score": scores[i]} for i in ordered]


def rerank(query: str, candidates: list[Result], k: int) -> list[Result]:
    """Rerank candidates with Voyage; score = relevance_score."""
    if not candidates:
        return []
    result = with_retries(
        lambda: get_client().rerank(
            query,
            [c["text"] for c in candidates],
            model=RERANK_MODEL,
            top_k=k,
        )
    )
    ranked: list[Result] = []
    for r in result.results:
        index: int = r.index  # pyright: ignore[reportUnknownMemberType]
        score: float = r.relevance_score  # pyright: ignore[reportUnknownMemberType]
        ranked.append({**candidates[index], "score": float(score)})
    return ranked


def retrieve(
    query: str,
    k: int = 5,
    mode: str = "hybrid+rerank",
    part: str | None = None,
    book: str | None = None,
) -> list[Result]:
    """Return the top-k chunks for query: [{id, path, score, text}]."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")

    vector = vector_search(query, part, book)
    if mode == "vector":
        return vector[:k]

    fused = rrf_fuse(vector, keyword_search(query, part, book))[:TOP_N]
    if mode == "hybrid":
        return fused[:k]

    return rerank(query, fused, k)


# --- CLI -------------------------------------------------------------------


def print_results(mode: str, results: list[Result]) -> None:
    print(f"\n[{mode}]")
    for r in results:
        snippet = " ".join(r["text"][:100].split())
        print(f"  {r['score']:.4f}  {r['path']:32}  {r['id']:16}  {snippet}")


def main() -> int:
    if len(sys.argv) != 2:
        print('usage: uv run python -m src.retrieve "question"', file=sys.stderr)
        return 2
    query = sys.argv[1]
    print(f"Q: {query}")
    for mode in MODES:
        print_results(mode, retrieve(query, k=5, mode=mode))
    return 0


if __name__ == "__main__":
    sys.exit(main())
