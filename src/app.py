"""Web UI: ask a question, watch the answer stream in, see the trace.

A small HTTP server from the standard library. GET / serves src/app.html;
GET /ask?q=... runs the pipeline and streams Server-Sent Events:

- trace:    one per step (embed, vector search, rerank) with its time,
            tokens and results; rerank lists every candidate with its
            vector rank, similarity and rerank score
- passages: the top K passages given to Claude
- delta:    a new piece of the answer text
- done:     answerable, citations, quote check, tokens, cost, timings,
            and request_id for the rating
- error:    message, if a step failed

POST /feedback takes {id, rating: "up" | "down", comment} from the
👍/👎 buttons. Questions and ratings go to logs/ (see src/journal.py).

    uv run python -m src.app            # http://127.0.0.1:8000
    uv run python -m src.app --port 8080
    uv run python -m src.app --no-log   # no journal, no rating buttons
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from src.config import DIMENSION, EMBED_MODEL, RERANK_MODEL, ROOT
from src.generate import EFFORT, K, MODEL, cost_usd, stream_answer
from src.journal import FEEDBACK_PATH, LOG_PATH, Journal
from src.retrieve import (
    DEFAULT_MODE,
    HNSW_EF_SEARCH,
    TOP_N,
    embed_query_with_usage,
    rerank_with_usage,
    vector_search,
)

HOST = "127.0.0.1"
PORT = 8000
PAGE_PATH = Path(__file__).with_name("app.html")
MAX_QUESTION_CHARS = 1000
SNIPPET_CHARS = 160  # passage text shown per candidate in the trace
MAX_FEEDBACK_BYTES = 10_000
CONFIG = {"model": MODEL, "effort": EFFORT, "mode": DEFAULT_MODE, "k": K, "top_n": TOP_N}

Send = Callable[[str, dict[str, Any]], None]  # (event, data)


def ms_since(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


# --- journal ---------------------------------------------------------------


journal = Journal()


# --- pipeline with trace ---------------------------------------------------


def run(question: str, send: Send, request_id: str | None = None) -> None:
    """The same steps as src.generate.answer_question (vector+rerank, top K),
    one by one, reporting each."""
    started = time.perf_counter()
    timings: dict[str, float] = {}

    t = time.perf_counter()
    query_vector, embed_tokens = embed_query_with_usage(question)
    timings["embed"] = ms_since(t)
    send("trace", {"step": "embed", "ms": timings["embed"], "model": EMBED_MODEL,
                   "dimension": DIMENSION, "tokens": embed_tokens})

    t = time.perf_counter()
    candidates = vector_search(question, n=TOP_N, embed=lambda _: query_vector)
    timings["vector_search"] = ms_since(t)
    send("trace", {"step": "vector_search", "ms": timings["vector_search"],
                   "n": len(candidates), "ef_search": HNSW_EF_SEARCH})

    t = time.perf_counter()
    ranked, rerank_tokens = rerank_with_usage(question, candidates)
    timings["rerank"] = ms_since(t)
    vector_rank = {c["id"]: (i, c["score"]) for i, c in enumerate(candidates, start=1)}
    send("trace", {
        "step": "rerank", "ms": timings["rerank"], "model": RERANK_MODEL,
        "tokens": rerank_tokens, "k": K,
        "candidates": [
            {
                "rank": i,
                "id": c["id"],
                "path": c["path"],
                "vector_rank": vector_rank[c["id"]][0],
                "similarity": round(vector_rank[c["id"]][1], 4),
                "rerank_score": round(c["score"], 4),
                "snippet": " ".join(c["text"][:SNIPPET_CHARS].split()),
            }
            for i, c in enumerate(ranked, start=1)
        ],
    })

    passages = ranked[:K]
    send("passages", {"passages": [
        {"n": n, "id": p["id"], "path": p["path"], "score": round(p["score"], 4), "text": p["text"]}
        for n, p in enumerate(passages, start=1)
    ]})

    t = time.perf_counter()
    first_piece: float | None = None
    answer: dict[str, Any] = {}
    for item in stream_answer(question, passages):
        if isinstance(item, str):
            if first_piece is None:
                first_piece = ms_since(t)
            send("delta", {"text": item})
        else:
            answer = item
    timings["claude_first_text"] = first_piece if first_piece is not None else ms_since(t)
    timings["claude"] = ms_since(t)
    timings["total"] = ms_since(started)

    send("done", {
        "answer": answer["answer"],
        "answerable": answer["answerable"],
        "citations": [c["n"] for c in answer["citations"]],
        "invalid_citations": answer["invalid_citations"],
        "quotes": answer["quotes"],
        "quotes_verified": answer["quotes_verified"],
        "stop_reason": answer["stop_reason"],
        "model": MODEL,
        "effort": EFFORT,
        "mode": DEFAULT_MODE,
        "input_tokens": answer["input_tokens"],
        "output_tokens": answer["output_tokens"],
        "cost_usd": cost_usd(MODEL, answer["input_tokens"], answer["output_tokens"]),
        "voyage_tokens": {"embed": embed_tokens, "rerank": rerank_tokens},
        "timings_ms": timings,
        "request_id": request_id,
    })


# --- HTTP ------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/":
            self.send_page()
        elif url.path == "/ask":
            question = parse_qs(url.query).get("q", [""])[0].strip()
            self.send_events(question[:MAX_QUESTION_CHARS])
        else:
            self.send_error(404)

    def send_page(self) -> None:
        body = PAGE_PATH.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_events(self, question: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()

        record = journal.start(question, CONFIG)

        def send(event: str, data: dict[str, Any]) -> None:
            journal.record_event(record, event, data)
            payload = json.dumps(data, ensure_ascii=False)
            self.wfile.write(f"event: {event}\ndata: {payload}\n\n".encode())
            self.wfile.flush()

        if not question:
            send("error", {"message": "Empty question."})
            return
        try:
            run(question, send, record["id"] if journal.enabled else None)
        except (BrokenPipeError, ConnectionResetError):
            pass  # the page was closed or a new question was asked
        except Exception as error:
            print(f"error: {error!r}", file=sys.stderr)
            try:
                send("error", {"message": f"{type(error).__name__}: {error}"})
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            journal.write(record)

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/feedback":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_FEEDBACK_BYTES:
            self.send_error(400, "bad body size")
            return
        try:
            data = json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            self.send_error(400, "body is not JSON")
            return
        problem = journal.rate(data)
        if problem:
            self.send_error(400, problem)
            return
        self.send_response(204)
        self.end_headers()

    def log_message(self, format: str, *args: Any) -> None:
        pass  # keep the console for errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Web UI for the RAG.")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-log", action="store_true",
                        help="don't write questions and ratings to logs/ (hides the rating buttons)")
    args = parser.parse_args()
    journal.enabled = not args.no_log
    server = ThreadingHTTPServer((HOST, args.port), Handler)
    print(f"Serving on http://{HOST}:{args.port}  (Ctrl+C to stop)")
    if journal.enabled:
        print(f"Journal: {LOG_PATH.relative_to(ROOT)}, ratings: {FEEDBACK_PATH.relative_to(ROOT)}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
