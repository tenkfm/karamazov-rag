"""Evaluate retrieval on evals/questions.jsonl.

For every mode and question, takes the full ranked candidate list (up to
TOP_N) and finds the rank of the first gold chunk. Reports recall@k
(share of questions with a gold chunk in the top k), MRR@10, breakdowns
by type and source, the questions every mode misses in the top 5, and
saves everything to evals/results/YYYY-MM-DD_HHMM.json.

Query embeddings and rerank results are cached in evals/cache/, so a
re-run spends no Voyage tokens.

    uv run python -m evals.run_evals                  # all modes
    uv run python -m evals.run_evals --modes vector   # selected modes
    uv run python -m evals.run_evals --no-cache       # ignore the cache (still updates it)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from evals.add_gold import read_jsonl
from src.config import DIMENSION, EMBED_MODEL, RERANK_MODEL, ROOT
from src.retrieve import (
    KEYWORD_OPERATOR,
    MODES,
    RRF_K,
    TOP_N,
    QueryVector,
    Result,
    embed_query_with_usage,
    rerank_with_usage,
    retrieve_candidates,
)

QUESTIONS_PATH = ROOT / "evals" / "questions.jsonl"
RESULTS_DIR = ROOT / "evals" / "results"
CACHE_DIR = ROOT / "evals" / "cache"
EMBED_CACHE_PATH = CACHE_DIR / "query_embeddings.json"
RERANK_CACHE_PATH = CACHE_DIR / "rerank.json"

RECALL_KS = (1, 5, 10, TOP_N)  # recall@TOP_N: the most a reranker can reach
MRR_K = 10
FAIL_K = 5  # a question fails if no mode has gold in the top FAIL_K
SAVED_TOP = 10  # top ids saved per question and mode
GROUPS = {
    "type": ("keyword", "paraphrase", "topic_not_answer"),
    "source": ("generated", "manual"),
}

Question = dict[str, Any]


# --- cached Voyage calls ---------------------------------------------------


@dataclass
class Usage:
    embed_tokens: int = 0
    embed_api_calls: int = 0
    embed_cache_hits: int = 0
    rerank_tokens: int = 0
    rerank_api_calls: int = 0
    rerank_cache_hits: int = 0


def load_cache(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_cache(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")


class CachedVoyage:
    """Query embeddings and reranks backed by JSON files.

    Each distinct request counts once per run: as a cache hit if it was
    in the cache file, or as an API call otherwise. With read_cache=False
    every request goes to the API, and its result replaces the cached one;
    other cache entries are kept.
    """

    def __init__(self, read_cache: bool) -> None:
        self.read_cache = read_cache
        self.embeddings: dict[str, list[float]] = load_cache(EMBED_CACHE_PATH)
        self.reranks: dict[str, list[list[Any]]] = load_cache(RERANK_CACHE_PATH)
        self.seen: set[str] = set()
        self.usage = Usage()

    def embed(self, query: str) -> QueryVector:
        key = f"{EMBED_MODEL}|{DIMENSION}|{query}"
        if key not in self.seen and (not self.read_cache or key not in self.embeddings):
            vector, tokens = embed_query_with_usage(query)
            self.embeddings[key] = list(vector)
            self.usage.embed_tokens += tokens
            self.usage.embed_api_calls += 1
        elif key not in self.seen:
            self.usage.embed_cache_hits += 1
        self.seen.add(key)
        return tuple(self.embeddings[key])

    def rerank(self, query: str, candidates: list[Result]) -> list[Result]:
        ids = sorted(c["id"] for c in candidates)
        key = f"{RERANK_MODEL}|{query}|{','.join(ids)}"
        if key not in self.seen and (not self.read_cache or key not in self.reranks):
            ranked, tokens = rerank_with_usage(query, candidates)
            self.reranks[key] = [[r["id"], r["score"]] for r in ranked]
            self.usage.rerank_tokens += tokens
            self.usage.rerank_api_calls += 1
        elif key not in self.seen:
            self.usage.rerank_cache_hits += 1
        self.seen.add(key)
        by_id = {c["id"]: c for c in candidates}
        return [{**by_id[i], "score": score} for i, score in self.reranks[key]]

    def save(self) -> None:
        save_cache(EMBED_CACHE_PATH, self.embeddings)
        save_cache(RERANK_CACHE_PATH, self.reranks)


# --- evaluation ------------------------------------------------------------


def first_gold_rank(ids: list[str], gold: set[str]) -> int | None:
    """Position of the first gold chunk, from 1; None if absent."""
    return next((i for i, chunk_id in enumerate(ids, start=1) if chunk_id in gold), None)


def evaluate_question(
    question: Question, modes: list[str], voyage: CachedVoyage
) -> dict[str, dict[str, Any]]:
    """Per mode: rank of the first gold chunk, top ids and top-1 path."""
    gold = set(question["gold_chunk_ids"])
    results: dict[str, dict[str, Any]] = {}
    for mode in modes:
        candidates = retrieve_candidates(
            question["question"], mode, embed=voyage.embed, reranker=voyage.rerank
        )
        ids = [c["id"] for c in candidates]
        results[mode] = {
            "rank": first_gold_rank(ids, gold),
            "top10": ids[:SAVED_TOP],
            "top1_path": candidates[0]["path"] if candidates else None,
        }
    return results


def metrics(ranks: list[int | None]) -> dict[str, float]:
    """recall@k for RECALL_KS and MRR@10 over a list of first-gold ranks."""
    n = len(ranks)
    if n == 0:
        return {}
    out = {f"recall@{k}": sum(r is not None and r <= k for r in ranks) / n for k in RECALL_KS}
    out[f"mrr@{MRR_K}"] = sum(1 / r for r in ranks if r is not None and r <= MRR_K) / n
    return out


def all_metrics(
    questions: list[Question], per_question: list[dict[str, dict[str, Any]]], modes: list[str]
) -> dict[str, Any]:
    """Overall metrics per mode, plus breakdowns by type and source."""
    out: dict[str, Any] = {}
    for mode in modes:
        ranks = [r[mode]["rank"] for r in per_question]
        mode_metrics: dict[str, Any] = {"overall": metrics(ranks)}
        for field, values in GROUPS.items():
            mode_metrics[f"by_{field}"] = {
                value: {
                    "n": sum(q[field] == value for q in questions),
                    **metrics([r for q, r in zip(questions, ranks) if q[field] == value]),
                }
                for value in values
            }
        out[mode] = mode_metrics
    return out


# --- output ----------------------------------------------------------------


def print_summary(results: dict[str, Any], modes: list[str]) -> None:
    columns = [f"recall@{k}" for k in RECALL_KS] + [f"mrr@{MRR_K}"]
    print(f"\n{'mode':16}" + "".join(f"{c:>11}" for c in columns))
    for mode in modes:
        overall = results[mode]["overall"]
        print(f"{mode:16}" + "".join(f"{overall[c]:>11.3f}" for c in columns))


def print_groups(results: dict[str, Any], modes: list[str]) -> None:
    for field, values in GROUPS.items():
        groups = results[modes[0]][f"by_{field}"]
        header = "".join(f"{v + ' (n=' + str(groups[v]['n']) + ')':>26}" for v in values)
        print(f"\nrecall@5 / mrr@{MRR_K} by {field}")
        print(f"{'mode':16}{header}")
        for mode in modes:
            by = results[mode][f"by_{field}"]
            cells = "".join(
                f"{by[v]['recall@5']:>15.3f} / {by[v][f'mrr@{MRR_K}']:.3f}" if by[v]["n"]
                else f"{'-':>26}"
                for v in values
            )
            print(f"{mode:16}{cells}")


def failures(
    questions: list[Question], per_question: list[dict[str, dict[str, Any]]], modes: list[str]
) -> list[tuple[Question, dict[str, dict[str, Any]]]]:
    """Questions with no gold chunk in the top FAIL_K in any mode."""
    return [
        (q, r)
        for q, r in zip(questions, per_question)
        if all(r[m]["rank"] is None or r[m]["rank"] > FAIL_K for m in modes)
    ]


def print_failures(fails: list[tuple[Question, dict[str, dict[str, Any]]]], modes: list[str]) -> None:
    print(f"\nFailures: gold not in top {FAIL_K} in any mode ({len(fails)})")
    for q, r in fails:
        print(f"\n{q['id']} [{q['type']}, {q['source']}] {q['question']}")
        print(f"  gold: {', '.join(q['gold_chunk_ids'])}")
        for mode in modes:
            rank = r[mode]["rank"]
            rank_text = str(rank) if rank is not None else f">{TOP_N}"
            print(f"  {mode:15} rank {rank_text:>4}   top-1: {r[mode]['top1_path']}")


def git_state() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    return {"git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain"))}


def results_path(now: datetime, prefix: str = "") -> Path:
    """evals/results/{prefix}YYYY-MM-DD_HHMM.json, with -2, -3... if taken."""
    base = prefix + now.strftime("%Y-%m-%d_%H%M")
    path = RESULTS_DIR / f"{base}.json"
    n = 2
    while path.exists():
        path = RESULTS_DIR / f"{base}-{n}.json"
        n += 1
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate retrieval modes.")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--no-cache", action="store_true",
                        help="don't read the cache (it is still updated)")
    args = parser.parse_args()
    modes: list[str] = args.modes

    questions = read_jsonl(QUESTIONS_PATH)
    voyage = CachedVoyage(read_cache=not args.no_cache)
    print(f"{len(questions)} questions, modes: {', '.join(modes)}")

    per_question: list[dict[str, dict[str, Any]]] = []
    try:
        for i, question in enumerate(questions, start=1):
            per_question.append(evaluate_question(question, modes, voyage))
            if sys.stdout.isatty():
                print(f"\r  evaluated {i}/{len(questions)}", end="", flush=True)
        if sys.stdout.isatty():
            print()
    finally:
        voyage.save()

    results = all_metrics(questions, per_question, modes)
    print_summary(results, modes)
    print_groups(results, modes)
    fails = failures(questions, per_question, modes)
    print_failures(fails, modes)

    now = datetime.now()
    report = {
        "created_at": now.isoformat(timespec="seconds"),
        "config": {
            "modes": modes,
            "keyword_operator": KEYWORD_OPERATOR,
            "top_n": TOP_N,
            "rrf_k": RRF_K,
            "embed_model": EMBED_MODEL,
            "dimension": DIMENSION,
            "rerank_model": RERANK_MODEL,
            **git_state(),
            "n_questions": len(questions),
            "questions_path": str(QUESTIONS_PATH.relative_to(ROOT)),
        },
        "metrics": results,
        "failures": [q["id"] for q, _ in fails],
        "usage": asdict(voyage.usage),
        "questions": [
            {
                "id": q["id"],
                "type": q["type"],
                "source": q["source"],
                "gold_chunk_ids": q["gold_chunk_ids"],
                "results": {m: {"rank": r[m]["rank"], "top10": r[m]["top10"]} for m in modes},
            }
            for q, r in zip(questions, per_question)
        ],
    }
    path = results_path(now)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    u = voyage.usage
    print(f"\nWrote {path.relative_to(ROOT)}")
    print(f"Voyage tokens: embeddings {u.embed_tokens:,}, rerank {u.rerank_tokens:,}")
    print(f"embeddings: {u.embed_api_calls} API calls, {u.embed_cache_hits} from cache; "
          f"rerank: {u.rerank_api_calls} API calls, {u.rerank_cache_hits} from cache")
    return 0


if __name__ == "__main__":
    sys.exit(main())
