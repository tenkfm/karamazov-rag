"""Journal of questions asked in the web UI, and the reader's ratings.

logs/questions.jsonl: one JSON object per question (not empty ones),
written by src/app.py when the request ends: id, question, status (done /
error / disconnected), the trace without passage texts, the answer and
its checks, tokens, cost and timings.

logs/feedback.jsonl: one line per rating from the 👍/👎 buttons: id of the
question, rating (up / down), optional comment. A later rating of the same
question replaces an earlier one.

Both files are not in git. Questions from real use, above all the ones
rated down, are material for a harder eval set. This module also prints
the rated questions:

    uv run python -m src.journal          # questions rated down
    uv run python -m src.journal --all    # all rated questions
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from src.config import ROOT

LOG_PATH = ROOT / "logs" / "questions.jsonl"
FEEDBACK_PATH = ROOT / "logs" / "feedback.jsonl"
RATINGS = ("up", "down")
MAX_COMMENT_CHARS = 2000
ID_RE = re.compile(r"[0-9a-f]{12}")

Record = dict[str, Any]


class Journal:
    """Appends questions and ratings as JSON lines (if enabled)."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.lock = threading.Lock()

    def start(self, question: str, config: dict[str, Any]) -> Record:
        return {
            "id": uuid.uuid4().hex[:12],
            "time": now(),
            "question": question,
            "status": "disconnected",  # until done or error
            "config": config,
        }

    @staticmethod
    def record_event(record: Record, event: str, data: dict[str, Any]) -> None:
        """Keep what an event says about the request, without passage texts."""
        if event == "trace":
            step = {key: value for key, value in data.items() if key != "candidates"}
            if "candidates" in data:
                step["candidates"] = [
                    {key: value for key, value in c.items() if key != "snippet"}
                    for c in data["candidates"]
                ]
            record.setdefault("trace", {})[data["step"]] = step
        elif event == "passages":
            record["passages"] = [
                {key: p[key] for key in ("n", "id", "path", "score")} for p in data["passages"]
            ]
        elif event == "done":
            record.update({key: value for key, value in data.items()
                           if key not in ("request_id", "model", "effort", "mode")})
            record["status"] = "done"
        elif event == "error":
            record["status"] = "error"
            record["error"] = data["message"]

    def write(self, record: Record) -> None:
        self.append(LOG_PATH, record)

    def rate(self, data: Any) -> str | None:
        """Save a rating from the page; returns an error message if invalid."""
        if not isinstance(data, dict):
            return "expected a JSON object"
        request_id, rating, comment = data.get("id"), data.get("rating"), data.get("comment", "")
        if not isinstance(request_id, str) or not ID_RE.fullmatch(request_id):
            return "bad id"
        if rating not in RATINGS:
            return f"rating must be one of {RATINGS}"
        if not isinstance(comment, str):
            return "comment must be a string"
        self.append(FEEDBACK_PATH, {
            "id": request_id, "time": now(), "rating": rating,
            "comment": comment.strip()[:MAX_COMMENT_CHARS],
        })
        return None

    def append(self, path: Path, record: Record) -> None:
        if not self.enabled:
            return
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self.lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(line)


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# --- reading ---------------------------------------------------------------


def read_lines(path: Path) -> list[Record]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def rated_questions(only_down: bool) -> list[tuple[Record, Record]]:
    """(question, its latest rating) in the order the questions were asked."""
    latest = {f["id"]: f for f in read_lines(FEEDBACK_PATH)}  # later lines win
    return [
        (q, latest[q["id"]])
        for q in read_lines(LOG_PATH)
        if q.get("id") in latest and (not only_down or latest[q["id"]]["rating"] == "down")
    ]


def print_rated(rated: list[tuple[Record, Record]]) -> None:
    for q, f in rated:
        mark = "👍" if f["rating"] == "up" else "👎"
        print(f"\n{mark} {q['time']}  {q['id']}  {q['question']}")
        if f["comment"]:
            print(f"  comment: {f['comment']}")
        print(f"  answer:  {q.get('answer') or q.get('error') or q['status']}")
        if q.get("passages"):
            cited = set(q.get("citations", []))
            print("  passages: " + ", ".join(
                f"{'*' if p['n'] in cited else ''}[{p['n']}] {p['path']} {p['id']}" for p in q["passages"]
            ))


def main() -> int:
    parser = argparse.ArgumentParser(description="Print questions rated in the web UI.")
    parser.add_argument("--all", action="store_true", help="also questions rated up")
    args = parser.parse_args()
    rated = rated_questions(only_down=not args.all)
    asked = len(read_lines(LOG_PATH))
    kind = "rated" if args.all else "rated down"
    print(f"{asked} question{'' if asked == 1 else 's'} in {LOG_PATH.relative_to(ROOT)}, "
          f"{len(rated)} {kind}")
    print_rated(rated)
    return 0


if __name__ == "__main__":
    sys.exit(main())
