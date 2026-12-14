"""Shared settings and helpers for the RAG pipeline and evals.

Loads .env from the repository root on import.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import anthropic
import voyageai.error
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATABASE_URL = os.environ["DATABASE_URL"]

EMBED_MODEL = "voyage-4"
DIMENSION = 1024
RERANK_MODEL = "rerank-2.5"

# Typographic variants folded together, so a quote typed with straight
# quotes still matches the book's curly ones.
CHAR_MAP = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "_": ""})

MAX_RETRIES = 6
BACKOFF_BASE_SECONDS = 1.0  # waits 1, 2, 4, 8, 16, 32 s

T = TypeVar("T")


def normalize(text: str) -> str:
    """Lowercase, collapse whitespace, fold quote marks, drop _italic_ marks."""
    return re.sub(r"\s+", " ", text.translate(CHAR_MAP)).strip().casefold()


def error_status(error: Exception) -> int | None:
    """HTTP status of a Voyage or Anthropic API error, if it has one."""
    if isinstance(error, anthropic.APIStatusError):
        return error.status_code
    if isinstance(error, voyageai.error.VoyageError):
        status = error.http_status
        if isinstance(status, int):
            return status
        if isinstance(error, voyageai.error.RateLimitError):
            return 429
        if isinstance(error, (voyageai.error.ServerError, voyageai.error.ServiceUnavailableError)):
            return 500
    return None


def is_retryable(error: Exception) -> bool:
    """True for rate limits (429) and server errors (5xx, including 529)."""
    status = error_status(error)
    return status is not None and (status == 429 or status >= 500)


def with_retries(call: Callable[[], T]) -> T:
    """Run call, retrying 429/5xx API errors with exponential backoff."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            return call()
        except (voyageai.error.VoyageError, anthropic.APIStatusError) as error:
            if not is_retryable(error) or attempt == MAX_RETRIES:
                raise
            wait = BACKOFF_BASE_SECONDS * 2**attempt
            print(f"  API error {error_status(error)}, retry in {wait:.0f}s")
            time.sleep(wait)
    raise AssertionError("unreachable")
