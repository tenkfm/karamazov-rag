"""Split the cleaned book into chunks for RAG.

Input:  data/processed/karamazov_clean.md
Output: data/processed/chunks.jsonl (one JSON object per line)

Steps:
1. Walk the #, ##, ### headings, tracking the current Part, Book and Chapter.
   Chunks never cross a chapter boundary. The Footnotes section is skipped.
2. Inside a chapter, collect paragraphs into a chunk while it is under
   ~500 tokens, never above ~800. A paragraph over the limit is split
   by sentences.
3. Start each next chunk with the last ~60 tokens of the previous one,
   as whole sentences (overlap).
4. Build chunk records with ids, path and source metadata.
5. Check: print chunk count and min/avg/max tokens; fail on an empty
   chunk or a chunk without a path.

Tokens are approximated as len(text) / 4.
"""

from __future__ import annotations

import json
import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IN_PATH = ROOT / "data" / "processed" / "karamazov_clean.md"
OUT_PATH = ROOT / "data" / "processed" / "chunks.jsonl"

TARGET_TOKENS = 500  # keep adding paragraphs while the chunk is below this
MAX_TOKENS = 800  # a chunk never grows above this
OVERLAP_TOKENS = 60  # desired overlap with the previous chunk
OVERLAP_MAX_TOKENS = 120  # skip the overlap if whole sentences can't fit

SOURCE = {
    "source": "gutenberg-28054",
    "title": "The Brothers Karamazov",
    "author": "Fyodor Dostoyevsky",
    "translator": "Constance Garnett",
}

PART_RE = re.compile(r"^# Part ([IVXLC]+)$")
EPILOGUE_RE = re.compile(r"^# Epilogue$")
FOOTNOTES_RE = re.compile(r"^# Footnotes$")
BOOK_RE = re.compile(r"^## Book ([IVXLC]+)\. (.+)$")
CHAPTER_RE = re.compile(r"^### Chapter ([IVXLC]+)\. (.+)$")

# End of a sentence: punctuation, optional closing quotes/brackets, whitespace,
# then something that can start a sentence.
SENTENCE_END_RE = re.compile(r"[.!?…]+[”’\"')\]]*\s+(?=[“‘\"'(\[_—A-Z0-9])")
# Words after which a period does not end a sentence.
ABBREVIATIONS = {"Mr", "Mrs", "Dr", "St", "Mme", "Mlle", "Messrs"}
INITIAL_RE = re.compile(r"(?:^|\s)[A-HJ-Z]$")  # single capital letter, not "I"


def n_tokens(text: str) -> int:
    """Approximate token count: len(text) / 4, rounded up."""
    return math.ceil(len(text) / 4)


def roman_to_int(roman: str) -> int:
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}
    total = 0
    for char, next_char in zip(roman, roman[1:] + " "):
        value = values[char]
        total += -value if values.get(next_char, 0) > value else value
    return total


# --- Step 1: walk headings -------------------------------------------------


@dataclass
class Chapter:
    part: str  # "Part II" or "Epilogue"
    part_num: int | None  # None for the epilogue
    book: str | None  # "Book V. Pro And Contra"; None in the epilogue
    book_num: int | None
    chapter: str  # "Chapter V. The Grand Inquisitor"
    chapter_num: int
    paragraphs: list[str] = field(default_factory=list[str])

    @property
    def id(self) -> str:
        if self.part_num is None:
            return f"ep-c{self.chapter_num:02d}"
        return f"p{self.part_num}-b{self.book_num}-c{self.chapter_num:02d}"

    @property
    def path(self) -> str:
        parts = [self.part]
        if self.book:
            parts.append(self.book.split(".")[0])  # "Book V"
        parts.append(self.chapter.split(".")[0])  # "Chapter V"
        return " > ".join(parts)


def read_chapters(markdown: str) -> list[Chapter]:
    """Group paragraphs by chapter, tracking the current Part and Book."""
    chapters: list[Chapter] = []
    part: str | None = None
    part_num: int | None = None
    book: str | None = None
    book_num: int | None = None
    skipping = False

    for block in markdown.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        if m := PART_RE.match(block):
            part, part_num = f"Part {m.group(1)}", roman_to_int(m.group(1))
            book = book_num = None
            skipping = False
        elif EPILOGUE_RE.match(block):
            part, part_num, book, book_num = "Epilogue", None, None, None
            skipping = False
        elif FOOTNOTES_RE.match(block):
            skipping = True
        elif skipping:
            continue
        elif m := BOOK_RE.match(block):
            book = block.removeprefix("## ")
            book_num = roman_to_int(m.group(1))
        elif m := CHAPTER_RE.match(block):
            if part is None:
                raise ValueError(f"Chapter outside a part: {block!r}")
            chapter = block.removeprefix("### ")
            num = roman_to_int(m.group(1))
            chapters.append(Chapter(part, part_num, book, book_num, chapter, num))
        elif block.startswith("#"):
            raise ValueError(f"Unknown heading: {block!r}")
        elif not chapters:
            raise ValueError(f"Text before the first chapter: {block[:60]!r}")
        else:
            chapters[-1].paragraphs.append(block)
    return chapters


# --- Step 2: sentences and paragraph splitting ----------------------------


def sentence_starts(text: str) -> list[int]:
    """Offsets where sentences start in text (always includes 0)."""
    starts = [0]
    for m in SENTENCE_END_RE.finditer(text):
        before = text[: m.start()]
        word = re.search(r"(\S+)$", before)
        if word and word.group(1).lstrip("“‘\"'(") in ABBREVIATIONS:
            continue
        if INITIAL_RE.search(before):
            continue
        starts.append(m.end())
    return starts


def split_sentences(text: str) -> list[str]:
    starts = sentence_starts(text) + [len(text)]
    return [text[a:b].strip() for a, b in zip(starts, starts[1:]) if text[a:b].strip()]


def split_by_words(text: str, limit: int) -> list[str]:
    """Last resort for a single sentence over the limit."""
    pieces: list[str] = []
    current = ""
    for word in text.split(" "):
        candidate = f"{current} {word}" if current else word
        if current and n_tokens(candidate) > limit:
            pieces.append(current)
            candidate = word
        current = candidate
    if current:
        pieces.append(current)
    return pieces


def split_long_paragraph(paragraph: str) -> list[str]:
    """Split a paragraph over MAX_TOKENS into pieces of ~TARGET_TOKENS."""
    pieces: list[str] = []
    current = ""
    for sentence in split_sentences(paragraph):
        if n_tokens(sentence) > MAX_TOKENS:
            if current:
                pieces.append(current)
                current = ""
            pieces.extend(split_by_words(sentence, TARGET_TOKENS))
            continue
        candidate = f"{current} {sentence}" if current else sentence
        if current and n_tokens(candidate) > TARGET_TOKENS:
            pieces.append(current)
            candidate = sentence
        current = candidate
    if current:
        pieces.append(current)
    return pieces


def chapter_units(chapter: Chapter) -> list[str]:
    """Paragraphs of a chapter, with over-long ones split by sentences.

    A paragraph counts as over-long if it would not fit into a chunk
    together with the overlap from the previous chunk.
    """
    units: list[str] = []
    for paragraph in chapter.paragraphs:
        if n_tokens(paragraph) > MAX_TOKENS - OVERLAP_MAX_TOKENS:
            units.extend(split_long_paragraph(paragraph))
        else:
            units.append(paragraph)
    return units


# --- Step 3: overlap -------------------------------------------------------


def tail_overlap(text: str) -> str:
    """Last whole sentences of text, about OVERLAP_TOKENS long.

    Takes sentences from the end until the overlap reaches OVERLAP_TOKENS.
    Returns "" if even the last sentence is over OVERLAP_MAX_TOKENS.
    """
    best = ""
    for start in reversed(sentence_starts(text)[1:]):
        candidate = text[start:].strip()
        if n_tokens(candidate) > OVERLAP_MAX_TOKENS:
            break
        best = candidate
        if n_tokens(candidate) >= OVERLAP_TOKENS:
            break
    return best


# --- Step 2 + 3: pack a chapter into chunk texts ---------------------------


def pack_chapter(units: list[str]) -> list[str]:
    """Collect paragraphs into chunks of ~TARGET_TOKENS, at most MAX_TOKENS.

    Each chunk after the first starts with an overlap from the previous one.
    """
    chunks: list[str] = []
    current: list[str] = []
    has_new = False  # current holds more than just the overlap

    def joined(parts: list[str]) -> str:
        return "\n\n".join(parts)

    for unit in units:
        if has_new and (
            n_tokens(joined(current)) >= TARGET_TOKENS
            or n_tokens(joined([*current, unit])) > MAX_TOKENS
        ):
            text = joined(current)
            chunks.append(text)
            overlap = tail_overlap(text)
            current = [overlap] if overlap else []
            if n_tokens(joined([*current, unit])) > MAX_TOKENS:
                current = []
            has_new = False
        current.append(unit)
        has_new = True

    if has_new:
        chunks.append(joined(current))
    return chunks


# --- Step 4: chunk records -------------------------------------------------


def build_records(chapters: list[Chapter]) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for chapter in chapters:
        for seq, text in enumerate(pack_chapter(chapter_units(chapter)), start=1):
            records.append(
                {
                    "id": f"{chapter.id}-{seq:03d}",
                    "part": chapter.part,
                    "book": chapter.book,
                    "chapter": chapter.chapter,
                    "path": chapter.path,
                    "seq": seq,
                    "parent_id": chapter.id,
                    "n_tokens": n_tokens(text),
                    "text": text,
                    **SOURCE,
                }
            )
    return records


def write_jsonl(records: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# --- Step 5: check ---------------------------------------------------------


def check_records(records: list[dict[str, object]], n_chapters: int) -> bool:
    """Print stats; return False if a chunk is empty or has no path."""
    sizes = [int(str(r["n_tokens"])) for r in records]
    print(f"chapters: {n_chapters}")
    print(f"chunks:   {len(records)}")
    print(f"tokens:   min {min(sizes)}, avg {sum(sizes) / len(sizes):.0f}, max {max(sizes)}")

    bad = [r["id"] for r in records if not str(r["text"]).strip() or not r["path"]]
    if bad:
        print(f"ERROR: empty chunk or missing path: {bad}", file=sys.stderr)
        return False
    return True


def main() -> int:
    chapters = read_chapters(IN_PATH.read_text(encoding="utf-8"))
    records = build_records(chapters)
    write_jsonl(records, OUT_PATH)
    print(f"Wrote {OUT_PATH.relative_to(ROOT)}\n")
    return 0 if check_records(records, len(chapters)) else 1


if __name__ == "__main__":
    sys.exit(main())
