"""Prepare the Gutenberg text of The Brothers Karamazov for RAG.

Input:  data/raw/karamazov.txt
Output: data/processed/karamazov_clean.md

Steps:
1. Cut the Project Gutenberg header and footer (START OF / END OF markers).
2. Drop the front matter: title page and table of contents.
3. Join the lines of each paragraph; separate paragraphs with a blank line.
4. Turn headings into Markdown: PART -> #, Book -> ##, Chapter -> ###.
5. Check: count parts, books and chapters and compare with the contents.

Run from the repository root:
    uv run python -m src.prepare
"""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "raw" / "karamazov.txt"
OUT_PATH = ROOT / "data" / "processed" / "karamazov_clean.md"

START_RE = re.compile(r"^\*\*\* START OF THE PROJECT GUTENBERG.*$", re.MULTILINE)
END_RE = re.compile(r"^\*\*\* END OF THE PROJECT GUTENBERG.*$", re.MULTILINE)

# Headings in the body of the book.
PART_RE = re.compile(r"^PART ([IVXLC]+)$")
BOOK_RE = re.compile(r"^Book ([IVXLC]+)\. (.+)$")
CHAPTER_RE = re.compile(r"^Chapter ([IVXLC]+)\.$")
SECTION_TITLES = {"EPILOGUE": "Epilogue", "FOOTNOTES": "Footnotes"}

# Entries in the table of contents.
TOC_PART_RE = re.compile(r"^Part [IVXLC]+$")
TOC_BOOK_RE = re.compile(r"^Book [IVXLC]+\. ")
TOC_CHAPTER_RE = re.compile(r"^Chapter [IVXLC]+\. ")

# A block whose lines (all but the last) are shorter than this is verse,
# a signature or a similar short-line block: its line breaks are kept.
# Prose in this file is wrapped at about 70 characters.
VERSE_MAX_LINE = 50


def read_raw(path: Path) -> str:
    """Read the raw text and normalize line endings."""
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def strip_gutenberg(text: str) -> str:
    """Step 1: keep only the text between the START OF and END OF markers."""
    start = START_RE.search(text)
    end = END_RE.search(text)
    if not start or not end:
        raise ValueError("Project Gutenberg START/END markers not found")
    return text[start.end() : end.start()]


def split_front_matter(text: str) -> tuple[str, str]:
    """Step 2: split off the title page and contents.

    Returns (contents, body). The body starts at the first PART heading.
    """
    contents = re.search(r"^Contents$", text, re.MULTILINE)
    body_start = re.search(r"^PART [IVXLC]+$", text, re.MULTILINE)
    if not contents or not body_start:
        raise ValueError("Contents or first PART heading not found")
    return text[contents.end() : body_start.start()], text[body_start.start() :]


def count_toc(contents: str) -> Counter[str]:
    """Count parts, epilogue, books and chapters listed in the contents."""
    counts: Counter[str] = Counter()
    for line in contents.splitlines():
        line = line.strip()
        if TOC_PART_RE.match(line):
            counts["parts"] += 1
        elif line == "Epilogue":
            counts["epilogue"] += 1
        elif TOC_BOOK_RE.match(line):
            counts["books"] += 1
        elif TOC_CHAPTER_RE.match(line):
            counts["chapters"] += 1
    return counts


def split_blocks(text: str) -> list[list[str]]:
    """Split text into blocks of non-empty lines separated by blank lines."""
    blocks = re.split(r"\n(?:[ \t]*\n)+", text)
    return [[line.rstrip() for line in b.split("\n")] for b in blocks if b.strip()]


def heading_markdown(lines: list[str]) -> tuple[str, str] | None:
    """Step 4: return (kind, markdown) if the block is a heading, else None."""
    first = lines[0].strip()
    if len(lines) == 1:
        if m := PART_RE.match(first):
            return "parts", f"# Part {m.group(1)}"
        if first in SECTION_TITLES:
            kind = "epilogue" if first == "EPILOGUE" else "section"
            return kind, f"# {SECTION_TITLES[first]}"
        if m := BOOK_RE.match(first):
            return "books", f"## Book {m.group(1)}. {m.group(2)}"
    if len(lines) == 2 and (m := CHAPTER_RE.match(first)):
        return "chapters", f"### Chapter {m.group(1)}. {lines[1].strip()}"
    return None


def indent_of(line: str) -> int:
    return len(line) - len(line.lstrip())


def split_by_indent(lines: list[str]) -> list[list[str]]:
    """Split a block where the indentation changes (e.g. an indented P.S.)."""
    groups: list[list[str]] = []
    for line in lines:
        if groups and (indent_of(line) > 0) == (indent_of(groups[-1][-1]) > 0):
            groups[-1].append(line)
        else:
            groups.append([line])
    return groups


def is_verse(lines: list[str]) -> bool:
    return len(lines) > 1 and all(len(line) < VERSE_MAX_LINE for line in lines[:-1])


def join_lines(lines: list[str]) -> str:
    """Join wrapped lines into one line.

    No space is added after a line ending in a dash or hyphen,
    so "word—" + "next" stays "word—next" and "non-" + "existence"
    becomes "non-existence".
    """
    out = ""
    for line in lines:
        if out and not out.endswith(("—", "-")):
            out += " "
        out += line
    return out


def paragraph_markdown(lines: list[str]) -> list[str]:
    """Step 3: turn a text block into one or more Markdown paragraphs."""
    paragraphs: list[str] = []
    for group in split_by_indent(lines):
        stripped = [line.strip() for line in group]
        if is_verse(stripped):
            paragraphs.append("\n".join(stripped))
        else:
            paragraphs.append(join_lines(stripped))
    return paragraphs


def to_markdown(body: str) -> tuple[str, Counter[str]]:
    """Steps 3 and 4: convert the body to Markdown and count headings."""
    out: list[str] = []
    counts: Counter[str] = Counter()
    for lines in split_blocks(body):
        heading = heading_markdown(lines)
        if heading:
            kind, md = heading
            counts[kind] += 1
            out.append(md)
        else:
            out.extend(paragraph_markdown(lines))
    return "\n\n".join(out) + "\n", counts


def check_counts(found: Counter[str], expected: Counter[str]) -> bool:
    """Step 5: print found vs contents counts; return True if they match."""
    ok = True
    print(f"{'':10} {'text':>6} {'contents':>9}")
    for kind in ("parts", "epilogue", "books", "chapters"):
        match = found[kind] == expected[kind]
        ok &= match
        mark = "ok" if match else "MISMATCH"
        print(f"{kind:10} {found[kind]:>6} {expected[kind]:>9}  {mark}")
    return ok


def main() -> int:
    text = strip_gutenberg(read_raw(RAW_PATH))
    contents, body = split_front_matter(text)
    markdown, found = to_markdown(body)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(markdown, encoding="utf-8")
    print(f"Wrote {OUT_PATH.relative_to(ROOT)} ({len(markdown):,} chars)\n")

    return 0 if check_counts(found, count_toc(contents)) else 1


if __name__ == "__main__":
    sys.exit(main())
