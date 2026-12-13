# karamazov-rag

Retrieval-augmented generation (RAG) over Fyodor Dostoevsky's *The Brothers Karamazov*, in the English translation by Constance Garnett.

Ask questions about the novel and get answers grounded in passages retrieved from the text.

> Status: steps 1–4 (prepare, chunk, embed, retrieve) and the retrieval evals are done. Answer generation (step 5) is next.

## Stack

| Part | Choice |
|---|---|
| Language / tooling | Python 3.12, [uv](https://docs.astral.sh/uv/) |
| Vector store | PostgreSQL 17 + [pgvector](https://github.com/pgvector/pgvector) (Docker) |
| Embeddings / reranking | [Voyage AI](https://www.voyageai.com/): `voyage-4` (1024 dims), `rerank-2.5` |
| Generation | Claude via the [Anthropic API](https://docs.anthropic.com/) |
| Config | `.env` via python-dotenv |

## Pipeline

| Step | Module | Purpose |
|---|---|---|
| 1 | `src/prepare.py` | Clean the raw Gutenberg text: strip header/footer, split into parts, books and chapters |
| 2 | `src/chunk.py` | Split chapters into overlapping chunks with metadata (part / book / chapter) |
| 3 | `src/embed.py` | Embed chunks with Voyage AI and store them in pgvector |
| 4 | `src/retrieve.py` | Fetch the chunks most relevant to the question: vector search, reranked by Voyage (see [Retrieval evals](#retrieval-evals)) |
| 5 | `src/generate.py` | Answer the question with Claude, using retrieved chunks as context |

The Footnotes section is not chunked yet.

## Retrieval evals

Before building generation we measured how well each retrieval mode finds the passage that answers a question, and picked the default mode from the numbers.

### Retrieval modes

| Mode | How it ranks |
|---|---|
| `vector` | Cosine similarity of Voyage embeddings (pgvector HNSW), top 50 |
| `hybrid` | `vector` + Postgres full-text search (any word of the question, `ts_rank_cd`), merged with Reciprocal Rank Fusion |
| `hybrid+rerank` | Top 50 of `hybrid`, reordered by Voyage `rerank-2.5` |
| `vector+rerank` | Top 50 of `vector`, reordered by Voyage `rerank-2.5` — **default** |

### Question set

`evals/questions.jsonl`, one question per line:

```json
{"id": "h09", "question": "What happened to Smerdyakov after his last conversation with Ivan?",
 "type": "topic_not_answer", "answer": "He hanged himself.",
 "quote": "But now Smerdyakov’s dead, he has hanged himself, and who’ll believe you alone?",
 "extra_quotes": ["informed him Smerdyakov had taken his own life"],
 "gold_chunk_ids": ["p4-b11-c10-001", "p4-b11-c10-005"], "source": "manual"}
```

- **type** — `keyword` (the question shares words with the answer), `paraphrase` (same meaning, other words), `topic_not_answer` (the question is about a well-known scene, but the answer is stated somewhere else, often in passing).
- **source** — `generated` (written by Claude from one chunk, then reviewed by hand) or `manual` (written or drafted for difficulty and checked by hand).
- **gold chunks** — every chunk whose text contains `quote` or one of `extra_quotes` (case, whitespace and quote marks ignored). `extra_quotes` cover answers the book states in more than one place. Gold ids are recomputed from the quotes, so they survive re-chunking.

### Metrics

For each question we take the rank of the first gold chunk in the mode's top 50.

- **recall@k** — share of questions with a gold chunk in the top k. recall@5 matters most: about five chunks will go to the model as context. recall@50 is the ceiling for reranking, which can only reorder its 50 candidates.
- **MRR@10** — mean of 1 / rank (1 for first place, 0.5 for second, 0 below 10th): how high the answer is, not only whether it is there.

### Running

```bash
uv run python -m evals.generate_candidates          # draft questions with Claude -> evals/candidates.jsonl
uv run python -m evals.add_gold                     # recompute gold_chunk_ids from quotes
uv run python -m evals.run_evals                    # all modes
uv run python -m evals.run_evals --modes vector     # selected modes
uv run python -m evals.run_evals --no-cache         # call the APIs again (cache is updated, not wiped)
```

Query embeddings and rerank results are cached in `evals/cache/` (not in git), so a re-run costs no API tokens. Each run writes `evals/results/YYYY-MM-DD_HHMM.json` with the config (including the git commit), metrics, failures and the top 10 ids per question and mode.

### How we got here

**1. Generated questions.** 60 chunks were sampled, 12 from each part and the epilogue; Claude (`claude-sonnet-5-5`) wrote one question per chunk with an exact supporting quote. 57 passed the checks (3 had quotes over 25 words), 29 keyword and 28 paraphrase, for 119,517 input and 9,468 output tokens.

**2. First eval set: 52 questions.** After review, 43 generated questions were kept and 9 hard `topic_not_answer` questions were written by hand (h01–h09): 24 keyword, 19 paraphrase, 9 topic_not_answer.

**3. First run** (`evals/results/2026-12-09_1708.json`):

| Mode | recall@5 | MRR@10 | recall@50 |
|---|---|---|---|
| vector | 0.750 | 0.599 | 0.962 |
| hybrid | 0.615 | 0.490 | 0.923 |
| hybrid+rerank | 0.904 | 0.841 | 0.923 |

- Hybrid was worse than plain vector, most of all on paraphrases (recall@5 0.421 vs 0.789). The keyword side matches any word of the question and has no IDF, so common words pull in noise that fusion mixes into a good vector ranking.
- Reranking fixed that and gave the best result, but its ceiling is hybrid's recall@50 (0.923), below vector's (0.962).
- Generated questions were too easy: rerank found all 43 (recall@5 1.000). Only the 9 manual questions told the modes apart (0.444). Five questions failed in every mode: h01, h03, h05, h07, h09.

**4. `vector+rerank`** (`2026-12-13_1722.json`): the same recall@5 and MRR@10 as hybrid+rerank (0.904 / 0.841), with the higher recall@50 of vector (0.962). This run also exposed a bug: `--no-cache` used to overwrite the whole cache file; it now keeps other entries.

**5. Incomplete gold.** For h09 ("What happened to Smerdyakov…") rerank's top-1 chunk said he had taken his own life, but the gold, built from one quote, pointed only to a later chunk, so a correct answer counted as a miss. We added `extra_quotes` (`2026-12-13_1737.json`): rerank recall@5 0.904 → 0.923, MRR@10 0.841 → 0.857, manual questions 0.444 → 0.556, four failures left.

**6. More hard questions.** 24 more `topic_not_answer` and `paraphrase` questions (h10–h33) were drafted with exact quotes and scored before review: vector 0.667, hybrid 0.500, both rerank modes 0.917 recall@5. Most turned out easier than h01–h09 because they contain rare names; only h12 was a real miss. Review fixed one answer and one gold set and dropped six questions: two duplicates of existing ones, two whose answer is repeated in several places in the book (gold hard to mark fully), two that added nothing. 18 went into the set.

**7. Final set: 70 questions** — 24 keyword, 24 paraphrase, 22 topic_not_answer; 43 generated, 27 manual (`2026-12-13_1742.json`):

| Mode | recall@1 | recall@5 | recall@10 | recall@50 | MRR@10 | topic_not_answer recall@5 | manual recall@5 |
|---|---|---|---|---|---|---|---|
| vector | 0.514 | 0.714 | 0.829 | 0.971 | 0.600 | 0.409 | 0.481 |
| hybrid | 0.386 | 0.586 | 0.714 | 0.943 | 0.471 | 0.273 | 0.370 |
| hybrid+rerank | 0.771 | 0.929 | 0.929 | 0.943 | 0.842 | 0.773 | 0.815 |
| **vector+rerank** | 0.771 | 0.929 | 0.929 | 0.971 | 0.839 | 0.773 | 0.815 |

### Decision and limits

- **Reranking is clearly needed**: on `topic_not_answer` questions recall@5 rises from 0.41 to 0.77.
- **`vector+rerank` is the default.** It ties with `hybrid+rerank` (MRR@10 differs by 0.003, one question one place) and has the higher ceiling (recall@50 0.971 vs 0.943) without full-text search. The tie means the choice rests on simplicity, not on a measured gain. `hybrid` stays in the code for comparison.
- **The headline recall@5 of 0.929 is optimistic.** The 43 generated questions are all found; on the 27 manual ones it is 0.815. With 22 hard questions one question moves their score by about 4.5 points, so small effects are below what this set can detect.
- **Five misses remain** (h01, h03, h05, h07, h12), all of one kind: the question names a central event and the answer sits in a dialogue in another scene. Changing the retrieval mode did not help; query rewriting and passing more chunks to the model will be tried with generation.
- Gold built from quotes can still miss an answer phrased differently elsewhere in the book; two such cases were found and fixed.

## Data

`data/raw/karamazov.txt` is the plain-text edition from [Project Gutenberg, eBook #28054](https://www.gutenberg.org/ebooks/28054), *The Brothers Karamazov*, translated by Constance Garnett. The text is in the public domain in the USA. The file keeps the Project Gutenberg start and end markers.

## Setup

Requirements: [uv](https://docs.astral.sh/uv/getting-started/installation/), Docker, and API keys for Anthropic and Voyage AI.

```bash
# 1. Install dependencies
uv sync

# 2. Start Postgres with pgvector
docker compose up -d

# 3. Configure environment
cp .env.example .env
```

Fill in `.env`:

```env
ANTHROPIC_API_KEY=...
VOYAGE_API_KEY=...
DATABASE_URL=postgresql://rag:rag@localhost:5432/karamazov
```

The `DATABASE_URL` above matches the credentials in `docker-compose.yml`.

## Project layout

```
.
├── data/raw/karamazov.txt   # source text (Gutenberg #28054)
├── data/processed/          # cleaned text and chunks.jsonl
├── docker-compose.yml       # Postgres 17 + pgvector
├── pyproject.toml           # project metadata and dependencies
├── src/                     # pipeline modules
├── evals/                   # retrieval eval set, scripts and results
└── .env.example             # required environment variables
```
