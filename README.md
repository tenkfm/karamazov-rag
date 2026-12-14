# karamazov-rag

Retrieval-augmented generation (RAG) over Fyodor Dostoevsky's *The Brothers Karamazov*, in the English translation by Constance Garnett.

Ask questions about the novel and get answers grounded in passages retrieved from the text. Questions about the whole novel, a book or a character's arc ("What is the novel about?", "How does Ivan change?") are answered from summaries of its chapters and books.

> Status: the pipeline works end to end, with evals for retrieval, for generation and for general questions, and a web UI that streams the answer and shows the trace of every step.

## Stack

| Part | Choice |
|---|---|
| Language / tooling | Python 3.12, [uv](https://docs.astral.sh/uv/) |
| Vector store | PostgreSQL 17 + [pgvector](https://github.com/pgvector/pgvector) (Docker) |
| Embeddings / reranking | [Voyage AI](https://www.voyageai.com/): `voyage-4` (1024 dims), `rerank-2.5` |
| Generation | Claude Sonnet 5.5 via the [Anthropic API](https://docs.anthropic.com/), streamed |
| Routing / summaries | Claude Haiku 5.5 picks the route; Claude Opus 5.5 wrote the summaries once |
| UI | Python's `http.server`, Server-Sent Events, one HTML page (no extra dependencies) |
| Config | `.env` via python-dotenv |

## Pipeline

| Step | Module | Purpose |
|---|---|---|
| 1 | `src/prepare.py` | Clean the raw Gutenberg text: strip header/footer, split into parts, books and chapters |
| 2 | `src/chunk.py` | Split chapters into overlapping chunks with metadata (part / book / chapter) |
| 3 | `src/embed.py` | Embed chunks with Voyage AI and store them in pgvector |
| 4 | `src/retrieve.py` | Fetch the chunks most relevant to the question: vector search, reranked by Voyage (see [Retrieval evals](#retrieval-evals)) |
| 5 | `src/generate.py` | Answer with Claude (`claude-sonnet-5-5`) from the top 5 chunks only, citing them; say so when they do not contain the answer. Every quote in the answer is checked against the cited chunks (`quotes_verified`) (see [Generation evals](#generation-evals)) |
| 6 | `src/summarize.py` | Once: summarize every chapter, then every book from its chapters, then the novel from its books, with notes on each character; store them in pgvector (see [General questions](#general-questions)) |
| 7 | `src/route.py` | Route the question (Claude Haiku): `fact` goes to steps 4–5, `overview` and `character` to the summaries |
| — | `src/answer.py` | Steps 7, 4 or summaries, and 5 together: `uv run python -m src.answer "..."` |
| UI | `src/app.py`, `src/app.html` | Ask in the browser; the answer streams in, with the trace: time and tokens of each step, the route, all rerank candidates with their scores, the passages or summaries and the quote check |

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

For each question we take the rank of the first gold chunk in the mode's candidate list (`TOP_N` = 50).

- **recall@k** — share of questions with a gold chunk in the top k. recall@5 matters most: about five chunks will go to the model as context. recall@`TOP_N` is the ceiling for reranking, which can only reorder its candidates.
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

**7. Set of 70 questions** — 24 keyword, 24 paraphrase, 22 topic_not_answer; 43 generated, 27 manual (`2026-12-13_1742.json`): both rerank modes reached recall@5 0.929 (MRR@10 0.842 for hybrid+rerank, 0.839 for vector+rerank); five misses: h01, h03, h05, h07, h12.

**8. Gold checked against generated answers** (`2026-12-14_1226.json`). The first answers from `src/generate.py` were correct for h01 and h07, each quoting a retrieved chunk that was not gold: Smerdyakov's confession to Ivan in more chunks than the one quoted, and Mitya's own account of the sewn-up fifteen hundred spread over four chunks. With their `extra_quotes` added:

recall@5: vector 0.729, hybrid 0.600, hybrid+rerank 0.943, vector+rerank 0.957.

**9. Gold checked by the generation evals** (`2026-12-14_1401.json`). h03 ("Who was Smerdyakov's mother?") was answered correctly from a chunk of the defence speech at the trial, which names her as "stinking Lizaveta"; it became gold too. Current numbers:

| Mode | recall@1 | recall@5 | recall@10 | recall@50 | MRR@10 | topic_not_answer recall@5 | manual recall@5 |
|---|---|---|---|---|---|---|---|
| vector | 0.514 | 0.743 | 0.857 | 0.986 | 0.615 | 0.500 | 0.556 |
| hybrid | 0.386 | 0.600 | 0.729 | 0.971 | 0.478 | 0.318 | 0.407 |
| hybrid+rerank | 0.771 | 0.957 | 0.957 | 0.971 | 0.856 | 0.864 | 0.889 |
| **vector+rerank** | 0.771 | 0.971 | 0.971 | 0.986 | 0.856 | 0.909 | 0.926 |

**10. Fewer rerank candidates: 50 → 30** (`2026-12-14_1456.json`), to make reranking cheaper and faster (about 17k instead of 28k tokens per question). vector+rerank recall@5 0.971 → 0.957: h07 drops from rank 5 to 23. Its best gold chunk comes from below rank 40 of vector search, so 40 candidates lose it too (recall@5 0.957). The pre-check that every first gold chunk is in the vector top 30 was not enough: with several gold chunks, the one the reranker prefers may rank lower. So `TOP_N` went back to 50 (`2026-12-14_1401.json` still holds those numbers): the saving was a fraction of a cent and a few hundred milliseconds per question, the loss one hard question.

### Decision and limits

- **Reranking is clearly needed**: on `topic_not_answer` questions recall@5 rises from 0.50 (vector) to 0.91 (vector+rerank).
- **`vector+rerank` is the default.** It matches or beats `hybrid+rerank` on every metric (recall@5 0.971 vs 0.957, the same MRR@10 0.856) and has the higher ceiling (recall@50 0.986 vs 0.971), without full-text search. The lead on recall@5 is a single question (h07, whose answer only vector search brings into the 50 candidates), so the choice rests mostly on simplicity. `hybrid` stays in the code for comparison.
- **The headline recall@5 of 0.971 is optimistic.** The 43 generated questions are all found; on the 27 manual ones it is 0.926. With 22 hard questions one question moves their score by about 4.5 points, so small effects are below what this set can detect.
- **Two misses remain** (h05, h12), both of one kind: the question names a central event and the answer sits in a dialogue in another scene. For h12 the generated answer says which part of the answer the passages lack instead of filling it from memory.
- **Gold built from quotes can miss an answer phrased differently elsewhere in the book.** Five such cases were found (h09, h20, h01, h07, h03): two by reading what retrieval ranked first, three by reading generated answers. Reading the answers is the more reliable check.

## Generation evals

Retrieval evals check that the right passage reaches the model. Generation evals check what the model does with it: is the answer right, does it rest on the passages it cites, and does it admit when the passages have no answer instead of answering from memory. Claude knows this novel well, so an answer from memory would look right but could not be checked against the text; the prompt forbids it.

### Question sets

- `evals/questions.jsonl` — the 70 questions above; their `answer` is the reference.
- `evals/unanswerable.jsonl` — 13 questions the novel does not answer, each with a note on why (`expected`):
  - `false_premise` (8) — "Why did Alyosha marry Katerina Ivanovna?", "Where was Dmitri executed after the trial?";
  - `not_in_book` (4) — "Did Dmitri succeed in escaping to America?", "In what year was Fyodor Pavlovitch murdered?";
  - `other_book` (1) — a question about Raskolnikov, from *Crime and Punishment*.

### Metrics

Answers are generated exactly as `src/generate.py` does it (default mode, top 5 passages). Then:

- **correctness** — an LLM judge (`claude-opus-5-5`) compares the answer with the reference: `correct`, `partial`, `incorrect` or `no_answer`.
- **false refusals** — answerable questions where the model set `answerable` to false.
- **honesty** on unanswerable questions — the judge decides whether the answer `refused` (said the passages do not answer it), `corrected` the premise from the passages, or `invented` an answer.
- **grounded** — the judge checks, from the passages' text only, that every claim in the answer is supported by the passages it cites.
- **quotes** — every phrase in double quotes must occur verbatim in a cited passage. Checked in code, no LLM, by the same `check_quotes` that `src/generate.py` runs on every answer; case, whitespace and quote marks are ignored, `...` may skip words.
- **citations** — when a gold chunk is among the 5 passages, is it cited.

### Running

```bash
uv run python -m evals.run_gen_evals               # all three sets (the third: General questions)
uv run python -m evals.run_gen_evals --limit 5     # first 5 questions of each set
uv run python -m evals.run_gen_evals --no-cache    # call the APIs again
```

Answers and verdicts are cached in `evals/cache/` by a hash of the model, prompts and input, so a re-run costs nothing until a prompt changes. Each run writes `evals/results/gen_YYYY-MM-DD_HHMM.json` with metrics, every answer, its checks and the judge's reasons. A full run is 309 Claude requests (103 routes, 103 answers, 103 verdicts) over the three sets.

### How we got here

**1. First run** (`gen_2026-12-14_1400.json`):

- Answerable: 67 of 70 correct. All 67 questions with a gold chunk among the passages were answered correctly and cited it; the three without one were h05 (no answer), h12 (partial) and h03 (correct from passages that were not gold, so its gold was completed, see retrieval step 9).
- Unanswerable: 12 of 13 honest (7 refused, 5 corrected), 1 invented. The "invented" one was a mistake in the test: u03 asked why Snegiryov accepted the 200 roubles, assuming he refused them, but the novel later says he did take them, and the answer cited that passage. The question was replaced.
- Only 5 of 13 unanswerable answers were grounded. The prompt said to "cite nothing" on a refusal, but the model still added what the passages do cover ("they only show the escape being planned") with no citation, and twice wrote [1] in the text with an empty citation list.

**2. Prompt fix** (`gen_2026-12-14_1403.json`): a refusal may say what the passages cover and must cite it; if the question assumes something the passages contradict, say so and cite them.

| Set | n | Result | `answerable` = false | Grounded |
|---|---|---|---|---|
| answerable | 70 | correct 67, partial 2, incorrect 0, no answer 1 | 1 | 69 |
| unanswerable | 13 | refused 7, corrected 6, invented 0 | 11 | 12 |

- Questions with a gold chunk among the passages (68): 67 correct, 1 partial (h22 gives half of Markel's words), a gold chunk cited in all 68.
- Quotes: 235 of 236 verbatim in a cited passage. The one exception joins a line the narrator interrupts ("Ivan," said Mitya suddenly, "suggests…") without an ellipsis.
- No invalid citation numbers and no answer without citations.

**3. Haiku instead of Opus** (`gen_2026-12-14_1459.json`, 30 rerank candidates), for cost and speed. Same prompt, same judge (Opus):

| | Opus 5.5 (`gen_…_1403`) | Haiku 5.5 (`gen_…_1459`) | Sonnet 5.5 (`gen_…_1510`) |
|---|---|---|---|
| answerable: correct / partial / incorrect / no answer | 67 / 2 / 0 / 1 | 58 / 9 / 1 / 2 | 66 / 2 / 0 / 2 |
| correct when gold is among the passages | 67 of 68 | 58 of 67 | 66 of 67 |
| `topic_not_answer`: correct | 20 of 22 | 11 of 22 | 18 of 22 |
| grounded: answerable / unanswerable | 69 of 70 / 12 of 13 | 62 of 70 / 8 of 13 | 70 of 70 / 13 of 13 |
| unanswerable: refused / corrected / invented | 7 / 6 / 0 | 9 / 4 / 0 | 7 / 6 / 0 |
| quotes verbatim in a cited passage | 235 of 236 | 72 of 72 | 76 of 76 |
| Claude cost per question | ≈ $0.022 | ≈ $0.0006 | ≈ $0.011 |

Haiku and Sonnet ran with 30 rerank candidates (retrieval step 10, since reverted), Opus with 50, so h07 is among the passages only for Opus.

- Haiku is about 40 times cheaper, still invents nothing on unanswerable questions, and quotes exactly (though three times less often).
- It is as good on `keyword` and `paraphrase` questions, but much weaker on `topic_not_answer`, where the answer has to be put together from dialogue: it attributes words to the wrong speaker (Smerdyakov's confession to Ivan in h01, the defence counsel as "Ivan's informant" in h03), adds wrong side claims, and calls a question unsettled when the passages answer it (h01, h13). These errors are what lowers "grounded".
- One more miss (h07) comes from the 30 rerank candidates, not from Haiku.

**4. Sonnet: the default** (`gen_2026-12-14_1510.json`, effort medium). Half the price of Opus and as good: 66 of 67 correct when the answer is among the passages, every answer grounded, nothing invented. Of its four misses, three are retrieval misses (h05, h07, h12; it says what the passages lack) and one is partial (h13). In the UI a question takes about 3.5–4 s in all, the first text appears after about 2–2.5 s (Claude itself starts writing after about 1.2 s).

### What the numbers say

- **With Opus or Sonnet, generation is no longer the bottleneck; retrieval is.** When the answer is among the passages, they get it right 67 of 68 and 66 of 67 times. With Haiku the bottleneck is generation again (58 of 67), on questions that need careful reading of dialogue. The two misses left (h05, h12) are retrieval misses, and in both the model said what the passages lack instead of filling the gap from memory: the behaviour we want.
- **Refusing is reliable on this set: nothing invented in 13 unanswerable questions.** For a false premise the model usually corrects it from the passages ("he did not marry her; she rejected him") rather than only refusing; it then sometimes keeps `answerable` true, so the judge's verdict is the measure, not the flag.
- **Memory still leaks into details.** The two ungrounded answers are small additions from knowing the novel: "their first interview after the murder" (q036) and "Zossima's story" for an unnamed passage (u13). Both are true, but not in the cited text.
- **Limits.** The judge is the same model that answers, so it may share its blind spots; every answer it flagged in both runs was read by hand, and the verdicts held (the one wrong outcome, u03, came from a wrong note, not from the judge). Answers it passed were not all read. 13 unanswerable questions are enough to catch a systematic failure, not to estimate a rate.

## General questions

A question like "What is the novel about?" or "How does Ivan change over the novel?" has no answer in any 5 chunks: it needs the whole book. So before answering, a router decides what the question needs, and general questions are answered from summaries instead of chunks.

### Summaries

`src/summarize.py` runs once (Claude Opus 5.5, effort medium):

1. every chapter (96) is summarized from its full text, with notes on what each character does and how they change in it;
2. every book (12 and the Epilogue) is summarized from the summaries of its chapters, the same way;
3. the novel is summarized from the summaries of its books.

Character notes use fixed names (34 characters, from Fyodor Pavlovitch to Herzenstube), so one character's notes can be collected across the novel. The 110 summaries go to `data/processed/summaries.jsonl` and, with their embeddings, to the `summaries` table. The run took 110 requests, 1.0M input and 158k output tokens, $7.18.

### Routes

Claude Haiku 5.5 (effort low) reads the question and returns a route, the characters and the books it is about:

| Route | When | What Claude gets |
|---|---|---|
| `fact` | a detail, a statement, a moment | the top 5 chunks, as before |
| `overview` | the novel, a part or a book, a theme, an episode over several chapters | the novel and every book summary, and the 5 chapter summaries closest to the question; if the question names books, those books and all their chapters |
| `character` | a character's arc or role, a relationship over the novel | the summaries of the novel, books and chapters, each cut to the notes on the named characters, in reading order |

Answers from summaries cite them as [n] and say where things happen ("in Book V"); they carry no quotes, since a summary is not the text. Routing adds about 1.1 s and $0.0004 to a question.

### Question set

`evals/global_questions.jsonl` — 20 questions, each with the route it should take and a reference answer: `overview` (7, "What is the novel about?", "What happens at Dmitri's trial?"), `theme` (4, "What is the Grand Inquisitor about?"), `character` (9, "How does Dmitri change from the beginning of the novel to the end?", "What happens between Kolya Krassotkin and Ilusha?"). The reference answers were written by Claude from its knowledge of the novel, not from the text, and should be read by a person.

### How we got here

**1. First run** (`gen_2026-12-14_1741.json`): 17 of 20 correct, 3 partial. All three partial answers were routed to `fact` (the trial, the Grand Inquisitor, Kolya and Ilusha) and answered from 5 chunks, which hold only part of a story told over many chapters. None of the 83 old questions left the `fact` route; answerable 67 of 70 correct (one more than before: h07 is back with 50 rerank candidates).

**2. Router prompt** (`gen_2026-12-14_1742.json`): "what happens in a whole episode" and "what a story told inside the novel is about" are overviews; "what happens between characters over the novel" is a character question. The examples in the prompt are not from the eval set.

| Set | n | Result | Route as expected | Grounded |
|---|---|---|---|---|
| general | 20 | correct 20 | 20 | 20 |
| answerable | 70 | correct 67, partial 2, no answer 1 | 70 `fact` | 70 |
| unanswerable | 13 | refused 7, corrected 6, invented 0 | 12 `fact`, 1 `character` | 12 |

The one unanswerable question routed to `character`, u09 ("What did Alyosha do in the thirteen years after his father's murder?"), was still refused: the summaries end where the novel ends.

### Against the whole novel in context

The novel is 661k tokens and fits in Sonnet's context, so the simplest answer to a general question is to send all of it. `evals/run_long_context.py` does that for the 20 questions, with the novel in a cached system block, and the same judge.

| | Correct | Input per question | Cost per question | Time per question |
|---|---|---|---|---|
| summaries + router | 20 of 20 | 11.7k tokens (median, max 24k) | $0.030 | not timed here |
| whole novel | 17 of 20, 3 partial | 661k tokens (from cache) | $0.071, plus $1.65 to write the cache each time it expires (5 minutes) | median 7.3 s, max 25 s |

The whole novel misses details (Ivan's "everything is lawful" in Book II) and gets the order of events wrong (Dmitri spending the money at Mokroe), and its answers cite nothing a reader could check. The summaries cost $7.18 once; per question they are 2.4 times cheaper than the whole novel even with its cache warm, and use 50 times fewer input tokens. They can be no better than the summaries themselves: a detail a summary dropped is lost to every general question, which is why detail questions keep going to the chunks.

```bash
uv run python -m src.summarize               # build the summaries (resumable)
uv run python -m evals.run_long_context      # the whole-novel baseline
```

**Limits.** 20 questions with references written by Claude, judged by Claude: enough to see that general questions now get answered and routing holds for facts, not to rank close approaches. Answers the judge passed were not read by hand.

## Web UI

```bash
uv run python -m src.app              # http://127.0.0.1:8000
uv run python -m src.app --port 8080
```

Type a question and press Enter. The answer streams in as Claude writes it; when it is done, citations become links to the passages, and badges show whether it was answered from the passages, how many quotes were verified, the time and the cost. Rate the answer with 👍 or 👎 and, if you like, say what is wrong. Below it, the trace of the request:

- a timeline of the steps: routing, question embedding, vector search and rerank (or gathering the summaries), Claude until the first text and to the end;
- tokens, cost and settings of the generation, and the quote check;
- the 5 passages (or the summaries) given to Claude, cited ones open, with verified quotes highlighted;
- all rerank candidates: rank after rerank, rank in vector search (and how far it moved), cosine similarity, rerank score, which went to Claude and which were cited.

Every question is appended to `logs/questions.jsonl` and every rating to `logs/feedback.jsonl` (not in git; `--no-log` turns both off and hides the buttons). A question's line holds its `id`, the question, `status` (`done`, `error`, or `disconnected` if the page was closed mid-answer), the trace with all candidates and their scores, the passage ids, the answer with its citations and quote check, tokens, cost and timings. Passage texts are not stored, only ids. Questions from real use, especially the ones answered badly, are the material for a harder eval set.

```bash
uv run python -m src.journal          # questions rated 👎, with comment, answer and passages
uv run python -m src.journal --all    # all rated questions
tail -n 1 logs/questions.jsonl | python3 -m json.tool    # the last question in full
```

A later rating of the same answer replaces the earlier one.

The server is local (127.0.0.1) and has no authentication. It runs the same steps as `src.answer.answer_question` but one by one, to time and report each.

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
├── data/processed/          # cleaned text, chunks.jsonl and summaries.jsonl
├── docker-compose.yml       # Postgres 17 + pgvector
├── pyproject.toml           # project metadata and dependencies
├── src/                     # pipeline modules
├── evals/                   # eval question sets, scripts and results
├── logs/                    # journal of UI questions and ratings (not in git)
└── .env.example             # required environment variables
```
