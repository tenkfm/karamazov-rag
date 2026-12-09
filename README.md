# karamazov-rag

Retrieval-augmented generation (RAG) over Fyodor Dostoevsky's *The Brothers Karamazov*, in the English translation by Constance Garnett.

Ask questions about the novel and get answers grounded in passages retrieved from the text.

> Status: early skeleton. The pipeline modules exist but are not implemented yet.

## Stack

| Part | Choice |
|---|---|
| Language / tooling | Python 3.12, [uv](https://docs.astral.sh/uv/) |
| Vector store | PostgreSQL 17 + [pgvector](https://github.com/pgvector/pgvector) (Docker) |
| Embeddings | [Voyage AI](https://www.voyageai.com/) |
| Generation | Claude via the [Anthropic API](https://docs.anthropic.com/) |
| Config | `.env` via python-dotenv |

## Pipeline

| Step | Module | Purpose |
|---|---|---|
| 1 | `src/prepare.py` | Clean the raw Gutenberg text: strip header/footer, split into parts, books and chapters |
| 2 | `src/chunk.py` | Split chapters into overlapping chunks with metadata (part / book / chapter) |
| 3 | `src/embed.py` | Embed chunks with Voyage AI and store them in pgvector |
| 4 | `src/retrieve.py` | Embed the question and fetch the most similar chunks |
| 5 | `src/generate.py` | Answer the question with Claude, using retrieved chunks as context |

The Footnotes section is not chunked yet.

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
├── docker-compose.yml       # Postgres 17 + pgvector
├── pyproject.toml           # project metadata and dependencies
├── src/                     # pipeline modules
└── .env.example             # required environment variables
```
