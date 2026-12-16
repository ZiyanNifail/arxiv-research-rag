# PaperPilot: a research assistant over recent arXiv papers

Ask a research question and get a short, cited literature review drawn from the newest arXiv papers in AI, NLP and information retrieval. Built for R&D teams, analysts and founders who need to know "what's the state of the art on X?" without reading 200 abstracts.

> "How are people evaluating RAG systems without human labels?" → a grouped summary of the relevant papers, each with its key idea, authors and year, linked to its arXiv page.

![stack](https://img.shields.io/badge/FastAPI-Claude-7c3aed) ![stack](https://img.shields.io/badge/Qdrant-Cloud-dc244c) ![license](https://img.shields.io/badge/license-MIT-blue)

## What it shows

| Technique | Where |
|---|---|
| **Multi-query retrieval**: Claude rewrites the question into three search queries in the vocabulary papers use, and results from all of them are pooled | `app/engine.py` → `ResearchEngine.expand` |
| **Maximal Marginal Relevance (MMR) re-ranking** over the pooled candidates, so the answer draws on several distinct papers instead of near-duplicates | `app/engine.py` → `mmr` |
| **Polite API client**: a rate limiter keeps calls at least 3 seconds apart, as the arXiv API terms ask | `app/sources.py` → `RateLimitedClient` |
| **Contextual chunks**: each abstract is prefixed with title, authors, date and categories | `app/sources.py` → `chunk_paper` |
| **Metadata filters** by arXiv category and year (Qdrant payload indexes) | `app/store.py` |
| **Grounded, streamed answers** with numbered citations and a prompt-injection guard | `app/rag.py`, `POST /api/ask/stream` |

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion [GitHub Actions, weekly]
        A[arXiv API<br/>1 request / 3 s] --> B[Abstract chunker]
        B --> C[Embeddings API<br/>Voyage / OpenAI / Gemini]
        C --> D[(Qdrant Cloud)]
    end
    subgraph Serving [Render web service]
        U[Browser UI] --> F[FastAPI]
        F --> Q[Claude: rewrite into 3 queries]
        Q -->|search each query| D
        D --> M[Pool + MMR re-rank]
        M -->|sources + question| G[Claude]
        G -->|cited answer, streamed| U
    end
```

## Tech stack

Python 3.12 · FastAPI · Anthropic Claude (`claude-sonnet-5-5`, configurable) · Voyage AI embeddings (or OpenAI / Gemini) · Qdrant Cloud · Docker · Render · GitHub Actions · pytest

## Data source and licence

- **arXiv API** (`https://export.arxiv.org/api/query`), no key needed. Only metadata is indexed: title, authors, abstract, categories and dates. Full-text PDFs are not stored; every answer links to the paper's arXiv page.
- arXiv releases this metadata under **CC0 1.0**. Following the [API terms of use](https://info.arxiv.org/help/api/tou.html), the ingester makes at most one request every three seconds, and this project is not affiliated with or endorsed by arXiv.
- Thank you to arXiv for use of its open access interoperability.

## Deploy it (all cloud, free tiers)

1. **Vector database**: create a free cluster on [Qdrant Cloud](https://cloud.qdrant.io) and copy its URL and API key. The app creates the collection and payload indexes on first run.
2. **Keys**: get an [Anthropic API key](https://console.anthropic.com) and a [Voyage AI](https://www.voyageai.com) key (or use OpenAI / Gemini embeddings, see `.env.example`).
3. **Index papers**: in your GitHub repo add secrets `EMBED_API_KEY`, `QDRANT_URL` and `QDRANT_API_KEY`, then run **Actions → Ingest arXiv papers → Run workflow**. The default 250 newest papers in each of four categories takes about a minute of API time.
4. **Serve**: on [Render](https://render.com) choose *New → Blueprint*, pick this repo (it reads `render.yaml`), and fill in `ANTHROPIC_API_KEY`, `EMBED_API_KEY`, `QDRANT_URL` and `QDRANT_API_KEY`.
5. Open the Render URL and ask away.

The same Docker image also runs on Railway, Fly.io, Google Cloud Run or Azure Container Apps. Prefer Postgres? Set `VECTOR_STORE=pgvector` and `DATABASE_URL`.

## Run locally (optional)

```bash
cp .env.example .env          # fill in keys
pip install -r requirements.txt
python -m app.ingest --categories cs.CL,cs.IR --terms "retrieval augmented generation" --per-category 100
uvicorn app.main:app --reload # http://localhost:8000
```

No keys yet? `EMBED_PROVIDER=hash LLM_PROVIDER=echo VECTOR_STORE=memory` runs the whole pipeline offline (query rewriting is skipped in that mode).

## API

| Method | Path | Body | Returns |
|---|---|---|---|
| `POST` | `/api/ask` | `{"question": "...", "filters": {"category": "cs.IR", "year": "2026"}}` | `{"answer", "sources": [...]}` |
| `POST` | `/api/ask/stream` | same | SSE events: `sources`, `token`, `done` |
| `GET` | `/api/options/category` · `/year` | | filter values |
| `GET` | `/api/categories` | | names for common category codes |
| `GET` | `/api/stats` | | number of indexed papers |
| `GET` | `/docs` | | interactive OpenAPI docs |

## Example questions

- What are recent approaches to reducing hallucinations in retrieval-augmented generation?
- How are people evaluating RAG systems without human labels?
- Compare recent methods for long-context retrieval versus chunking.
- What is new in efficient fine-tuning of small language models?

## Configuration

All settings are environment variables; see [`.env.example`](.env.example). Key ones: `CLAUDE_MODEL`, `CLAUDE_EFFORT`, `MULTI_QUERY`, `EMBED_BASE_URL`, `EMBED_MODEL`, `EMBED_DIM`, `VECTOR_STORE`, `QDRANT_URL`, `TOP_K`, `RATE_LIMIT_PER_MINUTE`. Turning `MULTI_QUERY` off saves one short Claude call per question.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q                     # offline: mocked arXiv feed, in-memory Qdrant
```

## Project layout

```
app/
  sources.py     arXiv client (rate-limited) + Atom parser + chunker
  engine.py      multi-query expansion + MMR re-ranking
  rag.py         prompt, citations, streaming
  store.py       Qdrant / pgvector / in-memory adapters
  embeddings.py  OpenAI-compatible embeddings client
  llm.py         Claude client (Anthropic SDK)
  web.py, main.py, static/index.html
tests/
```

## Limitations

Answers are based on abstracts only, so they can't report details that appear only in a paper's body. Preprints on arXiv are not peer reviewed.

## License

MIT for the code. arXiv metadata is CC0.
