# PaperPilot: ask recent arXiv papers

Ask a research question and get a short, cited answer drawn from recent arXiv abstracts, with a link to every paper it uses.

**Live:** https://paperpilot.nifail-rag.workers.dev

Questions to try:

- What are recent approaches to reducing hallucinations in retrieval-augmented generation?
- How are people evaluating RAG systems without human labels?
- Compare recent methods for long-context retrieval versus chunking.
- What is new in efficient fine-tuning of small language models?

## What it covers

The index holds papers submitted in the last six months that arXiv lists under computation and language (cs.CL), information retrieval (cs.IR), artificial intelligence (cs.AI) or machine learning (cs.LG), and whose abstract mentions one of these topics:

- retrieval-augmented generation, dense retrieval or reranking
- long context
- hallucination in language models
- LLM as a judge, LLM judges
- small language models, parameter-efficient fine-tuning, or LoRA for language models

The four categories together get about 2,750 papers a week, far more than a free database and a free embedding allowance can hold. The topics match about 200 of them. The index never holds more than the newest 6,000, plus any papers added by a one-off run. Papers that pass six months drop out at the next weekly update. To change the coverage, edit `TOPICS` and `CATEGORIES` in `app/sources.py` and `WINDOW` and `MAX_PAPERS` in `app/ingest.py`.

## How it works

```mermaid
flowchart LR
    subgraph weekly [GitHub Actions, weekly, Python]
        A[arXiv API] --> B[One passage per abstract] --> C[Embed with bge-m3]
    end
    C --> D[(Postgres with pgvector)]
    subgraph worker [Cloudflare Worker, TypeScript]
        U[Page] --> Q[Write up to three more searches] --> W[Embed them together] --> S[One SQL search] --> M[Hosted language model] --> U
    end
    S <--> D
```

- **Several searches per question.** Papers rarely describe themselves in the words of a question, so a language model writes up to three extra search queries. They are checked before use. If that step fails or takes more than five seconds, the search goes ahead with the question alone.
- **Varied results.** The SQL function `arxiv_papers_search` finds up to 40 candidates over all the queries, keeps each paper's best similarity, and picks eight by maximal marginal relevance, so that near-copies of one idea do not fill the list. Papers too far from the question are left out. If nothing is left, the page says so and no answer is written.
- **Categories.** The filter matches any category a paper is listed under, not only its first.
- **Weekly update.** Every run reads the whole six-month window again, in pages of 500 with at least three seconds between requests. About 5% of the papers are listed more than two weeks after their submission date, so reading only the newest ones would miss them. Papers that have not changed are not embedded or written again. An empty page from arXiv is tried again, and then fails the run.
- **Answers** come from a low-cost hosted model on Cloudflare Workers AI and are streamed. It is told to use only the abstracts found and to cite each one.
- **Highlights show what a citation covers.** The page marks the words from the start of the sentence, or from the citation before, up to each citation, in the colour of its paper.

## Data source and licence

- [arXiv API](https://info.arxiv.org/help/api/index.html), no key needed. Only metadata is indexed: title, authors, abstract, categories and submission date. Full papers are not stored; every source links to its arXiv page.
- arXiv releases this metadata under CC0 1.0. Following the [API terms of use](https://info.arxiv.org/help/api/tou.html), ingestion makes at most one request every three seconds over one connection.
- Thank you to arXiv for use of its open access interoperability. This project is not affiliated with or endorsed by arXiv.

## Set it up yourself

You need a [Supabase](https://supabase.com) project, a [Cloudflare](https://dash.cloudflare.com) account and Node 24.

1. **Database.** Run `db/schema.sql` in the Supabase SQL editor. It creates the table, the read functions the site uses, a daily count of questions, and a role named `rag_ingest` that can write to this table only. Give that role a login and a password of your own:
   `alter role rag_ingest login password '...';`
2. **Index.** Add these repository secrets on GitHub, then run the workflow "Update the index" from the Actions tab. It also runs every Tuesday at 04:00 UTC. The first run is the long one. If it stops halfway, run it again: finished papers are kept. GitHub pauses scheduled workflows in a public repository after 60 days without a commit; the Actions tab then shows a button to turn them on again.
   - `DATABASE_URL`: the session pooler connection string (port 5432) for `rag_ingest`, in the form `postgresql://rag_ingest.<project-ref>:<password>@<pooler host>:5432/postgres`
   - `CLOUDFLARE_ACCOUNT_ID` and `CLOUDFLARE_API_TOKEN`: the token needs the permissions "Workers AI: Read" and, to deploy from GitHub, "Workers Scripts: Edit" and "Account Settings: Read"
   - `CLOUDFLARE_AI_TOKEN`: optional, a second token with only "Workers AI: Read". The workflow then uses it instead, so that a job that installs Python packages cannot deploy
3. **Site.** Put your project's address in `SUPABASE_URL` in `worker/wrangler.jsonc`, then:

   ```bash
   cd worker
   npm ci
   npx wrangler secret put SUPABASE_KEY   # the publishable key, not the secret one
   npm run deploy
   ```

   After this first time, a merge into `main` that changes `worker/` puts the site live by itself. Pull requests get no public preview, because an old version would stay reachable on its link.

To run it on your own machine, copy `.env.example` to `.env` for ingestion and `worker/.dev.vars.example` to `worker/.dev.vars` for the site:

```bash
pip install -r requirements.txt
python -m app.ingest --limit 200   # a quick trial with the newest 200 papers
cd worker && npm run dev           # uses your Cloudflare account for the models
```

Runs with `--limit`, `--categories` or `--terms` only add papers, at most 1,000. The next normal run removes the ones that do not belong to the coverage above.

Python packages are pinned with their hashes. To change or update them, edit `requirements.in`, then run:

```bash
uv pip compile --universal --python-version 3.12 --generate-hashes --upgrade requirements.in -o requirements.txt
uv pip compile --universal --python-version 3.12 --generate-hashes --upgrade requirements-dev.in -o requirements-dev.txt
```

## Limits

Each visitor can ask five questions a minute and 15 a day, and the site answers 80 questions a day in total. The numbers are in `worker/wrangler.jsonc` and `daily` in `worker/src/index.ts`. A day starts at midnight UTC, when the free allowance of Workers AI does. The database counts the questions under a keyed hash of the visitor's address that changes every day, and does not store the address.

## Tests

```bash
pip install -r requirements-dev.txt && pytest -q
cd worker && npm ci && npm run check && npm test
```

Both run offline. The Worker tests apply `db/schema.sql` to an in-memory Postgres and search it. Set `TEST_DATABASE_URL` to an empty Postgres with pgvector to test the Python storage code against a real one, as CI does.

## Limits

- Answers rest on abstracts only, so details that appear only in the body of a paper are missing.
- arXiv preprints are not peer reviewed.
- Answers are written by a small language model and can be wrong or leave something out. Read the linked paper before relying on one.
- Eight papers are used per question. An answer is a sample of recent work, not a complete review.
- Work outside the topics, categories and six months above is not in the index.
- Maths in abstracts is written in LaTeX. The model is asked to rewrite it as plain text, but the excerpts under the sources show it as it is.

## Licence

MIT for the code. The fonts in `worker/public/fonts` have their own licence, included there. arXiv metadata is CC0.
