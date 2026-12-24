"""Ingestion CLI: `python -m app.ingest [--categories cs.CV] [--terms "visual question answering"] [--limit 200]`."""
from __future__ import annotations

import argparse
import logging
from datetime import datetime, timedelta, timezone

import httpx

from .config import get_settings
from .embeddings import Embedder, build_embedder
from .pipeline import run_ingest
from .sources import CATEGORIES, chunk_paper, fetch_papers, topic_query
from .store import Chunk, PgStore, Store

# About 200 matching papers a week make 5,300 in six months, or 29 MB in the database.
WINDOW = timedelta(days=183)
MAX_PAPERS = 6000
# One-off runs stay small: the next update has to remove their papers, and it refuses to remove over half the index.
MAX_EXTRA_PAPERS = 1000


class PaperStore(PgStore):
    """A paper is one chunk with a fixed id, so when it was not embedded again there is nothing to write.
    This saves a transaction for each of the thousands of papers a weekly run finds unchanged."""

    def replace_document(self, doc_id: str, chunks: list[Chunk], vectors: dict[str, list[float]]) -> int:
        return super().replace_document(doc_id, chunks, vectors) if chunks[0].id in vectors else 0


def options(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Index recent arXiv abstracts. With any option the run only adds papers; "
                                            "the next run without options removes them again.")
    p.add_argument("--categories", help=f"comma-separated arXiv categories (default: {','.join(CATEGORIES)})")
    p.add_argument("--terms", help="a phrase to look for in abstracts, instead of the built-in topics")
    p.add_argument("--limit", type=int, help="only the newest N papers, at most 1000, for a quick trial")
    args = p.parse_args(argv)
    args.whole = not (args.categories or args.terms or args.limit)
    args.categories = [c.strip() for c in args.categories.split(",")] if args.categories else CATEGORIES
    return args


def update(client: httpx.Client, embedder: Embedder, store: Store, args: argparse.Namespace, now: datetime, **kw) -> dict:
    """Reads the whole window every time, not only what was submitted since the last run: arXiv lists about one
    paper in twenty more than two weeks after its submission date. Unchanged papers are not embedded again,
    and papers that have left the window are pruned."""
    since = (now - WINDOW).replace(hour=0, minute=0)
    limit = MAX_PAPERS if args.whole else min(args.limit or MAX_EXTRA_PAPERS, MAX_EXTRA_PAPERS)
    papers = fetch_papers(client, topic_query(args.categories, args.terms), since, now, limit=limit, **kw)
    return run_ingest(papers, chunk_paper, embedder, store, prune=args.whole)


def main() -> None:
    args = options()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    s = get_settings()
    with httpx.Client(headers={"User-Agent": "rag-ingest/1.0"}, timeout=90) as client, \
            PaperStore(s.database_url, "arxiv_papers") as store:
        logging.info("done: %s", update(client, build_embedder(s), store, args, datetime.now(timezone.utc)))


if __name__ == "__main__":
    main()
