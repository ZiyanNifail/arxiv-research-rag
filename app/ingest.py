"""Ingestion CLI: `python -m app.ingest --categories cs.CL,cs.IR --per-category 300`."""
from __future__ import annotations

import argparse
import logging

from .config import get_settings
from .embeddings import build_embedder
from .pipeline import run_ingest
from .sources import DEFAULT_CATEGORIES, chunk_paper, fetch_documents
from .store import build_store


def main() -> None:
    p = argparse.ArgumentParser(description="Index recent arXiv paper abstracts.")
    p.add_argument("--categories", help="comma-separated arXiv categories (default: cs.CL,cs.IR,cs.AI,cs.LG)")
    p.add_argument("--terms", help="optional search terms, e.g. 'retrieval augmented generation'")
    p.add_argument("--per-category", type=int, default=250, help="newest N papers per category")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cats = [c.strip() for c in args.categories.split(",")] if args.categories else DEFAULT_CATEGORIES
    s = get_settings()
    docs = fetch_documents(cats, args.terms, args.per_category)
    stats = run_ingest(docs, chunk_paper, build_embedder(s), build_store(s, ("category", "year")))
    logging.info("done: %s", stats)


if __name__ == "__main__":
    main()
