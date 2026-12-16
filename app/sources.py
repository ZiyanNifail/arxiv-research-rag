"""arXiv API source (https://info.arxiv.org/help/api/user-manual.html).

Only metadata (title, authors, abstract, categories, dates) is indexed. arXiv releases this
metadata under CC0 1.0. The API terms ask clients to make no more than one request every three
seconds over a single connection and not to imply that arXiv endorses the project.
"""
from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator

import httpx

from .chunking import clean
from .pipeline import Document
from .store import Chunk

log = logging.getLogger(__name__)
API = "https://export.arxiv.org/api/query"
REQUEST_INTERVAL = 3.1          # seconds between calls, per the arXiv API terms
PAGE_SIZE = 100
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
DEFAULT_CATEGORIES = ["cs.CL", "cs.IR", "cs.AI", "cs.LG"]
CATEGORY_NAMES = {
    "cs.CL": "Computation and Language", "cs.IR": "Information Retrieval", "cs.AI": "Artificial Intelligence",
    "cs.LG": "Machine Learning", "cs.CV": "Computer Vision", "cs.SE": "Software Engineering",
    "cs.CR": "Cryptography and Security", "stat.ML": "Machine Learning (Statistics)",
    "q-fin.CP": "Computational Finance", "econ.EM": "Econometrics",
}
_ID_VERSION = re.compile(r"v\d+$")


class RateLimitedClient:
    """Wraps httpx.Client so consecutive arXiv calls are at least REQUEST_INTERVAL apart."""

    def __init__(self, client: httpx.Client, interval: float = REQUEST_INTERVAL) -> None:
        self.client, self.interval, self._last = client, interval, 0.0

    def get(self, url: str, **kwargs) -> httpx.Response:
        wait = self._last + self.interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        try:
            return self.client.get(url, **kwargs)
        finally:
            self._last = time.monotonic()


def build_query(category: str | None = None, terms: str | None = None) -> str:
    parts = []
    if category:
        parts.append(f"cat:{category}")
    if terms:
        words = " ".join(re.findall(r"[\w\-]+", terms))
        parts.append(f'all:"{words}"' if " " in words else f"all:{words}")
    if not parts:
        raise ValueError("give a category, search terms, or both")
    return " AND ".join(parts)


def _flat(text: str | None) -> str:
    """arXiv wraps titles and abstracts at ~80 columns; join them back into single lines."""
    return " ".join(clean(text or "").split())


def parse_feed(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    papers = []
    for entry in root.findall("a:entry", NS):
        raw_id = (entry.findtext("a:id", "", NS) or "").rsplit("/abs/", 1)[-1]
        if not raw_id or entry.findtext("a:title", "", NS).strip() == "Error":
            continue
        primary = entry.find("arxiv:primary_category", NS)
        cats = [c.get("term") for c in entry.findall("a:category", NS) if c.get("term")]
        published = (entry.findtext("a:published", "", NS) or "")[:10]
        papers.append({
            "arxiv_id": _ID_VERSION.sub("", raw_id),
            "title": _flat(entry.findtext("a:title", "", NS)),
            "abstract": _flat(entry.findtext("a:summary", "", NS)),
            "authors": [_flat(a.findtext("a:name", "", NS)) for a in entry.findall("a:author", NS)],
            "published": published,
            "updated": (entry.findtext("a:updated", "", NS) or "")[:10],
            "primary_category": primary.get("term") if primary is not None else (cats[0] if cats else ""),
            "categories": cats,
        })
    return papers


def search_papers(query: str, max_results: int, client) -> Iterator[dict]:
    """Newest-first search, paged PAGE_SIZE at a time."""
    start = 0
    while start < max_results:
        params = {"search_query": query, "start": start, "max_results": min(PAGE_SIZE, max_results - start),
                  "sortBy": "submittedDate", "sortOrder": "descending"}
        resp = client.get(API, params=params, timeout=60)
        resp.raise_for_status()
        page = parse_feed(resp.text)
        if not page:
            break
        yield from page
        start += len(page)


def paper_to_document(p: dict) -> Document:
    authors = p["authors"]
    author_str = ", ".join(authors[:6]) + (" et al." if len(authors) > 6 else "")
    return Document(
        id=p["arxiv_id"],
        title=p["title"],
        url=f"https://arxiv.org/abs/{p['arxiv_id']}",
        text=p["abstract"],
        metadata={"arxiv_id": p["arxiv_id"], "authors": author_str, "published": p["published"],
                  "year": p["published"][:4], "category": p["primary_category"],
                  "categories": ", ".join(p["categories"])},
    )


def fetch_documents(categories: Iterable[str], terms: str | None, per_category: int,
                    client: httpx.Client | None = None) -> Iterator[Document]:
    own = client is None
    raw = client or httpx.Client(headers={"User-Agent": "paperpilot-rag/1.0"}, follow_redirects=True)
    limited = RateLimitedClient(raw) if own else raw
    seen: set[str] = set()
    try:
        for cat in categories:
            n = 0
            for paper in search_papers(build_query(cat, terms), per_category, limited):
                if paper["arxiv_id"] in seen or not paper["abstract"]:
                    continue
                seen.add(paper["arxiv_id"])
                n += 1
                yield paper_to_document(paper)
            log.info("%s: %d papers", cat, n)
    finally:
        if own:
            raw.close()


def chunk_paper(doc: Document) -> list[Chunk]:
    """Abstracts are short, so one chunk per paper, prefixed with who/when/where for context."""
    m = doc.metadata
    header = f"{doc.title} | {m['authors']} | {m['published']} | {m['categories']}"
    meta = {**m, "title": doc.title, "url": doc.url}
    return [Chunk(f"{doc.id}:abstract", f"{header}\n{doc.text}", meta)]
