"""arXiv API source (https://info.arxiv.org/help/api/user-manual.html).

Only metadata (title, authors, abstract, categories, dates) is indexed. arXiv releases it under CC0 1.0.
The API terms ask for at most one request every three seconds over a single connection.
"""
from __future__ import annotations

import logging
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime

import httpx

from .http import request_with_retry
from .pipeline import Document
from .store import Chunk

log = logging.getLogger("app.sources")
API = "https://export.arxiv.org/api/query"
REQUEST_INTERVAL = 3.1
RETRY_WAIT = 20.0  # arXiv keeps refusing for about a minute once it has started to
PAGE_SIZE = 500
PAGE_ATTEMPTS = 4
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom",
      "opensearch": "http://a9.com/-/spec/opensearch/1.1/"}

CATEGORIES = ("cs.CL", "cs.IR", "cs.AI", "cs.LG")
# These four categories get about 2,750 papers a week, too many to index. The topics below match about 200.
# arXiv stems words: "retriever" would also match every "retrieve" and "retrieval".
TOPICS = (
    'abs:"retrieval augmented"', "abs:RAG", 'abs:"dense retrieval"', "abs:reranking", 'abs:"long context"',
    '(abs:hallucination AND abs:"language model")', 'abs:"LLM as a judge"', 'abs:"LLM judge"',
    'abs:"LLM judges"', 'abs:"small language models"',
    'abs:"parameter efficient fine tuning"', '(abs:LoRA AND abs:"language model")',
)

# https://arxiv.org/category_taxonomy
CATEGORY_NAMES = {
    "cs.AI": "Artificial intelligence", "cs.AR": "Hardware architecture", "cs.CC": "Computational complexity",
    "cs.CE": "Computational engineering, finance, and science", "cs.CG": "Computational geometry",
    "cs.CL": "Computation and language", "cs.CR": "Cryptography and security",
    "cs.CV": "Computer vision and pattern recognition", "cs.CY": "Computers and society", "cs.DB": "Databases",
    "cs.DC": "Distributed, parallel, and cluster computing", "cs.DL": "Digital libraries",
    "cs.DM": "Discrete mathematics", "cs.DS": "Data structures and algorithms", "cs.ET": "Emerging technologies",
    "cs.FL": "Formal languages and automata theory", "cs.GL": "General literature", "cs.GR": "Graphics",
    "cs.GT": "Computer science and game theory", "cs.HC": "Human-computer interaction",
    "cs.IR": "Information retrieval", "cs.IT": "Information theory", "cs.LG": "Machine learning",
    "cs.LO": "Logic in computer science", "cs.MA": "Multiagent systems", "cs.MM": "Multimedia",
    "cs.MS": "Mathematical software", "cs.NA": "Numerical analysis", "cs.NE": "Neural and evolutionary computing",
    "cs.NI": "Networking and internet architecture", "cs.OH": "Other computer science", "cs.OS": "Operating systems",
    "cs.PF": "Performance", "cs.PL": "Programming languages", "cs.RO": "Robotics", "cs.SC": "Symbolic computation",
    "cs.SD": "Sound", "cs.SE": "Software engineering", "cs.SI": "Social and information networks",
    "cs.SY": "Systems and control", "eess.AS": "Audio and speech processing", "eess.IV": "Image and video processing",
    "eess.SP": "Signal processing", "eess.SY": "Systems and control", "stat.AP": "Applications",
    "stat.CO": "Computation", "stat.ME": "Methodology", "stat.ML": "Machine learning", "stat.TH": "Statistics theory",
}


def category_label(code: str) -> str:
    return f"{CATEGORY_NAMES[code]} ({code})" if code in CATEGORY_NAMES else code


def topic_query(categories: Iterable[str] = CATEGORIES, terms: str | None = None) -> str:
    categories = list(categories)
    for code in categories:
        if not re.fullmatch(r"[a-z-]+(\.[A-Za-z-]+)?", code):
            raise ValueError(f"Not an arXiv category: {code!r}")
    topics = [f'abs:"{" ".join(re.findall(r"[\w-]+", terms))}"'] if terms else TOPICS
    return f"({' OR '.join(f'cat:{c}' for c in categories)}) AND ({' OR '.join(topics)})"


def _flat(text: str) -> str:
    """Joins wrapped lines. Abstracts are plain text with LaTeX, so nothing in them is treated as markup."""
    return " ".join(text.split())


def _paper(entry: ET.Element) -> Document:
    def text(path: str) -> str:
        return _flat(entry.findtext(path, "", NS))

    arxiv_id = re.sub(r"v\d+$", "", text("a:id").rsplit("/abs/", 1)[-1])
    if text("a:title") == "Error" or "/api/errors" in arxiv_id:
        raise RuntimeError(f"arXiv rejected the query: {text('a:summary')}")
    primary = entry.find("arxiv:primary_category", NS).get("term")
    codes = dict.fromkeys([primary, *(c.get("term") for c in entry.findall("a:category", NS))])
    names = [_flat(a.findtext("a:name", "", NS)) for a in entry.findall("a:author", NS)]
    published = text("a:published")[:10]
    return Document(
        id=arxiv_id, title=text("a:title"), url=f"https://arxiv.org/abs/{arxiv_id}", text=text("a:summary"),
        metadata={"arxiv_id": arxiv_id, "published": published, "year": published[:4],
                  "authors": ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else ""),
                  "category": category_label(primary), "categories": [category_label(c) for c in codes]})


def parse_feed(xml_text: str) -> tuple[int, list[Document]]:
    """The number of papers that match the query, and the ones on this page."""
    root = ET.fromstring(xml_text)
    return int(root.findtext("opensearch:totalResults", "0", NS)), [_paper(e) for e in root.findall("a:entry", NS)]


def _page(client: httpx.Client, params: dict, sleep: Callable[[float], None]) -> tuple[int, list[Document]]:
    """One page of results. arXiv sometimes answers with an empty page, which is not the end of the list."""
    for attempt in range(1, PAGE_ATTEMPTS + 1):
        sleep(REQUEST_INTERVAL if attempt == 1 else RETRY_WAIT)
        resp = request_with_retry(client, "GET", API, params=params, sleep=lambda s: sleep(max(s, RETRY_WAIT)))
        if resp.is_error:
            raise RuntimeError(f"arXiv answered with HTTP {resp.status_code}")
        total, papers = parse_feed(resp.text)
        if papers:
            return total, papers
        log.warning("empty page from arXiv, attempt %d of %d", attempt, PAGE_ATTEMPTS)
    return 0, []


def fetch_papers(client: httpx.Client, query: str, since: datetime, until: datetime, *, limit: int,
                 sleep: Callable[[float], None] = time.sleep) -> Iterator[Document]:
    """Papers first submitted between two moments, newest first, at most `limit`."""
    window = f"submittedDate:[{since:%Y%m%d%H%M} TO {until:%Y%m%d%H%M}]"
    params = {"search_query": f"{query} AND {window}", "max_results": min(PAGE_SIZE, limit),
              "sortBy": "submittedDate", "sortOrder": "descending"}
    start, total = 0, 1
    while start < min(total, limit):
        found, papers = _page(client, {**params, "start": start}, sleep)
        if not papers:
            raise RuntimeError(f"arXiv returned no papers at position {start} of {total}, {PAGE_ATTEMPTS} times in a row")
        total = max(total, found)  # a total that shrinks midway would end the list early, and the rest would be pruned
        yield from papers[:limit - start]
        start += len(papers)
        log.info("read %d of %d matching papers", min(start, limit), total)


def chunk_paper(doc: Document) -> list[Chunk]:
    """An abstract is at most 1,920 characters, so a paper is one chunk."""
    header = f"{doc.title} | {', '.join(doc.metadata['categories'])}"
    return [Chunk(f"{doc.id}:abstract", f"{header}\n{doc.text}", {**doc.metadata, "title": doc.title, "url": doc.url})]
