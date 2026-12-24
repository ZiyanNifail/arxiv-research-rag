"""PaperPilot's own ingestion: the arXiv query, paging, parsing and what stays in the index."""
import re
from datetime import datetime, timezone

import httpx
import pytest

from app import ingest, sources
from app.embeddings import HashEmbedder
from app.ingest import PaperStore, options, update
from app.pipeline import run_ingest
from app.sources import CATEGORIES, chunk_paper, fetch_papers, parse_feed, topic_query
from app.store import Chunk, MemoryStore

from .test_kit import CountingEmbedder, pg  # noqa: F401  (pg is a fixture)

# Two entries as the API returned them on 2026-12-23, with links left out.
SCREENING = """<entry>
    <id>http://arxiv.org/abs/2606.26382v1</id>
    <title>Charting the Growth of Social-Physical HRI (spHRI): A Systematic Review Pipeline Augmented
      by Small Language Models</title>
    <updated>2026-06-24T21:09:20Z</updated>
    <summary>To support scalable review practices, we evaluated the extent to which small language models (SLMs; &lt; 1.5B parameters) can assist with title and abstract screening.
While no SLMs matched human reviewers' performance, the models operated locally.</summary>
    <category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.AI" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.DL" scheme="http://arxiv.org/schemas/atom"/>
    <published>2026-06-24T21:09:20Z</published>
    <arxiv:primary_category term="cs.CL"/>
    <author><name>Mayumi Mohan</name></author>
    <author><name>Ju-Hung Chen</name></author>
    <author><name>Alexis E. Block</name></author>
  </entry>"""
CAMOUFLAGE = r"""<entry>
    <id>http://arxiv.org/abs/2608.20378v2</id>
    <title>Truth Lies Deep: Countering Semantic Camouflage via Latent Intent Verification</title>
    <updated>2026-09-01T06:47:13Z</updated>
    <summary>Results indicate that while late-layer representations are indistinguishable from safe queries (Detection Rate $&lt; 20\%$), early-layer representations retain a ``harm signature'' for $x &lt; \infty$ and y &gt; 0.</summary>
    <category term="q-fin.CP" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.AI" scheme="http://arxiv.org/schemas/atom"/>
    <published>2026-06-27T06:47:13Z</published>
    <arxiv:primary_category term="cs.AI"/>
    <author><name>Md. Hasib Ur Rahman</name></author>
  </entry>"""
SINCE, UNTIL = datetime(2026, 6, 23, tzinfo=timezone.utc), datetime(2026, 12, 23, 4, 5, tzinfo=timezone.utc)


def entry(n, day="2026-12-10", abstract="We study retrieval."):
    return (f"<entry><id>http://arxiv.org/abs/2612.{n:05d}v1</id><title>Paper {n}</title><summary>{abstract}</summary>"
            f"<published>{day}T00:00:00Z</published><category term='cs.IR'/><arxiv:primary_category term='cs.IR'/>"
            f"<author><name>A. Author</name></author></entry>")


def feed(entries, total):
    return ('<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" xmlns:arxiv="http://arxiv.org/schemas/atom" '
            f'xmlns="http://www.w3.org/2005/Atom"><opensearch:totalResults>{total}</opensearch:totalResults>{"".join(entries)}</feed>')


class FakeArxiv:
    """Serves `papers`, newest first, like the API. `faults` maps a request number to a response."""

    def __init__(self, papers, faults=None):
        self.papers, self.faults, self.log = papers, faults or {}, []
        self.client = httpx.Client(transport=httpx.MockTransport(self.handle))

    def handle(self, request):
        self.log.append(dict(request.url.params))
        if fault := self.faults.get(self.count):
            return fault
        start, size = int(self.log[-1]["start"]), int(self.log[-1]["max_results"])
        return httpx.Response(200, text=feed(self.papers[start:start + size], len(self.papers)))

    @property
    def count(self):
        return sum(isinstance(item, dict) for item in self.log)

    def fetch(self, limit=5000, query="cat:cs.IR"):
        return list(fetch_papers(self.client, query, SINCE, UNTIL, limit=limit, sleep=self.log.append))


@pytest.fixture(autouse=True)
def small_pages(monkeypatch):
    monkeypatch.setattr(sources, "PAGE_SIZE", 3)


# --- the query -------------------------------------------------------------------------------
def test_query_covers_the_four_categories_and_the_topics():
    query = topic_query()
    assert query.startswith("(cat:cs.CL OR cat:cs.IR OR cat:cs.AI OR cat:cs.LG) AND (")
    assert 'abs:"retrieval augmented"' in query and 'abs:"long context"' in query
    assert "abs:retriever" not in query  # arXiv stems it, so it also matches every "retrieve" and "retrieval"


def test_query_takes_other_categories_and_terms_as_plain_words():
    assert topic_query(["cs.CV"], 'visual "question" answering) OR cat:hep-th') == \
        '(cat:cs.CV) AND (abs:"visual question answering OR cat hep-th")'
    with pytest.raises(ValueError, match="cs.CL OR"):
        topic_query(["cs.CL OR cat:cs.CV"])


def test_every_page_asks_for_the_same_window_sorted_by_submission_date():
    arxiv = FakeArxiv([entry(i) for i in range(7)])
    assert len(arxiv.fetch()) == 7
    requests = [r for r in arxiv.log if isinstance(r, dict)]
    assert [r["start"] for r in requests] == ["0", "3", "6"]
    assert {r["search_query"] for r in requests} == {"cat:cs.IR AND submittedDate:[202606230000 TO 202612230405]"}
    assert {(r["sortBy"], r["sortOrder"]) for r in requests} == {("submittedDate", "descending")}


# --- paging ----------------------------------------------------------------------------------
def test_reads_every_page_not_only_the_newest_hundred():
    arxiv = FakeArxiv([entry(i) for i in range(250)])
    assert len({d.id for d in arxiv.fetch()}) == 250


def test_requests_are_at_least_three_seconds_apart_also_when_retrying():
    arxiv = FakeArxiv([entry(i) for i in range(7)], faults={2: httpx.Response(503), 3: httpx.Response(429)})
    assert len(arxiv.fetch()) == 7
    waited, first = 0, True
    for item in arxiv.log:
        if isinstance(item, dict):
            assert first or waited >= 3
            waited, first = 0, False
        else:
            waited += item
    assert arxiv.count == 5


def test_an_empty_page_is_tried_again():
    arxiv = FakeArxiv([entry(i) for i in range(5)], faults={2: httpx.Response(200, text=feed([], 5))})
    assert len(arxiv.fetch()) == 5


def test_a_total_that_shrinks_midway_does_not_end_the_list_early():
    papers = [entry(i) for i in range(12)]
    arxiv = FakeArxiv(papers, faults={2: httpx.Response(200, text=feed(papers[3:6], 7))})
    assert len(arxiv.fetch()) == 12


@pytest.mark.parametrize("total", [0, 5])
def test_pages_that_stay_empty_fail_the_run(total):
    faults = {n: httpx.Response(200, text=feed([], total)) for n in range(2, 30)}
    arxiv = FakeArxiv([entry(i) for i in range(5)], faults)
    with pytest.raises(RuntimeError, match="no papers at position 3 of 5"):
        arxiv.fetch()
    assert arxiv.count == 1 + sources.PAGE_ATTEMPTS


def test_an_empty_first_page_fails_the_run_too():
    with pytest.raises(RuntimeError, match="no papers"):
        FakeArxiv([]).fetch()


def test_a_short_page_does_not_skip_papers():
    papers = [entry(i) for i in range(6)]
    arxiv = FakeArxiv(papers, faults={1: httpx.Response(200, text=feed(papers[:1], 6))})
    assert [d.title for d in arxiv.fetch()] == [f"Paper {i}" for i in range(6)]


def test_errors_from_arxiv_fail_the_run():
    with pytest.raises(RuntimeError, match="HTTP 400"):
        FakeArxiv([], faults={1: httpx.Response(400)}).fetch()
    error = "<entry><id>https://arxiv.org/api/errors#x</id><title>Error</title><summary>malformed query</summary></entry>"
    with pytest.raises(RuntimeError, match="malformed query"):
        FakeArxiv([], faults={1: httpx.Response(200, text=feed([error], 1))}).fetch()


def test_the_limit_keeps_the_newest_papers():
    arxiv = FakeArxiv([entry(i) for i in range(20)])
    assert [d.title for d in arxiv.fetch(limit=4)] == [f"Paper {i}" for i in range(4)]
    assert arxiv.count == 2


# --- parsing ---------------------------------------------------------------------------------
def test_a_paper_as_it_is_indexed():
    total, (doc,) = parse_feed(feed([SCREENING], 4462))
    assert total == 4462
    (chunk,) = chunk_paper(doc)
    assert chunk.id == "2606.26382:abstract"
    header, passage = chunk.text.split("\n", 1)
    assert header == ("Charting the Growth of Social-Physical HRI (spHRI): A Systematic Review Pipeline Augmented by Small "
                      "Language Models | Computation and language (cs.CL), Artificial intelligence (cs.AI), Digital libraries (cs.DL)")
    assert passage.startswith("To support scalable") and "(SLMs; < 1.5B parameters) can assist" in passage and "\n" not in passage
    assert chunk.metadata == {
        "title": header.split(" | ")[0], "url": "https://arxiv.org/abs/2606.26382", "arxiv_id": "2606.26382",
        "authors": "Mayumi Mohan, Ju-Hung Chen, Alexis E. Block", "published": "2026-06-24", "year": "2026",
        "category": "Computation and language (cs.CL)",
        "categories": ["Computation and language (cs.CL)", "Artificial intelligence (cs.AI)", "Digital libraries (cs.DL)"],
    }


def test_latex_and_comparison_signs_survive():
    _, (doc,) = parse_feed(feed([CAMOUFLAGE], 1))
    assert r"(Detection Rate $< 20\%$), early-layer" in doc.text
    assert r"for $x < \infty$ and y > 0." in doc.text
    _, (doc,) = parse_feed(feed([entry(1, abstract="for $a &lt;b&gt; c$ and $p&lt;s&gt;q$ we win")], 1))
    assert doc.text == "for $a <b> c$ and $p<s>q$ we win"


def test_the_primary_category_comes_first_and_unknown_codes_stay_codes():
    _, (doc,) = parse_feed(feed([CAMOUFLAGE], 1))
    assert doc.metadata["categories"] == ["Artificial intelligence (cs.AI)", "q-fin.CP"]


@pytest.mark.parametrize("count, shown", [
    (1, "A0"), (3, "A0, A1, A2"), (4, "A0, A1, A2 and 1 more"), (20, "A0, A1, A2 and 17 more")])
def test_authors_beyond_the_third_are_counted(count, shown):
    authors = "".join(f"<author><name>A{i}</name></author>" for i in range(count))
    _, (doc,) = parse_feed(feed([re.sub(r"<author>.*</author>", authors, entry(1))], 1))
    assert doc.metadata["authors"] == shown


def test_a_revision_that_leaves_the_text_alone_is_not_embedded_again():
    embedder, store = CountingEmbedder(), MemoryStore()
    for version, updated in ("v1", "2026-06-24"), ("v2", "2026-12-01"):
        text = SCREENING.replace("26382v1", f"26382{version}").replace("<updated>2026-06-24", f"<updated>{updated}")
        run_ingest(parse_feed(feed([text], 1))[1], chunk_paper, embedder, store, prune=True)
    assert embedder.count == 1


# --- what stays in the index -----------------------------------------------------------------
def run(papers, store, embedder, args=(), today=UNTIL):
    arxiv = FakeArxiv(papers)
    stats = update(arxiv.client, embedder, store, options(list(args)), today, sleep=lambda s: None)
    return stats, next(r for r in arxiv.log if isinstance(r, dict))["search_query"]


def test_each_run_reads_the_whole_window_and_drops_what_has_aged_out():
    store, embedder = MemoryStore(), CountingEmbedder()
    _, query = run([entry(i) for i in range(10)], store, embedder)
    assert query.endswith("submittedDate:[202606230000 TO 202612230405]")  # 183 days, from the start of the day
    # A week later: one new paper, one listed late with an old submission date, and two too old for the window.
    papers = [entry(11, "2026-12-24"), *(entry(i) for i in range(4)), entry(12, "2026-08-01"), *(entry(i) for i in range(4, 8))]
    stats, _ = run(papers, store, embedder)
    assert store.document_ids() == {f"2612.{i:05d}" for i in [*range(8), 11, 12]}
    assert (stats["embedded"], stats["deleted"], embedder.count) == (2, 2, 12)


def test_the_index_never_grows_past_its_limit(monkeypatch):
    monkeypatch.setattr(ingest, "MAX_PAPERS", 4)
    store = MemoryStore()
    run([entry(i) for i in range(9)], store, HashEmbedder(64))
    assert store.document_ids() == {f"2612.{i:05d}" for i in range(4)}


@pytest.mark.parametrize("args", [["--categories", "cs.CV"], ["--terms", "visual question answering"], ["--limit", "2"]])
def test_a_partial_run_never_removes_papers(args):
    store = MemoryStore()
    run([entry(i) for i in range(3)], store, HashEmbedder(64))
    run([entry(9), entry(8)], store, HashEmbedder(64), args)
    assert store.document_ids() == {f"2612.{i:05d}" for i in (0, 1, 2, 8, 9)}


def test_a_partial_run_adds_a_bounded_number_of_papers(monkeypatch):
    monkeypatch.setattr(ingest, "MAX_EXTRA_PAPERS", 5)
    store = MemoryStore()
    run([entry(i) for i in range(20)], store, HashEmbedder(64), ["--terms", "neural network"])
    assert len(store.document_ids()) == 5


def test_default_options():
    args = options([])
    assert tuple(args.categories) == CATEGORIES and args.terms is None and args.whole
    assert options(["--categories", "", "--terms", ""]).whole  # blank workflow inputs mean the default


def test_papers_that_did_not_change_are_not_written_again(pg):  # noqa: F811
    url, table = pg
    writes = []

    class Watched(PaperStore):
        def _run(self, work):
            writes.append(work)
            return super()._run(work)

    with Watched(url, table) as store:
        run([entry(i) for i in range(5)], store, HashEmbedder(1024))
        writes.clear()
        stats, _ = run([*(entry(i) for i in range(4)), entry(4, abstract="Revised.")], store, HashEmbedder(1024))
        assert stats["embedded"] == 1
        assert len(writes) == 3  # one read of the hashes, one write, one list of documents to prune
        assert store.document_ids() == {f"2612.{i:05d}" for i in range(5)}


def test_a_paper_is_one_chunk():  # PaperStore relies on this
    _, (doc,) = parse_feed(feed([entry(1, abstract="word " * 400)], 1))
    assert [type(c) for c in chunk_paper(doc)] == [Chunk]
