import httpx
import pytest
from fastapi.testclient import TestClient

from app import engine as engine_mod
from app.embeddings import HashEmbedder
from app.engine import ResearchEngine, mmr, parse_queries
from app.llm import EchoLLM
from app.pipeline import run_ingest
from app.sources import RateLimitedClient, build_query, chunk_paper, fetch_documents, parse_feed
from app.store import Chunk, Hit, MemoryStore

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/2611.01234v2</id>
    <updated>2026-11-20T10:00:00Z</updated>
    <published>2026-11-18T10:00:00Z</published>
    <title>Self-Checking Retrieval-Augmented
      Generation Reduces Hallucination</title>
    <summary>We propose a verifier that checks each generated claim against retrieved passages,
      reducing hallucination in retrieval-augmented generation by 38 percent.</summary>
    <author><name>Aisha Rahman</name></author>
    <author><name>Wei Chen</name></author>
    <arxiv:primary_category term="cs.CL"/>
    <category term="cs.CL"/><category term="cs.IR"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2610.04321v1</id>
    <updated>2026-10-02T10:00:00Z</updated>
    <published>2026-10-02T10:00:00Z</published>
    <title>Label-Free Evaluation of RAG Pipelines</title>
    <summary>We evaluate retrieval-augmented generation systems without human labels using synthetic
      questions and answer-faithfulness scoring.</summary>
    <author><name>Maria Lopez</name></author>
    <arxiv:primary_category term="cs.IR"/>
    <category term="cs.IR"/>
  </entry>
</feed>"""


def test_parse_feed_strips_versions_and_whitespace():
    papers = parse_feed(FEED)
    assert [p["arxiv_id"] for p in papers] == ["2611.01234", "2610.04321"]
    assert papers[0]["title"] == "Self-Checking Retrieval-Augmented Generation Reduces Hallucination"
    assert papers[0]["authors"] == ["Aisha Rahman", "Wei Chen"]
    assert papers[0]["primary_category"] == "cs.CL" and papers[0]["categories"] == ["cs.CL", "cs.IR"]


def test_build_query():
    assert build_query("cs.CL") == "cat:cs.CL"
    assert build_query("cs.IR", "retrieval augmented generation") == 'cat:cs.IR AND all:"retrieval augmented generation"'
    with pytest.raises(ValueError):
        build_query()


def test_fetch_and_chunk_documents():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(dict(request.url.params))
        start = int(request.url.params["start"])
        return httpx.Response(200, text=FEED if start == 0 else "<feed xmlns='http://www.w3.org/2005/Atom'/>")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    docs = list(fetch_documents(["cs.CL", "cs.IR"], None, 5, client=client))
    assert [d.id for d in docs] == ["2611.01234", "2610.04321"]  # second category's duplicates dropped
    assert seen[0]["sortBy"] == "submittedDate" and seen[0]["search_query"] == "cat:cs.CL"
    chunk = chunk_paper(docs[0])[0]
    assert chunk.text.startswith("Self-Checking") and "Aisha Rahman" in chunk.text
    assert chunk.metadata["url"] == "https://arxiv.org/abs/2611.01234" and chunk.metadata["year"] == "2026"


def test_rate_limited_client_spaces_requests(monkeypatch):
    sleeps = []
    monkeypatch.setattr("app.sources.time.sleep", sleeps.append)
    client = RateLimitedClient(httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200))))
    client.get("https://export.arxiv.org/api/query")
    client.get("https://export.arxiv.org/api/query")
    assert len(sleeps) == 1 and sleeps[0] > 2.5


def test_parse_queries():
    text = "1. hallucination detection in RAG\n- claim verification retrieved evidence\n\n1. Hallucination detection in RAG\nok"
    assert parse_queries(text, 3) == ["hallucination detection in RAG", "claim verification retrieved evidence"]


def test_mmr_prefers_diverse_results():
    dup = [1.0, 0.0, 0.0]
    hits = [(Hit(Chunk(c, c, {}), 0), v) for c, v in [("a", dup), ("a2", dup), ("b", [0.6, 0.8, 0.0])]]
    assert [h.chunk.id for h in mmr([1.0, 0.1, 0.0], hits, 2, lambda_=0.5)] == ["a", "b"]
    assert [h.chunk.id for h in mmr([1.0, 0.1, 0.0], hits, 2, lambda_=1.0)] == ["a", "a2"]


class RewritingLLM:
    """Pretends to be Claude for the query-rewrite call, echoes for the answer."""

    def __init__(self):
        self.calls = 0
        self.echo = EchoLLM()

    def stream(self, system, messages, max_tokens=None):
        return self.echo.stream(system, messages, max_tokens)

    def complete(self, system, messages, max_tokens=None):
        if "search queries" in system:
            self.calls += 1
            return "label-free evaluation of RAG pipelines\nsynthetic questions faithfulness scoring"
        return self.echo.complete(system, messages, max_tokens)


def _engine(llm):
    store = MemoryStore()
    docs = [chunk_paper(d)[0] for d in fetch_documents(["cs.CL"], None, 5, client=httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text=FEED))))][:2]
    store.ensure_schema(256)
    e = HashEmbedder(256)
    store.upsert(docs, e.embed_documents([c.text for c in docs]))
    return ResearchEngine(e, store, llm, top_k=2)


def test_multi_query_retrieval_uses_rewrites():
    llm = RewritingLLM()
    eng = _engine(llm)
    queries = eng.expand("how do people test RAG without humans?")
    assert queries[0] == "how do people test RAG without humans?" and len(queries) == 3 and llm.calls == 1
    hits = eng.retrieve("how do people test RAG without humans?")
    assert {h.chunk.metadata["arxiv_id"] for h in hits} == {"2611.01234", "2610.04321"}


def test_echo_llm_skips_rewrite():
    assert _engine(EchoLLM()).expand("anything") == ["anything"]


def test_api(monkeypatch):
    eng = _engine(EchoLLM())
    monkeypatch.setattr(engine_mod, "get_engine", lambda: eng)
    from app import main
    monkeypatch.setattr(main, "get_engine", lambda: eng)
    api = TestClient(main.app)
    assert api.get("/health").status_code == 200
    assert "PaperPilot" in api.get("/").text
    assert api.get("/api/options/category").json() == ["cs.CL", "cs.IR"]
    r = api.post("/api/ask", json={"question": "label-free RAG evaluation", "filters": {"category": "cs.IR"}})
    body = r.json()
    assert r.status_code == 200 and body["sources"][0]["arxiv_id"] == "2610.04321"
    assert "[1]" in body["answer"]
    stream = api.post("/api/ask/stream", json={"question": "hallucination verifier"}).text
    assert "event: sources" in stream or '"type": "sources"' in stream


def test_ingest_pipeline():
    store = MemoryStore()
    docs = fetch_documents(["cs.CL"], None, 5, client=httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text=FEED))))
    stats = run_ingest(docs, chunk_paper, HashEmbedder(256), store)
    assert store.count() == 2 and stats
