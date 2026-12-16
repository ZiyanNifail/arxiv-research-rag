"""HTTP entrypoint: `uvicorn app.main:app`."""
from .engine import get_engine
from .sources import CATEGORY_NAMES
from .web import create_app

BRANDING = {
    "title": "PaperPilot",
    "tagline": "Ask research questions across recent arXiv papers. Answers cite the papers they come from.",
    "accent": "#7c3aed",
    "examples": [
        "What are recent approaches to reducing hallucinations in retrieval-augmented generation?",
        "How are people evaluating RAG systems without human labels?",
        "Compare recent methods for long-context retrieval versus chunking.",
        "What is new in efficient fine-tuning of small language models?",
    ],
    "filters": [{"key": "category", "label": "Category", "options": "/api/options/category"},
                {"key": "year", "label": "Year", "options": "/api/options/year"}],
    "meta_fields": ["authors", "published", "category"],
    "stream": True,
    "footer": "Metadata from the <a href='https://info.arxiv.org/help/api/index.html'>arXiv API</a> (CC0). "
              "Thank you to arXiv for use of its open access interoperability. Not affiliated with or "
              "endorsed by arXiv.",
}

app = create_app(lambda: get_engine(), BRANDING, allowed_filters=("category", "year"))


@app.get("/api/options/category")
def category_options() -> list[str]:
    return get_engine().store.distinct("category")


@app.get("/api/options/year")
def year_options() -> list[str]:
    return sorted(get_engine().store.distinct("year"), reverse=True)


@app.get("/api/categories")
def category_names() -> dict[str, str]:
    """Human-readable names for common arXiv category codes."""
    return CATEGORY_NAMES
