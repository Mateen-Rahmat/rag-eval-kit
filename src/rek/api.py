"""Small web UI: ask a question, see the cited answer and the retrieved chunks."""

from __future__ import annotations

import os
from pathlib import Path

from aeh.providers import get_provider
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rek.chunking import STRATEGIES
from rek.documents import load_corpus
from rek.embeddings import get_embedder
from rek.rag import RAG
from rek.store import InMemoryStore, PgVectorStore

STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    strategy: str = Field(default="heading", pattern="^(fixed|heading)$")
    k: int = Field(default=5, ge=1, le=10)


def create_app(docs_dir: str | None = None) -> FastAPI:
    embedder = get_embedder()
    dsn = os.getenv("REK_PG_DSN")
    store = PgVectorStore(dsn, embedder.dim) if dsn else InMemoryStore()
    rag = RAG(embedder, store, get_provider())
    docs = load_corpus(docs_dir or os.getenv("REK_DOCS", "docs_corpus"))
    counts = {s: len(rag.index(docs, s)) for s in STRATEGIES}

    app = FastAPI(title="rag-eval-kit")

    @app.get("/api/info")
    def info() -> dict:
        return {
            "documents": [{"id": d.id, "title": d.title, "source": d.source} for d in docs],
            "chunks": counts,
            "provider": rag.provider.name,
            "embedder": embedder.name,
            "store": "pgvector" if dsn else "memory",
        }

    @app.post("/api/ask")
    def ask(req: AskRequest) -> dict:
        ans = rag.answer(req.question, req.strategy, req.k)
        return {
            "answer": ans.text,
            "retrieved": [
                {
                    "rank": i,
                    "id": c.id,
                    "doc_title": c.doc_title,
                    "section": c.section,
                    "text": c.text,
                    "score": round(score, 4),
                    "cited": i in ans.cited,
                }
                for i, (c, score) in enumerate(ans.retrieved, 1)
            ],
        }

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    return app
