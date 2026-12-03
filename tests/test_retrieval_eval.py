import os

import numpy as np
import pytest
from aeh.providers import MockProvider

from rek.chunking import Chunk
from rek.embeddings import HashingEmbedder
from rek.evaluate import evaluate, load_questions, retrieval_metrics, to_markdown
from rek.judges import judge_citations, judge_faithfulness
from rek.rag import RAG, Answer
from rek.store import InMemoryStore

from .conftest import ROOT


def test_hashing_embedder_is_normalised_and_deterministic():
    emb = HashingEmbedder(dim=256)
    a = emb.embed(["refund my order", "refund my order", ""])
    assert np.allclose(a[0], a[1])
    assert np.isclose(np.linalg.norm(a[0]), 1.0)
    assert not a[2].any()
    sims = emb.embed(["refunds take ten days"]) @ emb.embed(["refund timing", "gift cards"]).T
    assert sims[0, 0] > sims[0, 1]


def test_retrieval_metrics_hand_computed():
    ranked = [Chunk(str(i), "d", "D", "", t) for i, t in enumerate(["x", "alpha beta", "gamma"])]
    m = retrieval_metrics(ranked, ["Alpha  Beta", "gamma", "missing"], ks=[1, 2, 3])
    assert m["recall@1"] == 0
    assert m["recall@2"] == pytest.approx(1 / 3)
    assert m["recall@3"] == pytest.approx(2 / 3)
    assert m["rr"] == 0.5


@pytest.fixture
def rag():
    return RAG(HashingEmbedder(), InMemoryStore(), MockProvider())


def test_answer_has_valid_citations(rag, corpus):
    rag.index(corpus, "heading")
    ans = rag.answer("How long is the warranty on an espresso machine?", "heading")
    assert ans.cited and all(1 <= n <= len(ans.retrieved) for n in ans.cited)
    assert "2 years" in ans.text
    assert ans.cited_chunks[0].doc_id == "warranty-policy"


def test_unanswerable_question_abstains(rag, corpus):
    rag.index(corpus, "heading")
    assert "don't know" in rag.answer("zzz qqq", "heading").text


def test_mock_judges_detect_unsupported_and_miscited(rag, corpus):
    rag.index(corpus, "heading")
    retrieved = rag.retrieve("gift card expiry", "heading", 3)
    judge = MockProvider()
    good = Answer("q", "Gift cards never expire [1].", retrieved, [1])
    invented = Answer(
        "q", "Gift cards expire after 90 days unless registered online [1].", retrieved, [1]
    )
    miscited = Answer("q", "Gift cards never expire [3].", retrieved, [3])
    uncited = Answer("q", "Gift cards never expire.", retrieved, [])
    assert judge_faithfulness(judge, good) == 1.0
    assert judge_faithfulness(judge, invented) == 0.0
    assert judge_citations(judge, good) == 1.0
    assert judge_citations(judge, miscited) == 0.0
    assert judge_citations(judge, uncited) == 0.0


def test_full_eval_runs_both_strategies(rag, corpus):
    questions = load_questions(ROOT / "eval" / "questions.yaml")
    assert len(questions) == 30
    report = evaluate(corpus, questions, rag, MockProvider(), ["fixed", "heading"])
    for strategy in ("fixed", "heading"):
        summary = report["strategies"][strategy]["summary"]
        assert 0 <= summary["recall@5"] <= 1 and summary["recall@1"] <= summary["recall@5"]
        assert summary["faithfulness"] is not None
    assert "| recall@5 |" in to_markdown(report)


@pytest.mark.pg
@pytest.mark.skipif(not os.getenv("REK_PG_DSN"), reason="REK_PG_DSN not set")
def test_pgvector_store_matches_memory(corpus):
    from rek.store import PgVectorStore

    emb = HashingEmbedder()
    mem = RAG(emb, InMemoryStore(), MockProvider())
    pg = RAG(
        emb, PgVectorStore(os.environ["REK_PG_DSN"], emb.dim, table="rek_test"), MockProvider()
    )
    for r in (mem, pg):
        r.index(corpus, "heading")
    q = "How many failed logins lock my account?"
    assert [c.id for c, _ in pg.retrieve(q, "heading", 3)] == [
        c.id for c, _ in mem.retrieve(q, "heading", 3)
    ]
    pg.index(corpus, "heading")  # re-index must replace, not duplicate
    assert len(pg.retrieve(q, "heading", 1000)) == len(mem.retrieve(q, "heading", 1000))


def test_web_api(monkeypatch):
    from fastapi.testclient import TestClient

    from rek.api import create_app

    monkeypatch.delenv("REK_PG_DSN", raising=False)
    client = TestClient(create_app(str(ROOT / "docs_corpus")))
    info = client.get("/api/info").json()
    assert len(info["documents"]) == 11 and info["store"] == "memory"
    data = client.post("/api/ask", json={"question": "Do gift cards expire?", "k": 3}).json()
    assert "never expire" in data["answer"]
    assert any(c["cited"] for c in data["retrieved"]) and len(data["retrieved"]) == 3
    assert client.post("/api/ask", json={"question": "x", "strategy": "bad"}).status_code == 422
    assert client.get("/").status_code == 200
