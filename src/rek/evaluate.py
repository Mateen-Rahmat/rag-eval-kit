"""Retrieval and answer evaluation over a labelled question set."""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from aeh.providers import Provider

from rek.chunking import Chunk
from rek.documents import Document
from rek.judges import judge_citations, judge_faithfulness
from rek.rag import RAG


@dataclass
class Question:
    id: str
    question: str
    evidence: list[str]
    answer: str = ""


def load_questions(path: str | Path) -> list[Question]:
    data = yaml.safe_load(Path(path).read_text())
    return [Question(**q) for q in data["questions"]]


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def contains_evidence(chunk: Chunk, evidence: str) -> bool:
    return _norm(evidence) in _norm(chunk.text)


def retrieval_metrics(ranked: list[Chunk], evidence: list[str], ks: list[int]) -> dict[str, float]:
    """recall@k: share of evidence strings found in the top k. MRR: 1 / rank of first hit."""
    out: dict[str, float] = {}
    for k in ks:
        found = sum(any(contains_evidence(c, e) for c in ranked[:k]) for e in evidence)
        out[f"recall@{k}"] = found / len(evidence)
    first = next(
        (i for i, c in enumerate(ranked, 1) if any(contains_evidence(c, e) for e in evidence)),
        None,
    )
    out["rr"] = 1 / first if first else 0.0
    return out


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [r[key] for r in rows if r.get(key) is not None]
    return round(statistics.mean(values), 4) if values else None


def evaluate(
    docs: list[Document],
    questions: list[Question],
    rag: RAG,
    judge: Provider,
    strategies: list[str],
    ks: list[int] | None = None,
    answer_k: int = 5,
    with_answers: bool = True,
) -> dict[str, Any]:
    """Evaluate each chunking strategy on the same questions, embedder and model."""
    ks = ks or [1, 3, 5]
    depth = max(max(ks), 10)
    report: dict[str, Any] = {"strategies": {}}
    for strategy in strategies:
        chunks = rag.index(docs, strategy)
        rows = []
        for q in questions:
            ranked = [c for c, _ in rag.retrieve(q.question, strategy, depth)]
            row: dict[str, Any] = {"id": q.id, **retrieval_metrics(ranked, q.evidence, ks)}
            row["top_chunk"] = ranked[0].id if ranked else None
            if with_answers:
                ans = rag.answer(q.question, strategy, answer_k)
                cited = ans.cited_chunks
                row["answer"] = ans.text
                row["cited"] = [c.id for c in cited]
                row["faithfulness"] = judge_faithfulness(judge, ans)
                row["citation_accuracy"] = judge_citations(judge, ans)
                # Deterministic check: did the answer cite a chunk holding the gold evidence?
                row["cited_evidence"] = float(
                    any(contains_evidence(c, e) for c in cited for e in q.evidence)
                )
            rows.append(row)

        summary = {
            "n_chunks": len(chunks),
            "avg_chunk_chars": round(statistics.mean(len(c.text) for c in chunks), 1),
            **{f"recall@{k}": _mean(rows, f"recall@{k}") for k in ks},
            "mrr@10": _mean(rows, "rr"),
        }
        if with_answers:
            summary |= {
                "faithfulness": _mean(rows, "faithfulness"),
                "citation_accuracy": _mean(rows, "citation_accuracy"),
                "cited_evidence_rate": _mean(rows, "cited_evidence"),
            }
        report["strategies"][strategy] = {"summary": summary, "questions": rows}
    return report


def to_markdown(report: dict[str, Any]) -> str:
    strategies = list(report["strategies"])
    keys = list(report["strategies"][strategies[0]]["summary"])
    lines = [
        "| Metric | " + " | ".join(strategies) + " |",
        "|---|" + "---|" * len(strategies),
    ]
    for key in keys:
        cells = [report["strategies"][s]["summary"][key] for s in strategies]
        lines.append(
            f"| {key} | " + " | ".join("n/a" if c is None else str(c) for c in cells) + " |"
        )
    return "\n".join(lines)
