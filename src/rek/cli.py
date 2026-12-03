"""``rek ask`` and ``rek eval``."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path

from aeh.providers import get_provider

from rek.documents import load_corpus
from rek.embeddings import get_embedder
from rek.evaluate import evaluate, load_questions, to_markdown
from rek.rag import RAG
from rek.store import InMemoryStore, PgVectorStore, VectorStore


def build_store(kind: str, dim: int) -> VectorStore:
    if kind == "memory":
        return InMemoryStore()
    dsn = os.getenv("REK_PG_DSN")
    if not dsn:
        raise SystemExit(
            "--store pg needs REK_PG_DSN, e.g. postgresql://rek:rek@localhost:5432/rek"
        )
    return PgVectorStore(dsn, dim)


def cmd_ask(args: argparse.Namespace) -> int:
    embedder = get_embedder()
    rag = RAG(embedder, build_store(args.store, embedder.dim), get_provider())
    rag.index(load_corpus(args.docs), args.strategy)
    ans = rag.answer(args.question, args.strategy, args.k)
    print(ans.text, "\n")
    for i, (chunk, score) in enumerate(ans.retrieved, 1):
        marker = "*" if i in ans.cited else " "
        print(f"{marker}[{i}] {score:.3f} {chunk.id}  {chunk.text[:90]!r}")
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    embedder = get_embedder()
    provider = get_provider()
    rag = RAG(embedder, build_store(args.store, embedder.dim), provider)
    report = evaluate(
        load_corpus(args.docs),
        load_questions(args.questions),
        rag,
        judge=provider,
        strategies=args.strategies.split(","),
        with_answers=not args.retrieval_only,
    )
    report["meta"] = {
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "provider": provider.name,
        "model": provider.model,
        "embedder": embedder.name,
        "store": args.store,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    table = to_markdown(report)
    out.with_suffix(".md").write_text(table + "\n")
    print(json.dumps(report["meta"]))
    print(table)
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from rek.api import create_app

    uvicorn.run(create_app(args.docs), host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rek", description="RAG with measurable quality")
    parser.add_argument("--docs", default="docs_corpus")
    parser.add_argument("--store", choices=["memory", "pg"], default="memory")
    sub = parser.add_subparsers(dest="command", required=True)

    p_ask = sub.add_parser("ask", help="Answer one question with citations")
    p_ask.add_argument("question")
    p_ask.add_argument("--strategy", choices=["fixed", "heading"], default="heading")
    p_ask.add_argument("-k", type=int, default=5)
    p_ask.set_defaults(func=cmd_ask)

    p_eval = sub.add_parser("eval", help="Evaluate chunking strategies on labelled questions")
    p_eval.add_argument("--questions", default="eval/questions.yaml")
    p_eval.add_argument("--strategies", default="fixed,heading")
    p_eval.add_argument("--out", default="runs/eval.json")
    p_eval.add_argument("--retrieval-only", action="store_true")
    p_eval.set_defaults(func=cmd_eval)

    p_serve = sub.add_parser("serve", help="Run the web UI")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)
