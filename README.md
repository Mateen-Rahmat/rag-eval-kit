# rag-eval-kit

Support assistants are only as good as the help-centre passages they retrieve. If retrieval returns the wrong section, even a strong model will answer confidently from it. `rag-eval-kit` is a document Q&A pipeline over a customer support help centre that answers with numbered citations, plus the evaluation needed to change it safely: retrieval quality (recall@k, MRR) on 30 labelled questions, answer quality (faithfulness and citation accuracy via LLM-as-judge), and a side-by-side comparison of two chunking strategies. Vectors live in Postgres with pgvector, with an in-memory store for tests.

![Q&A UI with cited answer and retrieved passages](docs/screenshot.png)

## Architecture

```mermaid
flowchart LR
    D[docs_corpus/<br/>10 Markdown articles<br/>+ 1 PDF] --> L[Loader<br/>PDF to Markdown]
    L --> C{Chunker}
    C -->|fixed-size| E[Embedder<br/>hash or OpenAI]
    C -->|heading-aware| E
    E --> S[(Postgres + pgvector<br/>or in-memory)]
    Q[Question] --> E2[Embed] --> S
    S -->|top k chunks| A[Answer with<br/>citations]
    A <--> P[Provider<br/>mock, OpenAI, Anthropic]
    A --> J[Judges<br/>faithfulness,<br/>citation accuracy]
    S --> R[Retrieval metrics<br/>recall@k, MRR]
    J --> T[Results table<br/>per strategy]
    R --> T
```

## Quickstart

Mock mode needs no API key and no database.

```bash
git clone https://github.com/Mateen-Rahmat/rag-eval-kit.git
cd rag-eval-kit
python -m venv .venv && source .venv/bin/activate
make setup     # app, Postgres driver, web UI and dev tools
make test      # unit tests (the pgvector test is skipped without a database)
make demo      # two questions answered from the command line
make eval      # compare both chunking strategies, in-memory store
make serve     # web UI at http://localhost:8000
```

With Postgres and pgvector:

```bash
make db        # docker compose up -d (pgvector/pgvector:pg16)
make eval-pg   # same evaluation, vectors stored in Postgres
REK_PG_DSN=postgresql://rek:rek@localhost:5432/rek pytest -q   # includes the pgvector test
```

For real models, copy `.env.example` to `.env` and set `AEH_PROVIDER=anthropic` or `openai` with the matching key. `REK_EMBEDDER=openai` switches embeddings to `text-embedding-3-small`. Never commit `.env`.

## How it works

**Corpus.** Eleven self-written help-centre articles: returns, shipping, cancellations, account security, payments, damaged items, subscriptions, gift cards, price adjustments, contacting support, and a warranty policy delivered as a PDF. PDF text comes back as hard-wrapped lines with no structure, so the loader rebuilds headings (short title-like lines) and paragraphs before chunking.

**Two chunking strategies.**

| Strategy | How it splits | Chunk text |
|---|---|---|
| `fixed` | 500-character windows with 100 characters of overlap, snapped to word boundaries | Raw text, sections can be mixed |
| `heading` | One chunk per Markdown section; long sections split on paragraph boundaries (max 900 characters) | Prefixed with `Document title > Section` |

**Retrieval.** Chunks are embedded and stored per strategy (a `namespace` column in Postgres), so both strategies share one table and can be compared on the same database. pgvector uses an HNSW index with cosine distance. The default embedder is a deterministic hashing embedder (unigrams and bigrams, log term frequency, L2 normalised) so everything runs offline; it is lexical, not semantic.

**Answering.** The top k chunks are numbered in the prompt and the model must cite each claim as `[n]` or say it does not know. Citations are parsed back to chunk ids, and the UI highlights the cited passages.

**Labels that survive re-chunking.** Each question lists evidence strings copied verbatim from the source documents. A retrieved chunk is relevant if it contains one. This keeps one label set valid for any chunking strategy, instead of labelling chunk ids that change every time chunking changes.

**Metrics.**

- `recall@k`: share of a question's evidence strings found in the top k chunks.
- `mrr@10`: mean reciprocal rank of the first relevant chunk.
- `faithfulness` (LLM judge): share of answer sentences supported by the retrieved excerpts.
- `citation_accuracy` (LLM judge): share of answer sentences whose cited excerpt actually supports them; uncited factual sentences count as wrong.
- `cited_evidence_rate` (deterministic): share of answers that cite at least one chunk containing the gold evidence.

## Evaluation results

> **These are mock results.** No API key was available, so answers come from a deterministic extractive stand-in (it quotes the best-matching sentences and cites them), the judges are lexical rules, and embeddings are the offline hashing embedder. Retrieval metrics are real measurements of the hashing embedder on this corpus. Faithfulness and citation accuracy are 1.0 by construction in mock mode, because an extractive answerer can only quote what it retrieved; they become meaningful with a real model and judge.

Run date: 2026-12-03. Provider `mock`, embedder `hash`, store Postgres 16 with pgvector (the in-memory store gives identical numbers). 30 questions, k=5 for answers. Raw results: [`results/mock-2026-12-03/`](results/mock-2026-12-03/).

| Metric | fixed-size | heading-aware |
|---|---|---|
| Chunks | 33 | 50 |
| Average chunk length (chars) | 427.9 | 256.2 |
| recall@1 | 0.700 | **0.833** |
| recall@3 | **0.933** | 0.900 |
| recall@5 | 0.933 | **1.000** |
| MRR@10 | 0.811 | **0.892** |
| Faithfulness (mock judge) | 1.000 | 1.000 |
| Citation accuracy (mock judge) | 1.000 | 1.000 |
| Cited-evidence rate | 0.900 | 0.900 |

What the numbers say:

- **Heading-aware chunking ranks the right passage first more often** (recall@1 0.83 vs 0.70, MRR 0.89 vs 0.81) and finds every evidence string within the top 5. Its chunks are smaller and about one topic, and the `Title > Section` prefix adds matching words such as "Warranty" and "Coverage".
- **Fixed-size is slightly better at recall@3** (0.93 vs 0.90). Larger chunks cover more text each, so a looser match can still land the evidence in the top 3.
- **Mixed-topic chunks hurt answers, not just ranking.** Ask "Can I use two promo codes on one order?" with fixed-size chunks and the top chunk spans the end of "Double charges" and the start of "Promo codes", so the extractive answer pulls in an irrelevant sentence about pending authorisations. Heading-aware chunks keep those sections apart.
- **The hardest questions use different words from the docs.** q05 ("exchange shoes for a different size") and q25 ("pause my Refill Club") miss at k=1 for both strategies. That is the limit of a lexical embedder and the first thing a semantic embedder should fix.

## Design decisions and trade-offs

- **Evidence strings instead of chunk-id labels.** Labels stay valid when chunking changes, which is what makes a strategy comparison possible. The trade-off is that an evidence string split across two fixed-size chunks is not found in either; I checked, and it does not happen on the current corpus, but it can on others.
- **One table, namespaced by strategy.** Both strategies share the same database and index, so the comparison isolates chunking. A production system would more likely use one table per index version.
- **Hashing embedder as the offline default.** Deterministic, free and fast, so CI can run real retrieval end to end. It is lexical, so it understates what a semantic embedder would achieve on paraphrased questions.
- **Code-generated citation numbers.** The model cites positions in the prompt and code maps them back to chunk ids, rather than asking the model to reproduce ids. Out-of-range citations are dropped instead of trusted.
- **Judges return a single score with reasons.** Simple to aggregate, but a sentence-level judge output would make disagreements easier to audit.

## Limitations

- Mock answers and mock judges cannot measure real answer quality; only the retrieval metrics are meaningful offline.
- 30 questions over 11 short documents is small. One question is worth about 0.033 of recall, so small differences are noise.
- The PDF heading heuristic works for simple single-column documents, not scanned PDFs, tables or multi-column layouts.
- No reranking, hybrid search or query rewriting.
- The judge has not been calibrated against human labels.

## Next steps

- Run with a semantic embedder and a real model and judge, and add the numbers next to the mock ones.
- Add hybrid retrieval (BM25 plus vectors) and a reranker, evaluated with the same harness.
- Calibrate the judges on a small human-labelled sample and report agreement.
- Add unanswerable questions to measure whether the assistant abstains when it should.
- Track index versions so old and new embeddings can be compared before switching.

## Project layout

```
src/rek/
  documents.py   Markdown and PDF loading
  chunking.py    fixed-size and heading-aware chunkers
  embeddings.py  hashing and OpenAI embedders
  store.py       in-memory and pgvector stores
  rag.py         retrieval and cited answers (plus the mock answerer)
  judges.py      faithfulness and citation judges (plus mock judges)
  evaluate.py    metrics and strategy comparison
  api.py         web UI backend
docs_corpus/     help-centre articles (Markdown and PDF)
eval/            30 labelled questions
results/         committed evaluation runs
scripts/         PDF generator for the warranty document
tests/           unit, API and pgvector integration tests
```

## License

MIT
