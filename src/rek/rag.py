"""Index documents, retrieve chunks and answer questions with numbered citations."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from aeh.providers import Completion, Message, MockProvider, MockRule, Provider, ToolSpec

from rek.chunking import Chunk, chunk_corpus
from rek.documents import Document
from rek.embeddings import Embedder
from rek.store import VectorStore
from rek.text import sentences, tokens

ANSWER_SYSTEM = """You answer customer questions using only the numbered help-centre excerpts
provided.
Cite every claim with the excerpt number in square brackets, for example [2].
If the excerpts do not contain the answer, say you don't know and suggest contacting support.
Keep the answer to one to three sentences."""

CITATION = re.compile(r"\[(\d+)\]")


@dataclass
class Answer:
    question: str
    text: str
    retrieved: list[tuple[Chunk, float]]
    cited: list[int] = field(default_factory=list)  # 1-based positions in ``retrieved``

    @property
    def cited_chunks(self) -> list[Chunk]:
        return [self.retrieved[i - 1][0] for i in self.cited if 0 < i <= len(self.retrieved)]


class RAG:
    def __init__(self, embedder: Embedder, store: VectorStore, provider: Provider) -> None:
        self.embedder = embedder
        self.store = store
        self.provider = provider
        if isinstance(provider, MockProvider):
            install_mock_answerer(provider)

    def index(self, docs: list[Document], strategy: str) -> list[Chunk]:
        """(Re)build the index for one chunking strategy."""
        chunks = chunk_corpus(docs, strategy)
        self.store.reset(strategy)
        self.store.add(strategy, chunks, self.embedder.embed([c.text for c in chunks]))
        return chunks

    def retrieve(self, question: str, strategy: str, k: int = 5) -> list[tuple[Chunk, float]]:
        return self.store.search(strategy, self.embedder.embed([question])[0], k)

    def answer(self, question: str, strategy: str, k: int = 5) -> Answer:
        retrieved = self.retrieve(question, strategy, k)
        context = "\n\n".join(f"[{i}] {c.text}" for i, (c, _) in enumerate(retrieved, 1))
        prompt = f"<excerpts>\n{context}\n</excerpts>\n\n<question>{question}</question>"
        completion = self.provider.complete(
            [Message(role="user", content=prompt)], system=ANSWER_SYSTEM, max_tokens=400
        )
        cited = sorted({int(n) for n in CITATION.findall(completion.text)})
        return Answer(question, completion.text.strip(), retrieved, cited)


def _excerpts(prompt: str) -> dict[int, str]:
    body = re.search(r"<excerpts>(.*?)</excerpts>", prompt, re.S)
    found = re.findall(
        r"\[(\d+)\] (.*?)(?=\n\n\[\d+\] |\Z)", body.group(1).strip() if body else "", re.S
    )
    return {int(n): text for n, text in found}


def mock_answer(system: str, messages: list[Message], tools: list[ToolSpec]) -> Completion:
    """Extractive stand-in for an LLM: quote the 2 sentences that best overlap the question.

    Sentences are scored by how many question tokens they share, with a small bonus
    for higher-ranked excerpts. Each quoted sentence is cited with its excerpt number.
    """
    prompt = messages[-1].content
    question = re.search(r"<question>(.*?)</question>", prompt, re.S)
    q_tokens = set(tokens(question.group(1) if question else ""))
    scored: list[tuple[float, int, str]] = []
    for n, text in _excerpts(prompt).items():
        body = text.split("\n", 1)[-1]  # drop the "Title > Section" header line
        for sent in sentences(body):
            overlap = len(q_tokens & set(tokens(sent)))
            if overlap:
                scored.append((overlap - 0.01 * n, n, sent))
    scored.sort(key=lambda t: -t[0])
    if not scored:
        text = "I don't know based on the help centre. Please contact support."
    else:
        text = " ".join(f"{sent.rstrip('.!?')} [{n}]." for _, n, sent in scored[:2])
    return Completion(text, [], "mock", len(prompt.split()), len(text.split()))


def install_mock_answerer(provider: MockProvider) -> None:
    if not any(r.name == "rag-answer" for r in provider.rules):
        provider.add_rule(MockRule("rag-answer", lambda s, m, t: s == ANSWER_SYSTEM, mock_answer))
