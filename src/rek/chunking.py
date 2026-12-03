"""Two chunking strategies.

* ``fixed``: windows of ``size`` characters with ``overlap``, snapped to word
  boundaries. Ignores document structure.
* ``heading``: one chunk per Markdown section, prefixed with the document title
  and heading so the chunk is self-describing. Sections longer than ``max_chars``
  are split on paragraph boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from rek.documents import Document


@dataclass
class Chunk:
    id: str
    doc_id: str
    doc_title: str
    section: str
    text: str


def fixed_size(doc: Document, size: int = 500, overlap: int = 100) -> list[Chunk]:
    """Character windows. Each window ends at the last space before ``size``."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = " ".join(doc.text.split())  # flatten newlines; structure is ignored on purpose
    chunks: list[Chunk] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start, end)
            end = space if space > start else end
        piece = text[start:end].strip()
        if piece:
            chunks.append(Chunk(f"{doc.id}#f{len(chunks)}", doc.id, doc.title, "", piece))
        if end >= len(text):
            break
        next_start = max(end - overlap, start + 1)
        space = text.find(" ", next_start)
        start = space + 1 if 0 <= space < end else next_start
    return chunks


_HEADING = re.compile(r"^(#{1,6})\s+(.+)$", re.M)


def _sections(markdown: str) -> list[tuple[str, str]]:
    """Split Markdown into (heading, body) pairs. Text before the first ## is the intro."""
    parts: list[tuple[str, str]] = []
    matches = list(_HEADING.finditer(markdown))
    current, start = "", 0
    for m in matches:
        body = markdown[start : m.start()].strip()
        if body:
            parts.append((current, body))
        current = m.group(2).strip() if len(m.group(1)) > 1 else ""
        start = m.end()
    tail = markdown[start:].strip()
    if tail:
        parts.append((current, tail))
    return parts


def heading_aware(doc: Document, max_chars: int = 900) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, body in _sections(doc.text):
        header = f"{doc.title} > {heading}" if heading else doc.title
        paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", body) if p.strip()]
        group: list[str] = []
        for para in paragraphs:
            if group and len(" ".join(group)) + len(para) > max_chars:
                chunks.append(_make(doc, heading, header, group, len(chunks)))
                group = []
            group.append(para)
        if group:
            chunks.append(_make(doc, heading, header, group, len(chunks)))
    return chunks


def _make(doc: Document, heading: str, header: str, group: list[str], n: int) -> Chunk:
    return Chunk(f"{doc.id}#h{n}", doc.id, doc.title, heading, f"{header}\n{' '.join(group)}")


STRATEGIES = {"fixed": fixed_size, "heading": heading_aware}


def chunk_corpus(docs: list[Document], strategy: str) -> list[Chunk]:
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown strategy {strategy!r}; choose from {sorted(STRATEGIES)}")
    return [c for d in docs for c in STRATEGIES[strategy](d)]
