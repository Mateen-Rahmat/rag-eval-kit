"""Load Markdown and PDF files into a common Document shape (Markdown text)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Document:
    id: str
    title: str
    source: str
    text: str  # Markdown; PDFs are converted so both chunkers see headings


def _title(markdown: str, fallback: str) -> str:
    match = re.search(r"^#\s+(.+)$", markdown, re.M)
    return match.group(1).strip() if match else fallback


def _looks_like_heading(line: str) -> bool:
    """Short line, starts upper-case, no sentence punctuation at the end."""
    line = line.strip()
    return 0 < len(line) <= 40 and line[0].isupper() and line[-1] not in ".,;:!?"


def pdf_to_markdown(path: Path) -> str:
    """Extract PDF text and rebuild headings and paragraphs.

    PDF text comes back as hard-wrapped lines with no structure. We treat short
    title-like lines as headings (the first one as the document title) and join
    the wrapped lines between them into paragraphs.
    """
    lines: list[str] = []
    for page in PdfReader(str(path)).pages:
        lines += (page.extract_text() or "").splitlines()
    out: list[str] = []
    paragraph: list[str] = []
    first_heading = True

    def flush() -> None:
        if paragraph:
            out.append(" ".join(paragraph))
            paragraph.clear()

    for raw in lines:
        line = raw.strip()
        if not line:
            flush()
        elif _looks_like_heading(line):
            flush()
            out.append(("# " if first_heading else "## ") + line)
            first_heading = False
        else:
            paragraph.append(line)
    flush()
    return "\n\n".join(out) + "\n"


def load_document(path: Path) -> Document:
    if path.suffix.lower() == ".pdf":
        text = pdf_to_markdown(path)
    elif path.suffix.lower() in {".md", ".markdown"}:
        text = path.read_text(encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {path}")
    return Document(id=path.stem, title=_title(text, path.stem), source=path.name, text=text)


def load_corpus(directory: str | Path) -> list[Document]:
    """Load every .md and .pdf file in a directory, sorted by name for stable ids."""
    directory = Path(directory)
    files = sorted(p for p in directory.iterdir() if p.suffix.lower() in {".md", ".pdf"})
    if not files:
        raise FileNotFoundError(f"No .md or .pdf files in {directory}")
    return [load_document(p) for p in files]
