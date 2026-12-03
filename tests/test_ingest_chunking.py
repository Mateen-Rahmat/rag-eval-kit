import pytest

from rek.chunking import chunk_corpus, fixed_size, heading_aware
from rek.documents import Document, pdf_to_markdown

from .conftest import ROOT


def test_corpus_loads_markdown_and_pdf(corpus):
    sources = {d.source for d in corpus}
    assert "warranty-policy.pdf" in sources
    assert len(corpus) == 11
    assert all(d.title for d in corpus)


def test_pdf_headings_are_recovered():
    md = pdf_to_markdown(ROOT / "docs_corpus" / "warranty-policy.pdf")
    assert md.startswith("# Warranty Policy")
    assert "## Coverage" in md and "## Making a claim" in md
    # Hard-wrapped lines are joined back into one paragraph.
    assert "espresso machines, blenders and kettles, are covered for 2 years" in md


def test_heading_aware_keeps_sections_and_prefixes_header(small_doc):
    chunks = heading_aware(small_doc)
    assert [c.section for c in chunks] == ["", "Window", "Refunds"]
    assert chunks[1].text == "Returns > Window\nYou can return items within 30 days."
    assert "Store credit is instant." in chunks[2].text


def test_heading_aware_splits_long_sections_on_paragraphs():
    body = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(6))
    doc = Document("d", "Doc", "d.md", f"# Doc\n\n## Long\n\n{body}")
    chunks = heading_aware(doc, max_chars=500)
    assert len(chunks) > 1
    assert all(c.section == "Long" for c in chunks)
    assert all(len(c.text) <= 500 + len("Doc > Long\n") + 250 for c in chunks)


def test_fixed_size_windows_overlap_and_cover_text(small_doc):
    chunks = fixed_size(small_doc, size=60, overlap=20)
    flat = " ".join(small_doc.text.split())
    assert all(len(c.text) <= 60 for c in chunks)
    assert chunks[0].text == flat[: len(chunks[0].text)]
    assert flat.endswith(chunks[-1].text)
    # Neighbouring chunks share some words because of the overlap.
    assert set(chunks[0].text.split()) & set(chunks[1].text.split())


def test_fixed_size_rejects_bad_overlap(small_doc):
    with pytest.raises(ValueError):
        fixed_size(small_doc, size=50, overlap=50)


def test_chunk_ids_unique(corpus):
    for strategy in ("fixed", "heading"):
        ids = [c.id for c in chunk_corpus(corpus, strategy)]
        assert len(ids) == len(set(ids))
    with pytest.raises(ValueError):
        chunk_corpus(corpus, "semantic")
