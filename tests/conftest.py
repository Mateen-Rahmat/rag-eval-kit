from pathlib import Path

import pytest

from rek.documents import Document, load_corpus

ROOT = Path(__file__).parent.parent


@pytest.fixture(scope="session")
def corpus():
    return load_corpus(ROOT / "docs_corpus")


@pytest.fixture
def small_doc():
    text = (
        "# Returns\n\nIntro paragraph about returns.\n\n"
        "## Window\n\nYou can return items within 30 days.\n\n"
        "## Refunds\n\nRefunds take 5 to 10 business days.\n\nStore credit is instant.\n"
    )
    return Document(id="returns", title="Returns", source="returns.md", text=text)
