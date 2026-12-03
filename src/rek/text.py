"""Tiny text utilities shared by the hashing embedder and the mock model."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "is",
        "it",
        "its",
        "my",
        "of",
        "on",
        "or",
        "our",
        "so",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
        "me",
        "am",
        "not",
        "no",
        "any",
    ]
)


def stem(word: str) -> str:
    """Very light suffix stripping so 'refunds' and 'refunded' match 'refund'."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 2 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def tokens(text: str) -> list[str]:
    """Lower-case content tokens with stopwords removed and light stemming."""
    return [stem(w) for w in re.findall(r"[a-z0-9$%]+", text.lower()) if w not in STOPWORDS]


def sentences(text: str) -> list[str]:
    """Split on sentence punctuation; a trailing citation like "[2]" stays with its sentence."""
    return [s.strip() for s in re.split(r"(?<=[.!?\]])\s+(?!\[)", text) if s.strip()]
