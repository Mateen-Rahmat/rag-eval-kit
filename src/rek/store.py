"""Vector stores: Postgres + pgvector for real use, in-memory for tests and demos.

Both store chunks under a ``namespace`` (we use the chunking strategy name) so
the two strategies can live side by side and be compared on the same database.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from rek.chunking import Chunk


class VectorStore(Protocol):
    def reset(self, namespace: str) -> None: ...

    def add(self, namespace: str, chunks: list[Chunk], vectors: np.ndarray) -> None: ...

    def search(self, namespace: str, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]: ...


class InMemoryStore:
    """Brute-force cosine similarity. Vectors are assumed L2-normalised."""

    def __init__(self) -> None:
        self._data: dict[str, tuple[list[Chunk], np.ndarray]] = {}

    def reset(self, namespace: str) -> None:
        self._data.pop(namespace, None)

    def add(self, namespace: str, chunks: list[Chunk], vectors: np.ndarray) -> None:
        old_chunks, old_vecs = self._data.get(namespace, ([], np.zeros((0, vectors.shape[1]))))
        self._data[namespace] = (old_chunks + chunks, np.vstack([old_vecs, vectors]))

    def search(self, namespace: str, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        chunks, vecs = self._data.get(namespace, ([], None))
        if not chunks:
            return []
        scores = vecs @ vector
        order = np.argsort(-scores, kind="stable")[:k]
        return [(chunks[i], float(scores[i])) for i in order]


class PgVectorStore:
    """Chunks in a single table with a ``vector(dim)`` column and an HNSW cosine index."""

    def __init__(self, dsn: str, dim: int, table: str = "rek_chunks") -> None:
        import psycopg
        from pgvector.psycopg import register_vector

        if not table.isidentifier():
            raise ValueError("table name must be a plain identifier")
        self.table = table
        self.conn = psycopg.connect(dsn, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)
        self.conn.execute(
            f"""CREATE TABLE IF NOT EXISTS {table} (
                    id TEXT NOT NULL,
                    namespace TEXT NOT NULL,
                    doc_id TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    section TEXT NOT NULL,
                    text TEXT NOT NULL,
                    embedding vector({dim}) NOT NULL,
                    PRIMARY KEY (namespace, id))"""
        )
        self.conn.execute(
            f"CREATE INDEX IF NOT EXISTS {table}_hnsw ON {table} "
            "USING hnsw (embedding vector_cosine_ops)"
        )

    def reset(self, namespace: str) -> None:
        self.conn.execute(f"DELETE FROM {self.table} WHERE namespace = %s", (namespace,))

    def add(self, namespace: str, chunks: list[Chunk], vectors: np.ndarray) -> None:
        with self.conn.cursor() as cur:
            cur.executemany(
                f"INSERT INTO {self.table} (id, namespace, doc_id, doc_title, section, text, "
                "embedding) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [
                    (c.id, namespace, c.doc_id, c.doc_title, c.section, c.text, v)
                    for c, v in zip(chunks, vectors, strict=True)
                ],
            )

    def search(self, namespace: str, vector: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        rows = self.conn.execute(
            f"SELECT id, doc_id, doc_title, section, text, 1 - (embedding <=> %s) AS score "
            f"FROM {self.table} WHERE namespace = %s ORDER BY embedding <=> %s, id LIMIT %s",
            (vector, namespace, vector, k),
        ).fetchall()
        return [(Chunk(r[0], r[1], r[2], r[3], r[4]), float(r[5])) for r in rows]
