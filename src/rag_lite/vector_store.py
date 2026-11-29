"""Vector store: a thin wrapper around a persistent Chroma collection.

Why Chroma: embedded (no server to run), persists to a local folder, supports
metadata, and the same code scales to a client/server Chroma deployment later.
The wrapper keeps Chroma-specific code in one file, so switching to FAISS, pgvector
or a managed store means rewriting this module only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
import numpy as np
from chromadb.config import Settings as ChromaSettings

from .ingest import Chunk


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float  # higher is better; cosine similarity for dense, fused score for hybrid


def collection_name(embed_model: str, chunk_size: int, chunk_overlap: int, strategy: str) -> str:
    """One collection per (embedder, chunking) combination.

    Vectors from different models live in different spaces - mixing them in one
    collection silently ruins retrieval. Encoding the config in the name makes that
    mistake impossible, and lets the evaluation keep several indexes side by side.
    """
    slug = re.sub(r"[^a-zA-Z0-9]+", "-", embed_model.split("/")[-1]).strip("-").lower()
    return f"rag-{slug}-{strategy}-{chunk_size}-{chunk_overlap}"[:63]


class ChromaStore:
    def __init__(self, path: Path, name: str) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self._name = name
        self._client = chromadb.PersistentClient(path=str(path), settings=ChromaSettings(anonymized_telemetry=False))
        self._col = self._open()

    def _open(self):
        # embedding_function=None: we always pass our own vectors, so Chroma never
        # downloads or runs its default model behind our back.
        return self._client.get_or_create_collection(
            self._name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
        )

    def reset(self) -> None:
        """Drop and recreate the collection (needed when the vector space itself changes)."""
        self._client.delete_collection(self._name)
        self._col = self._open()

    def count(self) -> int:
        return self._col.count()

    def existing_ids(self) -> set[str]:
        return set(self._col.get(include=[])["ids"])

    def delete_missing(self, wanted_ids: set[str]) -> int:
        """Remove chunks that no longer exist in the source documents.

        Chunk IDs contain a content hash, so an edited paragraph gets a new ID and its
        old version is deleted here - stale text can never be retrieved as an answer.
        """
        stale = list(self.existing_ids() - wanted_ids)
        if stale:
            self._col.delete(ids=stale)
        return len(stale)

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        self._col.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=vectors.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[{"doc_id": c.doc_id, "title": c.title, "section": c.section} for c in chunks],
        )

    def all_chunks(self) -> list[Chunk]:
        """Every stored chunk, used to build the BM25 index and to fit LSA."""
        got = self._col.get(include=["documents", "metadatas"])
        chunks = [
            Chunk(i, m["doc_id"], m["title"], m["section"], d)
            for i, d, m in zip(got["ids"], got["documents"], got["metadatas"])
        ]
        return sorted(chunks, key=lambda c: c.chunk_id)

    def query(self, vector: np.ndarray, k: int) -> list[ScoredChunk]:
        res = self._col.query(query_embeddings=[vector.tolist()], n_results=min(k, max(1, self.count())),
                              include=["documents", "metadatas", "distances"])
        out = []
        for i, d, m, dist in zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]):
            # Chroma returns cosine *distance* (1 - similarity); convert so higher = better.
            out.append(ScoredChunk(Chunk(i, m["doc_id"], m["title"], m["section"], d), 1.0 - dist))
        return out
