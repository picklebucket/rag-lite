"""Retrievers: dense (vectors), sparse (BM25) and hybrid (both, fused with RRF).

Why offer all three? They fail differently:
  * Dense retrieval understands paraphrase ("cancel my plan" ~ "downgrade") but can
    miss exact identifiers such as error codes (BL-E413) or numbers.
  * BM25 nails exact terms but misses synonyms.
  * Hybrid usually beats both, and the evaluation script measures whether it does on
    *your* documents rather than assuming it.
"""

from __future__ import annotations

import re
from typing import Protocol

from rank_bm25 import BM25Okapi

from .embeddings import Embedder
from .ingest import Chunk
from .vector_store import ChromaStore, ScoredChunk

_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")  # keeps "bl-e413", "v4.2", "2fa" intact
_STOP = frozenset("a an and are as at be by can do does for from how i if in is it of on or the to "
                  "what when where which who why will with my our we you your this that".split())


def _fold(tok: str) -> str:
    """Conservative plural folding ('logs' -> 'log', 'policies' -> 'policy').
    Full stemmers (Porter) merge too many unrelated technical terms."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")) and tok.isalpha():
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    return [_fold(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class Retriever(Protocol):
    def retrieve(self, query: str, k: int) -> list[ScoredChunk]: ...


class DenseRetriever:
    def __init__(self, store: ChromaStore, embedder: Embedder) -> None:
        self.store, self.embedder = store, embedder

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        return self.store.query(self.embedder.embed_query(query), k)


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        # BM25 is rebuilt in memory from the stored chunks at start-up: for thousands of
        # chunks this takes milliseconds, so there is no second index to keep in sync.
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.text) for c in chunks]) if chunks else None

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        if not self._bm25:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [ScoredChunk(self.chunks[i], float(scores[i])) for i in ranked if scores[i] > 0]


class HybridRetriever:
    """Reciprocal Rank Fusion (Cormack et al., 2009): score = Σ 1 / (rrf_k + rank).

    RRF only uses *ranks*, so it needs no tuning to reconcile BM25 scores (unbounded)
    with cosine similarities (-1..1) - the usual pain point of weighted-sum hybrids.
    rrf_k=60 is the standard constant from the paper.
    """

    def __init__(self, dense: DenseRetriever, sparse: BM25Retriever, rrf_k: int = 60, fetch_k: int = 20) -> None:
        self.dense, self.sparse, self.rrf_k, self.fetch_k = dense, sparse, rrf_k, fetch_k

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        fused: dict[str, float] = {}
        by_id: dict[str, Chunk] = {}
        # Over-fetch from each retriever so a chunk ranked #8 by one and #2 by the
        # other can still surface in the final top-k.
        for results in (self.dense.retrieve(query, self.fetch_k), self.sparse.retrieve(query, self.fetch_k)):
            for rank, sc in enumerate(results, start=1):
                fused[sc.chunk.chunk_id] = fused.get(sc.chunk.chunk_id, 0.0) + 1.0 / (self.rrf_k + rank)
                by_id[sc.chunk.chunk_id] = sc.chunk
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [ScoredChunk(by_id[i], fused[i]) for i in top]
