"""The RAG pipeline: ingest -> retrieve -> generate, wired from one Settings object.

    pipe = RAGPipeline(Settings())
    pipe.ingest()                       # idempotent; only new/changed chunks are embedded
    answer = pipe.answer("Which plans include SSO?")
    print(answer.text, answer.cited_chunks)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

from .config import Settings
from .embeddings import Embedder, make_embedder
from .generation import Answer, Generator, make_generator, parse_citations
from .ingest import build_chunks
from .retrieval import BM25Retriever, DenseRetriever, HybridRetriever, Retriever
from .vector_store import ChromaStore, ScoredChunk, collection_name

log = logging.getLogger("rag_lite")


@dataclass
class IngestStats:
    documents: int
    chunks: int
    embedded: int
    deleted: int
    seconds: float


class RAGPipeline:
    def __init__(self, settings: Settings | None = None, *,
                 embedder: Embedder | None = None, generator: Generator | None = None) -> None:
        self.settings = s = settings or Settings()
        # Dependency injection: tests and the evaluation can pass in a shared embedder
        # (load the model once for many configs) or a fake generator (no API calls).
        self.embedder = embedder or make_embedder(s.embedder, s.resolved_embed_model())
        self.store = ChromaStore(
            s.index_dir, collection_name(self.embedder.name, s.chunk_size, s.chunk_overlap, s.chunk_strategy)
        )
        self._generator = generator
        self._retriever: Retriever | None = None

    # ------------------------------------------------------------------ ingest --

    def ingest(self) -> IngestStats:
        t0 = time.perf_counter()
        s = self.settings
        chunks = build_chunks(s.docs_dir, s.chunk_size, s.chunk_overlap, s.chunk_strategy)
        wanted = {c.chunk_id for c in chunks}

        if self.embedder.corpus_dependent:
            # LSA's vector space is learned from the corpus, so any document change
            # moves every vector (and can even change the dimension): rebuild the
            # collection, re-fit, and re-embed everything.
            deleted = len(self.store.existing_ids() - wanted)
            self.store.reset()
            self.embedder.fit(sorted_texts(chunks))
            todo = chunks
        else:
            deleted = self.store.delete_missing(wanted)
            # Neural embedders are fixed functions: only embed chunks we don't have yet.
            # On a large corpus this turns a re-ingest from minutes into seconds.
            have = self.store.existing_ids()
            todo = [c for c in chunks if c.chunk_id not in have]

        if todo:
            self.store.upsert(todo, self.embedder.embed_documents([c.text for c in todo]))
        self._retriever = None  # force retrievers to rebuild over the new chunk set
        n_docs = len({c.doc_id for c in chunks})
        stats = IngestStats(n_docs, len(chunks), len(todo), deleted, round(time.perf_counter() - t0, 2))
        log.info("Ingested %s", stats)
        return stats

    # --------------------------------------------------------------- retrieval --

    def _build(self) -> Retriever:
        chunks = self.store.all_chunks()
        if not chunks:
            raise RuntimeError("The index is empty. Run `rag-lite ingest` first.")
        if self.embedder.corpus_dependent:
            self.embedder.fit(sorted_texts(chunks))  # deterministic re-fit, see embeddings.py
        dense = DenseRetriever(self.store, self.embedder)
        sparse = BM25Retriever(chunks)
        if self._generator is None:
            self._generator = make_generator(self.settings.llm, self.settings.llm_model,
                                             self.settings.max_answer_tokens, [c.text for c in chunks])
        return {"dense": dense, "bm25": sparse, "hybrid": HybridRetriever(dense, sparse)}[self.settings.retriever]

    @property
    def generator(self) -> Generator:
        if self._generator is None:
            self._retriever = self._build()
        return self._generator  # type: ignore[return-value]

    def retrieve(self, question: str, k: int | None = None) -> list[ScoredChunk]:
        if self._retriever is None:
            self._retriever = self._build()
        return self._retriever.retrieve(question, k or self.settings.top_k)

    # -------------------------------------------------------------- generation --

    def answer(self, question: str) -> Answer:
        t0 = time.perf_counter()
        contexts = self.retrieve(question)
        t1 = time.perf_counter()
        text = self.generator.generate(question, contexts)
        t2 = time.perf_counter()
        return Answer(
            question=question,
            text=text,
            contexts=contexts,
            citations=parse_citations(text),
            backend=self.generator.name,
            timings_ms={"retrieve": round((t1 - t0) * 1000, 1), "generate": round((t2 - t1) * 1000, 1)},
        )


def sorted_texts(chunks) -> list[str]:
    # Same order at ingest and query time, so LSA's fit is identical both times.
    return [c.text for c in sorted(chunks, key=lambda c: c.chunk_id)]
