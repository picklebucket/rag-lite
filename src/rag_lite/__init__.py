"""rag-lite: a small, well-documented Retrieval-Augmented Generation pipeline with evaluation.

Modules, in pipeline order:
    ingest.py        load documents, structure-aware chunking
    embeddings.py    pluggable embedders (Sentence-Transformers, OpenAI, offline LSA)
    vector_store.py  persistent Chroma collection
    retrieval.py     dense, BM25 and hybrid (RRF) retrievers
    generation.py    grounded prompting, citations, LLM backends
    pipeline.py      wires everything together from a Settings object
    evaluation/      retrieval + answer-quality metrics and the experiment runner
"""

from .config import Settings
from .pipeline import RAGPipeline

__all__ = ["RAGPipeline", "Settings"]
__version__ = "0.1.0"
