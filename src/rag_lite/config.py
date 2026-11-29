"""Central configuration for the pipeline.

Every knob that affects answer quality lives here (chunk size, top-k, retriever,
models) so that an experiment is fully described by one `Settings` object. The
evaluation harness relies on that: it builds variants with `dataclasses.replace`
and compares them on the same question set.

Values can be overridden with environment variables (or a `.env` file you source),
which keeps secrets such as API keys out of the code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

EmbedderName = Literal["sentence-transformers", "openai", "lsa"]
LLMName = Literal["auto", "anthropic", "openai", "extractive"]
RetrieverName = Literal["dense", "bm25", "hybrid"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # --- data -----------------------------------------------------------------
    docs_dir: Path = field(default_factory=lambda: Path(_env("RAG_DOCS_DIR", str(PROJECT_ROOT / "data" / "docs"))))
    index_dir: Path = field(default_factory=lambda: Path(_env("RAG_INDEX_DIR", str(PROJECT_ROOT / ".index"))))

    # --- chunking -------------------------------------------------------------
    # Sizes are in *words* (≈1.3 tokens each for English). Words keep the chunker
    # tokenizer-independent, so it behaves the same whichever embedder you choose.
    # The evaluation script sweeps several sizes - rerun it when your documents change.
    chunk_size: int = field(default_factory=lambda: int(_env("RAG_CHUNK_SIZE", "200")))
    chunk_overlap: int = field(default_factory=lambda: int(_env("RAG_CHUNK_OVERLAP", "40")))
    # "section" = split on headings first (default); "fixed" = naive sliding window baseline.
    chunk_strategy: Literal["section", "fixed"] = field(default_factory=lambda: _env("RAG_CHUNK_STRATEGY", "section"))  # type: ignore[assignment]

    # --- embeddings -----------------------------------------------------------
    embedder: EmbedderName = field(default_factory=lambda: _env("RAG_EMBEDDER", "sentence-transformers"))  # type: ignore[assignment]
    # all-MiniLM-L6-v2: 384-dim, ~90 MB, fast on CPU, a strong default for English docs.
    embed_model: str = field(default_factory=lambda: _env("RAG_EMBED_MODEL", ""))

    # --- retrieval ------------------------------------------------------------
    retriever: RetrieverName = field(default_factory=lambda: _env("RAG_RETRIEVER", "hybrid"))  # type: ignore[assignment]
    top_k: int = field(default_factory=lambda: int(_env("RAG_TOP_K", "5")))

    # --- generation -----------------------------------------------------------
    # "auto" picks Anthropic if ANTHROPIC_API_KEY is set, else OpenAI if
    # OPENAI_API_KEY is set, else the no-LLM extractive fallback - so the project
    # always runs end-to-end, even without an API key.
    llm: LLMName = field(default_factory=lambda: _env("RAG_LLM", "auto"))  # type: ignore[assignment]
    llm_model: str = field(default_factory=lambda: _env("RAG_LLM_MODEL", ""))
    max_answer_tokens: int = 500

    def resolved_embed_model(self) -> str:
        if self.embed_model:
            return self.embed_model
        return {
            "sentence-transformers": "sentence-transformers/all-MiniLM-L6-v2",
            "openai": "text-embedding-3-small",
            "lsa": "tfidf-svd-256",
        }[self.embedder]
