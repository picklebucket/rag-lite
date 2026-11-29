"""Embedding backends behind one tiny interface.

Every backend turns text into L2-normalised vectors, so cosine similarity in the
vector store is just a dot product and scores are comparable across queries.

    sentence-transformers  local model, free, private (default: all-MiniLM-L6-v2)
    openai                 hosted API (text-embedding-3-small), needs OPENAI_API_KEY
    lsa                    TF-IDF + truncated SVD (latent semantic analysis): a classic,
                           fully offline baseline with zero downloads. Used by the test
                           suite and CI, and as a yardstick in the evaluation - a neural
                           embedder that can't beat LSA isn't earning its keep.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str
    # True if the vector space is learned from the corpus (LSA). Such embedders must be
    # re-fitted, and every chunk re-embedded, whenever the documents change.
    corpus_dependent: bool

    def fit(self, corpus: list[str]) -> None:
        """Learn from the corpus if the model needs it (only LSA does). No-op otherwise."""

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.clip(norms, 1e-12, None)


class SentenceTransformerEmbedder:
    corpus_dependent = False

    def __init__(self, model: str) -> None:
        # Imported lazily: torch is heavy and not needed for the LSA or OpenAI paths.
        from sentence_transformers import SentenceTransformer

        self.name = model
        self._model = SentenceTransformer(model)
        # Some retrieval models (E5, BGE) expect an instruction prefix on queries.
        # MiniLM doesn't; extend this map if you switch models.
        self._query_prefix = {"intfloat/e5-small-v2": "query: "}.get(model, "")
        self._doc_prefix = {"intfloat/e5-small-v2": "passage: "}.get(model, "")

    def fit(self, corpus: list[str]) -> None:
        pass

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        vecs = self._model.encode([self._doc_prefix + t for t in texts], batch_size=32,
                                  normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        vec = self._model.encode([self._query_prefix + text], normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vec[0], dtype=np.float32)


class OpenAIEmbedder:
    corpus_dependent = False

    def __init__(self, model: str) -> None:
        from openai import OpenAI  # reads OPENAI_API_KEY (and OPENAI_BASE_URL, if set)

        self.name = model
        self._client = OpenAI()

    def fit(self, corpus: list[str]) -> None:
        pass

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 256):  # batch to stay well under request size limits
            resp = self._client.embeddings.create(model=self.name, input=texts[i:i + 256])
            out += [d.embedding for d in resp.data]
        return _normalise(np.asarray(out, dtype=np.float32))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class LSAEmbedder:
    """TF-IDF -> truncated SVD. Must be fitted on the corpus before use.

    Fitting is deterministic (fixed random_state), so the pipeline simply refits on the
    stored chunks when it loads, rather than pickling a model to disk.
    """

    corpus_dependent = True

    def __init__(self, dims: int = 256) -> None:
        self.name = f"tfidf-svd-{dims}"
        self._dims = dims
        self._vectorizer = None
        self._svd = None

    def fit(self, corpus: list[str]) -> None:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))
        tfidf = self._vectorizer.fit_transform(corpus)
        # SVD rank can't exceed the matrix dimensions on a small corpus.
        k = max(2, min(self._dims, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=k, random_state=42).fit(tfidf)

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self._vectorizer is None:
            raise RuntimeError("LSAEmbedder.fit() must be called before embedding")
        return _normalise(self._svd.transform(self._vectorizer.transform(texts)).astype(np.float32))

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text])[0]


def make_embedder(kind: str, model: str) -> Embedder:
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(model)
    if kind == "openai":
        return OpenAIEmbedder(model)
    if kind == "lsa":
        return LSAEmbedder(int(model.rsplit("-", 1)[-1]) if model[-1].isdigit() else 256)
    raise ValueError(f"Unknown embedder {kind!r}")
