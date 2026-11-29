"""Test suite. Runs fully offline in a few seconds:
- the LSA embedder replaces the neural model (no download),
- a fake generator / mocked SDK clients replace real LLM calls (no API key).
"""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_lite import RAGPipeline, Settings
from rag_lite.evaluation.metrics import groundedness, matches, retrieval_metrics, token_f1
from rag_lite.evaluation.run import load_eval_set, run_generation_eval
from rag_lite.generation import NO_ANSWER, Answer, AnthropicGenerator, OpenAIGenerator, parse_citations
from rag_lite.ingest import Chunk, build_chunks, load_documents
from rag_lite.retrieval import tokenize
from rag_lite.vector_store import ScoredChunk

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "data" / "docs"


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    docs = tmp_path / "docs"
    shutil.copytree(DOCS, docs)
    return replace(Settings(), docs_dir=docs, index_dir=tmp_path / "index", embedder="lsa",
                   embed_model="", llm="extractive", retriever="hybrid")


@pytest.fixture()
def pipe(settings: Settings) -> RAGPipeline:
    p = RAGPipeline(settings)
    p.ingest()
    return p


def _sc(text: str, doc_id: str = "d.md") -> ScoredChunk:
    return ScoredChunk(Chunk("id", doc_id, "T", "S", text), 1.0)


# ------------------------------------------------------------------ ingest --

def test_section_chunking_respects_headings():
    chunks = build_chunks(DOCS, 200, 40, "section")
    audit = [c for c in chunks if c.section == "Audit logs"]
    assert len(audit) == 1
    assert audit[0].text.startswith("Data Retention and Export > Audit logs")  # contextual header
    assert "Trash" not in audit[0].text                                       # no topic mixing


def test_chunk_ids_are_deterministic_and_content_addressed():
    a = [c.chunk_id for c in build_chunks(DOCS, 200, 40)]
    assert a == [c.chunk_id for c in build_chunks(DOCS, 200, 40)]
    assert len(set(a)) == len(a)


def test_fixed_chunking_respects_size():
    chunks = build_chunks(DOCS, 100, 20, "fixed")
    # Body is packed by whole lines, so it may exceed the target by at most one line.
    assert max(len(c.text.split()) for c in chunks) < 130


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        build_chunks(DOCS, 50, 50)


def test_hidden_files_are_ignored(settings: Settings):
    (settings.docs_dir / ".secret.md").write_text("# Secret\npassword=hunter2")
    assert all(not d.doc_id.startswith(".") for d in load_documents(settings.docs_dir))


# --------------------------------------------------------------- indexing --

def test_reingest_removes_stale_chunks(pipe: RAGPipeline, settings: Settings):
    before = pipe.store.count()
    (settings.docs_dir / "troubleshooting.md").unlink()
    stats = pipe.ingest()
    assert stats.deleted > 0 and pipe.store.count() == before - stats.deleted
    assert all(c.doc_id != "troubleshooting.md" for c in pipe.store.all_chunks())


def test_index_is_persistent(pipe: RAGPipeline, settings: Settings):
    reopened = RAGPipeline(settings)  # new process-equivalent: refits LSA from stored chunks
    assert reopened.store.count() == pipe.store.count()
    assert reopened.retrieve("SCIM provisioning")[0].chunk.section == "SCIM provisioning"


# ---------------------------------------------------------------- retrieval --

@pytest.mark.parametrize("retriever", ["bm25", "dense", "hybrid"])
def test_retrievers_find_exact_facts(settings: Settings, retriever: str):
    p = RAGPipeline(replace(settings, retriever=retriever))
    p.ingest()
    top = p.retrieve("What is the API rate limit on the Business plan?", 3)
    assert any(matches(sc.chunk.text, "| Business | 1,000 |") for sc in top)


def test_tokenizer_keeps_identifiers():
    assert "bl-e413" in tokenize("Error BL-E413 happened")
    assert tokenize("audit logs policies") == ["audit", "log", "policy"]


# --------------------------------------------------------------- generation --

def test_citation_parsing():
    assert parse_citations("A [1]. B [2][3]. C [1, 4].") == [1, 2, 3, 4]


def test_extractive_answers_and_abstains(pipe: RAGPipeline):
    ans = pipe.answer("How long can deleted tasks be restored from the trash?")
    assert "30 days" in ans.text and ans.citations and not ans.abstained
    assert pipe.answer("Who is the CEO of Brightline?").text == NO_ANSWER


def test_anthropic_backend_builds_grounded_prompt(monkeypatch):
    captured = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text="Thirty days [1].")])

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    gen = AnthropicGenerator("claude-haiku-5-5", 200)
    monkeypatch.setattr(gen._client.messages, "create", fake_create)
    out = gen.generate("How long is the trash kept?", [_sc("Trash\nItems stay 30 days.")])
    assert out == "Thirty days [1]."
    assert "ONLY the numbered context" in captured["system"]
    assert "[1] (source: d.md › S)" in captured["messages"][0]["content"]


def test_openai_backend(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    gen = OpenAIGenerator("gpt-5-mini", 200)
    reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=NO_ANSWER))])
    monkeypatch.setattr(gen._client.chat.completions, "create", lambda **kw: reply)
    assert gen.generate("q", [_sc("x")]) == NO_ANSWER


# ---------------------------------------------------------------- metrics --

def test_retrieval_metrics():
    results = [_sc("nothing here"), _sc("Retained for **1 year** on Enterprise"), _sc("other")]
    m = retrieval_metrics(results, ["retained for 1 year", "missing fact"])
    assert m["hit@1"] == 0.0 and m["hit@3"] == 1.0 and m["mrr"] == 0.5 and m["recall@5"] == 0.5


def test_answer_metrics():
    assert token_f1("Audit logs are kept for 1 year [1].", "1 year on Enterprise") > 0.3
    assert token_f1("completely unrelated", "1 year") == 0.0
    ans = Answer("q", "Kept for 1 year [1].", [_sc("Audit logs are kept for 1 year.")], [1])
    assert groundedness(ans) == 1.0


def test_eval_set_is_well_formed():
    items = load_eval_set()
    assert len({q["id"] for q in items}) == len(items)
    for q in items:
        assert q["type"] in {"factual", "multi-hop", "paraphrase", "unanswerable"}
        assert bool(q["evidence"]) == (q["type"] != "unanswerable") == bool(q["reference_answer"])


def test_generation_eval_end_to_end(pipe: RAGPipeline):
    items = [q for q in load_eval_set() if q["id"] in {"q16", "u03"}]
    records, summary = run_generation_eval(pipe, items)
    assert summary["unanswerable_abstention_rate"] == 1.0
    assert summary["hit@5"] == 1.0
    json.dumps(records)  # records must be serialisable for the JSONL output


class HashEmbedder:
    """Stand-in for a neural model: a fixed function of the text (not corpus-dependent)."""
    name, corpus_dependent = "hash-64", False
    calls = 0

    def fit(self, corpus):
        pass

    def embed_documents(self, texts):
        import numpy as np
        HashEmbedder.calls += len(texts)
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for tok in tokenize(t):
                out[i, hash(tok) % 64] += 1.0
        return out / np.clip(np.linalg.norm(out, axis=1, keepdims=True), 1e-9, None)

    def embed_query(self, text):
        return self.embed_documents([text])[0]


def test_incremental_ingest_only_embeds_changed_chunks(settings: Settings):
    pipe = RAGPipeline(settings, embedder=HashEmbedder())
    first = pipe.ingest()
    assert first.embedded == first.chunks
    assert pipe.ingest().embedded == 0                      # nothing changed -> nothing embedded
    path = settings.docs_dir / "faq-new.md"
    path.write_text("# FAQ\n\n## Pets\nDogs are welcome in the office on Fridays.")
    third = pipe.ingest()
    assert third.embedded == 1 and third.deleted == 0       # only the new chunk
    assert pipe.retrieve("are dogs allowed in the office")[0].chunk.doc_id == "faq-new.md"


def test_neural_embedder_wrappers_normalise_and_batch(monkeypatch):
    """The default (Sentence-Transformers) and OpenAI paths, with the model/API faked."""
    import sys

    import numpy as np

    from rag_lite.embeddings import OpenAIEmbedder, SentenceTransformerEmbedder

    class FakeST:
        def __init__(self, name):
            self.name = name

        def encode(self, texts, normalize_embeddings=False, **kw):
            assert normalize_embeddings  # we rely on unit vectors for cosine scores
            return np.ones((len(texts), 4)) / 2.0

    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=FakeST))
    st = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    assert st.embed_documents(["a", "b"]).shape == (2, 4) and st.embed_query("q").shape == (4,)

    monkeypatch.setenv("OPENAI_API_KEY", "test")
    oa = OpenAIEmbedder("text-embedding-3-small")
    batches = []

    def fake_create(model, input):
        batches.append(len(input))
        return SimpleNamespace(data=[SimpleNamespace(embedding=[3.0, 4.0]) for _ in input])

    monkeypatch.setattr(oa._client.embeddings, "create", fake_create)
    vecs = oa.embed_documents(["x"] * 300)
    assert batches == [256, 44]                                  # batched requests
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0)       # normalised
