"""Evaluation metrics - deliberately simple, transparent and dependency-free.

RAG has two places to fail, so we measure them separately:

RETRIEVAL  (did we fetch the right evidence?)
    Each eval question lists *evidence*: short phrases copied from the source docs
    that any correct answer depends on. A retrieved chunk is relevant if it contains
    one. This is stricter than "right document" (a 400-word chunk from the right file
    can still miss the fact) and works identically across chunking strategies, so
    different configurations are compared fairly.
    hit@k      at least one evidence phrase in the top-k chunks
    recall@k   share of *all* evidence facts found in the top-k (matters for multi-hop)
    MRR        1 / rank of the first relevant chunk: rewards putting evidence first

GENERATION (did we use the evidence well?)
    answer_f1        token-overlap F1 vs. a reference answer (SQuAD-style). A cheap
                     lexical proxy for correctness: good for spotting regressions, blind
                     to paraphrase. The optional LLM judge covers that gap.
    groundedness     share of the answer's content words found in the passages it cites.
                     A low score flags possible hallucination.
    citation checks  every [n] points at a real passage; at least one cited passage comes
                     from a relevant document.
    abstention       on unanswerable questions the system should say it doesn't know;
                     on answerable ones it should not (false abstention).

If retrieval metrics are poor, fix chunking/retrieval before touching the prompt -
no prompt can answer from evidence that was never retrieved.
"""

from __future__ import annotations

import re
from collections import Counter

from ..generation import Answer
from ..retrieval import tokenize
from ..vector_store import ScoredChunk


def _norm(text: str) -> str:
    """Lower-case, drop Markdown emphasis/code marks, collapse whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[*`]", "", text)).lower().strip()


def matches(chunk_text: str, fact: str | list[str]) -> bool:
    """A fact is one phrase, or a list of alternative phrasings of the same fact."""
    alternatives = fact if isinstance(fact, list) else [fact]
    text = _norm(chunk_text)
    return any(_norm(a) in text for a in alternatives)


def retrieval_metrics(results: list[ScoredChunk], evidence: list, ks=(1, 3, 5)) -> dict[str, float]:
    relevant = [any(matches(sc.chunk.text, f) for f in evidence) for sc in results]
    first = next((i for i, rel in enumerate(relevant, 1) if rel), None)
    out = {f"hit@{k}": float(first is not None and first <= k) for k in ks}
    kmax = max(ks)
    top = [sc.chunk.text for sc in results[:kmax]]
    out[f"recall@{kmax}"] = sum(any(matches(t, f) for t in top) for f in evidence) / len(evidence)
    out["mrr"] = 1.0 / first if first else 0.0
    return out


def _content_tokens(text: str) -> list[str]:
    text = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", " ", text)  # drop citation markers
    text = text.replace(",", "")                       # "1,000" == "1000"
    return tokenize(text)


def token_f1(prediction: str, reference: str) -> float:
    pred, ref = _content_tokens(prediction), _content_tokens(reference)
    if not pred or not ref:
        return 0.0
    common = sum((Counter(pred) & Counter(ref)).values())
    if common == 0:
        return 0.0
    precision, recall = common / len(pred), common / len(ref)
    return 2 * precision * recall / (precision + recall)


def groundedness(answer: Answer) -> float:
    """Fraction of answer content tokens that appear in the cited passages
    (or in all retrieved passages if the answer cites nothing)."""
    tokens = _content_tokens(answer.text)
    if not tokens:
        return 0.0
    support = answer.cited_chunks or answer.contexts
    vocab = {t for sc in support for t in _content_tokens(sc.chunk.text)}
    return sum(t in vocab for t in tokens) / len(tokens)


def citation_metrics(answer: Answer, relevant_docs: list[str]) -> dict[str, float]:
    n = len(answer.contexts)
    valid = bool(answer.citations) and all(1 <= c <= n for c in answer.citations)
    cited_relevant = any(sc.chunk.doc_id in relevant_docs for sc in answer.cited_chunks)
    return {"citation_valid": float(valid), "cites_relevant_doc": float(cited_relevant)}


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")
