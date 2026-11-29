"""Generation: turn retrieved chunks + a question into a grounded, cited answer.

Three backends share one interface:
    anthropic   Claude via the Anthropic API (ANTHROPIC_API_KEY)
    openai      any OpenAI-compatible chat API (OPENAI_API_KEY; set OPENAI_BASE_URL
                to use Ollama, vLLM, Azure OpenAI or another compatible endpoint)
    extractive  no LLM at all: returns the best-matching sentences verbatim. It is a
                baseline and a zero-cost demo mode, not a substitute for an LLM.
"""

from __future__ import annotations

import math
import os
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Protocol

from .retrieval import tokenize
from .vector_store import ScoredChunk

# One exact sentence for "not in the documents". A fixed string makes abstention
# measurable: the evaluation checks for it on questions the docs can't answer.
NO_ANSWER = "I don't know based on the available documents."

SYSTEM_PROMPT = f"""You answer questions about a product using ONLY the numbered context passages provided.

Rules:
- Use only facts stated in the context. Do not use outside knowledge, even if you are confident.
- Cite the passages that support each sentence with their numbers in square brackets, e.g. [1] or [2][3].
- If the context does not contain the answer, reply with exactly: "{NO_ANSWER}"
- If the context answers only part of the question, answer that part and say what is missing.
- Be concise: one to four sentences unless the question asks for steps or a list."""


@dataclass
class Answer:
    question: str
    text: str
    contexts: list[ScoredChunk]
    citations: list[int] = field(default_factory=list)  # 1-based indexes into contexts
    backend: str = ""
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def abstained(self) -> bool:
        return NO_ANSWER.lower().rstrip(".") in self.text.lower()

    @property
    def cited_chunks(self) -> list[ScoredChunk]:
        return [self.contexts[i - 1] for i in self.citations if 1 <= i <= len(self.contexts)]


def format_context(contexts: list[ScoredChunk]) -> str:
    # Each passage is labelled with its number *and* its source, so the model can cite
    # precisely and a human reading the prompt (or a log) can audit it.
    return "\n\n".join(f"[{i}] (source: {sc.chunk.source})\n{sc.chunk.text}" for i, sc in enumerate(contexts, 1))


def build_user_prompt(question: str, contexts: list[ScoredChunk]) -> str:
    # Documents first, question last: models attend best to instructions at the end of
    # a long prompt, and this layout matches how most LLM providers recommend RAG prompts.
    return f"<context>\n{format_context(contexts)}\n</context>\n\nQuestion: {question}"


def parse_citations(text: str) -> list[int]:
    """Extract [1], [2][3] and [1, 3] style citations, de-duplicated, in order."""
    found: list[int] = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text):
        for n in group.split(","):
            if int(n) not in found:
                found.append(int(n))
    return found


class Generator(Protocol):
    name: str

    def generate(self, question: str, contexts: list[ScoredChunk]) -> str: ...


class AnthropicGenerator:
    def __init__(self, model: str, max_tokens: int) -> None:
        import anthropic

        self.name, self.max_tokens = f"anthropic:{model}", max_tokens
        self._model = model
        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

    def generate(self, question: str, contexts: list[ScoredChunk]) -> str:
        resp = self._client.messages.create(
            model=self._model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_user_prompt(question, contexts)}],
        )
        return "".join(b.text for b in resp.content if b.type == "text").strip()


class OpenAIGenerator:
    def __init__(self, model: str, max_tokens: int) -> None:
        from openai import OpenAI

        self.name, self.max_tokens = f"openai:{model}", max_tokens
        self._model = model
        self._client = OpenAI()  # reads OPENAI_API_KEY and optional OPENAI_BASE_URL

    def generate(self, question: str, contexts: list[ScoredChunk]) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            max_completion_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(question, contexts)},
            ],
        )
        return (resp.choices[0].message.content or "").strip()


def split_sentences(body: str) -> list[str]:
    """Sentences from Markdown text. Hard-wrapped lines are re-joined first; each table
    row and each list item (with its wrapped continuation lines) is its own unit."""
    units: list[str] = []
    para: list[str] = []

    def flush() -> None:
        if para:
            units.append(" ".join(para))
            para.clear()

    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            flush()
        elif stripped.startswith("|"):
            flush()
            if not re.fullmatch(r"[|\-\s:]+", stripped):  # skip |---| separator rows
                units.append(stripped)
        elif stripped.startswith(("- ", "* ")) or re.match(r"^\d+\.\s", stripped):
            flush()
            para.append(stripped)  # a list item starts a new unit; wrapped lines join it
        else:
            para.append(stripped)
    flush()
    return [s for u in units for s in re.split(r"(?<=[.!?])\s+(?=[A-Z*`])", u) if s.strip()]


class ExtractiveGenerator:
    """Pick the context sentences that best cover the question's (rare) words.

    Words are weighted by IDF over the whole corpus, so a match on "hipaa" counts and a
    match on "brightline" (in every document) barely does. If no sentence covers enough
    of the question, it abstains - a crude but honest stand-in for an LLM's judgement.
    """

    name = "extractive"

    def __init__(self, corpus: list[str], min_coverage: float = 0.4, max_sentences: int = 2) -> None:
        df = Counter(t for text in corpus for t in set(tokenize(text)))
        n = max(1, len(corpus))
        self._idf = {t: math.log(1 + n / c) for t, c in df.items()}
        self._default_idf = math.log(1 + n)  # unseen word: as rare as it gets
        self.min_coverage, self.max_sentences = min_coverage, max_sentences

    def generate(self, question: str, contexts: list[ScoredChunk]) -> str:
        q_terms = set(tokenize(question))
        if not q_terms:
            return NO_ANSWER
        total = sum(self._idf.get(t, self._default_idf) for t in q_terms)
        candidates = []
        for ci, sc in enumerate(contexts, start=1):
            header, _, body = sc.chunk.text.partition("\n")
            # The section header counts towards every sentence under it: in
            # "Audit logs: ...they are retained for 1 year", the sentence alone never
            # says "audit logs" - its heading does.
            header_terms = set(tokenize(header))
            for sent in split_sentences(body):
                overlap = q_terms & (set(tokenize(sent)) | header_terms)
                if sent.strip() and overlap:
                    coverage = sum(self._idf.get(t, self._default_idf) for t in overlap) / total
                    candidates.append((coverage, -ci, sent.strip(), ci))
        candidates.sort(reverse=True)
        if not candidates or candidates[0][0] < self.min_coverage:
            return NO_ANSWER
        picked = candidates[: self.max_sentences]
        return " ".join(f"{s} [{ci}]" for _, _, s, ci in picked)


def make_generator(kind: str, model: str, max_tokens: int, corpus: list[str]) -> Generator:
    if kind == "auto":
        kind = "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else \
               "openai" if os.environ.get("OPENAI_API_KEY") else "extractive"
    if kind == "anthropic":
        return AnthropicGenerator(model or "claude-haiku-5-5", max_tokens)
    if kind == "openai":
        return OpenAIGenerator(model or "gpt-5-mini", max_tokens)
    if kind == "extractive":
        return ExtractiveGenerator(corpus)
    raise ValueError(f"Unknown LLM backend {kind!r}")
