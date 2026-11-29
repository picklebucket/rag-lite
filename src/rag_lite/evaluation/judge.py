"""Optional LLM-as-judge for answer quality.

Lexical metrics can't tell that "one year" and "12 months" mean the same thing. An LLM
judge can, at the cost of an API call per question. We ask for two narrow judgements
rather than one vague "quality" score, because narrow rubrics are more consistent:

    correctness  1-5   does the answer match the reference answer's facts?
    faithful     bool  is every claim supported by the retrieved context?

Good practice when using a judge: use a stronger (or at least different) model than
the generator, keep temperature-free rubric prompts fixed across runs, and spot-check
a sample of verdicts by hand before trusting the numbers.
"""

from __future__ import annotations

import json
import os
import re

from ..generation import Answer, format_context

JUDGE_PROMPT = """You are grading an answer produced by a retrieval-augmented assistant.

<question>{question}</question>
<reference_answer>{reference}</reference_answer>
<retrieved_context>
{context}
</retrieved_context>
<candidate_answer>{answer}</candidate_answer>

Grade two things:
1. correctness (integer 1-5): how well the candidate's facts match the reference answer.
   5 = all key facts correct, 3 = partially correct or missing key facts, 1 = wrong or no answer.
   Ignore wording, style and citation markers.
2. faithful (true/false): is EVERY factual claim in the candidate supported by the retrieved context?

Respond with only a JSON object: {{"correctness": <1-5>, "faithful": <true|false>, "reason": "<one sentence>"}}"""


class LLMJudge:
    def __init__(self, provider: str, model: str) -> None:
        self.provider, self.model = provider, model
        if provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic()
        else:
            from openai import OpenAI
            self._client = OpenAI()

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    def _complete(self, prompt: str) -> str:
        if self.provider == "anthropic":
            resp = self._client.messages.create(model=self.model, max_tokens=300,
                                                messages=[{"role": "user", "content": prompt}])
            return "".join(b.text for b in resp.content if b.type == "text")
        resp = self._client.chat.completions.create(model=self.model, max_completion_tokens=300,
                                                    messages=[{"role": "user", "content": prompt}])
        return resp.choices[0].message.content or ""

    def grade(self, answer: Answer, reference: str) -> dict:
        raw = self._complete(JUDGE_PROMPT.format(
            question=answer.question, reference=reference,
            context=format_context(answer.contexts), answer=answer.text))
        # Models occasionally wrap JSON in prose or code fences; extract the object.
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        try:
            data = json.loads(match.group(0)) if match else {}
            return {"judge_correctness": int(data["correctness"]),
                    "judge_faithful": bool(data["faithful"]),
                    "judge_reason": str(data.get("reason", ""))}
        except (KeyError, ValueError, TypeError):
            return {"judge_correctness": None, "judge_faithful": None, "judge_reason": f"unparseable: {raw[:120]}"}


def make_judge(kind: str = "auto", model: str = "") -> LLMJudge | None:
    """auto -> Anthropic if ANTHROPIC_API_KEY, else OpenAI if OPENAI_API_KEY, else no judge."""
    kind = os.environ.get("RAG_JUDGE", kind)
    model = os.environ.get("RAG_JUDGE_MODEL", model)
    if kind == "none":
        return None
    if kind == "auto":
        kind = "anthropic" if os.environ.get("ANTHROPIC_API_KEY") else \
               "openai" if os.environ.get("OPENAI_API_KEY") else "none"
    if kind == "none":
        return None
    default = {"anthropic": "claude-sonnet-5-5", "openai": "gpt-5"}[kind]
    return LLMJudge(kind, model or default)
