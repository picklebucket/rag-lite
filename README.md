# rag-lite: a lightweight RAG pipeline with evaluation

A clean, well-documented **Retrieval-Augmented Generation (RAG)** pipeline with a built-in
**evaluation harness**. It covers structure-aware chunking, embeddings, a Chroma vector
store, hybrid retrieval, grounded answers with citations and abstention, and a
repeatable way to measure all of it.

```console
$ rag-lite ask "How long are audit logs kept on Enterprise?"
They are available on the Business plan, where they are retained for **90 days**, and on the
Enterprise plan, where they are retained for **1 year**. [1] Audit logs record sign-ins,
permission changes, exports and integration changes. [1]

Sources:
 *[1] data-retention-and-export.md › Audit logs  (score 0.033)
  [2] plans-and-billing.md › Plans  (score 0.032)
  [3] data-retention-and-export.md › Deleting a workspace  (score 0.032)
  ...
(* = cited)  backend=extractive  retrieve=670ms generate=0.4ms
```

<sub>Output from the offline mode (no API key), where the "generator" quotes the best
source sentences. With `ANTHROPIC_API_KEY` set, Claude writes the answer from the same
cited passages.</sub>

The point of this repo is not the size of the pipeline. It is that **every design choice
is measured**. The evaluation compares chunking strategies, retrievers and embedders on a
labelled question set, then grades the answers for correctness, grounding, citations and
abstention.

---

## Contents

- [Architecture](#architecture)
- [Quick start](#quick-start)
- [Design choices](#design-choices)
- [Evaluation](#evaluation)
- [Configuration](#configuration)
- [Project structure](#project-structure)
- [Limitations and next steps](#limitations-and-next-steps)

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["Ingestion (rag-lite ingest)"]
        D[("data/docs<br/>Markdown")] --> L[Load]
        L --> C["Chunk<br/>split on headings → pack by size<br/>+ contextual header"]
        C --> E["Embed<br/>MiniLM · OpenAI · LSA"]
        E --> V[("Chroma<br/>persistent, cosine")]
    end

    subgraph Query["Query (rag-lite ask)"]
        Q[Question] --> R1[Dense search]
        Q --> R2[BM25 search]
        V -.-> R1
        R1 --> F["Reciprocal Rank Fusion<br/>top-k chunks"]
        R2 --> F
        F --> P["Grounded prompt<br/>numbered sources + rules"]
        P --> G["LLM<br/>Claude · OpenAI-compatible · extractive"]
        G --> A["Answer + [n] citations<br/>or explicit 'I don't know'"]
    end

    subgraph Eval["Evaluation (rag-lite eval / notebook)"]
        S[("eval_set.jsonl<br/>34 labelled questions")] --> M1["Retrieval sweep<br/>hit@k · recall · MRR"]
        S --> M2["Answer metrics<br/>F1 · grounding · citations · abstention<br/>+ optional LLM judge"]
        M1 --> REP["results/report.md"]
        M2 --> REP
    end
```

| Stage | Module | What it does |
|---|---|---|
| Ingest | `ingest.py` | Loads Markdown or text and splits it into chunks along headings. Each chunk gets a header and a content-hashed ID. |
| Embed | `embeddings.py` | One interface with three backends: Sentence-Transformers (default), OpenAI, and an offline LSA baseline |
| Store | `vector_store.py` | Persistent Chroma collection, one per embedder and chunking config. Re-runs embed only new or changed chunks and delete stale ones. |
| Retrieve | `retrieval.py` | Dense, BM25, and hybrid via Reciprocal Rank Fusion |
| Generate | `generation.py` | Grounded prompt with numbered sources, citation parsing, a fixed "don't know" sentence, and pluggable LLM backends |
| Orchestrate | `pipeline.py` | Wires everything from one `Settings` object; components can be injected for tests and experiments |
| Evaluate | `evaluation/` | Metrics, the optional LLM judge, the sweep runner and the report writer |

---

## Quick start

Requires Python 3.10+.

```bash
git clone <your-repo-url> rag-lite && cd rag-lite
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e ".[anthropic,notebook,dev]"

export ANTHROPIC_API_KEY=sk-ant-...      # optional: see "Without an API key" below

rag-lite ingest                          # chunk + embed + index data/docs
rag-lite ask "Which plans include SAML SSO?" --show-context
rag-lite eval                            # retrieval sweep + answer evaluation → results/report.md
jupyter notebook notebooks/evaluation.ipynb
pytest                                   # 21 offline tests, ~4 s
```

The first run downloads `all-MiniLM-L6-v2` (about 90 MB) from Hugging Face. After that,
everything except the LLM call runs locally.

**Without an API key**, the pipeline still runs end to end. `RAG_LLM=auto` falls back
to an *extractive* generator that returns the best-matching source sentences with
citations, and the evaluation uses lexical metrics only. `RAG_EMBEDDER=lsa` removes the
model download too, so nothing needs network access. The tests and CI run this way.

**Other LLMs:** `RAG_LLM=openai` works with any OpenAI-compatible endpoint, including
local models through Ollama:
`OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama RAG_LLM_MODEL=llama3.1 rag-lite ask "..."`.

---

## Design choices

### Chunking: structure first, then size

Documents are split **on Markdown headings first**, then packed into windows of about
200 words, with 40 words of overlap only when a section is long. Each chunk starts with
a **contextual header** such as `Data Retention and Export > Audit logs`.

Why: a fixed window that straddles "Trash: 30 days" and "Audit logs: 90 days" produces
a chunk that matches both questions and answers neither cleanly. The header fixes a
second problem: the sentence "they are retained for 1 year" never says *what* is
retained, but its heading does. The evaluation compares this against naive fixed windows
of 100, 200 and 400 words.

Sizes are counted in words rather than tokens. This keeps the chunker independent of the
embedder's tokenizer (roughly 1.3 tokens per English word).

### Embeddings: local by default, pluggable

| Backend | When to use it |
|---|---|
| `sentence-transformers/all-MiniLM-L6-v2` (default) | Free, private, fast on CPU, 384 dimensions. A strong baseline for English docs. |
| `openai` `text-embedding-3-small` | When you already use a hosted API and want stronger multilingual quality |
| `lsa` (TF-IDF + SVD) | Offline baseline with no downloads. If a neural model can't beat it, the model isn't earning its cost. |

Vectors are L2-normalised, so the store's cosine similarity is consistent across backends.
Each embedder and chunking combination gets **its own Chroma collection**. Mixing vectors
from two models in one index silently ruins retrieval, so the naming rules this out.

### Vector store: Chroma

Chroma runs embedded (no server), persists to a folder, and stores metadata (doc,
section) next to vectors. All Chroma code lives in `vector_store.py`, so switching to
FAISS, pgvector or a managed store is a one-file change.

Ingestion is **idempotent and incremental**. Chunk IDs include a content hash, so
re-running `ingest` embeds only new or edited chunks and deletes chunks whose source text
changed. Without this, an edited paragraph leaves its old version behind as a stale
answer.

### Retrieval: hybrid with Reciprocal Rank Fusion

Dense search handles paraphrase ("close our account" ≈ "delete the workspace") but can
miss exact identifiers such as `BL-E413` or `1,000`. BM25 has the opposite profile.
**Hybrid** retrieval runs both, over-fetches 20 results from each, and merges them with
**Reciprocal Rank Fusion** (score = Σ 1/(60 + rank)).

RRF uses only ranks, so there is no fragile weight to tune between BM25 scores (no upper
bound) and cosine similarities (−1 to 1). The tokenizer keeps identifiers like `bl-e413`
and `v4.2` intact, which matters for product docs.

### Generation: grounded, cited, allowed to say "I don't know"

- The **system prompt** restricts the model to the numbered passages, requires `[n]`
  citations, and specifies one exact sentence to use when the answer isn't there.
- **Passages come first and the question last.** Each passage is labelled with its
  source, so both the model and anyone reading the logs can audit it.
- **Abstention is a fixed string**, which makes it *measurable*. The eval checks that the
  system declines on unanswerable questions and doesn't decline on answerable ones.
- **Backends:** Claude (`claude-haiku-5-5` by default), any OpenAI-compatible API, or the
  extractive fallback. All share one `Generator` interface.

---

## Evaluation

RAG fails in two places, so the evaluation measures them separately. If retrieval is
weak, no prompt can fix it.

### The question set (`data/eval_set.jsonl`)

There are 34 questions over a fictional product's docs ("Brightline", 9 Markdown files):

| Type | Count | What it tests |
|---|---|---|
| factual | 20 | Single-fact lookup, including look-alike facts (30-day trash vs 90-day audit logs vs 48-hour export links) |
| multi-hop | 3 | Answers needing two facts, sometimes from two documents |
| paraphrase | 7 | Questions that share few words with the docs ("get my money back" vs "refunded") |
| unanswerable | 4 | Traps. For example, the docs mention an Enterprise "SLA" but never give a percentage, so a model that invents "99.9%" fails. |

Each answerable question has a **reference answer** and **evidence phrases** copied from
the source. A retrieved chunk counts as relevant only if it *contains* an evidence phrase.
This is stricter than "came from the right document", and it judges every chunking
strategy by the same rule. A test checks that every evidence phrase really exists in the
corpus.

### Metrics

| Stage | Metric | Meaning |
|---|---|---|
| Retrieval | **hit@1 / hit@3 / hit@5** | Evidence found in the top k chunks |
| | **recall@5** | Share of *all* required facts retrieved (important for multi-hop) |
| | **MRR** | 1 / rank of the first relevant chunk. Rewards putting evidence first. |
| | **mrr_paraphrase** | MRR on paraphrased questions only, where semantic search should matter |
| Answer | **answer_f1** | Token-overlap F1 against the reference. A cheap lexical proxy, blind to paraphrase. |
| | **groundedness** | Share of the answer's content words found in the passages it cites. Low values flag hallucination. |
| | **citation_valid / cites_relevant_doc** | Citations point to real passages, and at least one comes from a relevant doc |
| | **abstention** | Declines on unanswerable questions; *false abstention rate* on answerable ones |
| | **LLM judge** *(optional)* | Correctness from 1 to 5 against the reference, and whether every claim is supported by the context |

The **LLM judge** turns on automatically when an API key is set (`claude-sonnet-5-5` by
default, configurable). It asks two narrow questions instead of one vague "quality"
score, because narrow rubrics give more consistent verdicts. Use a different or stronger
model than the generator, and spot-check some verdicts by hand.

### Running it

```bash
rag-lite eval                                     # 12-config sweep + answer eval
rag-lite eval --embedders lsa,sentence-transformers   # also compare embedders (24 configs)
rag-lite eval --quick                             # answer eval for the current config only
```

The outputs go to `results/`:
- `report.md`: config, ranked sweep table, answer metrics, per-question results, and a **list of failures to read by hand**
- `retrieval_sweep.csv` and `retrieval_sweep.png`
- `generation_results.jsonl`

[`notebooks/evaluation.ipynb`](notebooks/evaluation.ipynb) walks through the same
analysis with tables and charts, breaks results down by question type, and maps common
symptoms to fixes.

### Baseline results (offline: LSA embedder + extractive generator)

These numbers come from the fully offline configuration (no model download, no API key),
so anyone can reproduce them exactly with `RAG_EMBEDDER=lsa rag-lite eval`.

![Retrieval sweep](results/retrieval_sweep.png)

| Config (top 5 by MRR) | hit@1 | hit@5 | MRR | MRR (paraphrase) |
|---|---|---|---|---|
| fixed-200 · dense | 0.867 | 0.967 | 0.906 | 0.595 |
| section-200 · hybrid | 0.833 | 0.967 | 0.894 | 0.643 |
| fixed-200 · hybrid | 0.833 | 0.967 | 0.894 | 0.619 |
| section-200 · dense | 0.833 | 0.967 | 0.892 | 0.643 |
| section-200 · bm25 | 0.833 | 0.967 | 0.883 | 0.595 |

| Answer metric (extractive baseline) | Value |
|---|---|
| Answer F1, factual / multi-hop / paraphrase | 0.43 / 0.14 / 0.06 |
| False abstention rate (answerable questions) | 0.27 |
| Abstention on unanswerable questions | 1.00 |
| Citations valid / cite a relevant doc | 1.00 / 0.95 |

**What the baseline shows:**
- **Paraphrase is the weak spot.** MRR drops from about 0.9 to about 0.6 on paraphrased
  questions, because LSA is still a word-overlap method. This is the gap a neural
  embedder should close. Run `--embedders lsa,sentence-transformers` to measure it.
- **Large fixed windows hurt precision.** `fixed-400` has the lowest hit@1, because the
  fact is buried in a chunk that mixes topics.
- **The extractive baseline is safe but weak.** It never makes things up (groundedness
  1.0, 100% abstention on traps), but it gives up on 27% of answerable questions and
  can't combine facts for multi-hop questions. That is what the LLM is for.
- **Read differences with care.** With 30 answerable questions, one question is worth
  0.033. Differences smaller than about 0.05 are within noise. Grow the eval set before
  making fine-grained decisions.

> To add the headline configuration, set `ANTHROPIC_API_KEY` and run
> `rag-lite eval --embedders lsa,sentence-transformers`. The report, chart and judge
> scores regenerate automatically.

---

## Configuration

Settings come from environment variables; the CLI flags `--embedder`, `--retriever`,
`--llm` and `--top-k` override them.

| Variable | Default | Options / notes |
|---|---|---|
| `RAG_DOCS_DIR` | `data/docs` | Folder of `.md` / `.txt` files |
| `RAG_INDEX_DIR` | `.index` | Chroma persistence folder |
| `RAG_CHUNK_STRATEGY` | `section` | `section` or `fixed` |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `200` / `40` | In words |
| `RAG_EMBEDDER` | `sentence-transformers` | `sentence-transformers`, `openai`, `lsa` |
| `RAG_EMBED_MODEL` | per backend | e.g. `BAAI/bge-small-en-v1.5` |
| `RAG_RETRIEVER` | `hybrid` | `dense`, `bm25`, `hybrid` |
| `RAG_TOP_K` | `5` | Passages sent to the LLM |
| `RAG_LLM` | `auto` | `auto`, `anthropic`, `openai`, `extractive` |
| `RAG_LLM_MODEL` | `claude-haiku-5-5` / `gpt-5-mini` | Generator model |
| `RAG_JUDGE` / `RAG_JUDGE_MODEL` | `auto` / `claude-sonnet-5-5` | `none` disables the judge |

---

## Project structure

```text
rag-lite/
├── src/rag_lite/
│   ├── config.py           # Settings: every quality knob in one place
│   ├── ingest.py           # loading + structure-aware chunking
│   ├── embeddings.py       # Sentence-Transformers / OpenAI / LSA
│   ├── vector_store.py     # Chroma wrapper, incremental sync
│   ├── retrieval.py        # dense, BM25, hybrid (RRF)
│   ├── generation.py       # prompt, citations, abstention, LLM backends
│   ├── pipeline.py         # ingest → retrieve → generate
│   ├── cli.py              # rag-lite ingest | ask | eval
│   └── evaluation/
│       ├── metrics.py      # retrieval + answer metrics
│       ├── judge.py        # optional LLM-as-judge
│       └── run.py          # sweep, answer eval, report, chart
├── data/
│   ├── docs/               # sample corpus (fictional product docs)
│   └── eval_set.jsonl      # 34 labelled questions
├── notebooks/evaluation.ipynb
├── results/                # generated by `rag-lite eval`
└── tests/test_rag_lite.py  # 21 offline tests (fake embedder, mocked LLMs)
```

---

## Limitations and next steps

- **Small eval set.** Thirty answerable questions is enough to catch regressions, not to
  rank close configurations (see the noise note above). Next step: grow it to 100+
  questions, partly generated by an LLM from the docs and reviewed by hand.
- **No re-ranker.** A cross-encoder (e.g. `BAAI/bge-reranker-base`) over the top 20
  hybrid candidates is the usual next gain in hit@1.
- **Markdown and text only.** PDF, HTML or Confluence loaders would plug into `ingest.py`.
- **Single-shot queries.** Query rewriting or decomposition would help multi-hop
  questions.
- **CI gating.** Run `rag-lite eval --quick` in CI and fail the build if MRR or the
  abstention rate drops below a threshold.

## License

MIT
