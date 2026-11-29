"""Experiment runner: retrieval sweep + end-to-end answer evaluation + report.

    rag-lite eval            # full run: sweep 12 retrieval configs, then grade answers
    rag-lite eval --quick    # skip the sweep, grade answers for the current config only

Outputs (in ./results):
    retrieval_sweep.csv        one row per configuration
    generation_results.jsonl   one record per question: answer, contexts, scores
    report.md                  human-readable summary, including the failures to inspect
"""

from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

from ..config import PROJECT_ROOT, Settings
from ..embeddings import Embedder, make_embedder
from ..pipeline import RAGPipeline
from .judge import LLMJudge, make_judge
from .metrics import citation_metrics, groundedness, mean, retrieval_metrics, token_f1

EVAL_SET = PROJECT_ROOT / "data" / "eval_set.jsonl"
RESULTS_DIR = PROJECT_ROOT / "results"

# The sweep compares structure-aware chunking with naive fixed windows of three sizes,
# crossed with the three retrievers. Small enough to run in seconds on a laptop.
CHUNKING = [("section", 200, 40), ("fixed", 100, 20), ("fixed", 200, 40), ("fixed", 400, 80)]
RETRIEVERS = ["bm25", "dense", "hybrid"]


def load_eval_set(path: Path = EVAL_SET) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# --------------------------------------------------------------- retrieval --

def run_retrieval_sweep(base: Settings, items: list[dict], embedders: list[str] | None = None,
                        k: int = 5) -> list[dict]:
    answerable = [q for q in items if q["evidence"]]
    cache: dict[str, Embedder] = {}  # load each embedding model once, reuse across configs
    rows = []
    for emb in embedders or [base.embedder]:
        for strategy, size, overlap in CHUNKING:
            for retriever in RETRIEVERS:
                s = replace(base, embedder=emb, embed_model="" if emb != base.embedder else base.embed_model,
                            chunk_strategy=strategy, chunk_size=size, chunk_overlap=overlap, retriever=retriever)
                if emb not in cache:
                    cache[emb] = make_embedder(emb, s.resolved_embed_model())
                pipe = RAGPipeline(s, embedder=cache[emb], generator=_NoGen())
                stats = pipe.ingest()
                t0 = time.perf_counter()
                per_q = [retrieval_metrics(pipe.retrieve(q["question"], k), q["evidence"]) for q in answerable]
                latency = (time.perf_counter() - t0) / len(answerable) * 1000
                row = {"embedder_kind": emb, "embedder": cache[emb].name, "chunking": f"{strategy}-{size}",
                       "retriever": retriever, "chunks": stats.chunks}
                row |= {m: round(mean(r[m] for r in per_q), 3) for m in per_q[0]}
                # Paraphrased questions share few words with the docs: this column shows
                # where semantic (dense) retrieval earns its keep over keyword search.
                row["mrr_paraphrase"] = round(mean(r["mrr"] for r, q in zip(per_q, answerable)
                                                   if q["type"] == "paraphrase"), 3)
                row["ms_per_query"] = round(latency, 1)
                rows.append(row)
                print(f"  {row['embedder']:<22} {row['chunking']:<12} {retriever:<7} "
                      f"hit@1={row['hit@1']:.2f} hit@5={row['hit@5']:.2f} mrr={row['mrr']:.2f}")
    return rows


def settings_for_row(base: Settings, row: dict) -> Settings:
    """Turn a sweep row back into Settings, e.g. to run the answer eval on the best config."""
    strategy, size, overlap = next(c for c in CHUNKING if f"{c[0]}-{c[1]}" == row["chunking"])
    return replace(base, embedder=row["embedder_kind"], embed_model="", chunk_strategy=strategy,
                   chunk_size=size, chunk_overlap=overlap, retriever=row["retriever"])


class _NoGen:
    """Placeholder generator: the sweep only measures retrieval, so no LLM is created."""
    name = "none"

    def generate(self, question, contexts):  # pragma: no cover - never called
        raise RuntimeError("retrieval-only pipeline")


# -------------------------------------------------------------- generation --

def run_generation_eval(pipe: RAGPipeline, items: list[dict], judge: LLMJudge | None = None) -> tuple[list[dict], dict]:
    records = []
    for q in items:
        ans = pipe.answer(q["question"])
        answerable = bool(q["evidence"])
        rec = {
            "id": q["id"], "type": q["type"], "question": q["question"], "answer": ans.text,
            "reference": q["reference_answer"], "abstained": ans.abstained,
            "correct_abstention": ans.abstained != answerable,  # abstain iff unanswerable
            "retrieved": [sc.chunk.source for sc in ans.contexts], "citations": ans.citations,
            **{f"ms_{k}": v for k, v in ans.timings_ms.items()},
        }
        if answerable:
            rec |= retrieval_metrics(ans.contexts, q["evidence"])
            rec |= citation_metrics(ans, q["relevant_docs"])
            rec["answer_f1"] = round(token_f1(ans.text, q["reference_answer"]), 3)
            rec["groundedness"] = round(groundedness(ans), 3)
            if judge and not ans.abstained:
                rec |= judge.grade(ans, q["reference_answer"])
        records.append(rec)

    ans_recs = [r for r in records if r["reference"]]
    unans = [r for r in records if not r["reference"]]
    judged = [r for r in ans_recs if r.get("judge_correctness") is not None]
    summary = {
        "backend": pipe.generator.name,
        "questions": len(records),
        "answerable": len(ans_recs),
        "unanswerable": len(unans),
        "hit@5": mean(r["hit@5"] for r in ans_recs),
        "answer_f1": mean(r["answer_f1"] for r in ans_recs),
        "groundedness": mean(r["groundedness"] for r in ans_recs if not r["abstained"]),
        "citation_valid": mean(r["citation_valid"] for r in ans_recs if not r["abstained"]),
        "cites_relevant_doc": mean(r["cites_relevant_doc"] for r in ans_recs if not r["abstained"]),
        "false_abstention_rate": mean(r["abstained"] for r in ans_recs),
        "unanswerable_abstention_rate": mean(r["abstained"] for r in unans),
    }
    # Break answer quality down by question type: averages hide where a system fails.
    for qtype in sorted({r["type"] for r in ans_recs}):
        summary[f"answer_f1[{qtype}]"] = mean(r["answer_f1"] for r in ans_recs if r["type"] == qtype)
    if judged:
        summary["judge"] = judge.name  # type: ignore[union-attr]
        summary["judge_correctness_1to5"] = mean(r["judge_correctness"] for r in judged)
        summary["judge_faithful_rate"] = mean(r["judge_faithful"] for r in judged)
    return records, {k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()}


def failures(records: list[dict]) -> list[dict]:
    """The questions worth reading by hand - evaluation is for finding these."""
    out = []
    for r in records:
        reasons = []
        if not r["correct_abstention"]:
            reasons.append("abstained on answerable question" if r["abstained"] else "answered an unanswerable question")
        if r.get("hit@5") == 0.0:
            reasons.append("no relevant document retrieved")
        if r.get("answer_f1") is not None and not r["abstained"] and r["answer_f1"] < 0.2:
            reasons.append(f"low answer F1 ({r['answer_f1']})")
        if r.get("judge_faithful") is False:
            reasons.append("judge: unsupported claims")
        if reasons:
            out.append({"id": r["id"], "question": r["question"], "reasons": reasons, "answer": r["answer"]})
    return out


# ------------------------------------------------------------------ report --

def _md_table(rows: list[dict]) -> str:
    if not rows:
        return "_(none)_"
    cols = list(rows[0])
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines)


def save_sweep_chart(sweep: list[dict], path: Path) -> Path | None:
    """MRR per configuration as a PNG (embedded in the README). Needs matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    configs = list(dict.fromkeys(f"{r['embedder']} · {r['chunking']}" for r in sweep))
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.9 * len(configs) + 1.5), sharey=True)
    height = 0.8 / len(RETRIEVERS)
    for ax, metric, title in [(axes[0], "mrr", "MRR, all answerable questions"),
                              (axes[1], "mrr_paraphrase", "MRR, paraphrased questions only")]:
        for j, retriever in enumerate(RETRIEVERS):
            vals = [next(r[metric] for r in sweep if f"{r['embedder']} · {r['chunking']}" == c
                         and r["retriever"] == retriever) for c in configs]
            ax.barh([i + (j - 1) * height for i in range(len(configs))], vals, height, label=retriever)
        ax.set_yticks(range(len(configs)), configs)
        ax.set_xlim(0, 1)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, title="retriever", loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout()
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return path


def write_report(out_dir: Path, settings: Settings, sweep: list[dict], records: list[dict], summary: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if sweep:
        with open(out_dir / "retrieval_sweep.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sweep[0]))
            w.writeheader()
            w.writerows(sweep)
        save_sweep_chart(sweep, out_dir / "retrieval_sweep.png")
    with open(out_dir / "generation_results.jsonl", "w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    cfg = {k: str(v) for k, v in asdict(settings).items() if k not in ("docs_dir", "index_dir")}
    cfg["embed_model"] = settings.resolved_embed_model()
    cfg["llm"] = summary["backend"]
    parts = [
        "# Evaluation report\n",
        f"Generated {time.strftime('%Y-%m-%d %H:%M')} · {summary['questions']} questions "
        f"({summary['answerable']} answerable, {summary['unanswerable']} unanswerable)\n",
        "## Configuration under test\n", _md_table([cfg]), "",
    ]
    if sweep:
        ranked = sorted(sweep, key=lambda r: (r["mrr"], r["hit@1"]), reverse=True)
        best = ranked[0]
        parts += ["## Retrieval sweep (sorted by MRR)\n", _md_table(ranked), "",
                  f"**Best:** `{best['embedder']}` + `{best['chunking']}` chunking + `{best['retriever']}` "
                  f"retriever (MRR {best['mrr']:.3f}, hit@1 {best['hit@1']:.3f}).\n"]
    parts += ["## Answer quality\n", _md_table([{"metric": k, "value": v} for k, v in summary.items()]), ""]
    if "judge" not in summary:
        parts.append("_No LLM judge configured (set ANTHROPIC_API_KEY or OPENAI_API_KEY); "
                     "answer quality is measured with lexical metrics only._\n")
    parts += ["## Per-question results\n", _md_table([
        {"id": r["id"], "type": r["type"], "hit@5": r.get("hit@5", "-"), "f1": r.get("answer_f1", "-"),
         "grounded": r.get("groundedness", "-"), "abstained": r["abstained"], "ok_abstain": r["correct_abstention"],
         **({"judge": r.get("judge_correctness", "-")} if "judge" in summary else {})}
        for r in records]), ""]
    parts += ["## Failures to inspect\n"]
    fails = failures(records)
    parts += [f"- **{f['id']}** {f['question']}  \n  _{'; '.join(f['reasons'])}_  \n  > {f['answer'][:300]}"
              for f in fails] or ["None 🎉"]
    path = out_dir / "report.md"
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return path


def run_evaluation(settings: Settings, sweep: bool = True, embedders: list[str] | None = None,
                   out_dir: Path = RESULTS_DIR) -> dict:
    items = load_eval_set()
    sweep_rows: list[dict] = []
    if sweep:
        print("Retrieval sweep:")
        sweep_rows = run_retrieval_sweep(settings, items, embedders)

    print("\nAnswer evaluation:")
    pipe = RAGPipeline(settings)
    pipe.ingest()
    judge = make_judge()
    records, summary = run_generation_eval(pipe, items, judge)
    for k, v in summary.items():
        print(f"  {k:<30} {v}")
    path = write_report(out_dir, settings, sweep_rows, records, summary)
    print(f"\nReport written to {path}")
    return {"sweep": sweep_rows, "records": records, "summary": summary}
