"""Command-line interface: `rag-lite ingest | ask | eval`."""

from __future__ import annotations

import argparse
import logging
import textwrap
from dataclasses import replace

from .config import Settings
from .pipeline import RAGPipeline


def _settings(args: argparse.Namespace) -> Settings:
    # CLI flags override env vars, which override defaults.
    s = Settings()
    overrides = {k: v for k, v in {
        "embedder": args.embedder, "retriever": args.retriever, "llm": args.llm, "top_k": args.top_k,
    }.items() if v is not None}
    return replace(s, **overrides)


def main() -> None:
    ap = argparse.ArgumentParser(prog="rag-lite", description="Lightweight RAG pipeline with evaluation")
    ap.add_argument("--embedder", choices=["sentence-transformers", "openai", "lsa"])
    ap.add_argument("--retriever", choices=["dense", "bm25", "hybrid"])
    ap.add_argument("--llm", choices=["auto", "anthropic", "openai", "extractive"])
    ap.add_argument("--top-k", type=int)
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="Chunk, embed and index the documents")
    ask = sub.add_parser("ask", help="Answer a question from the documents")
    ask.add_argument("question")
    ask.add_argument("--show-context", action="store_true", help="Print the retrieved passages")
    ev = sub.add_parser("eval", help="Run the evaluation suite and write a report")
    ev.add_argument("--quick", action="store_true", help="Skip the configuration sweep")
    ev.add_argument("--embedders", help="Comma-separated embedders to compare in the sweep, "
                                         "e.g. 'lsa,sentence-transformers'")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    settings = _settings(args)

    if args.cmd == "eval":
        from .evaluation.run import run_evaluation
        embedders = args.embedders.split(",") if args.embedders else None
        run_evaluation(settings, sweep=not args.quick, embedders=embedders)
        return

    pipe = RAGPipeline(settings)
    if args.cmd == "ingest":
        st = pipe.ingest()
        print(f"Indexed {st.documents} documents -> {st.chunks} chunks "
              f"({st.embedded} embedded, {st.deleted} stale removed) in {st.seconds}s "
              f"[embedder={pipe.embedder.name}]")
    elif args.cmd == "ask":
        if pipe.store.count() == 0:
            pipe.ingest()
        ans = pipe.answer(args.question)
        print(textwrap.fill(ans.text, 100))
        print("\nSources:")
        for i, sc in enumerate(ans.contexts, 1):
            mark = "*" if i in ans.citations else " "
            print(f" {mark}[{i}] {sc.chunk.source}  (score {sc.score:.3f})")
            if args.show_context:
                print(textwrap.indent(sc.chunk.text, "       "))
        print(f"\n(* = cited)  backend={ans.backend}  retrieve={ans.timings_ms['retrieve']}ms "
              f"generate={ans.timings_ms['generate']}ms")


if __name__ == "__main__":
    main()
