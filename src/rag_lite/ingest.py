"""Ingestion: load documents and split them into retrievable chunks.

Chunking is the most underrated quality lever in RAG. The rules used here:

1. **Respect document structure.** Split on Markdown headings first, so a chunk never
   mixes two topics (e.g. "Trash: 30 days" and "Audit logs: 90 days").
2. **Then pack by size** with a sliding window and overlap, so long sections still fit
   the embedder's input limit and facts at a boundary appear in two chunks.
3. **Add a contextual header** ("Doc title > Section") to every chunk. A chunk that
   says "retained for 1 year" is ambiguous on its own; with the header
   "Data Retention > Audit logs" it is both retrievable and citable.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".md", ".markdown", ".txt"}
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass(frozen=True)
class Document:
    doc_id: str   # path relative to the docs folder, e.g. "sso-and-security.md"
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str  # deterministic: same input -> same ID, which makes re-ingestion idempotent
    doc_id: str
    title: str
    section: str
    text: str      # header + body; this is what gets embedded and shown to the LLM

    @property
    def source(self) -> str:
        return f"{self.doc_id} › {self.section}"


def load_documents(docs_dir: Path) -> list[Document]:
    docs = []
    docs_dir = docs_dir.resolve()
    for path in sorted(docs_dir.rglob("*")):
        rel = path.relative_to(docs_dir)
        # Skip hidden files/folders (.git, .env, editor state): never knowledge content.
        if path.suffix.lower() not in SUPPORTED or any(p.startswith(".") for p in rel.parts):
            continue
        text = path.read_text(encoding="utf-8")
        first_h1 = next((m.group(2) for line in text.splitlines() if (m := _HEADING.match(line)) and len(m.group(1)) == 1), None)
        docs.append(Document(rel.as_posix(), first_h1 or path.stem, text))
    if not docs:
        raise FileNotFoundError(f"No .md/.txt documents found in {docs_dir}")
    return docs


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Return (section_title, body) pairs, one per heading. Fenced code is respected."""
    sections: list[tuple[str, str]] = []
    title, buf, in_code = "Overview", [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        m = None if in_code else _HEADING.match(line)
        if m:
            if "".join(buf).strip():
                sections.append((title, "\n".join(buf).strip()))
            title, buf = m.group(2), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((title, "\n".join(buf).strip()))
    return sections


def _pack_lines(body: str, size: int, overlap: int) -> list[str]:
    """Pack whole lines into windows of <= `size` words, carrying ~`overlap` words over.

    Lines are the natural unit of Markdown (list items, table rows, wrapped paragraph
    lines), so packing by line keeps tables and lists readable for the LLM. A single
    line longer than `size` is split by words as a fallback.
    """
    lines: list[str] = []
    for line in body.splitlines():
        words = line.split()
        if len(words) > size:   # rare: one huge line -> hard-wrap it
            lines += [" ".join(words[i:i + size]) for i in range(0, len(words), size)]
        elif words:
            lines.append(line.rstrip())

    windows: list[str] = []
    current: list[str] = []
    for line in lines:
        if current and sum(len(l.split()) for l in current) + len(line.split()) > size:
            windows.append("\n".join(current))
            # Overlap: start the next window with the tail lines of this one, so a fact
            # that straddles the boundary is fully contained in at least one chunk.
            tail, n = [], 0
            for prev in reversed(current):
                if n >= overlap:
                    break
                tail.insert(0, prev)
                n += len(prev.split())
            current = tail if n < size else []
        current.append(line)
    if current:
        windows.append("\n".join(current))
    return windows


def chunk_document(doc: Document, chunk_size: int, chunk_overlap: int, strategy: str = "section") -> list[Chunk]:
    """Split one document into chunks.

    strategy="section" (default): heading-aware, then packed by size (see module doc).
    strategy="fixed": naive sliding window over the whole document, ignoring headings.
        Kept as a baseline so the evaluation can show what structure-awareness buys.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")
    if strategy == "section":
        parts = [(sec, win) for sec, body in _split_sections(doc.text)
                 for win in _pack_lines(body, chunk_size, chunk_overlap)]
    elif strategy == "fixed":
        parts = [(f"part {i + 1}", win) for i, win in enumerate(_pack_lines(doc.text, chunk_size, chunk_overlap))]
    else:
        raise ValueError(f"Unknown chunk strategy {strategy!r}")

    chunks = []
    for idx, (section, window) in enumerate(parts):
        header = doc.title if section == doc.title else f"{doc.title} > {section}"
        text = f"{header}\n{window}"
        # Deterministic ID with a content hash: re-ingesting unchanged docs is a
        # no-op, and edited chunks get new IDs so stale vectors can be removed.
        digest = hashlib.sha1(text.encode()).hexdigest()[:10]
        chunks.append(Chunk(f"{doc.doc_id}#{idx}-{digest}", doc.doc_id, doc.title, section, text))
    return chunks


def build_chunks(docs_dir: Path, chunk_size: int, chunk_overlap: int, strategy: str = "section") -> list[Chunk]:
    return [c for d in load_documents(docs_dir) for c in chunk_document(d, chunk_size, chunk_overlap, strategy)]
