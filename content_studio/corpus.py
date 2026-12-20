"""RAG corpus: load Markdown/text files, chunk them by `##` section, embed and search.

The corpus is small (tens of chunks), so exact cosine search in pure Python is
fast enough and keeps the project free of a vector database. Vectors are cached
in a JSON index next to the corpus and rebuilt when any file or the embedding
model changes.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from langsmith import traceable

CORPUS_SUFFIXES = {".md", ".txt"}
INDEX_VERSION = 1


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


@dataclass
class Chunk:
    chunk_id: str  # "<file>#<n>", stable across runs
    file: str
    doc_title: str
    heading: str
    text: str

    def embedding_text(self) -> str:
        # Anchor the vector with the document and section names, but keep the
        # stored text as the plain body that agents quote and cite.
        return f"{self.doc_title} — {self.heading}\n{self.text}"


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def chunk_document(path: Path, root: Path) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    rel = path.relative_to(root).as_posix()
    title_match = re.search(r"^#\s+(.+)$", raw, flags=re.MULTILINE)
    doc_title = title_match.group(1).strip() if title_match else path.stem
    parts = re.split(r"^##\s+(.+)$", raw, flags=re.MULTILINE)
    chunks: list[Chunk] = []
    if len(parts) == 1:
        body = re.sub(r"^#\s+.+$", "", raw, flags=re.MULTILINE)
        if _clean(body):
            chunks.append(Chunk(f"{rel}#1", rel, doc_title, doc_title, _clean(body)))
        return chunks
    # parts = [preamble, heading1, body1, heading2, body2, ...]
    for n, i in enumerate(range(1, len(parts), 2), start=1):
        heading = parts[i].strip()
        body = _clean(parts[i + 1])
        if body:
            chunks.append(Chunk(f"{rel}#{n}", rel, doc_title, heading, body))
    return chunks


def load_corpus(root: Path) -> list[Chunk]:
    files = sorted(
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in CORPUS_SUFFIXES and p.name.lower() != "readme.md"
    )
    chunks: list[Chunk] = []
    for path in files:
        chunks.extend(chunk_document(path, root))
    return chunks


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class CorpusIndex:
    def __init__(self, root: Path, embedder: Embedder, index_path: Path | None = None):
        self.root = root
        self.embedder = embedder
        self.index_path = index_path or root / ".index.json"
        self.chunks: list[Chunk] = []
        self.vectors: list[list[float]] = []

    def _fingerprint(self, chunks: list[Chunk]) -> str:
        h = hashlib.sha256()
        h.update(f"v{INDEX_VERSION}|{self.embedder.name}".encode())
        for c in chunks:
            h.update(c.chunk_id.encode())
            h.update(c.embedding_text().encode())
        return h.hexdigest()

    def build(self) -> "CorpusIndex":
        chunks = load_corpus(self.root)
        if not chunks:
            raise ValueError(f"No .md or .txt documents found in {self.root}")
        fingerprint = self._fingerprint(chunks)
        if self.index_path.is_file():
            try:
                cached = json.loads(self.index_path.read_text(encoding="utf-8"))
                if cached.get("fingerprint") == fingerprint:
                    self.chunks = [Chunk(**c) for c in cached["chunks"]]
                    self.vectors = cached["vectors"]
                    return self
            except (json.JSONDecodeError, KeyError, TypeError):
                pass  # corrupt cache: rebuild below
        self.chunks = chunks
        self.vectors = self.embedder.embed_documents([c.embedding_text() for c in chunks])
        self.index_path.write_text(
            json.dumps(
                {
                    "fingerprint": fingerprint,
                    "embed_model": self.embedder.name,
                    "chunks": [asdict(c) for c in chunks],
                    "vectors": self.vectors,
                }
            ),
            encoding="utf-8",
        )
        return self

    @traceable(run_type="retriever", name="corpus_search")
    def search(self, query: str, k: int = 4) -> list[dict]:
        """Return the top-k chunks as LangSmith-friendly documents."""
        qv = self.embedder.embed_query(query)
        scored = sorted(
            ((_cosine(qv, v), c) for v, c in zip(self.vectors, self.chunks)),
            key=lambda t: t[0],
            reverse=True,
        )[:k]
        return [
            {
                "page_content": c.text,
                "metadata": {
                    "chunk_id": c.chunk_id,
                    "file": c.file,
                    "doc_title": c.doc_title,
                    "heading": c.heading,
                    "score": round(score, 4),
                },
            }
            for score, c in scored
        ]


class OllamaEmbedder:
    """Wraps langchain-ollama embeddings and adds the nomic task prefixes."""

    def __init__(self, model: str, base_url: str, num_gpu: int | None = None):
        from langchain_ollama import OllamaEmbeddings

        self.name = model
        self._emb = OllamaEmbeddings(model=model, base_url=base_url, num_gpu=num_gpu)
        self._nomic = "nomic" in model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._nomic:
            texts = [f"search_document: {t}" for t in texts]
        return self._emb.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._emb.embed_query(f"search_query: {text}" if self._nomic else text)
