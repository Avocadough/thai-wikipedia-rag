"""Persisted Thai Lexical BM25 Retriever (pythainlp newmm + char 3-grams)."""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from pythainlp.tokenize import word_tokenize

from src.retrieval.types import RetrievedChunk

_ALPHA_NUM_RE = re.compile(r"[a-zA-Z0-9]+(?:\.[0-9]+)?")
_THAI_SPAN_RE = re.compile(r"[ก-๙]+")


def tokenize_thai(text: str) -> list[str]:
    """Tokenize Thai + English text with pythainlp newmm and Thai char 3-grams."""
    if not text:
        return []
    lowered = text.lower()
    tokens: list[str] = []

    # 1. Word segmentation via pythainlp newmm
    for tok in word_tokenize(lowered, engine="newmm", keep_whitespace=False):
        tok_clean = tok.strip()
        if not tok_clean:
            continue
        if _THAI_SPAN_RE.search(tok_clean) or _ALPHA_NUM_RE.search(tok_clean):
            tokens.append(tok_clean)

    # 2. Thai character 3-grams for proper nouns / transliterations
    for span in _THAI_SPAN_RE.findall(lowered):
        if len(span) >= 3:
            for i in range(len(span) - 2):
                tokens.append(span[i : i + 3])

    return tokens


class ThaiLexicalRetriever:
    """In-memory + disk-persisted BM25 retriever with inverted index."""

    def __init__(
        self,
        docs_meta: list[dict[str, Any]],
        doc_lens: list[int],
        avg_dl: float,
        idf: dict[str, float],
        postings: dict[str, list[list[int]]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.docs_meta = docs_meta
        self.doc_lens = doc_lens
        self.avg_dl = avg_dl or 1.0
        self.idf = idf
        self.postings = postings
        self.k1 = k1
        self.b = b

    @classmethod
    def from_documents(
        cls, documents: list[Document], k1: float = 1.5, b: float = 0.75
    ) -> "ThaiLexicalRetriever":
        docs_meta: list[dict[str, Any]] = []
        doc_lens: list[int] = []
        df: Counter[str] = Counter()
        postings: dict[str, list[list[int]]] = defaultdict(list)

        for idx, doc in enumerate(documents):
            m = doc.metadata
            docs_meta.append(
                {
                    "chunk_id": m["chunk_id"],
                    "passage_id": m["passage_id"],
                    "title": m["title"],
                    "source_url": m["source_url"],
                    "char_start": int(m["char_start"]),
                    "char_end": int(m["char_end"]),
                    "text": m["raw_text"],
                }
            )
            toks = tokenize_thai(doc.page_content)
            doc_lens.append(len(toks))
            tf = Counter(toks)
            for term, freq in tf.items():
                df[term] += 1
                postings[term].append([idx, freq])

        n_docs = len(documents)
        avg_dl = (sum(doc_lens) / n_docs) if n_docs else 1.0
        idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }
        return cls(
            docs_meta=docs_meta,
            doc_lens=doc_lens,
            avg_dl=avg_dl,
            idf=idf,
            postings=dict(postings),
            k1=k1,
            b=b,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "k1": self.k1,
            "b": self.b,
            "avg_dl": self.avg_dl,
            "doc_lens": self.doc_lens,
            "idf": self.idf,
            "postings": self.postings,
            "docs_meta": self.docs_meta,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "ThaiLexicalRetriever":
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(
            docs_meta=payload["docs_meta"],
            doc_lens=payload["doc_lens"],
            avg_dl=float(payload["avg_dl"]),
            idf=payload["idf"],
            postings=payload["postings"],
            k1=float(payload.get("k1", 1.5)),
            b=float(payload.get("b", 0.75)),
        )

    def search(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        if not self.docs_meta or k <= 0:
            return []
        q_tokens = set(tokenize_thai(query))
        if not q_tokens:
            return []

        scores: dict[int, float] = defaultdict(float)
        k1 = self.k1
        b = self.b
        avg_dl = self.avg_dl

        for term in q_tokens:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_idx, freq in self.postings.get(term, ()):
                dl = self.doc_lens[doc_idx] or 1
                denom = freq + k1 * (1.0 - b + b * (dl / avg_dl))
                scores[doc_idx] += idf * ((freq * (k1 + 1.0)) / denom)

        ranked = sorted(
            scores.items(),
            key=lambda pair: (-pair[1], self.docs_meta[pair[0]]["chunk_id"]),
        )[:k]

        results: list[RetrievedChunk] = []
        for rank_idx, (doc_idx, score) in enumerate(ranked, start=1):
            meta = self.docs_meta[doc_idx]
            results.append(
                RetrievedChunk(
                    chunk_id=meta["chunk_id"],
                    passage_id=meta["passage_id"],
                    title=meta["title"],
                    source_url=meta["source_url"],
                    char_start=meta["char_start"],
                    char_end=meta["char_end"],
                    text=meta["text"],
                    score=round(float(score), 6),
                    rank=rank_idx,
                    method="lexical",
                    lexical_rank=rank_idx,
                    lexical_score=round(float(score), 6),
                )
            )
        return results
