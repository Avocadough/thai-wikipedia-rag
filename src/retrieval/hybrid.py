"""Hybrid Reciprocal Rank Fusion (RRF) retriever combining Lexical BM25 + Qdrant Dense."""
from __future__ import annotations

import time
from typing import Any, Literal

from src.retrieval.dense_qdrant import QdrantDenseRetriever
from src.retrieval.lexical import ThaiLexicalRetriever
from src.retrieval.types import RetrievedChunk


class HybridRRFRetriever:
    """Unified retriever supporting lexical, dense, and RRF hybrid search."""

    def __init__(
        self,
        lexical: ThaiLexicalRetriever,
        dense: QdrantDenseRetriever,
        rrf_k: int = 60,
    ) -> None:
        self.lexical = lexical
        self.dense = dense
        self.rrf_k = rrf_k

    def _fuse(
        self,
        lex_hits: list[RetrievedChunk],
        dense_hits: list[RetrievedChunk],
        k: int,
    ) -> list[RetrievedChunk]:
        by_cid: dict[str, RetrievedChunk] = {}
        rrf_scores: dict[str, float] = {}
        lex_ranks: dict[str, int] = {}
        lex_scores: dict[str, float] = {}
        dense_ranks: dict[str, int] = {}
        dense_scores: dict[str, float] = {}

        for c in lex_hits:
            by_cid[c.chunk_id] = c
            lex_ranks[c.chunk_id] = c.rank
            lex_scores[c.chunk_id] = c.score
            rrf_scores[c.chunk_id] = rrf_scores.get(c.chunk_id, 0.0) + (
                1.0 / (self.rrf_k + c.rank)
            )

        for c in dense_hits:
            if c.chunk_id not in by_cid:
                by_cid[c.chunk_id] = c
            dense_ranks[c.chunk_id] = c.rank
            dense_scores[c.chunk_id] = c.score
            rrf_scores[c.chunk_id] = rrf_scores.get(c.chunk_id, 0.0) + (
                1.0 / (self.rrf_k + c.rank)
            )

        ordered = sorted(
            rrf_scores.items(),
            key=lambda pair: (-pair[1], pair[0]),
        )[:k]

        results: list[RetrievedChunk] = []
        for rank_idx, (cid, score) in enumerate(ordered, start=1):
            base = by_cid[cid]
            results.append(
                RetrievedChunk(
                    chunk_id=base.chunk_id,
                    passage_id=base.passage_id,
                    title=base.title,
                    source_url=base.source_url,
                    char_start=base.char_start,
                    char_end=base.char_end,
                    text=base.text,
                    score=round(float(score), 6),
                    rank=rank_idx,
                    method="hybrid",
                    lexical_rank=lex_ranks.get(cid),
                    dense_rank=dense_ranks.get(cid),
                    lexical_score=lex_scores.get(cid),
                    dense_score=dense_scores.get(cid),
                )
            )
        return results

    def search(
        self,
        query: str,
        mode: Literal["hybrid", "dense", "lexical"] = "hybrid",
        k: int = 3,
        candidate_k: int | None = None,
    ) -> list[RetrievedChunk]:
        if mode == "lexical":
            return self.lexical.search(query, k=k)
        if mode == "dense":
            return self.dense.search(query, k=k)
        if mode == "hybrid":
            pool_k = candidate_k if candidate_k is not None else max(20, k * 5)
            lex_hits = self.lexical.search(query, k=pool_k)
            dense_hits = self.dense.search(query, k=pool_k)
            return self._fuse(lex_hits, dense_hits, k=k)
        raise ValueError(f"Unsupported retrieval mode: {mode}")

    def compare(
        self, query: str, k: int = 3, candidate_k: int | None = None
    ) -> dict[str, Any]:
        """Run lexical, dense, and hybrid on the same query for side-by-side comparison."""
        pool_k = candidate_k if candidate_k is not None else max(20, k * 5)

        t0 = time.perf_counter()
        lex_pool = self.lexical.search(query, k=pool_k)
        lex_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        dense_pool = self.dense.search(query, k=pool_k)
        dense_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        hybrid_hits = self._fuse(lex_pool, dense_pool, k=k)
        fuse_ms = (time.perf_counter() - t2) * 1000.0

        return {
            "query": query,
            "top_k": k,
            "lexical": {
                "chunks": lex_pool[:k],
                "latency_ms": round(lex_ms, 2),
            },
            "dense": {
                "chunks": dense_pool[:k],
                "latency_ms": round(dense_ms, 2),
            },
            "hybrid": {
                "chunks": hybrid_hits,
                "latency_ms": round(lex_ms + dense_ms + fuse_ms, 2),
            },
        }

    def close(self) -> None:
        self.dense.close()

    def __enter__(self) -> "HybridRRFRetriever":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()
