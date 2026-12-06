"""Evaluate First-Pass Retrieval (Lexical BM25 vs Qdrant Dense vs Hybrid RRF) on iApp splits."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings
from src.data.iapp_loader import canonical_passage_id, load_iapp_splits
from src.providers import get_embeddings
from src.retrieval.dense_qdrant import QdrantDenseRetriever
from src.retrieval.hybrid import HybridRRFRetriever
from src.retrieval.lexical import ThaiLexicalRetriever
from src.retrieval.types import RetrievedChunk


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * p))
    return round(sorted_vals[idx], 2)


def _chunk_covers_gold(chunk: RetrievedChunk, gold_pid: str, answers: dict[str, Any]) -> bool:
    if chunk.passage_id != gold_pid:
        return False
    starts = answers.get("answer_start", [])
    ends = answers.get("answer_end", [])
    texts = answers.get("text", [])
    for idx, (s, t) in enumerate(zip(starts, texts)):
        e = ends[idx] if idx < len(ends) else (s + len(t))
        if chunk.char_start <= s and e <= chunk.char_end:
            return True
    return False


def evaluate_split(
    retriever: HybridRRFRetriever,
    rows: list[dict[str, Any]],
    top_k: int = 3,
    eval_k: int = 5,
) -> dict[str, Any]:
    modes = ("lexical", "dense", "hybrid")

    # Warmup queries (first 5 rows) so warm latency excludes cold client/model init
    for row in rows[:5]:
        for mode in modes:
            retriever.search(row["question"], mode=mode, k=eval_k)

    per_mode_records: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    for row in rows:
        q = row["question"]
        qid = row["question_id"]
        gold_pid = canonical_passage_id(row["context"])
        answers = row["answers"]

        for mode in modes:
            t0 = time.perf_counter()
            hits = retriever.search(q, mode=mode, k=eval_k)
            ms = (time.perf_counter() - t0) * 1000.0

            span_hit_at_1 = bool(hits and _chunk_covers_gold(hits[0], gold_pid, answers))
            span_hit_at_3 = any(_chunk_covers_gold(c, gold_pid, answers) for c in hits[:top_k])
            span_hit_at_5 = any(_chunk_covers_gold(c, gold_pid, answers) for c in hits[:eval_k])
            passage_hit_at_3 = any(c.passage_id == gold_pid for c in hits[:top_k])

            rr = 0.0
            for rank_idx, c in enumerate(hits[:eval_k], start=1):
                if _chunk_covers_gold(c, gold_pid, answers):
                    rr = 1.0 / rank_idx
                    break

            per_mode_records[mode].append(
                {
                    "question_id": qid,
                    "question": q,
                    "gold_passage_id": gold_pid,
                    "gold_title": row.get("title", ""),
                    "gold_answer": (answers.get("text") or [""])[0],
                    "span_hit_at_1": span_hit_at_1,
                    "span_hit_at_3": span_hit_at_3,
                    "span_hit_at_5": span_hit_at_5,
                    "passage_hit_at_3": passage_hit_at_3,
                    "rr": rr,
                    "latency_ms": ms,
                    "top3": [
                        {
                            "rank": c.rank,
                            "chunk_id": c.chunk_id,
                            "title": c.title,
                            "score": c.score,
                        }
                        for c in hits[:top_k]
                    ],
                }
            )

    summary: dict[str, Any] = {}
    n = len(rows)
    for mode in modes:
        recs = per_mode_records[mode]
        lats = sorted(r["latency_ms"] for r in recs)
        summary[mode] = {
            "total": n,
            "gold_evidence_hit_at_3": round(sum(r["span_hit_at_3"] for r in recs) / n, 4),
            "gold_evidence_hit_at_1": round(sum(r["span_hit_at_1"] for r in recs) / n, 4),
            "gold_evidence_hit_at_5": round(sum(r["span_hit_at_5"] for r in recs) / n, 4),
            "passage_hit_at_3": round(sum(r["passage_hit_at_3"] for r in recs) / n, 4),
            "mrr_at_5": round(sum(r["rr"] for r in recs) / n, 4),
            "latency_p50_ms": round(statistics.median(lats), 2),
            "latency_p95_ms": _percentile(lats, 0.95),
            "latency_mean_ms": round(statistics.mean(lats), 2),
        }

    # Extract paired win/loss examples
    lex_recs = {r["question_id"]: r for r in per_mode_records["lexical"]}
    den_recs = {r["question_id"]: r for r in per_mode_records["dense"]}
    hyb_recs = {r["question_id"]: r for r in per_mode_records["hybrid"]}

    lex_miss_dense_win = []
    dense_miss_lex_win = []
    rrf_saved = []
    all_miss = []

    for qid, lr in lex_recs.items():
        dr = den_recs[qid]
        hr = hyb_recs[qid]
        if (not lr["span_hit_at_3"]) and dr["span_hit_at_3"] and len(lex_miss_dense_win) < 5:
            lex_miss_dense_win.append({"question": lr["question"], "gold_title": lr["gold_title"], "lexical_top3": lr["top3"], "dense_top3": dr["top3"], "hybrid_top3": hr["top3"]})
        elif lr["span_hit_at_3"] and (not dr["span_hit_at_3"]) and len(dense_miss_lex_win) < 5:
            dense_miss_lex_win.append({"question": lr["question"], "gold_title": lr["gold_title"], "lexical_top3": lr["top3"], "dense_top3": dr["top3"], "hybrid_top3": hr["top3"]})
        elif (not lr["span_hit_at_3"]) and (not dr["span_hit_at_3"]) and hr["span_hit_at_3"] and len(rrf_saved) < 5:
            rrf_saved.append({"question": lr["question"], "gold_title": lr["gold_title"], "lexical_top3": lr["top3"], "dense_top3": dr["top3"], "hybrid_top3": hr["top3"]})
        elif (not lr["span_hit_at_3"]) and (not dr["span_hit_at_3"]) and (not hr["span_hit_at_3"]) and len(all_miss) < 5:
            all_miss.append({"question": lr["question"], "gold_title": lr["gold_title"], "gold_answer": lr["gold_answer"], "hybrid_top3": hr["top3"]})

    return {
        "summary": summary,
        "paired_examples": {
            "lexical_miss_dense_win": lex_miss_dense_win,
            "dense_miss_lexical_win": dense_miss_lex_win,
            "rrf_only_win": rrf_saved,
            "all_miss": all_miss,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate First-Pass Retrieval on iApp splits.")
    parser.add_argument("--split", choices=["valid", "test"], required=True)
    args = parser.parse_args()

    settings = Settings.from_env()
    splits = load_iapp_splits(settings.data_zip_path)
    rows = splits[args.split]

    lexical = ThaiLexicalRetriever.load(settings.lexical_index_path)
    embeddings = get_embeddings(settings)
    with QdrantDenseRetriever(
        embeddings=embeddings,
        qdrant_path=settings.qdrant_path,
        qdrant_url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
    ) as dense:
        retriever = HybridRRFRetriever(lexical=lexical, dense=dense, rrf_k=settings.rrf_k)
        result = evaluate_split(retriever, rows, top_k=3, eval_k=5)

    out_dir = settings.project_root / "research" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"retrieval_{args.split}.json"
    payload = {
        "split": args.split,
        "embedding_model": settings.embedding_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "rrf_k": settings.rrf_k,
        **result,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"=== Retrieval Evaluation ({args.split}, n={len(rows)}) ===")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
