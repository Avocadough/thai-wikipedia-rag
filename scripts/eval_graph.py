"""Evaluate LangGraph end-to-end on frozen 50-question test sample + 25 unanswerable probes."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings
from src.data.iapp_loader import canonical_passage_id, load_iapp_splits
from src.graph.wiki_graph import build_wiki_graph, run_wiki_rag
from src.providers import get_embeddings
from src.retrieval.dense_qdrant import QdrantDenseRetriever
from src.retrieval.hybrid import HybridRRFRetriever
from src.retrieval.lexical import ThaiLexicalRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate LangGraph end-to-end.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output JSON path (defaults to research/results/graph_eval.json)",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    manifest_path = settings.project_root / "data" / "eval" / "eval_manifest.json"
    probes_path = settings.project_root / "data" / "eval" / "unanswerable_probes.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    probes = json.loads(probes_path.read_text(encoding="utf-8"))

    splits = load_iapp_splits(settings.data_zip_path)
    test_by_qid = {r["question_id"]: r for r in splits["test"]}
    sample_rows = [test_by_qid[qid] for qid in manifest["graph_eval_test_sample_qids"]]

    lexical = ThaiLexicalRetriever.load(settings.lexical_index_path)
    embeddings = get_embeddings(settings)
    with QdrantDenseRetriever(
        embeddings=embeddings,
        qdrant_path=settings.qdrant_path,
        qdrant_url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
    ) as dense:
        retriever = HybridRRFRetriever(lexical=lexical, dense=dense, rrf_k=settings.rrf_k)
        graph = build_wiki_graph(retriever, settings)

        # 1. Answerable 50-question frozen test sample
        ans_records: list[dict[str, Any]] = []
        for idx, row in enumerate(sample_rows, start=1):
            gold_pid = canonical_passage_id(row["context"])
            resp = run_wiki_rag(
                query=row["question"],
                retriever=retriever,
                settings=settings,
                mode="hybrid",
                top_k=3,
                compiled_graph=graph,
            )
            first_hit = any(c.passage_id == gold_pid for c in resp.first_pass_chunks)
            post_hit = any(c.passage_id == gold_pid for c in resp.retrieved_chunks)
            valid_cids = {c.chunk_id for c in resp.retrieved_chunks}
            citation_valid = (
                bool(resp.citations)
                and all(cid in valid_cids for cid in resp.citations)
            )
            ans_records.append(
                {
                    "question_id": row["question_id"],
                    "question": row["question"],
                    "gold_title": row.get("title", ""),
                    "gold_answer": (row["answers"].get("text") or [""])[0],
                    "answer": resp.answer,
                    "abstained": resp.abstained,
                    "abstain_reason": resp.abstain_reason,
                    "citations": resp.citations,
                    "citation_valid": citation_valid,
                    "rewrite_used": resp.rewrite_used,
                    "rewritten_query": resp.rewritten_query,
                    "first_pass_passage_hit": first_hit,
                    "post_rewrite_passage_hit": post_hit,
                    "latency_ms": resp.latency_ms,
                }
            )
            if idx % 10 == 0:
                print(f"  Answerable progress: {idx}/{len(sample_rows)}")

        # 2. Unanswerable 25 probes
        probe_records: list[dict[str, Any]] = []
        for idx, probe in enumerate(probes, start=1):
            resp = run_wiki_rag(
                query=probe["question"],
                retriever=retriever,
                settings=settings,
                mode="hybrid",
                top_k=3,
                compiled_graph=graph,
            )
            probe_records.append(
                {
                    "probe_id": probe["probe_id"],
                    "category": probe["category"],
                    "question": probe["question"],
                    "abstained": resp.abstained,
                    "abstain_reason": resp.abstain_reason,
                    "rewrite_used": resp.rewrite_used,
                    "answer": resp.answer,
                    "citations": resp.citations,
                    "latency_ms": resp.latency_ms,
                }
            )

    n_ans = len(ans_records)
    answered = [r for r in ans_records if not r["abstained"]]
    n_probe = len(probe_records)
    ans_lats = sorted(r["latency_ms"] for r in ans_records)
    probe_lats = sorted(r["latency_ms"] for r in probe_records)

    summary = {
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "answerable_sample": {
            "total": n_ans,
            "answered_count": len(answered),
            "false_abstention_count": n_ans - len(answered),
            "answer_coverage_rate": round(len(answered) / n_ans, 4),
            "citation_validity_among_answered": round(
                sum(r["citation_valid"] for r in answered) / len(answered), 4
            ) if answered else 0.0,
            "first_pass_passage_hit_at_3": round(
                sum(r["first_pass_passage_hit"] for r in ans_records) / n_ans, 4
            ),
            "post_rewrite_passage_hit_at_3": round(
                sum(r["post_rewrite_passage_hit"] for r in ans_records) / n_ans, 4
            ),
            "rewrite_trigger_rate": round(
                sum(r["rewrite_used"] for r in ans_records) / n_ans, 4
            ),
            "rewrite_recovery_count": sum(
                1
                for r in ans_records
                if r["rewrite_used"] and (not r["first_pass_passage_hit"]) and r["post_rewrite_passage_hit"]
            ),
            "latency_p50_ms": round(statistics.median(ans_lats), 2),
            "latency_p95_ms": round(ans_lats[min(len(ans_lats) - 1, int(len(ans_lats) * 0.95))], 2),
        },
        "unanswerable_probes": {
            "total": n_probe,
            "abstained_count": sum(r["abstained"] for r in probe_records),
            "abstention_accuracy": round(
                sum(r["abstained"] for r in probe_records) / n_probe, 4
            ),
            "latency_p50_ms": round(statistics.median(probe_lats), 2),
        },
    }

    out_dir = settings.project_root / "research" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output if args.output is not None else (out_dir / "graph_eval.json")
    if not out_path.is_absolute():
        out_path = (settings.project_root / out_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "summary": summary,
                "answerable_records": ans_records,
                "unanswerable_records": probe_records,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("=== LangGraph Evaluation Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
