"""Query persisted Thai Wikipedia RAG index from CLI (without re-indexing)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import Settings
from src.providers import get_embeddings
from src.retrieval.dense_qdrant import QdrantDenseRetriever
from src.retrieval.hybrid import HybridRRFRetriever
from src.retrieval.lexical import ThaiLexicalRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Query persisted Thai Wikipedia RAG indexes.")
    parser.add_argument("query", type=str, help="Thai search query or question")
    parser.add_argument(
        "--mode",
        choices=["hybrid", "dense", "lexical"],
        default="hybrid",
        help="Retrieval mode",
    )
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to retrieve")
    parser.add_argument(
        "--rag",
        action="store_true",
        help="Run full LangGraph RAG workflow to synthesize grounded answer",
    )
    args = parser.parse_args()

    settings = Settings.from_env()
    if not settings.lexical_index_path.exists():
        raise FileNotFoundError(
            f"Lexical index not found at {settings.lexical_index_path}. Run scripts/build_index.py first."
        )

    lexical = ThaiLexicalRetriever.load(settings.lexical_index_path)
    embeddings = get_embeddings(settings)
    dense = QdrantDenseRetriever(
        embeddings=embeddings,
        qdrant_path=settings.qdrant_path,
        qdrant_url=settings.qdrant_url,
        collection_name=settings.qdrant_collection,
    )
    retriever = HybridRRFRetriever(lexical=lexical, dense=dense, rrf_k=settings.rrf_k)

    try:
        if args.rag:
            from src.graph.wiki_graph import run_wiki_rag

            resp = run_wiki_rag(
                query=args.query,
                retriever=retriever,
                settings=settings,
                mode=args.mode,
                top_k=args.top_k,
            )
            print(f"=== RAG Answer (mode={resp.mode}, abstained={resp.abstained}, latency={resp.latency_ms} ms) ===")
            if resp.rewrite_used:
                print(f"Rewritten Query: {resp.rewritten_query}")
            print(resp.answer)
            print(f"\nCitations: {resp.citations}")
            print("\n=== Evidence Passages ===")
            for c in resp.retrieved_chunks:
                print(f"[{c.rank}] {c.chunk_id} | {c.title} | score={c.score}")
                print(f"    URL: {c.source_url}")
                print(f"    Text: {c.text[:280]}{'...' if len(c.text) > 280 else ''}")
        else:
            t0 = time.perf_counter()
            chunks = retriever.search(args.query, mode=args.mode, k=args.top_k)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            print(f"=== Retrieval Only (mode={args.mode}, latency={ms} ms) ===")
            for c in chunks:
                print(f"[{c.rank}] {c.chunk_id} | {c.title} | score={c.score} (lex={c.lexical_rank}, dense={c.dense_rank})")
                print(f"    URL: {c.source_url}")
                print(f"    Offsets: [{c.char_start}, {c.char_end}) | Text: {c.text[:280]}{'...' if len(c.text) > 280 else ''}")
    finally:
        retriever.close()


if __name__ == "__main__":
    main()
